"""Vector store over award abstracts (Chroma), for retrieval-augmented answers.

Documents: one entry per *project* (awards with an identical abstract, ``corpus.project_key``),
represented by its lowest award ID, with every award ID of the project in the metadata so
answers can cite any of them. Each project's title + abstract is split into overlapping word
windows, because the default embedding model reads at most 256 tokens; every chunk starts with
the title. NSF's closing boilerplate sentence ("This award reflects NSF's statutory
mission ...") is removed first: it is in nearly every abstract and carries no topic.

Embeddings are computed here and passed to Chroma explicitly (the collection has no embedding
function), so the embedder is swappable behind the small ``Embedder`` protocol and recorded in
the collection metadata. Default: all-MiniLM-L6-v2 through Chroma's bundled ONNX runtime, on
the CPU, so indexing does not compete with an Ollama run for the GPU.

Optional extraction metadata: with ``--extractions``, each chunk also carries the model's
is_hazard_research flag, hazard types, and U.S. states, so queries can be filtered (e.g. to
AZ/NM/NV/UT for "the Southwest"). These fields are unvalidated LLM output; a filter can drop
relevant projects the model mis-tagged.

Sources: NSF awards, plus SBIR/STTR awards with ``--sbir`` (``collect.sbir``; IDs ``sbir-<hash>``)
and NOAA/USGS grants with ``--usaspending`` (``collect.usaspending``; IDs ``noaa-<FAIN>``,
``usgs-<FAIN>``). Every chunk carries ``source`` ("nsf", "sbir" or "usaspending"); SBIR chunks
also carry ``agency`` and ``phase``, USAspending chunks ``agency`` (NOAA, USGS), ``cfda`` and
``url`` (the award's USAspending page). Most USAspending grants have no title: their chunks are
embedded without one, and ``title`` holds the description's first words for display.
The collection records which sources it holds, and ``corpus_awards`` loads the same awards
for the BM25 half of hybrid search. (The collection keeps its original name,
``nsf_awards_2015``, even when it holds SBIR awards.)

CLI:  python -m hazard_gap.rag.store                 # build (resumes; skips chunks already in)
      python -m hazard_gap.rag.store --extractions data/processed/extractions_qwen2.5_7b_v4.jsonl --rebuild
      python -m hazard_gap.rag.store --extractions data/processed/extractions_qwen2.5_7b_v4.jsonl \
          --sbir --sbir-extractions data/processed/extractions_sbir_qwen2.5_7b_v4.jsonl \
          --usaspending --usaspending-extractions \
          data/processed/extractions_usaspending_qwen2.5_7b_v4.jsonl --rebuild
      python -m hazard_gap.rag.store --status
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from ..agent.search import SNIPPET_CHARS, SearchHit
from ..collect.sbir import PROCESSED_PATH as SBIR_PATH
from ..collect.usaspending import PROCESSED_PATH as USASPENDING_PATH
from ..corpus import clean_abstract, project_key
from ..extract.run import AWARDS_PATH, load_awards, start_year
from ..extract.schema import US_STATES

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORE_DIR = PROJECT_ROOT / "data" / "vectorstore" / "chroma"
COLLECTION = "nsf_awards_2015"

CHUNK_WORDS = 140  # ~200 tokens with the title, under MiniLM's 256-token limit
CHUNK_OVERLAP = 30
BATCH = 128

_BOILERPLATE = re.compile(
    r"This award reflects NSF'?s statutory mission and has been deemed worthy of support through "
    r"evaluation using the Foundation'?s intellectual merit\s+and broader impacts review "
    r"criteria\.?",
    re.IGNORECASE,
)
_STATE_CODES = sorted(set(US_STATES.values()))
SOURCES = ("nsf", "sbir", "usaspending")
SOURCE_PATHS = {"nsf": AWARDS_PATH, "sbir": SBIR_PATH, "usaspending": USASPENDING_PATH}
USASPENDING_AWARD_URL = "https://www.usaspending.gov/award/{}"
DISPLAY_TITLE_WORDS = 12


def display_title(text: str, words: int = DISPLAY_TITLE_WORDS) -> str:
    """First words of an untitled award's description, for lists and citations."""
    w = text.split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def corpus_awards(sources: Iterable[str] = ("nsf",), min_year: int = 2015) -> list[dict]:
    """Awards from the given sources (start year >= min_year), each with ``source`` set."""
    out = []
    for src in sources:
        for a in load_awards(SOURCE_PATHS[src], min_year=min_year):
            out.append({**a, "source": a.get("source") or src})
    return out


def collection_sources(col) -> list[str]:
    """Sources a collection holds (collections built before SBIR support hold NSF only)."""
    return ((col.metadata or {}).get("sources") or "nsf").split("+")


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 via Chroma's bundled ONNX model (downloaded once to ~/.cache/chroma)."""

    name = "all-MiniLM-L6-v2 (chromadb ONNX)"

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(list(texts))]


def strip_boilerplate(text: str) -> str:
    return re.sub(r"\s+", " ", _BOILERPLATE.sub(" ", text)).strip()


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Overlapping windows of ``size`` words; a short last window is merged into the previous."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = size - overlap
    starts = list(range(0, len(words) - overlap, step))
    if len(starts) > 1 and len(words) - starts[-1] < size // 3:
        starts.pop()  # the previous window is extended to the end instead
    out = []
    for n, s in enumerate(starts):
        end = len(words) if n == len(starts) - 1 else s + size
        out.append(" ".join(words[s:end]))
    return out


class Doc(BaseModel):
    id: str  # "<representative award id>#<chunk index>"
    text: str
    metadata: dict[str, Any]


def extraction_metadata(ex: dict | None) -> dict[str, Any]:
    """Flatten an extraction into Chroma-filterable scalars (Chroma metadata has no lists)."""
    if not ex:
        return {"ex_ok": False}
    meta: dict[str, Any] = {
        "ex_ok": True,
        "is_hazard_research": bool(ex.get("is_hazard_research")),
        "primary_hazard": ex.get("primary_hazard") or "",
    }
    for h in ex.get("hazard_types") or []:
        meta[f"hz_{h}"] = True
    for g in ex.get("geographic_focus") or []:
        for c in g.get("us_state_codes") or []:
            if c.upper() in _STATE_CODES:
                meta[f"st_{c.upper()}"] = True
    return meta


def project_docs(
    awards: Iterable[dict],
    extractions: dict[str, dict | None] | None = None,
    size: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP,
) -> list[Doc]:
    """Chunks for every project. extractions: award ID -> extraction dict (or None if failed)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for a in awards:
        if clean_abstract(a.get("abstractText", "")):
            groups[project_key(a)].append(a)
    docs = []
    for members in groups.values():
        members = sorted(members, key=lambda a: str(a["id"]))
        rep = members[0]
        ids = [str(a["id"]) for a in members]
        title = (rep.get("title") or "").strip()
        body = strip_boilerplate(clean_abstract(rep.get("abstractText", "")))
        meta: dict[str, Any] = {
            "award_id": ids[0],
            "award_ids": ",".join(ids),
            "title": title or display_title(body),
            "start_year": start_year(rep) or 0,
            "source": rep.get("source") or "nsf",
            # One flag per member award, so any award ID can be looked up with a where filter.
            **{f"aid_{i}": True for i in ids},
        }
        if meta["source"] == "sbir":
            meta["agency"] = rep.get("agency") or ""
            meta["phase"] = rep.get("phase") or ""
        elif meta["source"] == "usaspending":
            meta["agency"] = rep.get("agency") or ""
            meta["cfda"] = rep.get("cfdaNumber") or ""
            if rep.get("generatedId"):
                meta["url"] = USASPENDING_AWARD_URL.format(rep["generatedId"])
        if extractions is not None:
            # The project's extraction: first member with a successful one (same rule as the
            # gap analysis's collapse_to_projects).
            ex = next((extractions[i] for i in ids if extractions.get(i)), None)
            meta.update(extraction_metadata(ex))
        chunks = chunk_words(body, size, overlap) or [""]
        for n, chunk in enumerate(chunks):
            docs.append(
                Doc(
                    id=f"{ids[0]}#{n}",
                    text=f"{title}. {chunk}".strip() if title else chunk,
                    metadata={**meta, "chunk": n, "n_chunks": len(chunks)},
                )
            )
    return docs


def load_extractions(path: Path) -> tuple[dict[str, dict | None], str]:
    """award ID -> extraction (None when it failed), and a tag "<model> <prompt version>"."""
    out: dict[str, dict | None] = {}
    tag = ""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[str(r["id"])] = r.get("extraction")
            tag = tag or f"{r.get('model')} {r.get('prompt_version')}"
    return out, tag


def open_collection(store_dir: Path = STORE_DIR, name: str = COLLECTION, client=None):
    import chromadb

    client = client or chromadb.PersistentClient(path=str(store_dir))
    return client.get_collection(name, embedding_function=None)


def build_index(
    docs: list[Doc],
    embedder: Embedder,
    *,
    store_dir: Path = STORE_DIR,
    name: str = COLLECTION,
    extractions_tag: str = "none",
    sources: Sequence[str] = ("nsf",),
    rebuild: bool = False,
    client=None,
    batch: int = BATCH,
) -> dict[str, Any]:
    """Add docs not yet in the collection. ``rebuild`` drops the collection first.

    Refuses to add to an existing collection built with a different embedder or extraction tag
    (mixing them would make similarity scores or filters inconsistent): pass rebuild=True.
    """
    import chromadb

    client = client or chromadb.PersistentClient(path=str(store_dir))
    if rebuild and name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    meta = {
        "embedder": embedder.name,
        "chunk_words": CHUNK_WORDS,
        "chunk_overlap": CHUNK_OVERLAP,
        "extractions": extractions_tag,
        "sources": "+".join(sources),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    col = client.get_or_create_collection(
        name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}, metadata=meta
    )
    for key in ("embedder", "extractions", "sources"):
        have = (col.metadata or {}).get(key, "nsf" if key == "sources" else None)
        if have != meta[key]:
            raise ValueError(
                f"collection {name!r} was built with {key}={have!r}, not {meta[key]!r}; "
                "use rebuild=True (--rebuild)"
            )
    existing = set(col.get(include=[])["ids"]) if col.count() else set()
    todo = [d for d in docs if d.id not in existing]
    t0 = time.time()
    for i in range(0, len(todo), batch):
        part = todo[i : i + batch]
        col.add(
            ids=[d.id for d in part],
            embeddings=embedder.embed([d.text for d in part]),
            documents=[d.text for d in part],
            metadatas=[d.metadata for d in part],
        )
        if (i // batch) % 10 == 0:
            log.info("indexed %d/%d chunks", i + len(part), len(todo))
    return {
        "chunks_total": col.count(),
        "chunks_added": len(todo),
        "projects": len({d.metadata["award_id"] for d in docs}),
        "seconds": round(time.time() - t0, 1),
        "collection_metadata": col.metadata,
    }


def where_filter(
    *,
    hazard: str | None = None,
    states: Iterable[str] = (),
    hazard_research_only: bool = False,
    source: str | None = None,
) -> dict[str, Any] | None:
    """Chroma ``where`` clause over the extraction metadata and source (None if no filter)."""
    clauses: list[dict[str, Any]] = []
    if source:
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
        clauses.append({"source": source})
    if hazard_research_only:
        clauses.append({"is_hazard_research": True})
    if hazard:
        clauses.append({f"hz_{hazard}": True})
    codes = sorted({s.strip().upper() for s in states if s.strip()})
    bad = [c for c in codes if c not in _STATE_CODES]
    if bad:
        raise ValueError(f"unknown state codes: {bad}")
    if len(codes) == 1:
        clauses.append({f"st_{codes[0]}": True})
    elif codes:
        clauses.append({"$or": [{f"st_{c}": True} for c in codes]})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class Passage(BaseModel):
    chunk_id: str
    text: str
    similarity: float  # 1 - cosine distance


class ProjectHit(BaseModel):
    award_id: str
    award_ids: list[str]
    title: str
    start_year: int | None
    similarity: float  # best chunk
    passages: list[Passage]  # matching chunks, best first
    metadata: dict[str, Any]
    # Rank in each retriever that found it (1 = best), e.g. {"vector": 3, "bm25": 1}.
    ranks: dict[str, int] = {}


class VectorSearch:
    """Semantic search over the collection, grouped by project.

    Also implements the agent's ``Searcher`` protocol (``search`` / ``more_like``), so the
    related-abstract tool can use it instead of BM25.
    """

    def __init__(self, collection, embedder: Embedder) -> None:
        self.col = collection
        self.embedder = embedder
        have = (collection.metadata or {}).get("embedder")
        if have and have != embedder.name:
            raise ValueError(
                f"collection embedded with {have!r}, query embedder is {embedder.name!r}"
            )

    def projects(
        self,
        query: str,
        k: int = 6,
        *,
        where: dict[str, Any] | None = None,
        exclude_ids: Iterable[str] = (),
        per_project: int = 2,
    ) -> list[ProjectHit]:
        return self._vector(self.embedder.embed([query])[0], k, where, exclude_ids, per_project)

    def _vector(
        self,
        qvec: list[float],
        k: int,
        where: dict[str, Any] | None,
        exclude_ids: Iterable[str],
        per_project: int,
    ) -> list[ProjectHit]:
        exclude = {str(i) for i in exclude_ids}
        n = min(max(k * 6, 20), max(self.col.count(), 1))
        res = self.col.query(
            query_embeddings=[qvec],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = _group(res, k, exclude, per_project)
        for rank, h in enumerate(hits, 1):
            h.ranks["vector"] = rank
        return hits

    # --- Searcher protocol -------------------------------------------------------------
    def search(self, query: str, k: int = 5, exclude_ids: Iterable[str] = ()) -> list[SearchHit]:
        return [_to_search_hit(h) for h in self.projects(query, k, exclude_ids=exclude_ids)]

    def more_like(self, award_id: str, k: int = 5) -> list[SearchHit]:
        got = self.col.get(where={f"aid_{award_id}": True}, include=["documents"])
        if not got["ids"]:
            raise KeyError(f"unknown award {award_id}")
        first = min(zip(got["ids"], got["documents"], strict=True))[1]
        return [_to_search_hit(h) for h in self.projects(first, k, exclude_ids=[str(award_id)])]


def _group(res: dict, k: int, exclude: set[str], per_project: int) -> list[ProjectHit]:
    """Group a Chroma query result (one query) into at most k projects, best chunk first."""
    hits: dict[str, ProjectHit] = {}
    for cid, text, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
    ):
        ids = meta["award_ids"].split(",")
        if exclude & set(ids):
            continue  # excluding an award excludes its whole project
        rep = meta["award_id"]
        sim = round(1.0 - float(dist), 4)
        if rep not in hits:
            if len(hits) >= k:
                continue
            hits[rep] = ProjectHit(
                award_id=rep,
                award_ids=ids,
                title=meta.get("title", ""),
                start_year=meta.get("start_year") or None,
                similarity=sim,
                passages=[],
                metadata={
                    key: v
                    for key, v in meta.items()
                    if key not in ("chunk", "award_ids") and not key.startswith("aid_")
                },
            )
        if len(hits[rep].passages) < per_project:
            hits[rep].passages.append(Passage(chunk_id=cid, text=text, similarity=sim))
    return list(hits.values())


class HybridSearch(VectorSearch):
    """Vector search fused with BM25 keyword search by reciprocal rank fusion (RRF).

    Why: the small embedding model can let one part of a question dominate. In testing,
    "hurricane impacts on hospitals and healthcare on the Gulf Coast" retrieved six Gulf hurricane
    projects and missed the hospital-evacuation award that BM25 ranks first. RRF score is
    sum(1 / (rrf_k + rank)) over the two rankings (rrf_k = 60, the usual constant).

    BM25 hits are looked up in Chroma, which applies the same ``where`` filter and supplies the
    project's best-matching passages, so both retrievers return the same kind of hit.
    """

    def __init__(self, collection, embedder: Embedder, bm25, rrf_k: int = 60) -> None:
        super().__init__(collection, embedder)
        self.bm25 = bm25
        self.rrf_k = rrf_k

    def projects(
        self,
        query: str,
        k: int = 6,
        *,
        where: dict[str, Any] | None = None,
        exclude_ids: Iterable[str] = (),
        per_project: int = 2,
    ) -> list[ProjectHit]:
        exclude = {str(i) for i in exclude_ids}
        n_cand = max(3 * k, 15)
        qvec = self.embedder.embed([query])[0]
        vec = self._vector(qvec, n_cand, where, exclude, per_project)
        found: dict[str, ProjectHit] = {h.award_id: h for h in vec}
        rank_of_rep: dict[str, int] = {}
        for hit in self.bm25.search(query, k=n_cand, exclude_ids=exclude):
            clause = {f"aid_{hit.award_id}": True}
            res = self.col.query(
                query_embeddings=[qvec],
                n_results=per_project,
                where={"$and": [where, clause]} if where else clause,
                include=["documents", "metadatas", "distances"],
            )
            grouped = _group(res, 1, exclude, per_project)
            if not grouped:
                continue  # filtered out, or not in the index
            h = grouped[0]
            if h.award_id in rank_of_rep:
                continue
            rank_of_rep[h.award_id] = len(rank_of_rep) + 1
            found.setdefault(h.award_id, h)
        for rep, r in rank_of_rep.items():
            found[rep].ranks["bm25"] = r

        def rrf(h: ProjectHit) -> float:
            return sum(1.0 / (self.rrf_k + r) for r in h.ranks.values())

        return sorted(found.values(), key=lambda h: (-rrf(h), h.award_id))[:k]


def _to_search_hit(h: ProjectHit) -> SearchHit:
    text = h.passages[0].text if h.passages else ""
    return SearchHit(
        award_id=h.award_id,
        title=h.title,
        start_year=h.start_year,
        score=h.similarity,
        snippet=text[:SNIPPET_CHARS],
        same_abstract_ids=[i for i in h.award_ids if i != h.award_id],
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the Chroma vector store over award abstracts.")
    ap.add_argument("--extractions", type=Path, help="extractions JSONL to add as filter metadata")
    ap.add_argument("--rebuild", action="store_true", help="drop and rebuild the collection")
    ap.add_argument("--sbir", action="store_true", help="also index SBIR awards (collect.sbir)")
    ap.add_argument("--sbir-extractions", type=Path, help="SBIR extractions JSONL (with --sbir)")
    ap.add_argument("--usaspending", action="store_true",
                    help="also index NOAA/USGS grants (collect.usaspending)")  # fmt: skip
    ap.add_argument("--usaspending-extractions", type=Path,
                    help="NOAA/USGS extractions JSONL (with --usaspending)")  # fmt: skip
    ap.add_argument("--limit", type=int, help="index only the first N projects (smoke test)")
    ap.add_argument("--min-year", type=int, default=2015)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.status:
        col = open_collection()
        ids = col.get(include=[])["ids"]
        print(json.dumps({"chunks": len(ids), "projects": len({i.split("#")[0] for i in ids}),
                          "metadata": col.metadata}, indent=2))  # fmt: skip
        return
    extractions, tag = (None, "none")
    if args.extractions:
        extractions, tag = load_extractions(args.extractions)
    sources = ["nsf"]
    for src in ("sbir", "usaspending"):
        on, ex_path = getattr(args, src), getattr(args, f"{src}_extractions")
        if on:
            sources.append(src)
        if ex_path:
            if not on or extractions is None:
                ap.error(f"--{src}-extractions needs --{src} and --extractions")
            src_ex, src_tag = load_extractions(ex_path)
            extractions.update(src_ex)
            if src_tag != tag.split(";")[0]:
                tag = f"{tag}; {src}: {src_tag}"
        elif on and extractions is not None:
            ap.error(f"--{src} with --extractions needs --{src}-extractions (else no metadata)")
    docs = project_docs(corpus_awards(sources, min_year=args.min_year), extractions)
    if args.limit:
        keep = sorted({d.metadata["award_id"] for d in docs})[: args.limit]
        docs = [d for d in docs if d.metadata["award_id"] in set(keep)]
    log.info("%d chunks from %d projects", len(docs), len({d.metadata["award_id"] for d in docs}))
    summary = build_index(
        docs, MiniLMEmbedder(), extractions_tag=tag, sources=sources, rebuild=args.rebuild
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
