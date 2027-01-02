"""Answer questions about the award corpus with citations to award IDs (retrieval-augmented).

Steps:
  1. Retrieve the top-k projects for the question from the Chroma store (``rag.store``),
     optionally filtered by the extraction metadata (hazard, states, hazard research only).
  2. Ask the local LLM to answer from those passages only, citing award IDs in brackets.
  3. Check every cited ID against the retrieved sources. IDs that were not retrieved are
     reported as ``invalid_citations`` (a fabricated or misremembered citation), and the answer
     is flagged. Sources the answer never cites are listed too, so a reader can see what was
     retrieved but not used.

The answer is only as good as retrieval: a project the retriever misses cannot be cited, and
"the sources do not cover this" means the top-k passages did not, not that no such award exists.

Every answer is appended to the audit log (``agent/audit.py``) as tool ``rag_answer``.

CLI:
  python -m hazard_gap.rag.answer "What research covers wildfire threats to the power grid in the Southwest?"
  python -m hazard_gap.rag.answer "..." --states AZ NM NV UT --hazard wildfire --hazard-only
  python -m hazard_gap.rag.answer "..." --retrieve-only
  python -m hazard_gap.rag.answer "..." --source sbir      # only SBIR awards (if indexed)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

import requests
from pydantic import BaseModel

from ..agent.audit import ToolCallLog
from ..agent.search import BM25Index
from ..extract.schema import US_STATES
from .store import (
    SOURCES,
    HybridSearch,
    MiniLMEmbedder,
    ProjectHit,
    VectorSearch,
    collection_sources,
    corpus_awards,
    open_collection,
    where_filter,
)

TOOL_NAME = "rag_answer"
DEFAULT_K = 6
SOURCE_CHARS = 1400  # per source; keeps k=6 sources inside a 4,096-token context

# Prompt versions (tuned on a handful of ad-hoc questions only, no labeled QA set):
#   r1  first version.
#   r2  r1 cited loosely related sources with speculation ("could be relevant to ...", "could
#       include asteroid impacts"): ask for direct relevance only and a note on what's missing.
#   r3  r2 copied the question's place onto a source ("focuses on the Southwest region" for an
#       abstract that names no region): never attribute the question's place to a source.
#   r4  SBIR awards added to the index: the prompt names both NSF and SBIR/STTR awards and the
#       SBIR ID form; sources show the funding agency. Rules otherwise unchanged from r3.
#   r5  NOAA and USGS grants (from USAspending) added: the prompt names them and their ID form
#       (noaa-/usgs- + the grant number). Rules otherwise unchanged from r3. Example IDs in the
#       prompt are made up and match no award.
PROMPT_VERSION = "r5"
NO_COVERAGE = "The retrieved awards do not cover this question."
SYSTEM_PROMPT = """\
You answer questions about U.S. federally funded research awards, using ONLY the sources
provided. Sources are National Science Foundation (NSF) grants, with 7-digit IDs; Small
Business Innovation Research (SBIR/STTR) awards from various agencies, with IDs like
sbir-0a1b2c3d4e5f; and NOAA or USGS grants, with IDs like noaa-NA00ABC1234567 or
usgs-G00AC00000. Each source starts with its award ID in square brackets, then the year and,
for non-NSF awards, the funding agency.

Rules:
- Cite the award ID in square brackets after every statement that uses a source, e.g. [2012345],
  [sbir-0a1b2c3d4e5f] or [noaa-NA00ABC1234567]. Cite only IDs that appear in the sources. Never
  make up an ID.
- Use only what the sources say. Do not add locations, funding amounts, findings, or institutions
  that the sources do not state.
- Include a source only if it directly addresses the question. Many retrieved sources are only
  loosely related: leave those out. Never speculate about how a source "could" or "might" relate.
- Places: say a source is about a place only if that source's own text names the place. Never
  carry a place from the question over to a source. If the question names a place and a source
  names no place, say the source does not state where the work is focused.
- If the sources address only part of the question (for example the hazard but not the place or
  the infrastructure), answer that part and say plainly which part they do not cover.
- If no source directly addresses the question, reply only: "{NO_COVERAGE}"
- Be concise: one short bullet per relevant award, saying what it studies.
""".replace("{NO_COVERAGE}", NO_COVERAGE)

# Places a question may name, for the deterministic place-attribution check. A region also
# counts as supported if the source names one of its states.
REGIONS: dict[str, list[str]] = {
    "southwest": ["arizona", "new mexico", "nevada", "utah"],
    "pacific northwest": ["washington", "oregon", "idaho"],
    "northwest": ["washington", "oregon", "idaho"],
    "northeast": ["new york", "new jersey", "pennsylvania", "new england"],
    "new england": ["maine", "vermont", "new hampshire", "massachusetts", "connecticut",
                    "rhode island"],
    "southeast": ["florida", "georgia", "carolina", "alabama"],
    "midwest": ["ohio", "illinois", "indiana", "michigan", "wisconsin", "iowa", "missouri",
                "minnesota", "great lakes"],
    "great lakes": ["michigan", "ohio", "wisconsin", "illinois", "lake erie", "lake michigan"],
    "gulf coast": ["texas", "louisiana", "mississippi", "alabama", "florida", "gulf of mexico"],
    "great plains": ["kansas", "nebraska", "oklahoma", "dakota"],
    "appalachia": ["west virginia", "kentucky", "appalachian"],
    "west coast": ["california", "oregon", "washington"],
    "east coast": ["atlantic"],
}  # fmt: skip
PLACE_TERMS = sorted(
    set(REGIONS) | {s for s in US_STATES if s not in {"us virgin islands"}}, key=len, reverse=True
)

_ID = re.compile(r"(?<![\w-])(?:\d{7}|sbir-[0-9a-f]{12}|(?:noaa|usgs)-[A-Za-z0-9]+)(?![\w-])")
_BRACKET = re.compile(r"\[([^\[\]]{1,200})\]")


class Generator(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str: ...


@dataclass
class OllamaChat:
    model: str = "qwen2.5:7b"
    host: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    )
    # Same context size as the extraction backend, so Ollama reuses the loaded model instead of
    # reloading it with different settings (which would slow a concurrent extraction run).
    num_ctx: int = 4096
    num_predict: int = 700
    timeout: float = 300.0
    session: requests.Session = field(default_factory=requests.Session)

    def complete(self, system: str, user: str) -> str:
        resp = self.session.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": self.num_ctx,
                    "num_predict": self.num_predict,
                },
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


class Source(BaseModel):
    award_id: str
    award_ids: list[str]
    title: str
    start_year: int | None
    similarity: float
    source: str = "nsf"
    agency: str = ""
    url: str = ""  # award page, when the source has stable ones (USAspending)
    ranks: dict[str, int] = {}  # rank in each retriever that found it
    cited: bool = False


class Answer(BaseModel):
    question: str
    answer: str | None
    citations: list[str]  # cited award IDs that were retrieved, in order of first citation
    invalid_citations: list[str]  # cited IDs that were not among the retrieved sources
    sources: list[Source]
    filters: dict[str, Any]
    k: int
    model: str | None
    prompt_version: str = PROMPT_VERSION
    embedder: str
    retriever: str = ""
    time: str
    seconds: float
    warnings: list[str] = []


def format_sources(hits: list[ProjectHit], max_chars: int = SOURCE_CHARS) -> str:
    blocks = []
    for h in hits:
        # Passages overlap by a few words; join distinct ones in document order.
        passages = sorted(h.passages, key=lambda p: int(p.chunk_id.split("#")[1]))
        # Every chunk starts with "<title>. "; keep the title once.
        prefix = f"{h.title}. "
        text = " ... ".join(
            p.text.removeprefix(prefix) if n else p.text for n, p in enumerate(passages)
        )
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " ..."
        blocks.append(f"[{h.award_id}]{source_label(h.start_year, h.metadata)}\n{text}")
    return "\n\n".join(blocks)


def source_label(year: int | None, meta: dict[str, Any]) -> str:
    """ " (2019)" for NSF, " (2019, SBIR Phase II, Department of Defense)" for SBIR,
    " (2023, NOAA grant)" for USAspending."""
    parts = [str(year)] if year else []
    if meta.get("source") == "sbir":
        parts.append(" ".join(x for x in ("SBIR", meta.get("phase") or "") if x))
        if meta.get("agency"):
            parts.append(meta["agency"])
    elif meta.get("source") == "usaspending":
        parts.append(f"{meta.get('agency') or 'federal'} grant")
    return f" ({', '.join(parts)})" if parts else ""


def user_prompt(question: str, hits: list[ProjectHit]) -> str:
    return f"Question: {question.strip()}\n\nSources:\n\n{format_sources(hits)}"


def cited_ids(answer: str) -> list[str]:
    """Award IDs the answer cites in brackets, in order: 7-digit NSF IDs, SBIR IDs and
    NOAA/USGS IDs (e.g. [2012345], [2012345, 2054321], [sbir-0a1b2c3d4e5f], [usgs-G23AC00248])."""
    out: list[str] = []
    for m in _BRACKET.finditer(answer):
        for i in _ID.findall(m.group(1)):
            if i not in out:
                out.append(i)
    return out


def check_citations(answer: str, hits: list[ProjectHit]) -> tuple[list[str], list[str], set[str]]:
    """(valid cited IDs as representative IDs, invalid IDs, representative IDs cited).

    Citing any award of a project counts as citing that project.
    """
    rep_of = {i: h.award_id for h in hits for i in h.award_ids}
    valid, invalid, reps = [], [], set()
    for i in cited_ids(answer):
        if i in rep_of:
            valid.append(i)
            reps.add(rep_of[i])
        else:
            invalid.append(i)
    return valid, invalid, reps


_NEGATION = re.compile(r"\b(not|no|nor|without|doesn't|don't|unclear)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def place_terms(text: str) -> list[str]:
    """Known U.S. states and regions named in text (longest match wins: "pacific northwest"
    suppresses "northwest", "west virginia" suppresses "virginia")."""
    low = text.lower()
    found: list[str] = []
    for t in PLACE_TERMS:  # longest first
        if re.search(rf"\b{re.escape(t)}", low) and not any(t in f for f in found):
            found.append(t)
    return found


def place_supported(term: str, source_text: str) -> bool:
    low = source_text.lower()
    return any(re.search(rf"\b{re.escape(x)}", low) for x in [term, *REGIONS.get(term, [])])


def unsupported_places(question: str, answer: str, hits: list[ProjectHit]) -> list[tuple[str, str]]:
    """(place, award ID) pairs where the answer ties a place named in the question to a cited
    source whose text (as shown to the model) never names that place or, for a region, one of
    its states.

    Heuristic: works per sentence, a sentence without its own citation inherits the citations
    of its line (the model writes one bullet per award), and sentences with a negation ("does
    not state a location") are skipped. It checks only places from the question, which is the
    failure seen in testing; it is not a general claim-support check.
    """
    terms = place_terms(question)
    if not terms:
        return []
    text_of = {}
    for h in hits:
        shown = format_sources([h])
        for i in h.award_ids:
            text_of[i] = shown
    out: list[tuple[str, str]] = []
    for line in answer.splitlines():
        line_ids = cited_ids(line)
        for sent in _SENTENCE.split(line):
            if _NEGATION.search(sent):
                continue
            ids = cited_ids(sent) or line_ids
            for term in place_terms(sent):
                if term not in terms:
                    continue
                for i in ids:
                    supported = i not in text_of or place_supported(term, text_of[i])
                    if not supported and (term, i) not in out:
                        out.append((term, i))
    return out


def answer_question(
    question: str,
    search: VectorSearch,
    generator: Generator | None,
    *,
    k: int = DEFAULT_K,
    hazard: str | None = None,
    states: list[str] | None = None,
    hazard_research_only: bool = False,
    source: str | None = None,
    audit: ToolCallLog | None = None,
) -> Answer:
    """generator=None retrieves only (no LLM call)."""
    t0 = time.time()
    filters = {
        "hazard": hazard,
        "states": states or [],
        "hazard_research_only": hazard_research_only,
        "source": source,
    }
    where = where_filter(
        hazard=hazard,
        states=states or [],
        hazard_research_only=hazard_research_only,
        source=source,
    )
    extraction_filter = hazard or states or hazard_research_only
    if extraction_filter and (search.col.metadata or {}).get("extractions", "none") == "none":
        raise ValueError("filters need a store built with --extractions")
    if source and source not in collection_sources(search.col):
        raise ValueError(f"the store holds no {source} awards (build it with --{source})")
    hits = search.projects(question, k=k, where=where)
    warnings: list[str] = []
    text, valid, invalid, reps = None, [], [], set()
    if not hits:
        warnings.append("no sources retrieved")
    elif generator is not None:
        text = generator.complete(SYSTEM_PROMPT, user_prompt(question, hits)).strip()
        valid, invalid, reps = check_citations(text, hits)
        if invalid:
            warnings.append(f"cites award IDs that were not retrieved: {', '.join(invalid)}")
        if not valid and NO_COVERAGE.lower().rstrip(".") not in text.lower():
            warnings.append("answer cites no retrieved award")
        for term, i in unsupported_places(question, text, hits):
            warnings.append(f"answer ties '{term}' to [{i}], but that source's text never names it")
    result = Answer(
        question=question,
        answer=text,
        citations=valid,
        invalid_citations=invalid,
        sources=[
            Source(
                award_id=h.award_id,
                award_ids=h.award_ids,
                title=h.title,
                start_year=h.start_year,
                similarity=h.similarity,
                source=h.metadata.get("source") or "nsf",
                agency=h.metadata.get("agency") or "",
                url=h.metadata.get("url") or "",
                ranks=h.ranks,
                cited=h.award_id in reps,
            )
            for h in hits
        ],
        filters=filters,
        k=k,
        model=generator.model if generator is not None else None,
        embedder=search.embedder.name,
        retriever=type(search).__name__,
        time=datetime.now(UTC).isoformat(timespec="seconds"),
        seconds=round(time.time() - t0, 2),
        warnings=warnings,
    )
    if audit is not None:
        audit.record(
            TOOL_NAME,
            {"question": question, "k": k, **filters},
            result.model_dump(exclude={"question"}),
            error="; ".join(warnings) or None,
        )
    return result


def format_answer(a: Answer) -> str:
    lines = [f"Q: {a.question}", ""]
    if a.answer is not None:
        lines += [a.answer, ""]
    for w in a.warnings:
        lines.append(f"WARNING: {w}")
    lines.append("Sources retrieved (* = cited):")
    for s in a.sources:
        mark = "*" if s.cited else " "
        sib = f" (+{len(s.award_ids) - 1} collaborative)" if len(s.award_ids) > 1 else ""
        year = s.start_year or "?"
        how = "+".join(f"{r}#{n}" for r, n in s.ranks.items())
        src = {"sbir": f"  SBIR/{s.agency}", "usaspending": f"  {s.agency}"}.get(s.source, "")
        lines.append(
            f" {mark} [{s.award_id}]{sib} {year}  sim {s.similarity:.3f}  {how}{src}  {s.title}"
        )
    model = f"{a.model} prompt {a.prompt_version}" if a.model else "retrieval only"
    lines.append(f"\n{model}; {a.retriever}; embedder {a.embedder}; k={a.k}; {a.seconds:.1f} s")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Answer a question with citations to award IDs.")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=DEFAULT_K, help="projects to retrieve")
    ap.add_argument("--hazard", help="only projects the model tagged with this hazard")
    ap.add_argument("--states", nargs="+", help="only projects the model located in these states")
    ap.add_argument(
        "--hazard-only", action="store_true", help="only projects flagged hazard research"
    )
    ap.add_argument("--source", choices=SOURCES, help="only awards from this source")
    ap.add_argument("--retrieve-only", action="store_true", help="skip the LLM; list sources")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--vector-only", action="store_true", help="skip BM25 fusion")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # abstracts contain dashes etc.; Windows console

    col = open_collection()
    if args.vector_only:
        search = VectorSearch(col, MiniLMEmbedder())
    else:
        # BM25 over the same awards the collection holds.
        bm25 = BM25Index(corpus_awards(collection_sources(col), min_year=2015))
        search = HybridSearch(col, MiniLMEmbedder(), bm25)
    gen = None if args.retrieve_only else OllamaChat(model=args.model)
    a = answer_question(
        args.question,
        search,
        gen,
        k=args.k,
        hazard=args.hazard,
        states=args.states,
        hazard_research_only=args.hazard_only,
        source=args.source,
        audit=ToolCallLog(),
    )
    print(json.dumps(a.model_dump(), indent=2) if args.json else format_answer(a))


if __name__ == "__main__":
    main()
