"""Related-abstract search tool for the agent.

When the hazard or place in an abstract is ambiguous, the agent can look at similar awards in
the corpus before deciding (e.g. other awards at the same field site, or on the same program).

Backend: an in-memory BM25 keyword index over title + abstract, with no extra dependencies and
no GPU, so it can run while an extraction run is using the GPU. It sits behind the small
``Searcher`` protocol so the embedding/vector store from the RAG milestone can replace it
without changing the tool.

What the tool returns: award ID, title, start year, score, and a short abstract snippet. It
deliberately leaves out the awardee institution and its location: the institution is not where
research is aimed, and showing it would invite the agent to use it as the study location.

Every call is written to the agent audit log (``agent/audit.py``).

CLI:  python -m hazard_gap.agent.search "dead pool reservoir hydropower" -k 5
      python -m hazard_gap.agent.search --like 2241893
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any, Protocol

from pydantic import BaseModel

from ..extract.run import load_awards, start_year
from .audit import ToolCallLog

TOOL_NAME = "search_related_abstracts"
MAX_K = 10
SNIPPET_CHARS = 300
MAX_QUERY_TERMS = 40  # for "more like this" queries built from a whole abstract

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = frozenset(
    """a about above after again all also among an and any are as at be been being between both
    but by can could did do does during each either for from further had has have having here
    how however i if in into is it its itself may might more most much must new no nor not of
    on once one only or other our out over own per project proposed provide research same
    several shall should so some such than that the their them then there these they this
    those through thus to too two under until up upon use used using very via was we well were
    what when where whether which while who will with within without would""".split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


class SearchHit(BaseModel):
    award_id: str
    title: str
    start_year: int | None
    score: float
    snippet: str
    # Collaborative NSF projects get one award ID per institution with the same abstract; they
    # are collapsed into one hit, and the other IDs are listed here.
    same_abstract_ids: list[str] = []


class Searcher(Protocol):
    def search(
        self, query: str, k: int = 5, exclude_ids: Iterable[str] = ()
    ) -> list[SearchHit]: ...

    def more_like(self, award_id: str, k: int = 5) -> list[SearchHit]: ...


def clean_abstract(text: str) -> str:
    # NSF abstracts sometimes start with the award ID on its own line; collapse whitespace.
    return re.sub(r"\s+", " ", re.sub(r"^\s*\d{7}\s*", "", text or "")).strip()


def snippet(text: str, terms: set[str], width: int = SNIPPET_CHARS) -> str:
    """The window of the abstract with the most query terms (falls back to the start)."""
    if len(text) <= width:
        return text
    words = text.split(" ")
    best_start, best_hits, pos = 0, -1, 0
    starts = []
    for w in words:
        starts.append(pos)
        pos += len(w) + 1
    for i, start in enumerate(starts):
        window = text[start : start + width]
        hits = sum(1 for t in tokenize(window) if t in terms)
        if hits > best_hits:
            best_start, best_hits = start, hits
        if start + width >= len(text):
            break
        if i > 2000:  # very long abstracts: good enough
            break
    out = text[best_start : best_start + width].rsplit(" ", 1)[0]
    return ("…" if best_start else "") + out + "…"


class BM25Index:
    def __init__(self, awards: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.titles: list[str] = []
        self.abstracts: list[str] = []
        self.years: list[int | None] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_terms: list[Counter] = []
        for a in awards:
            i = len(self.ids)
            title, abstract = (
                (a.get("title") or "").strip(),
                clean_abstract(a.get("abstractText", "")),
            )
            tf = Counter(tokenize(f"{title} {title} {abstract}"))  # title counted twice
            self.ids.append(str(a["id"]))
            self.titles.append(title)
            self.abstracts.append(abstract)
            self.years.append(start_year(a))
            self.doc_len.append(sum(tf.values()))
            self.doc_terms.append(tf)
            for term, n in tf.items():
                self.postings[term].append((i, n))
        self.index_of = {aid: i for i, aid in enumerate(self.ids)}
        groups: dict[str, list[int]] = defaultdict(list)
        for i, text in enumerate(self.abstracts):
            groups[text.lower()].append(i)
        self.group_of = [0] * len(self.ids)
        self.group_members: list[list[str]] = []
        for members in groups.values():
            for i in members:
                self.group_of[i] = len(self.group_members)
            self.group_members.append([self.ids[i] for i in members])
        self.n_docs = len(self.ids)
        self.avg_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.idf = {
            t: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def _score(self, terms: Counter) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for term, qtf in terms.items():
            for i, tf in self.postings.get(term, ()):
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += qtf * self.idf[term] * tf * (self.k1 + 1) / norm
        return scores

    def _hits(
        self, scores: dict[int, float], terms: set[str], k: int, exclude: set[str]
    ) -> list[SearchHit]:
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], self.ids[kv[0]]))
        # Excluding an award also excludes its same-abstract siblings (they would echo it back).
        seen = {self.group_of[self.index_of[a]] for a in exclude if a in self.index_of}
        out = []
        for i, s in ranked:
            g = self.group_of[i]
            if self.ids[i] in exclude or g in seen:
                continue
            seen.add(g)
            out.append(
                SearchHit(
                    award_id=self.ids[i],
                    title=self.titles[i],
                    start_year=self.years[i],
                    score=round(s, 3),
                    snippet=snippet(self.abstracts[i], terms),
                    same_abstract_ids=[a for a in self.group_members[g] if a != self.ids[i]],
                )
            )
            if len(out) >= k:
                break
        return out

    def search(self, query: str, k: int = 5, exclude_ids: Iterable[str] = ()) -> list[SearchHit]:
        terms = Counter(tokenize(query))
        return self._hits(self._score(terms), set(terms), k, set(exclude_ids))

    def more_like(self, award_id: str, k: int = 5) -> list[SearchHit]:
        """Awards similar to a given award: its most distinctive terms as the query."""
        i = self.index_of.get(str(award_id))
        if i is None:
            raise KeyError(f"unknown award {award_id}")
        tf = self.doc_terms[i]
        top = sorted(tf, key=lambda t: (-tf[t] * self.idf[t], t))[:MAX_QUERY_TERMS]
        terms = Counter({t: 1 for t in top})
        return self._hits(self._score(terms), set(top), k, {str(award_id)})


class RelatedAbstractSearch:
    """The agent-facing tool: validates arguments, runs the search, writes the audit log."""

    def __init__(self, searcher: Searcher, audit: ToolCallLog | None = None) -> None:
        self.searcher = searcher
        self.audit = audit or ToolCallLog()

    def __call__(self, query: str, k: int = 5, *, award_id: str | None = None) -> dict[str, Any]:
        k = max(1, min(int(k), MAX_K))
        args = {"query": query, "k": k}
        error, hits = None, []
        if not tokenize(query):
            error = "empty query"
        else:
            # Never return the award being decided on: it would just echo the abstract back.
            hits = self.searcher.search(query, k=k, exclude_ids=[award_id] if award_id else [])
        out = {
            "query": query,
            "error": error,
            "results": [h.model_dump() for h in hits],
        }
        self.audit.record(TOOL_NAME, args, out, award_id=award_id, error=error)
        return out


SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Keyword search over other award abstracts in the corpus. Use it when the hazard "
            "or place in the current abstract is ambiguous, to see how related awards (same "
            "site, program, or topic) describe it. Returns award IDs, titles, start years, and "
            "short snippets; cite award IDs when they inform a decision."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords, e.g. a site name plus topic.",
                },
                "k": {
                    "type": "integer",
                    "description": f"Number of results, 1-{MAX_K} (default 5).",
                },
            },
            "required": ["query"],
        },
    },
}


def run_tool(
    tool: RelatedAbstractSearch, arguments: dict[str, Any], award_id: str | None = None
) -> str:
    """Execute a search tool call from the LLM; returns the JSON string to send back."""
    out = tool(str(arguments.get("query", "")), arguments.get("k", 5) or 5, award_id=award_id)
    return json.dumps(out, ensure_ascii=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Search related award abstracts (BM25).")
    ap.add_argument("query", nargs="?", default="")
    ap.add_argument("--like", help="find awards similar to this award ID instead")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--min-year", type=int, default=2015)
    args = ap.parse_args(argv)
    index = BM25Index(load_awards(min_year=args.min_year))
    if args.like:
        hits = [h.model_dump() for h in index.more_like(args.like, k=args.k)]
        print(json.dumps({"like": args.like, "results": hits}, ensure_ascii=False, indent=1))
    else:
        print(
            json.dumps(
                RelatedAbstractSearch(index)(args.query, args.k), ensure_ascii=False, indent=1
            )
        )


if __name__ == "__main__":
    main()
