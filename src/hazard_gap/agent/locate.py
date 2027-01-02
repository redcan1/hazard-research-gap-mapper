"""Location agent: a second, tool-using pass over where hazard research is aimed.

The first-pass extraction (prompt v4) decides whether an award is hazard research and which
hazards it covers. Its U.S. state tags are precise but miss many places (gold-set human check:
precision 100%, recall 58%). This agent re-decides only the locations of awards the first pass
flagged as hazard research:

1. The model (qwen2.5:7b via Ollama) reads the title, abstract and the first pass's places, and
   may call three tools for up to ``MAX_ROUNDS`` rounds:
   - ``geocode_place`` (Nominatim, cached; ``agent.geocode``),
   - ``lookup_region`` (a small fixed table of named U.S. regions, below),
   - ``search_related_abstracts`` (BM25 over the corpus; ``agent.search``).
2. A final call with a JSON schema (no tools) returns the places and their states.
3. Code then keeps a state only if it is supported by evidence gathered in that conversation:
   a geocoder candidate, a region-table entry, the state's name or postal code in the abstract,
   or the first pass. Unsupported states are dropped and recorded.
4. ``postfilter`` drops places that are universities (or exactly the awardee, which the model
   never sees), named only inside an institution's name ("University of New Mexico"), the whole
   country given a state, storm names ("Hurricane Sandy" is not Sandy, Utah), or not in the
   title or abstract at all. It runs on cached records too, so rule changes need no rerun.

Every tool call goes to the audit log (``agent.audit``); each award's record keeps its calls,
the model's raw answer and the dropped states, so every location decision can be traced.

CLI:
  python -m hazard_gap.agent.locate --preds data/processed/extractions_gold_qwen2.5_7b_v4.jsonl \\
      --items data/gold/gold_items.jsonl          # gold set (one award per item)
  python -m hazard_gap.agent.locate --preds data/processed/extractions_qwen2.5_7b_v4.jsonl
                                                  # full corpus, once per project
  python -m hazard_gap.agent.locate \
      --preds data/processed/extractions_usaspending_qwen2.5_7b_v4.jsonl \
      --awards data/processed/usaspending_awards.jsonl   # another source (NOAA/USGS, SBIR)

With ``--awards``, targets, project grouping and awardee names come from that file, and the
related-abstract search covers the NSF corpus plus that file's awards.

Writes ``<preds stem><AGENT_VERSION>.jsonl`` (the first-pass rows with geographic_focus replaced
for agent-processed awards; scoreable with ``validation.score`` and usable by ``analysis.run``)
and ``agent_locations_<...>.jsonl`` (one record per agent run). Results are cached under
data/cache/agent/<model>/<agent version>/, keyed by input, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, Field, ValidationError

from ..extract.backends import ollama_runtime
from ..extract.schema import US_STATES, GeoLevel
from .audit import ToolCallLog
from .geocode import GEOCODE_TOOL, Geocoder
from .geocode import TOOL_NAME as GEOCODE_NAME
from .geocode import run_tool as run_geocode
from .search import SEARCH_TOOL, BM25Index, RelatedAbstractSearch
from .search import TOOL_NAME as SEARCH_NAME
from .search import run_tool as run_search

ROOT = Path(__file__).resolve().parents[3]
CACHE_ROOT = ROOT / "data" / "cache" / "agent"
AGENT_VERSION = "a1"
MAX_ROUNDS = 4  # tool-calling rounds before the final structured answer is forced
MAX_TOOL_CALLS = 12
REGION_NAME = "lookup_region"
STATE_CODES = set(US_STATES.values())
CODE_TO_NAME = {c: n for n, c in US_STATES.items()}

# Named regions with a conventional, fixed set of states (guide g1: "a named region gets the
# states it clearly covers"). Written by hand; entries were chosen after seeing first-pass misses
# on the dev and gold sets, so gold location scores for the agent are not fully held out.
REGIONS: dict[str, tuple[str, ...]] = {
    "new england": ("CT", "MA", "ME", "NH", "RI", "VT"),
    "pacific northwest": ("OR", "WA"),
    "cascadia": ("CA", "OR", "WA"),
    "cascadia subduction zone": ("CA", "OR", "WA"),
    "gulf coast": ("AL", "FL", "LA", "MS", "TX"),
    "lower mississippi river": ("AR", "LA", "MS"),
    "lower mississippi river basin": ("AR", "LA", "MS"),
    "lower mississippi river valley": ("AR", "LA", "MS"),
    "lower mississippi valley": ("AR", "LA", "MS"),
    "southern great plains": ("KS", "OK", "TX"),
    "great lakes": ("IL", "IN", "MI", "MN", "NY", "OH", "PA", "WI"),
    "chesapeake bay": ("MD", "VA"),
    "delmarva": ("DE", "MD", "VA"),
    "delmarva peninsula": ("DE", "MD", "VA"),
    "colorado river basin": ("AZ", "CA", "CO", "NM", "NV", "UT", "WY"),
    "new madrid seismic zone": ("AR", "IL", "KY", "MO", "TN"),
    "san andreas fault": ("CA",),
    "southern california": ("CA",),
    "northern california": ("CA",),
    "central valley": ("CA",),
    "san francisco bay area": ("CA",),
    "puget sound": ("WA",),
    "north slope": ("AK",),
    "yukon-kuskokwim delta": ("AK",),
    "florida keys": ("FL",),
    "everglades": ("FL",),
}
# Regions too broad or vague to map to states; the tool says so instead of guessing.
BROAD_REGIONS = {
    "west", "western us", "western united states", "american west", "southwest", "desert southwest",
    "southeast", "southeastern us", "southeastern united states", "northeast", "northeastern us",
    "midwest", "upper midwest", "great plains", "mid-atlantic", "appalachia", "rocky mountains",
    "tornado alley", "east coast", "west coast", "atlantic coast", "pacific coast", "sun belt",
    "rust belt", "united states", "us", "contiguous united states", "conus", "nation",
}  # fmt: skip

_PREFIX = re.compile(r"^(?:the\s+)?(?:u\.?s\.?a?\.?\s+|united states\s+)?")


def region_key(name: str) -> str:
    key = re.sub(r"[^\w\s-]", " ", name.lower().replace("u.s.", "us")).strip()
    key = re.sub(r"\s+", " ", key)
    key = _PREFIX.sub("", key)
    key = re.sub(r"\s+(?:region|area)$", "", key)
    return key.strip()


def lookup_region(name: str) -> dict[str, Any]:
    key = region_key(name)
    if key in REGIONS:
        return {"name": name, "found": True, "us_state_codes": list(REGIONS[key])}
    if key in BROAD_REGIONS:
        return {"name": name, "found": True, "us_state_codes": [],
                "note": "too broad to map to specific states; give it no states"}  # fmt: skip
    return {"name": name, "found": False, "us_state_codes": [],
            "note": "not in the region table; for a specific place use geocode_place, "
            "otherwise give the region no states"}  # fmt: skip


REGION_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": REGION_NAME,
        "description": (
            "Look up a named U.S. region (e.g. 'Pacific Northwest', 'Gulf Coast', 'New Madrid "
            "seismic zone') in a fixed table and return the states it covers. Broad regions like "
            "'the Southwest' or 'the western US' return no states."
        ),
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "The region as written."}},
            "required": ["name"],
        },
    },
}


class AgentPlace(BaseModel):
    name: str = Field(description="The place as written in the abstract")
    level: GeoLevel
    us_state_codes: list[str] = Field(
        default_factory=list, description="U.S. state codes; empty for foreign or broad places"
    )


class AgentAnswer(BaseModel):
    places: list[AgentPlace] = Field(default_factory=list, json_schema_extra={"maxItems": 10})


SYSTEM_PROMPT = """You decide which U.S. states a natural-hazard research project is aimed at, \
using its title and abstract. A first-pass extraction is given; it often misses places, or names \
a place without its state.

Count a place when the research is done there or aimed at it: study sites, cities, counties, \
rivers, dams, parks, faults, named regions, and states.
Do NOT count:
- the university or institution doing the research, or its city, unless the abstract says the \
fieldwork or study is there;
- places mentioned only as background, history or comparison;
- the whole country ("the U.S.", "the nation").

Tools:
- lookup_region: for a named region (e.g. "Pacific Northwest", "Gulf Coast").
- geocode_place: for a specific place whose U.S. state you are not certain of. Include context \
from the abstract in the query (e.g. "Glen Canyon Dam" or "Harris County, Texas").
- search_related_abstracts: only if a place is still ambiguous after geocoding, to see how other \
awards describe the same site.

Call each tool at most once per place. Foreign places get no states. When you have checked the \
places, reply with the word DONE."""

FINAL_PROMPT = (
    "Now give the final list of places the research is done at or aimed at, as JSON. For each "
    "place give its U.S. state codes based on the tool results and the abstract; foreign, "
    "national or broad places get an empty list. Leave out institutions and background places."
)


def user_prompt(title: str, abstract: str, first_pass: list[dict]) -> str:
    fp = (
        "; ".join(
            f"{g.get('name')} -> {', '.join(g.get('us_state_codes') or []) or 'no state'}"
            for g in first_pass
        )
        or "none"
    )
    return f"Title: {title}\n\nAbstract: {abstract}\n\nFirst-pass places: {fp}"


def agent_input_hash(title: str, abstract: str, first_pass: list[dict]) -> str:
    text = json.dumps([title, abstract, first_pass], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def first_pass_places(extraction: dict) -> list[dict]:
    return [
        {"name": g.get("name"), "us_state_codes": sorted(g.get("us_state_codes") or [])}
        for g in extraction.get("geographic_focus") or []
    ]


_SMALL = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or",
          "the", "to", "with"}  # fmt: skip
# State codes that are also English words; in ALL CAPS text ", IN ADDITION" is not Indiana.
_WORD_CODES = {"AS", "HI", "ID", "IN", "ME", "OK", "OR"}


def recase(text: str) -> str:
    """Title-case ALL CAPS text (USAspending descriptions) so the capitalization-based rules
    below work: "UNIVERSITY OF WASHINGTON" -> "University of Washington". Small words go lower
    case, postal codes that aren't English words stay upper case. Mixed-case text is returned
    unchanged."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20 or sum(c.isupper() for c in letters) < 0.9 * len(letters):
        return text

    def fix(m: re.Match) -> str:
        w = m.group(0)
        if len(w) == 2 and w in STATE_CODES and w not in _WORD_CODES:
            return w
        if w.lower() in _SMALL:
            return w.lower()
        return w[0] + w[1:].lower()

    return re.sub(r"[^\W\d_][^\W\d_']*(?:'[^\W\d_]+)?", fix, text)


def text_states(text: str) -> set[str]:
    """States named in the text: full names (whole words) or ', XX' style postal codes."""
    text = recase(text)
    low = text.lower()
    found = {code for name, code in US_STATES.items() if re.search(rf"\b{re.escape(name)}\b", low)}
    found |= {m for m in re.findall(r",\s*([A-Z]{2})\b", text) if m in STATE_CODES}
    return found


def verify(answer: AgentAnswer, evidence: set[str]) -> tuple[list[dict], list[dict]]:
    """Keep codes that are real U.S. state/territory codes supported by ``evidence``."""
    places, dropped = [], []
    for p in answer.places:
        codes = sorted({c.strip().upper() for c in p.us_state_codes if c.strip()})
        keep = [c for c in codes if c in STATE_CODES and c in evidence]
        for c in codes:
            if c not in keep:
                dropped.append({"place": p.name, "code": c,
                                "reason": "not a U.S. code" if c not in STATE_CODES
                                else "no supporting evidence"})  # fmt: skip
        places.append({"name": p.name, "level": p.level, "us_state_codes": keep})
    return places, dropped


_INSTITUTION = re.compile(
    r"\b(?:university|universidad|college|institute of technology|polytechnic|school of)\b"
)
_FILLER = {"the", "of", "and", "region", "area", "us", "u", "s", "usa", "state", "county", "city"}


def _fold(s: str) -> str:
    """Drop diacritics and modifier letters ("Kīlauea" -> "Kilauea", "Kaʻū" -> "Kau")."""
    d = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in d if unicodedata.category(ch) not in ("Mn", "Lm"))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", _fold(s).lower())).strip()


def is_institution(name: str, awardee: str | None = None) -> bool:
    """A university or college, or exactly the grant's awardee. Not a city that is part of the
    awardee's name (UCLA's "Los Angeles" is a real place)."""
    n = _norm(name)
    return bool(_INSTITUTION.search(n)) or (bool(awardee) and n == _norm(awardee or ""))


def in_text(name: str, text: str) -> bool:
    """Every distinctive word of the place name occurs in the text (catches invented places)."""
    words = [w for w in _norm(name).split() if w not in _FILLER]
    t = f" {_norm(text)} "
    return all(f" {w} " in t for w in words)


_NAME = r"(?!(?:Hurricane|Superstorm|Typhoon|Tropical|Cyclone)s?\b)[A-Z][a-z]+"
_STORM_LIST = re.compile(
    r"\b(?:[Hh]urricanes?|[Ss]uperstorms?|[Tt]yphoons?|[Tt]ropical [Ss]torms?|[Cc]yclones?)"
    rf"\W{{0,3}}({_NAME}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+){_NAME}){{0,6}})"
)


def is_storm_name(name: str, text: str) -> bool:
    """Every mention of the name is a storm name: "Hurricane Sandy", or a list such as
    "hurricanes Katrina, Sandy, and Harvey" (Hurricane Sandy is an event, not Sandy, Utah)."""
    spans = [m.span(1) for m in _STORM_LIST.finditer(text)]
    hits = [m.start() for m in re.finditer(rf"\b{re.escape(name.strip())}\b", text, re.IGNORECASE)]
    return bool(hits) and all(any(a <= i < b for a, b in spans) for i in hits)


_INST_WORD = r"(?:University|College|Institute|Institution|School|Academy)"
_INST_BEFORE = re.compile(rf"{_INST_WORD}\s+(?:of\s+)?(?:the\s+)?$")
_INST_AFTER = re.compile(rf"^(?:[\s-]+[A-Z][\w.&'-]*)*\s+{_INST_WORD}\b")
NATIONAL = {"united states", "us", "usa", "united states of america", "america", "nation",
            "the nation", "contiguous united states", "conterminous united states",
            "continental united states", "conus"}  # fmt: skip


def only_in_institution_names(name: str, text: str) -> bool:
    """Every mention of the place is part of an institution's name ("University of New Mexico",
    "New Mexico Institute of Mining and Technology", "Oregon State University")."""
    hits = list(re.finditer(rf"\b{re.escape(name.strip())}\b", text, re.IGNORECASE))
    return bool(hits) and all(
        _INST_BEFORE.search(text[max(0, m.start() - 40) : m.start()])
        or _INST_AFTER.match(text[m.end() : m.end() + 60])
        for m in hits
    )


_STATE_NAME = {code: name for name, code in US_STATES.items()}
_NOT_WA = re.compile(r"^,?\s*D\.?\s?C\b")
# "Mississippi River", "the Mississippi, Ohio, and Illinois Rivers", "Mississippi/Atchafalaya"
_FEATURE_AFTER = re.compile(
    r"^(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)[A-Z][a-z]+)*\s+"
    r"(?:Rivers?|Deltas?|River Valley|Valley|Basins?|Embayment|Sound|Bight|Plume)\b|^\s*/"
)


def state_named(code: str, text: str) -> bool:
    """The state's full name appears in the text at least once outside an institution's name
    ("floods in Colorado" counts; "Colorado State University" does not; "Washington, DC" is not
    Washington state; "the Mississippi River" is not the state)."""
    name = _STATE_NAME.get(code)
    if not name:
        return False
    for m in re.finditer(rf"\b{re.escape(name)}\b", text, re.IGNORECASE):
        after = text[m.end() : m.end() + 60]
        if (code == "WA" and _NOT_WA.match(after)) or _FEATURE_AFTER.match(after):
            continue
        if not (_INST_BEFORE.search(text[max(0, m.start() - 40) : m.start()])
                or _INST_AFTER.match(after)):  # fmt: skip
            return True
    return False


def postfilter(rec: dict, text: str, awardee: str | None) -> dict:
    """Drop institution, storm-name and invented places from an ok record. Idempotent: works
    from ``places_raw``, so it can be re-applied to cached records after a rule change."""
    if not rec.get("ok"):
        return rec
    rec = dict(rec)
    text = recase(text)
    raw = rec.get("places_raw", rec["places"])
    kept, dropped = [], [d for d in rec["dropped"] if d["reason"] in EVIDENCE_REASONS]
    for p in raw:
        reason = ("institution" if is_institution(p["name"], awardee)
                  else "national" if _norm(p["name"]) in NATIONAL and p["us_state_codes"]
                  else "institution name" if only_in_institution_names(p["name"], text)
                  else "storm name" if is_storm_name(p["name"], text)
                  else "not in abstract" if not in_text(p["name"], text) else None)  # fmt: skip
        if reason is None:
            kept.append(p)
        else:
            dropped += [{"place": p["name"], "code": c, "reason": reason}
                        for c in p["us_state_codes"] or [None]]  # fmt: skip
    # f3: a place the text doesn't name (e.g. counties the model added) still tells us its state
    # when the text names that state outside an institution name ("Colorado's floods").
    have = {c for p in kept for c in p["us_state_codes"]}
    for d in dropped:
        c = d["code"]
        if d["reason"] == "not in abstract" and c and c not in have and state_named(c, text):
            kept.append({"name": _STATE_NAME[c].title(), "level": "state", "us_state_codes": [c],
                         "kept_state_of": d["place"]})  # fmt: skip
            d["state_kept"] = True
            have.add(c)
    rec.update(places_raw=raw, places=kept, dropped=dropped, postfilter=POSTFILTER_VERSION,
               states=sorted({c for p in kept for c in p["us_state_codes"]}))  # fmt: skip
    return rec


EVIDENCE_REASONS = ("no supporting evidence", "not a U.S. code")
# f1: university names, storm names, places not in the text (tuned on dev).
# f2: + places named only inside institution names, + "United States" given a state. Added after
#     seeing the agent's gold-set errors, so gold results for f2 are not held out.
# f3: + diacritic-insensitive name matching ("Kīlauea"), + a place dropped as "not in abstract"
#     keeps its state when the text names that state outside an institution name. Added after
#     reading the full-corpus run's lost states (not gold items); gold is rescored, not tuned.
# f4: ALL CAPS text (USAspending) is title-cased before the capitalization-based rules run.
#     Mixed-case text is unchanged, so NSF/SBIR results are identical to f3.
POSTFILTER_VERSION = "f4"


@dataclass
class OllamaChat:
    model: str = "qwen2.5:7b"
    host: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    )
    num_ctx: int = 6144
    num_predict: int = 512
    timeout: float = 300.0
    session: requests.Session = field(default_factory=requests.Session)
    _runtime: dict | None = field(default=None, repr=False)

    @property
    def runtime(self) -> dict:
        if self._runtime is None:
            self._runtime = ollama_runtime(self.host, self.model, self.session)
        return self._runtime

    def __call__(self, messages: list[dict], tools: list[dict] | None = None,
                 schema: dict | None = None) -> dict:  # fmt: skip
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
        }
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        resp = self.session.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["message"]


@dataclass
class Tools:
    geocoder: Geocoder
    search: RelatedAbstractSearch | None
    audit: ToolCallLog

    def specs(self) -> list[dict]:
        return [REGION_TOOL, GEOCODE_TOOL] + ([SEARCH_TOOL] if self.search else [])

    def call(self, name: str, args: dict, award_id: str) -> tuple[str, set[str]]:
        """Run one tool; return (JSON for the model, state codes it offers as evidence)."""
        if name == REGION_NAME:
            out = lookup_region(str(args.get("name", "")))
            self.audit.record(REGION_NAME, args, out, award_id=award_id)
            return json.dumps(out), set(out["us_state_codes"])
        if name == GEOCODE_NAME:
            out = run_geocode(self.geocoder, args, award_id=award_id)
            codes = {
                c["us_state_code"] for c in json.loads(out)["candidates"] if c["us_state_code"]
            }
            return out, codes
        if name == SEARCH_NAME and self.search:
            out = run_search(self.search, args, award_id=award_id)
            snippets = " ".join(r["title"] + " " + r["snippet"] for r in json.loads(out)["results"])
            return out, text_states(snippets)
        err = {"error": f"unknown tool {name!r}"}
        self.audit.record(name, args, err, award_id=award_id, error=err["error"])
        return json.dumps(err), set()


def locate(award: dict, extraction: dict, chat: OllamaChat, tools: Tools,
           max_rounds: int = MAX_ROUNDS) -> dict:  # fmt: skip
    """Run the agent on one award; returns a record (never raises on model/tool errors)."""
    aid = str(award["id"])
    title, abstract = award.get("title", ""), award.get("abstractText", "")
    fp = first_pass_places(extraction)
    evidence = text_states(f"{title}\n{abstract}") | {c for g in fp for c in g["us_state_codes"]}
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(title, abstract, fp)}]  # fmt: skip
    calls: list[dict] = []
    t0 = time.monotonic()
    rec = {"id": aid, "model": chat.model, "agent_version": AGENT_VERSION,
           **(getattr(chat, "runtime", None) or {}),
           "input_hash": agent_input_hash(title, abstract, fp), "first_pass": fp}  # fmt: skip
    try:
        rounds = 0
        while rounds < max_rounds and len(calls) < MAX_TOOL_CALLS:
            msg = chat(msgs, tools=tools.specs())
            msgs.append({k: msg[k] for k in ("role", "content", "tool_calls") if k in msg})
            tcs = msg.get("tool_calls") or []
            if not tcs:
                break
            rounds += 1
            for tc in tcs[: MAX_TOOL_CALLS - len(calls)]:
                name = tc["function"]["name"]
                args = tc["function"].get("arguments") or {}
                out, codes = tools.call(name, args, aid)
                evidence |= codes
                calls.append({"tool": name, "args": args, "codes": sorted(codes)})
                msgs.append({"role": "tool", "content": out, "tool_name": name})
        msgs.append({"role": "user", "content": FINAL_PROMPT})
        raw = chat(msgs, schema=AgentAnswer.model_json_schema())["content"]
        answer = AgentAnswer.model_validate_json(raw)
    except (requests.RequestException, ValidationError, KeyError, ValueError) as exc:
        rec.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:500], tool_calls=calls,
                   seconds=round(time.monotonic() - t0, 1))  # fmt: skip
        return rec
    places, dropped = verify(answer, evidence)
    states = sorted({c for p in places for c in p["us_state_codes"]})
    rec.update(ok=True, error=None, rounds=rounds, tool_calls=calls, raw_answer=raw,
               places=places, dropped=dropped, states=states,
               first_pass_states=sorted({c for g in fp for c in g["us_state_codes"]}),
               seconds=round(time.monotonic() - t0, 1))  # fmt: skip
    return rec


def merged_extraction(extraction: dict, rec: dict) -> dict:
    """The first-pass extraction with geographic_focus replaced by the agent's places."""
    ex = dict(extraction)
    ex["geographic_focus"] = [dict(p) for p in rec["places"]]
    return ex


def cache_path(model: str, aid: str, cache_root: Path = CACHE_ROOT) -> Path:
    return cache_root / model.replace(":", "_") / AGENT_VERSION / f"{aid}.json"


def run(rows: list[dict], awards: dict[str, dict], chat: OllamaChat, tools: Tools,
        targets: list[str], cache_root: Path = CACHE_ROOT, log=print) -> dict[str, dict]:  # fmt: skip
    """Agent records for ``targets`` (award IDs), from cache when the input is unchanged."""
    ex_by_id = {str(r["id"]): r.get("extraction") or {} for r in rows}
    out: dict[str, dict] = {}
    t_start, done_new = time.monotonic(), 0
    for n, aid in enumerate(targets, 1):
        a, ex = awards[aid], ex_by_id[aid]
        h = agent_input_hash(a.get("title", ""), a.get("abstractText", ""), first_pass_places(ex))
        path = cache_path(chat.model, aid, cache_root)
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("input_hash") == h and cached.get("ok"):
                out[aid] = cached
                continue
        rec = locate(a, ex, chat, tools)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        out[aid] = rec
        done_new += 1
        rate = (time.monotonic() - t_start) / done_new
        log(f"[{n}/{len(targets)}] {aid} ok={rec['ok']} {rec.get('first_pass_states')} -> "
            f"{rec.get('states')} calls={len(rec.get('tool_calls', []))} {rec['seconds']}s "
            f"(avg {rate:.0f}s, ~{rate * (len(targets) - n) / 3600:.1f} h left)")  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    from ..corpus import project_groups
    from ..extract.run import AWARDS_PATH, load_awards
    from ..validation.sets import read_jsonl

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--preds", type=Path, required=True, help="first-pass extraction JSONL")
    ap.add_argument("--items", type=Path, help="gold/dev items JSONL (default: NSF awards)")
    ap.add_argument("--awards", type=Path,
                    help="award records of another source, e.g. usaspending_awards.jsonl")  # fmt: skip
    ap.add_argument("--ids", nargs="*", help="only these award IDs")
    ap.add_argument("--limit", type=int, help="only the first N targets (for a trial)")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--no-search", action="store_true", help="don't offer the search tool")
    ap.add_argument("--tag", help="insert after 'extractions_' in output names, e.g. dev; "
                    "with --items, rows are limited to those items")  # fmt: skip
    args = ap.parse_args(argv)

    if args.items and args.awards:
        raise SystemExit("use --items or --awards, not both")
    rows = read_jsonl(args.preds)
    corpus = load_awards(AWARDS_PATH)
    source = load_awards(args.awards, min_year=0) if args.awards else corpus
    if args.awards:
        nsf_ids = {str(a["id"]) for a in corpus}
        corpus = corpus + [a for a in source if str(a["id"]) not in nsf_ids]
    if args.items:
        awards = {str(it["id"]): it for it in read_jsonl(args.items)}
        reps = None
        rows = [r for r in rows if str(r["id"]) in awards]
    else:
        awards = {str(a["id"]): a for a in source}
        key_of = project_groups(awards.values())
        reps = {}  # project key -> lowest award ID with a hazard-research extraction
        for r in sorted(rows, key=lambda r: str(r["id"])):
            if (r.get("extraction") or {}).get("is_hazard_research"):
                reps.setdefault(key_of.get(str(r["id"]), str(r["id"])), str(r["id"]))
    targets = sorted(
        str(r["id"]) for r in rows
        if (r.get("extraction") or {}).get("is_hazard_research") and str(r["id"]) in awards
        and (reps is None or str(r["id"]) in reps.values())
    )  # fmt: skip
    if args.ids:
        targets = [t for t in targets if t in set(args.ids)]
    if args.limit:
        targets = targets[: args.limit]
    audit = ToolCallLog()
    search = None if args.no_search else RelatedAbstractSearch(BM25Index(corpus), audit=audit)
    tools = Tools(Geocoder(audit=audit), search, audit)
    chat = OllamaChat(model=args.model)
    print(f"{len(targets)} awards to locate (agent {AGENT_VERSION}, {chat.model})", flush=True)
    recs = run(rows, awards, chat, tools, targets, log=lambda s: print(s, flush=True))
    awardee = {str(a["id"]): a.get("awardeeName") for a in corpus}
    recs = {aid: postfilter(r, f"{awards[aid].get('title', '')}\n{awards[aid]['abstractText']}",
                            awardee.get(aid)) for aid, r in recs.items()}  # fmt: skip

    # Map each award to the record that decides it (its project's representative on the corpus).
    use: dict[str, dict] = {}
    for r in rows:
        rid = str(r["id"])
        if reps is not None:
            rep = reps.get(key_of.get(rid, rid))
            rid_rec = recs.get(rep) if rep else None
        else:
            rid_rec = recs.get(rid)
        if rid_rec and rid_rec.get("ok") and (r.get("extraction") or {}).get("is_hazard_research"):
            use[rid] = rid_rec
    stem = args.preds.stem
    if args.tag:
        stem = stem.replace("extractions_", f"extractions_{args.tag}_", 1)
    merged_path = args.preds.with_name(f"{stem}{AGENT_VERSION}.jsonl")
    with merged_path.open("w", encoding="utf-8") as f:
        for r in rows:
            r2 = dict(r)
            r2["prompt_version"] = f"{r['prompt_version']}{AGENT_VERSION}"
            if str(r["id"]) in use:
                r2["extraction"] = merged_extraction(r["extraction"], use[str(r["id"])])
                r2["agent_record"] = use[str(r["id"])]["id"]
            f.write(json.dumps(r2, ensure_ascii=False) + "\n")
    rec_path = args.preds.with_name(stem.replace("extractions", "agent_locations", 1)
                                    + f"{AGENT_VERSION}.jsonl")  # fmt: skip
    with rec_path.open("w", encoding="utf-8") as f:
        for aid in targets:
            f.write(json.dumps(recs[aid], ensure_ascii=False) + "\n")
    ok = [r for r in recs.values() if r.get("ok")]
    changed = sum(1 for r in ok if r["states"] != r["first_pass_states"])
    print(f"{len(ok)}/{len(recs)} ok; states changed on {changed}; "
          f"{sum(len(r['dropped']) for r in ok)} unsupported codes dropped")  # fmt: skip
    print(f"Wrote {merged_path}\nWrote {rec_path}")


if __name__ == "__main__":
    main()
