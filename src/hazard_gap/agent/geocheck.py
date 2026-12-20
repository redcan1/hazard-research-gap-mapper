"""Cross-check the model's U.S. state tags by geocoding the places it extracted.

For every place the model lists for a hazard-research project, look the place name up with
the geocoding tool and compare the geocoder's candidates with the model's state codes.

Outcomes per place:
  agree            the geocoder's top match is in one of the model's states
  agree_ambiguous  the top match is elsewhere, but another candidate is in a model state
                   (an ambiguous name such as "Springfield"; the model's choice is plausible)
  agree_with_hint  no match at first, but "<name>, <model's state>" finds the place in that state
  conflict         the model gave states, the geocoder's matches are U.S. but in none of them
  conflict_unverified  a conflict or model_us_geo_foreign where "<name>, <model's state>" still
                   finds something of that name in the model's state, but only a street, trail
                   or facility. The name exists there, so the model's state is kept.
  model_us_geo_foreign  the model gave states, every geocoder match is outside the U.S.
  model_missed     the model gave no state, the geocoder's top match is in a U.S. state
  agree_no_state   neither side puts it in a U.S. state
  not_found        the geocoder returned nothing (or failed)

Skipped: national-level entries ("United States") and names that are just a state name.

Adjusted states: corrections are applied only to point-like places (levels city, county,
site), where a geocoder is reliable. For conflict / model_us_geo_foreign / model_missed the
model's codes for that place are replaced by the geocoder's top-match state (or none). Region
and state-level entries keep the model's codes: the geocoder returns a single point for a
region like "the Southwest", which says nothing about which states the region spans.

The geocoder can be wrong too (it picks the most prominent match for an ambiguous name).
``score`` measures whether the adjusted states agree better with reference labels than the
model's states do, instead of assuming the geocoder is right.

CLI:  python -m hazard_gap.agent.geocheck --preds data/processed/extractions_qwen2.5_7b_v4.jsonl
      python -m hazard_gap.agent.geocheck --cache-dir data/cache/extractions/qwen2.5_7b/v4
      python -m hazard_gap.agent.geocheck --preds data/processed/extractions_gold_qwen2.5_7b_v4.jsonl \
          --labels gold --annotator claude-opus-5-5
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..analysis.coverage import award_states, collapse_to_projects
from ..analysis.nri import STATES_50_DC
from ..corpus import project_groups
from ..extract.run import load_awards
from ..extract.schema import US_STATES
from ..validation.score import multilabel
from ..validation.sets import labels_path, load_labels, read_jsonl
from .geocode import Geocoder, GeocodeResult

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
POINT_LEVELS = {"city", "county", "site"}
SKIP_LEVELS = {"national"}
CORRECTABLE = {"conflict", "model_us_geo_foreign", "model_missed"}
_STATE_NAMES = set(US_STATES) | {c.lower() for c in US_STATES.values()}
_STATE_FULL = {code: name.title() for name, code in US_STATES.items() if " islands" not in name}
# OSM categories that are businesses or facilities, not places: a company named "Houston Inc."
# must not count as a match for "Houston metropolitan area".
POI_CATEGORIES = {
    "amenity",
    "shop",
    "office",
    "craft",
    "building",
    "healthcare",
    "club",
    "highway",
    "aeroway",
    "railway",  # streets/airports named after places
    "tourism",  # attractions and exhibits ("Himalayan Mountains" at a zoo)
    "leisure",  # parks and reserves named after places ("Onslow Street Reserve" for Onslow Bay)
}
# Names made only of these words are not places ("urban communities", "four cities").
GENERIC_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "near",
        "around",
        "along",
        "across",
        "their",
        "its",
        "our",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "several",
        "many",
        "multiple",
        "some",
        "all",
        "other",
        "these",
        "those",
        "urban",
        "rural",
        "coastal",
        "inland",
        "suburban",
        "remote",
        "local",
        "regional",
        "small",
        "large",
        "major",
        "low",
        "lying",
        "community",
        "communities",
        "city",
        "cities",
        "town",
        "towns",
        "village",
        "villages",
        "county",
        "counties",
        "neighborhood",
        "neighborhoods",
        "area",
        "areas",
        "region",
        "regions",
        "site",
        "sites",
        "location",
        "locations",
        "place",
        "places",
        "zone",
        "zones",
        "district",
        "districts",
        "forest",
        "forests",
        "watershed",
        "watersheds",
        "river",
        "rivers",
        "stream",
        "streams",
        "lake",
        "lakes",
        "coast",
        "coasts",
        "coastline",
        "shoreline",
        "shorelines",
        "island",
        "islands",
        "mountain",
        "mountains",
        "basin",
        "basins",
        "valley",
        "valleys",
        "delta",
        "deltas",
        "wetland",
        "wetlands",
        "marsh",
        "marshes",
        "estuary",
        "estuaries",
        "bay",
        "bays",
        "beach",
        "beaches",
        "field",
        "fields",
        "plot",
        "plots",
        "farm",
        "farms",
        "ranch",
        "ranches",
        "catchment",
        "catchments",
        "landscape",
        "landscapes",
        "ecosystem",
        "ecosystems",
        "grassland",
        "grasslands",
        "desert",
        "deserts",
        "study",
        "test",
        "experimental",
        "research",
        "national",
        "state",
        "states",
        "country",
        "countries",
        "world",
        "global",
        "nation",
        "nations",
        "public",
        "private",
        "households",
        "homes",
        "infrastructure",
        "network",
        "networks",
        "north",
        "south",
        "east",
        "west",
        "northern",
        "southern",
        "eastern",
        "western",
        "central",
        "northeast",
        "northwest",
        "southeast",
        "southwest",
        "northeastern",
        "northwestern",
        "southeastern",
        "southwestern",
        "upper",
        "lower",
        "metropolitan",
        "metro",
    ]
)
_SUFFIX = re.compile(r"\s+(?:(?:metropolitan|metro)\s+(?:area|region)|area|metro)$", re.IGNORECASE)
LIMIT = 5  # candidates per query
HINT_MAX_STATES = 3  # only re-query with the model's state when it gave at most this many


def is_state_name(name: str) -> bool:
    key = name.strip().lower().removesuffix(" state").removesuffix(", usa").removesuffix(", us")
    return key in _STATE_NAMES


def place_entries(rows: Iterable[dict]) -> Iterable[dict]:
    """Places listed for hazard-research rows, one dict per geographic_focus entry."""
    for r in rows:
        ex = r.get("extraction")
        if not ex or not ex.get("is_hazard_research"):
            continue
        for i, g in enumerate(ex.get("geographic_focus") or []):
            yield {
                "award_id": str(r["id"]),
                "entry": i,
                "name": g.get("name", ""),
                "level": g.get("level"),
                "model_states": sorted({c.upper() for c in g.get("us_state_codes") or []}),
            }


def is_generic(name: str) -> bool:
    words = re.findall(r"[a-z]+", name.lower())
    return not words or all(w in GENERIC_WORDS for w in words)


def query_name(name: str) -> str:
    """Name as sent to the geocoder: okina/apostrophes removed, metro-area suffixes dropped."""
    q = re.sub(r"[\u2018\u2019\u02bb'`]", "", name).strip()
    stripped = _DIRECTION.sub("", _SUFFIX.sub("", q)).strip()
    return stripped or q


_DIRECTION = re.compile(
    r"^(?:(?:north|south)?(?:east|west)(?:ern)?|north(?:ern)?|south(?:ern)?|central|upper|lower)\s+",
    re.IGNORECASE,
)


# Abbreviations OSM spells out: "St. George" is "Saint George" in OSM.
_ABBREV = {"st": "saint", "ste": "sainte", "mt": "mount", "ft": "fort"}


def _words(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return {_ABBREV.get(w, w) for w in re.findall(r"[a-z0-9]+", folded)}


def name_matches(query: str, name: str) -> bool:
    """The match's name must contain every distinctive (non-generic) word of the query, so
    "Canterbury Plains" does not match "Plains Cemetery"."""
    key = {w for w in _words(query) if w not in GENERIC_WORDS}
    return bool(key) and key <= _words(name)


def place_candidates(result: GeocodeResult, name: str | None = None) -> list:
    """Candidates that are places and whose name matches ``name`` (default: the query; pass
    the bare place name for "<place>, <State>" hint queries)."""
    if result.error:
        return []
    key = name if name is not None else result.query
    return [
        c
        for c in result.candidates
        if c.category not in POI_CATEGORIES and name_matches(key, c.name)
    ]


def _is_us(c) -> bool:
    return bool(c.us_state_code) or c.country_code == "us"


def _is_foreign(c) -> bool:
    return bool(c.country_code) and not _is_us(c)  # no country (offshore): unknown


def classify(model_states: list[str], result: GeocodeResult) -> tuple[str, str | None]:
    """Return (outcome, geocoder top-match state or None). Business/facility matches ignored."""
    cands = place_candidates(result)
    if not cands:
        return "not_found", None
    if _is_us(cands[0]) and not cands[0].us_state_code:
        return "not_found", None  # U.S. match without a state (e.g. a park spanning states)
    top = cands[0].us_state_code
    cand_states = {c.us_state_code for c in cands if c.us_state_code}
    model = set(model_states)
    if model:
        if top in model:
            return "agree", top
        if cand_states & model:
            return "agree_ambiguous", top
        if cand_states:
            # A conflict needs the geocoder's best match itself to be in another U.S. state; a
            # foreign best match with U.S. runners-up ("St. John" -> Cornwall) settles nothing.
            return ("conflict", top) if top else ("not_found", None)
        if all(_is_foreign(c) for c in cands):
            return "model_us_geo_foreign", None
        return "not_found", None
    if top:
        return "model_missed", top
    return "agree_no_state", None


def check(rows: Iterable[dict], geocoder: Geocoder, limit: int | None = None) -> list[dict]:
    out = []
    for e in place_entries(rows):
        if e["level"] in SKIP_LEVELS or not e["name"].strip():
            e["outcome"], e["geo_state"] = "skipped_national", None
        elif is_state_name(e["name"]):
            e["outcome"], e["geo_state"] = "skipped_state_name", None
        elif is_generic(e["name"]):
            e["outcome"], e["geo_state"] = "skipped_generic", None
        else:
            if limit is not None and sum(1 for o in out if "geo_top" in o) >= limit:
                break
            e["query"] = query_name(e["name"])
            res = geocoder.geocode(e["query"], award_id=e["award_id"], limit=LIMIT)
            e["outcome"], e["geo_state"] = classify(e["model_states"], res)
            cands = place_candidates(res)
            e["geo_top"] = cands[0].display_name if cands else None
            e["geo_type"] = cands[0].type if cands else None
            e["geo_candidate_states"] = sorted({c.us_state_code for c in cands if c.us_state_code})
            # Before flagging, ask whether the place also exists in the state the model chose
            # (small or ambiguous names: "Twomile Run" exists in both Ohio and Virginia).
            if (
                e["outcome"] in {"conflict", "model_us_geo_foreign", "not_found"}
                and 0 < len(e["model_states"]) <= HINT_MAX_STATES
            ):
                for st in e["model_states"]:
                    if st not in _STATE_FULL:
                        continue
                    hint = geocoder.geocode(
                        f"{e['query']}, {_STATE_FULL[st]}", award_id=e["award_id"], limit=1
                    )
                    hc = place_candidates(hint, name=e["query"])
                    if hc and hc[0].us_state_code == st:
                        e["outcome"], e["geo_state"] = "agree_with_hint", st
                        e["geo_hint_match"] = hc[0].display_name
                        break
                    # Only a street or facility of that name in the model's state ("Buena Vista"
                    # trail in Nevada for the Buena Vista valley): too weak to confirm the model,
                    # but enough doubt that a same-name place elsewhere should not overrule it.
                    weak = [
                        c
                        for c in (hint.candidates if not hint.error else [])
                        if c.us_state_code == st and name_matches(e["query"], c.name)
                    ]
                    if weak and e["outcome"] in {"conflict", "model_us_geo_foreign"}:
                        e["outcome"] = "conflict_unverified"
                        e["geo_hint_match"] = weak[0].display_name
        out.append(e)
    return out


def adjusted_states(rows: Iterable[dict], records: list[dict]) -> dict[str, set[str]]:
    """Per row: U.S. states (50 + DC) after applying corrections to point-like places."""
    by_entry = {(r["award_id"], r["entry"]): r for r in records}
    out = {}
    for row in rows:
        ex = row.get("extraction") or {}
        states: set[str] = set()
        for i, g in enumerate(ex.get("geographic_focus") or []):
            rec = by_entry.get((str(row["id"]), i))
            codes = {c.upper() for c in g.get("us_state_codes") or []}
            if rec and rec["level"] in POINT_LEVELS and rec["outcome"] in CORRECTABLE:
                codes = {rec["geo_state"]} if rec["geo_state"] else set()
            states |= codes
        out[str(row["id"])] = states & set(STATES_50_DC)
    return out


def score(rows: list[dict], records: list[dict], labels: dict) -> dict[str, Any]:
    """Model vs adjusted states against reference labels, on reference-positive items."""
    adj = adjusted_states(rows, records)
    preds = {str(r["id"]): r.get("extraction") or {} for r in rows}
    ids = [i for i, lb in labels.items() if lb.is_hazard_research and i in preds]
    ref = {i: set(labels[i].us_state_codes) & set(STATES_50_DC) for i in ids}
    return {
        "n": len(ids),
        "model": multilabel([(ref[i], award_states(preds[i])) for i in ids]),
        "adjusted": multilabel([(ref[i], adj.get(i, set())) for i in ids]),
    }


def summarize(records: list[dict]) -> dict[str, Any]:
    by_level: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        by_level[r["level"] or "?"][r["outcome"]] += 1
    return {"total": Counter(r["outcome"] for r in records), "by_level": by_level}


OUTCOMES = ["agree", "agree_ambiguous", "agree_with_hint", "conflict", "conflict_unverified",
            "model_us_geo_foreign", "model_missed",
            "agree_no_state", "not_found", "skipped_state_name", "skipped_generic",
            "skipped_national"]  # fmt: skip


def format_report(records: list[dict], meta: dict, scored: dict | None = None) -> str:
    s = summarize(records)
    geocoded = sum(1 for r in records if "geo_top" in r)
    L = [
        f"# Geocoding cross-check of state tags ({meta['model']}, prompt {meta['prompt_version']})",
        "",
        (
            f"Generated {datetime.now(UTC).date().isoformat()} by `python -m hazard_gap.agent.geocheck` "
            f"from `{meta['source']}`. Every number below comes from that run."
        ),
        "",
        (
            f"- Hazard-research {meta['unit']}s checked: {meta['n_rows']:,}; place entries: "
            f"{len(records):,}; geocoded: {geocoded:,} (unique queries are cached)."
        ),
        (
            "- Geocoder: OpenStreetMap Nominatim, top 3 candidates per place name as written by the "
            "model. Its top match can itself be wrong for ambiguous names, so a conflict is a flag "
            "for review, not proof the model is wrong."
        ),
        "",
        "## Outcomes by place level",
        "",
        "| Level | " + " | ".join(OUTCOMES) + " |",
        "|---|" + "---|" * len(OUTCOMES),
    ]
    for level in sorted(s["by_level"]):
        c = s["by_level"][level]
        L.append(f"| {level} | " + " | ".join(str(c.get(o, 0)) for o in OUTCOMES) + " |")
    t = s["total"]
    L.append("| **all** | " + " | ".join(f"**{t.get(o, 0)}**" for o in OUTCOMES) + " |")
    point = [r for r in records if r["level"] in POINT_LEVELS and "geo_top" in r]
    if point:
        pc = Counter(r["outcome"] for r in point)
        n = len(point)
        L += [
            "",
            (
                f"Point-like places (city, county, site) geocoded: {n:,}. Agree (incl. ambiguous, with hint): "
                f"{(pc['agree'] + pc['agree_ambiguous'] + pc['agree_with_hint']) / n:.0%}; conflict: {pc['conflict'] / n:.0%}; "
                f"model says U.S. but geocoder says foreign: {pc['model_us_geo_foreign'] / n:.0%}; "
                f"model missed a U.S. state: {pc['model_missed'] / n:.0%}; not found: "
                f"{pc['not_found'] / n:.0%}. Only these places are corrected in the adjusted states."
            ),
        ]
    if scored:
        m, a = scored["model"]["micro"], scored["adjusted"]["micro"]
        L += [
            "",
            f"## Effect on agreement with reference labels ({meta['labels']})",
            "",
            (
                f"U.S. states (50 + DC) on the {scored['n']} items the reference labels as hazard "
                "research. Agreement with LLM-written labels, not accuracy."
            ),
            "",
            "| States from | Precision | Recall | F1 | Exact set match |",
            "|---|---|---|---|---|",
            (
                f"| Model | {m['precision']:.0%} | {m['recall']:.0%} | {m['f1']:.0%} | "
                f"{scored['model']['exact_match']:.0%} |"
            ),
            (
                f"| Model + geocoder corrections | {a['precision']:.0%} | {a['recall']:.0%} | "
                f"{a['f1']:.0%} | {scored['adjusted']['exact_match']:.0%} |"
            ),
        ]
    flagged = [r for r in records if r["outcome"] in CORRECTABLE and r["level"] in POINT_LEVELS]
    L += ["", f"## Corrections applied: point-like places ({len(flagged)})", "",
          ("Region and state-level entries are never corrected (the geocoder returns one point "
           "for a region), so they are not listed here; see the JSONL output."), "",
          "| Award | Place (as extracted) | Level | Model states | Outcome | Geocoder top match |",
          "|---|---|---|---|---|---|"]  # fmt: skip
    for r in sorted(flagged, key=lambda r: (r["outcome"], r["level"] or "", r["name"]))[:150]:
        L.append(
            f"| {r['award_id']} | {r['name']} | {r['level']} | {', '.join(r['model_states']) or '-'} "
            f"| {r['outcome']} | {(r.get('geo_top') or '-')[:80]} |"
        )
    if len(flagged) > 150:
        L.append(f"| … | {len(flagged) - 150} more in the JSONL output | | | | |")
    return "\n".join(L) + "\n"


def load_rows(preds: Path | None, cache_dir: Path | None) -> tuple[list[dict], str]:
    if preds:
        return read_jsonl(preds), str(preds)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cache_dir.glob("*.json"))]
    return rows, f"{cache_dir} (cache, {len(rows)} records)"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--preds", type=Path)
    src.add_argument("--cache-dir", type=Path, help="read an in-progress run's cache instead")
    ap.add_argument("--count-awards", action="store_true", help="check every award, not projects")
    ap.add_argument("--labels", help="label set (e.g. gold) to score model vs adjusted states")
    ap.add_argument("--annotator", default="human")
    ap.add_argument("--limit", type=int, help="geocode at most this many places (trial runs)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    rows, source = load_rows(args.preds, args.cache_dir)
    rows = [r for r in rows if r.get("model")]
    model, pv = rows[0]["model"], rows[0]["prompt_version"]
    unit = "award"
    # Labels are keyed by award ID, so scoring needs every award, not project representatives.
    if not args.count_awards and not args.labels:
        rows, _ = collapse_to_projects(rows, project_groups(load_awards(min_year=0)))
        unit = "project"
    hz_rows = [r for r in rows if (r.get("extraction") or {}).get("is_hazard_research")]
    records = check(hz_rows, Geocoder(), limit=args.limit)

    scored, labels_name = None, None
    if args.labels:
        labels = load_labels(labels_path(args.labels, annotator=args.annotator))
        scored = score(rows, records, labels)
        labels_name = f"{args.labels} set, {args.annotator}"
    tag = f"{model.replace(':', '_')}_{pv}" + (f"_{args.labels}" if args.labels else "")
    meta = {"model": model, "prompt_version": pv, "source": source, "unit": unit,
            "n_rows": len(hz_rows), "labels": labels_name}  # fmt: skip
    out_jsonl = ROOT / "data" / "processed" / f"geocheck_{tag}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = ROOT / "docs" / "results" / f"geocheck_{tag}.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(format_report(records, meta, scored), encoding="utf-8")
    print(f"Wrote {out_jsonl}\nWrote {md}")
    print(dict(summarize(records)["total"]))


if __name__ == "__main__":
    main()
