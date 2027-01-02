"""Data access for the explorer app (``app/explore.py``). No Streamlit here, so it is testable.

The app only reads what the pipeline already wrote; it recomputes nothing:
  data/processed/gap_state_<tag>.csv               per state x hazard: observed, expected, gap, LISA
  data/processed/gap_state_award_ids_<tag>.json    representative award IDs counted per state
  data/processed/extractions_<tag>.jsonl           the model's fields per award
  docs/results/gap_state_<tag>.md                  Moran's I per hazard (parsed from the report)
  data/processed/awards.jsonl                      titles and abstracts
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ..corpus import clean_abstract
from ..extract.run import AWARDS_PATH, load_awards, start_year

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "docs" / "results"
DEFAULT_TAG = "qwen2.5_7b_v4"
NSF_AWARD_URL = "https://www.nsf.gov/awardsearch/show-award/?AWD_ID={}"
LISA_LABELS = {
    "LL": "Under-researched, among under-researched neighbors",
    "HH": "Over-researched, among over-researched neighbors",
    "LH": "Under-researched outlier",
    "HL": "Over-researched outlier",
    "ns": "Not significant",
}


@dataclass(frozen=True)
class Artifacts:
    tag: str = DEFAULT_TAG
    processed: Path = PROCESSED
    results: Path = RESULTS
    awards: Path = AWARDS_PATH

    @property
    def gap_csv(self) -> Path:
        return self.processed / f"gap_state_{self.tag}.csv"

    @property
    def award_ids(self) -> Path:
        return self.processed / f"gap_state_award_ids_{self.tag}.json"

    @property
    def extractions(self) -> Path:
        return self.processed / f"extractions_{self.tag}.jsonl"

    @property
    def report(self) -> Path:
        return self.results / f"gap_state_{self.tag}.md"

    def missing(self) -> list[Path]:
        return [p for p in (self.gap_csv, self.award_ids, self.extractions, self.awards)
                if not p.exists()]  # fmt: skip


# Runs the explorer can show, in menu order: tag -> (label, one-line description).
RUNS: dict[str, tuple[str, str]] = {
    "qwen2.5_7b_v4": (
        "Main result",
        "States as the first-pass extraction (prompt v4) read them from each abstract.",
    ),
    "qwen2.5_7b_v4a1": (
        "Location agent",
        (
            "States re-derived by a tool-using agent (geocoder, region table, related-abstract "
            "search) whose answers are kept only with evidence in the text or a tool result. A "
            "robustness check on the main result, not a replacement."
        ),
    ),
}


def available_runs(processed: Path = PROCESSED, results: Path = RESULTS,
                   awards: Path = AWARDS_PATH) -> list[str]:  # fmt: skip
    """Tags in ``RUNS`` whose outputs all exist, in menu order."""
    return [t for t in RUNS if not Artifacts(t, processed, results, awards).missing()]


def flagged_states(table: pd.DataFrame, hazard: str = "all") -> list[str]:
    sub = table[(table["hazard"] == hazard) & table["flag_gap"].astype(bool)]
    return sorted(sub["code"])


def award_url(award_id: str) -> str | None:
    """Public NSF award page; None for SBIR awards (SBIR.gov has no stable per-award URL)."""
    aid = str(award_id)
    return NSF_AWARD_URL.format(aid) if re.fullmatch(r"\d{7}", aid) else None


def load_gap_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"code": str})
    df["lisa_cluster"] = df["lisa_cluster"].fillna("")
    return df


def hazards_in(table: pd.DataFrame) -> list[str]:
    """'all' first, then hazards with at least one located project."""
    counts = table.groupby("hazard")["observed"].sum()
    rest = sorted(h for h in counts.index if h != "all" and counts[h] > 0)
    return ["all", *rest]


_MORAN_ROW = re.compile(
    r"^\|\s*(?P<hazard>[a-z_]+)\s*\|\s*(?P<n>\d+)\s*\|\s*(?P<i>-?[\d.]+)\s*\|[^|]*\|[^|]*\|"
    r"\s*(?P<p>[\d.]+)\s*\|"
)


def moran_by_hazard(report_md: str) -> dict[str, dict[str, float]]:
    """Moran's I and permutation p per hazard, from the gap report's clustering table.
    Hazards the report skipped (too few projects) are absent."""
    out: dict[str, dict[str, float]] = {}
    in_table = False
    for line in report_md.splitlines():
        if line.startswith("## "):
            in_table = line.startswith("## Spatial clustering")
            continue
        m = _MORAN_ROW.match(line) if in_table else None
        if m:
            out[m["hazard"]] = {"n": int(m["n"]), "moran_i": float(m["i"]), "p": float(m["p"])}
    return out


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_extractions(path: Path) -> dict[str, dict]:
    """award ID -> extraction dict (failed extractions are left out)."""
    return {str(r["id"]): r["extraction"] for r in read_jsonl(path) if r.get("extraction")}


def load_award_index(path: Path = AWARDS_PATH) -> dict[str, dict]:
    return {str(a["id"]): a for a in load_awards(path, min_year=2015)}


def state_projects(
    state: str,
    hazard: str,
    ids_payload: dict[str, Any],
    extractions: dict[str, dict],
    awards: dict[str, dict],
) -> pd.DataFrame:
    """Projects counted for ``state`` (and ``hazard`` unless 'all'), one row each.

    Uses exactly the representative IDs the gap analysis counted, so the list matches the
    map's 'observed' number for 'all'; for a single hazard it keeps projects whose hazard
    list includes it (the analysis's per-hazard rule).
    """
    rows = []
    siblings = ids_payload.get("project_award_ids", {})
    for rep in ids_payload.get("by_state", {}).get(state, []):
        ex = extractions.get(rep) or {}
        hz = ex.get("hazard_types") or []
        if hazard != "all" and hazard not in hz:
            continue
        a = awards.get(rep, {})
        places = [
            g.get("name", "")
            for g in ex.get("geographic_focus") or []
            if state in [c.upper() for c in g.get("us_state_codes") or []]
        ]
        rows.append(
            {
                "award_id": rep,
                "award_ids": siblings.get(rep, [rep]),
                "title": (a.get("title") or "").strip(),
                "start_year": start_year(a) if a else None,
                "primary_hazard": ex.get("primary_hazard") or "",
                "hazards": ", ".join(hz),
                "places": "; ".join(p for p in places if p),
                "url": award_url(rep),
            }
        )
    df = pd.DataFrame(rows, columns=["award_id", "award_ids", "title", "start_year",
                                     "primary_hazard", "hazards", "places", "url"])  # fmt: skip
    return df.sort_values(["start_year", "award_id"], ascending=[False, True], ignore_index=True)


def abstract_of(award: dict, max_chars: int = 1500) -> str:
    text = clean_abstract(award.get("abstractText", ""))
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + " ..."


def states_geojson(gdf, table: pd.DataFrame, hazard: str) -> dict:
    """GeoJSON of the 50 states + DC joined with the gap table for one hazard (for Altair)."""
    sub = table[table["hazard"] == hazard].set_index("code")
    g = gdf[gdf.index.isin(sub.index)].copy()
    g = g[["NAME", "geometry"]].join(sub[["observed", "expected", "gap", "eal_share",
                                          "flag_gap", "lisa_cluster"]])  # fmt: skip
    g["code"] = g.index
    g["expected"] = g["expected"].round(1)
    g["gap"] = g["gap"].round(2)
    g["eal_pct"] = (g["eal_share"] * 100).round(2)
    g["flag"] = g["flag_gap"].map({True: "flagged gap", False: ""})
    g["lisa"] = g["lisa_cluster"].replace("", "n/a (AK, HI)")
    g = g.drop(columns=["eal_share", "flag_gap", "lisa_cluster"])
    g["geometry"] = g["geometry"].simplify(0.02)
    return json.loads(g.to_json())
