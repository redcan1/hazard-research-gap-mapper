"""State-level research gap analysis.

CLI:  python -m hazard_gap.analysis.run [--preds data/processed/extractions_qwen2.5_7b_v3.jsonl]
      [--count-awards] [--no-dollars] [--min-year 2022 --max-year 2025]
      [--add-source PREDS AWARDS ...]

Other sources and a year window: ``--add-source`` adds another extraction file and its award
records (e.g. NOAA/USGS from USAspending, ``extractions_usaspending_<model>_<pv>.jsonl`` with
``usaspending_awards.jsonl``); ``--min-year``/``--max-year`` keep awards by start year (inclusive),
for all sources. Outputs then get a suffix (``..._2022-2025_nsf+noaa+usgs``), and with added
sources the report also runs NSF alone over the same years and compares the two.

Counting unit: by default awards that share an identical abstract (one NSF award per institution
in a collaborative project) count once, as one project; ``--count-awards`` counts every award.
Per-award counting is also reported as a sensitivity check, as is weighting by NSF dollars
(``estimatedTotalAmt``, summed over a project's awards and split evenly across its states).

Inputs (download first; see docs/DATA_SOURCES.md):
  data/raw/nri/NRI_Table_States/NRI_Table_States.csv         FEMA NRI v1.20 state table
  data/raw/census/cb_2023_us_state_20m/cb_2023_us_state_20m.shp   Census state boundaries

Outputs:
  data/processed/gap_state_<model>_<prompt>.csv     one row per state x hazard
  docs/results/gap_state_<model>_<prompt>.md        report (numbers generated, not hand-written)
  docs/results/gap_state_<model>_<prompt>.png       maps (gap score and LISA clusters, all hazards)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..corpus import project_groups
from ..extract.run import AWARDS_PATH, load_awards, start_year
from ..validation.sets import read_jsonl
from .coverage import award_states, collapse_to_projects, project_dollars, state_coverage
from .gap import NONCONTIGUOUS, flag_gaps, gap_table, morans, queen_weights
from .nri import HAZARD_TO_NRI, NRI_STATES_CSV, load_nri_states

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PREDS = PROJECT_ROOT / "data" / "processed" / "extractions_qwen2.5_7b_v3.jsonl"
STATES_SHP = (
    PROJECT_ROOT / "data" / "raw" / "census" / "cb_2023_us_state_20m" / "cb_2023_us_state_20m.shp"
)
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
MIN_AWARDS_FOR_MORAN = 30  # skip spatial stats for hazards with too few located awards
DOLLAR_CAP_PCT = 95  # capped-dollar variant: cap each project at this percentile of counted ones


def _rel(p: Path) -> str:
    p = p.resolve()
    return p.relative_to(PROJECT_ROOT).as_posix() if p.is_relative_to(PROJECT_ROOT) else str(p)


def load_states_gdf(path: Path = STATES_SHP):
    import geopandas as gpd

    gdf = gpd.read_file(path)
    return gdf.set_index("STUSPS").sort_index()


SOURCE_LABELS = {"nsf": "NSF", "sbir": "SBIR", "noaa": "NOAA", "usgs": "USGS"}


def source_of(award: dict | None) -> str:
    """nsf, sbir, or the USAspending agency (noaa, usgs)."""
    if not award:
        return "unknown"
    src = (award.get("source") or "nsf").lower()
    return (award.get("agency") or src).lower() if src == "usaspending" else src


def award_amount(award: dict) -> float | None:
    """NSF ``estimatedTotalAmt`` (planned total) or USAspending/SBIR ``awardAmount``."""
    for k in ("estimatedTotalAmt", "awardAmount"):
        v = award.get(k)
        if v not in (None, ""):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def in_window(year: int | None, min_year: int | None, max_year: int | None) -> bool:
    if year is None:
        return min_year is None and max_year is None
    return (min_year is None or year >= min_year) and (max_year is None or year <= max_year)


def output_suffix(min_year: int | None, max_year: int | None, sources: list[str]) -> str:
    parts = []
    if min_year is not None or max_year is not None:
        parts.append(f"{min_year or ''}-{max_year or ''}")
    if sources != ["nsf"]:
        parts.append("+".join(sources))
    return "".join(f"_{p}" for p in parts)


def source_comparison(out: dict, base: dict, source_by_id: dict[str, str]) -> dict:
    """All sources vs NSF alone over the same awards window: flags, clustering, rank agreement,
    and which source each counted state attribution comes from."""
    a, b = out["results"]["all"], base["results"]["all"]
    by_state = {
        code: Counter(source_by_id.get(str(i), "unknown") for i in ids)
        for code, ids in out["stats"]["award_ids_by_state"].items()
    }
    counted = Counter()
    for ids in out["stats"]["award_ids_by_state"].values():
        counted.update(source_by_id.get(str(i), "unknown") for i in ids)
    return {
        "rank_corr": float(b["table"]["gap"].rank().corr(a["table"]["gap"].rank())),
        "flags_all": sorted(a["table"].index[a["table"]["flag_gap"]]),
        "flags_nsf": sorted(b["table"].index[b["table"]["flag_gap"]]),
        "moran_all": a["moran"], "moran_nsf": b["moran"],
        "stats_nsf": base["stats"], "by_state": by_state, "attributions": counted,
        "table_nsf": b["table"],
    }  # fmt: skip


def analyze(
    rows: list[dict],
    nri: pd.DataFrame,
    states_gdf,
    key_of: dict[str, str] | None = None,
    geocheck_records: list[dict] | None = None,
    amounts: dict[str, float] | None = None,
    titles: dict[str, str] | None = None,
) -> dict:
    """Main analysis counts projects (awards sharing an abstract count once) when ``key_of``
    maps award IDs to project keys; per-award counting is then kept as a sensitivity check.
    ``geocheck_records`` (output of ``agent.geocheck``) adds a sensitivity check that uses the
    geocoder-corrected states. ``amounts`` (award ID -> NSF dollars) adds a dollar-weighted
    sensitivity check; ``titles`` (award ID -> title) labels its largest projects."""
    award_counts = None
    project_stats = None
    if key_of is not None:
        award_counts, _ = state_coverage(rows)
        rows, project_stats = collapse_to_projects(rows, key_of)
    counts, stats = state_coverage(rows)
    contiguous = states_gdf.loc[[c for c in nri.index if c not in NONCONTIGUOUS]]
    w = queen_weights(contiguous)

    results = {}
    for hz in ["all"] + list(HAZARD_TO_NRI):
        t = gap_table(counts[f"n_{hz}"], nri[f"eal_{hz}"])
        t["flag_gap"] = flag_gaps(t)
        entry = {"table": t, "total_awards": int(t["observed"].sum()), "moran": None}
        if entry["total_awards"] >= MIN_AWARDS_FOR_MORAN and t["eal"].sum() > 0:
            entry["moran"] = morans(t["gap"], w)
        results[hz] = entry

    # Sensitivity: same award counts against NRI composite EAL (all 18 hazards).
    t = gap_table(counts["n_all"], nri["eal_nri_composite"])
    sens = {"table": t, "moran": morans(t["gap"], w)}
    base = results["all"]["table"]["gap"]
    sens["rank_corr"] = float(base.rank().corr(t["gap"].rank()))

    # Sensitivity: fractional counting, so an award tagged with many states (e.g. "western US"
    # expanded to 10 states) carries the same total weight as a single-state award.
    t = gap_table(counts["w_all"], nri["eal_all"])
    frac = {"table": t, "moran": morans(t["gap"], w)}
    frac["rank_corr"] = float(base.rank().corr(t["gap"].rank()))

    # Sensitivity: count every award (a multi-institution project counts once per award).
    geo = None
    if geocheck_records is not None:
        from ..agent.geocheck import adjusted_states

        adj = adjusted_states(rows, geocheck_records)
        ex_by_id = {str(r["id"]): r.get("extraction") or {} for r in rows}
        changed = {rid: st for rid, st in adj.items() if st != award_states(ex_by_id[rid])}
        gcounts, gstats = state_coverage(rows, states_override=changed)
        t = gap_table(gcounts["n_all"], nri["eal_all"])
        t["flag_gap"] = flag_gaps(t)
        geo = {"table": t, "moran": morans(t["gap"], w), "changed": changed, "stats": gstats,
               "rank_corr": float(base.rank().corr(t["gap"].rank())),
               "records_matched": sum(1 for r in geocheck_records
                                      if str(r["award_id"]) in adj)}  # fmt: skip

    dollars = None
    if amounts is not None:
        dollars = dollar_check(rows, counts, stats, nri, w, base, frac, amounts, titles or {})

    per_award = None
    if award_counts is not None:
        t = gap_table(award_counts["n_all"], nri["eal_all"])
        per_award = {"table": t, "moran": morans(t["gap"], w)}
        per_award["rank_corr"] = float(base.rank().corr(t["gap"].rank()))
    return {"counts": counts, "stats": stats, "results": results, "sensitivity": sens,
            "fractional": frac, "per_award": per_award, "project_stats": project_stats,
            "geocheck": geo, "dollars": dollars,
            "unit": "project" if key_of is not None else "award"}  # fmt: skip


def dollar_check(rows, counts, stats, nri, w, base, frac, amounts, titles) -> dict:
    """Gap score with NSF dollars in place of project counts.

    Each counted project's dollars are split evenly across its states (like fractional counting,
    so a multi-state project's dollars are not multiplied). The gap pseudo-count is the median
    counted project's dollars, so it plays the role of "+1 project", and a state is flagged when
    it should have at least 3 typical projects' worth. A capped variant limits each project to
    the DOLLAR_CAP_PCT percentile, so a few $10-20M centers can't decide a state alone.
    """
    dol = project_dollars(rows, amounts)
    counted = sorted({str(i) for ids in stats["award_ids_by_state"].values() for i in ids})
    vals = np.array([dol[i] for i in counted])
    pseudo = float(np.median(vals))
    cap = float(np.percentile(vals, DOLLAR_CAP_PCT))
    capped = {i: min(v, cap) for i, v in dol.items()}
    dcounts, _ = state_coverage(rows, weights={"d_all": dol, "d_cap": capped})

    def one(col: str) -> dict:
        t = gap_table(dcounts[col], nri["eal_all"], pseudo=pseudo)
        t["flag_gap"] = flag_gaps(t, min_expected=3 * pseudo)
        return {"table": t, "moran": morans(t["gap"], w),
                "rank_corr": float(base.rank().corr(t["gap"].rank())),
                "rank_corr_frac": float(frac["table"]["gap"].rank().corr(t["gap"].rank()))}  # fmt: skip

    ex = {str(r["id"]): r.get("extraction") or {} for r in rows}
    top = sorted(counted, key=lambda i: -dol[i])[:10]
    total = float(vals.sum())
    return {"main": one("d_all"), "capped": one("d_cap"), "pseudo": pseudo, "cap": cap,
            "cap_pct": DOLLAR_CAP_PCT, "n": len(counted), "total": total,
            "n_capped": int((vals > cap).sum()),
            "top10_share": float(sum(dol[i] for i in top) / total) if total else 0.0,
            "top": [(i, dol[i], sorted(award_states(ex[i])), titles.get(i, "")) for i in top],
            "missing": sum(1 for r in rows for i in r.get("project_award_ids", [r["id"]])
                           if str(i) not in amounts)}  # fmt: skip


def long_table(out: dict, nri: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for hz, e in out["results"].items():
        t = e["table"].copy()
        t.insert(0, "hazard", hz)
        t.insert(1, "state", nri["state"])
        if e["moran"] is not None:
            t = t.join(e["moran"]["local"][["Ii", "p_sim", "cluster"]].add_prefix("lisa_"))
        frames.append(t.reset_index())
    return pd.concat(frames, ignore_index=True)


def _money(x: float) -> str:
    return f"${x / 1e9:.2f}B" if x >= 1e9 else f"${x / 1e6:.0f}M"


def _money_small(x: float) -> str:
    return f"${x / 1e6:.1f}M" if x >= 1e6 else f"${x / 1e3:.0f}k"


def source_section(out: dict, nri: pd.DataFrame, U: str) -> list[str]:
    c = out.get("source_comparison")
    if not c:
        return []
    labels = [k for k in (out.get("inputs") or {}).get("sources", {}) if k != "nsf"]
    ma, mn = c["moran_all"], c["moran_nsf"]
    sn = c["stats_nsf"]
    tn, ta = c["table_nsf"], out["results"]["all"]["table"]
    L = [
        "## NSF alone vs all sources (same years)",
        "",
        (
            f"The same analysis on NSF {U}s only: {sn['counted']:,} counted "
            f"(all sources: {out['stats']['counted']:,}). State attributions by source: "
            + ", ".join(
                f"{SOURCE_LABELS.get(k, k)} {v:,}" for k, v in c["attributions"].most_common()
            )
            + "."
        ),
        "",
        f"- Flagged, NSF alone: {', '.join(c['flags_nsf']) or 'none'}.",
        f"- Flagged, all sources: {', '.join(c['flags_all']) or 'none'}.",
        f"- Spearman rank correlation of state gap scores: {c['rank_corr']:.3f}.",
        (
            "- Moran's I: NSF alone "
            + (f"{mn['I']:.3f} (p = {mn['p_sim']:.3f})" if mn else "n/a")
            + ", all sources "
            + (f"{ma['I']:.3f} (p = {ma['p_sim']:.3f})" if ma else "n/a")
            + "."
        ),
        "",
        "States flagged in either run, or whose gap score moves by 0.5 or more:",
        "",
        f"| State | NSF {U}s | "
        + " | ".join(f"{SOURCE_LABELS.get(k, k)} {U}s" for k in labels)
        + " | Gap, NSF alone | Gap, all sources | Flagged (NSF / all) |",
        "|---|---|" + "---|" * len(labels) + "---|---|---|",
    ]
    moved = (ta["gap"] - tn["gap"]).abs() >= 0.5
    show = sorted(set(c["flags_nsf"]) | set(c["flags_all"]) | set(ta.index[moved]))
    for code in sorted(show, key=lambda k: ta.loc[k, "gap"]):
        bs = c["by_state"].get(code, Counter())
        L.append(
            f"| {nri.loc[code, 'state']} | {bs.get('nsf', 0)} | "
            + " | ".join(str(bs.get(k, 0)) for k in labels)
            + f" | {tn.loc[code, 'gap']:+.2f} | {ta.loc[code, 'gap']:+.2f} | "
            f"{'yes' if code in c['flags_nsf'] else ''} / {'yes' if code in c['flags_all'] else ''} |"
        )
    L += ["", (
        "Expected counts are rescaled in each run (each run's total times the state's EAL share), "
        "so adding sources can move a state's gap score even where its own count doesn't change."
    ), ""]  # fmt: skip
    return L


def format_report(out: dict, nri: pd.DataFrame, model: str, pv: str) -> str:
    s = out["stats"]
    R = out["results"]
    a = R["all"]["table"]
    U = out.get("unit", "award")
    ps = out.get("project_stats")
    tag = f"{model.replace(':', '_')}_{pv}"
    L = [
        f"# State-level research gap analysis ({model}, prompt {pv})",
        "",
        (
            f"Generated {datetime.now(UTC).date().isoformat()} by `python -m hazard_gap.analysis.run`. "
            "Every number below comes from that run."
        ),
        "",
        (
            "> **Not human-validated.** The extractions have been checked only by agreement with "
            "LLM-written reference labels on a 100-award gold set (see "
            f"`data/gold/gold_report_{tag}_vs_claude-opus-5-5.md`), not against human labels. "
            "Treat these results as provisional."
        ),
        "",
        "## Inputs",
        "",
    ]
    inp = out.get("inputs") or {}
    srcs = inp.get("sources") or {"nsf": None}
    only_nsf = list(srcs) == ["nsf"]
    window = inp.get("years")
    if window:
        span = f"start year {window[0] or '...'}-{window[1] or '...'}"
    else:
        span = "start year 2015+"
    what = (
        f"NSF awards ({span})"
        if only_nsf
        else f"Awards ({span}; "
        + ", ".join(f"{SOURCE_LABELS.get(k, k)} {v:,}" for k, v in srcs.items())
        + ")"
    )
    if not only_nsf or window:
        L.append(
            f"- Sources: {', '.join(SOURCE_LABELS.get(k, k) for k in srcs)}; awards with {span}"
            + (f" ({inp['dropped_year']:,} extraction records outside the window left out)"
               if inp.get("dropped_year") else "")
            + ". Extraction files: "
            + "; ".join(f"`{f['path']}` (prompt {f['prompt_version']})" for f in inp["files"])
            + "."
        )  # fmt: skip
    if ps:
        L.append(
            f"- {what} with extraction records: {ps['awards']:,}. NSF gives "
            "each institution in a collaborative project its own award ID with the same abstract, "
            f"so awards with an identical abstract are counted as one project: {ps['projects']:,} "
            f"projects, of which {ps['multi_award_projects']:,} have more than one award "
            f"({ps['awards_in_multi_award_projects']:,} awards)."
        )
    L += [
        (
            f"- Successful extractions ({U}s): {s['awards'] - s['failed']:,} "
            "(failed extractions are not counted)."
        ),
        f"- Flagged as hazard research by the model: {s['hazard_research']:,} {U}s.",
        (
            f"- Of those, located in at least one of the 50 states or DC: {s['located_us_state']:,} "
            f"({s['located_us_state'] / s['hazard_research']:.0%}); with at least one hazard that maps "
            f"to the NRI: {s['counted']:,}. Only these enter the comparison."
        ),
        (
            f"- State-{U} attributions (a {U} naming 2 states counts twice): "
            f"{int(a['observed'].sum()):,}."
        ),
        (
            "- Risk: FEMA National Risk Index v1.20 (December 2025), Expected Annual Loss total "
            "(building + dollarized population + agriculture). The all-hazards baseline sums EAL over "
            "the 11 hazards that the award search and extraction cover (hurricane, inland + coastal "
            "flooding, wildfire, earthquake, tsunami, landslide, drought, heat wave, tornado, winter "
            "weather + ice storm + cold wave, volcanic). Hail, strong wind, lightning and avalanche are "
            "left out because no award search targeted them; the full NRI composite is reported as a "
            "sensitivity check below."
        ),
        "",
        "## Method",
        "",
        (
            f"The counting unit is the {U}. "
            f"For each state, expected {U}s = total {U}s x the state's share of national EAL. "
            "Gap score = ln((observed + 1) / (expected + 1)). Negative means less research than the "
            "state's share of loss implies. A state is flagged as a gap when its EAL is in the top "
            f"third of states, it is expected to have at least 3 {U}s, and observed {U}s are under "
            "half of expected. Spatial clustering of the "
            "gap score uses the contiguous 48 states + DC (queen contiguity, row-standardized, 999 "
            "permutations); Alaska and Hawaii are excluded from spatial statistics only."
        ),
        "",
        "## All hazards: largest gaps",
        "",
        f"| State | EAL | EAL share | {U.capitalize()}s | Expected | Gap score | Flagged |",
        "|---|---|---|---|---|---|---|",
    ]
    for code, r in a.sort_values("gap").head(15).iterrows():
        L.append(
            f"| {nri.loc[code, 'state']} | {_money(r['eal'])} | {r['eal_share']:.1%} | "
            f"{int(r['observed'])} | {r['expected']:.1f} | {r['gap']:+.2f} | {'yes' if r['flag_gap'] else ''} |"
        )
    L += ["", "## All hazards: most over-represented", "",
          f"| State | EAL share | {U.capitalize()}s | Expected | Gap score |", "|---|---|---|---|---|"]  # fmt: skip
    for code, r in a.sort_values("gap", ascending=False).head(10).iterrows():
        L.append(
            f"| {nri.loc[code, 'state']} | {r['eal_share']:.1%} | {int(r['observed'])} | "
            f"{r['expected']:.1f} | {r['gap']:+.2f} |"
        )

    sv = out["sensitivity"]
    sm = sv["moran"]
    sflag = flag_gaps(sv["table"])
    L += [
        "",
        "## Sensitivity: full NRI composite EAL",
        "",
        (
            f"Same {U} counts, compared against EAL_VALT (all 18 NRI hazards). "
            f"Spearman rank correlation of state gap scores with the main baseline: {sv['rank_corr']:.3f}. "
            f"Moran's I = {sm['I']:.3f} (p = {sm['p_sim']:.3f}). Flagged gap states: "
            f"{', '.join(sflag[sflag].index) or 'none'} (main baseline: "
            f"{', '.join(a[a['flag_gap']].index) or 'none'})."
        ),
    ]

    fr = out["fractional"]
    fm = fr["moran"]
    fflag = flag_gaps(fr["table"])
    floc = fm["local"]
    fll = ", ".join(floc[floc["cluster"] == "LL"].index) or "none"
    fhh = ", ".join(floc[floc["cluster"] == "HH"].index) or "none"
    L += [
        "",
        "## Sensitivity: fractional counting",
        "",
        (
            f"{s.get('counted_5plus_states', 0)} located {U}s name 5 or more states (often a "
            'broad region such as "western US" expanded into states) and supply '
            f"{s.get('attributions_5plus_states', 0):,} of the {int(a['observed'].sum()):,} "
            f"state attributions. Here each {U} adds 1/k to each of its k states instead of 1. "
            f"Spearman rank correlation of state gap scores with the main analysis: "
            f"{fr['rank_corr']:.3f}. Moran's I = {fm['I']:.3f} (p = {fm['p_sim']:.3f}). "
            f"LISA low-low: {fll}; high-high: {fhh}. Flagged gap states: "
            f"{', '.join(fflag[fflag].index) or 'none'}."
        ),
    ]

    gc = out.get("geocheck")
    if gc is not None:
        gm, gflag = gc["moran"], gc["table"]["flag_gap"]
        n_changed = len(gc["changed"])
        L += [
            "",
            "## Sensitivity: geocoder-corrected states",
            "",
            (
                f"States re-checked by geocoding the places the model extracted "
                f"(`python -m hazard_gap.agent.geocheck`, file `{out.get('geocheck_source', '?')}`). "
                "Only cities, counties, and sites are corrected; regions keep the model's states. "
                f"{U.capitalize()}s whose state set changed: {n_changed}. State-{U} attributions: "
                f"{int(gc['table']['observed'].sum()):,} (main: {int(a['observed'].sum()):,}). "
                f"Spearman rank correlation of state gap scores with the main analysis: "
                f"{gc['rank_corr']:.3f}. Moran's I = {gm['I']:.3f} (p = {gm['p_sim']:.3f}). "
                f"Flagged gap states: {', '.join(gflag[gflag].index) or 'none'}."
            ),
        ]

    dl = out.get("dollars")
    if dl is not None:
        dm, dc = dl["main"], dl["capped"]
        capped_name = (
            f"Dollars, each {U} capped at the {dl['cap_pct']}th percentile "
            f"({_money_small(dl['cap'])}; {dl['n_capped']} capped)"
        )
        L += [
            "",
            "## Sensitivity: " + ("NSF" if only_nsf else "award") + " dollars instead of counts",
            "",
            (
                f"Each counted {U}'s "
                + (
                    "NSF dollars (`estimatedTotalAmt`, the planned total, "
                    if only_nsf
                    else "dollars (NSF `estimatedTotalAmt`, the planned total; `awardAmount` "
                    "for the other sources, which for USAspending is the amount obligated so "
                    "far, so not the same measure; "
                )
                + f"summed over its awards; not inflation-adjusted) are split evenly across its states. "
                f"{dl['n']:,} {U}s, {_money(dl['total'])} in total; median {U} "
                f"{_money_small(dl['pseudo'])}, which replaces the +1 in the gap score, and a "
                f"state is flagged only if it should have at least 3 x that. The 10 largest "
                f"{U}s hold {dl['top10_share']:.0%} of the dollars."
            ),
            "",
            "| Variant | Spearman vs main | vs fractional counts | Moran's I (p) | LISA low-low | Flagged gap states |",
            "|---|---|---|---|---|---|",
        ]
        for name, v in [("Dollars", dm), (capped_name, dc)]:
            loc = v["moran"]["local"]
            fl = v["table"]["flag_gap"]
            L.append(
                f"| {name} | {v['rank_corr']:.3f} | {v['rank_corr_frac']:.3f} | "
                f"{v['moran']['I']:.3f} ({v['moran']['p_sim']:.3f}) | "
                f"{', '.join(loc[loc['cluster'] == 'LL'].index) or 'none'} | "
                f"{', '.join(fl[fl].index) or 'none'} |"
            )

        L += ["", f"Largest {U}s by dollars:", "", f"| {U.capitalize()} | Dollars | States | Title |",
              "|---|---|---|---|"]  # fmt: skip
        for i, d, sts, title in dl["top"]:
            L.append(f"| {i} | {_money_small(d)} | {', '.join(sts)} | {title} |")
        L += ["", "Dollars by state (all hazards), largest shortfalls first:", "",
              "| State | Dollars | Expected | Gap score | Flagged |", "|---|---|---|---|---|"]  # fmt: skip
        for code, r in dm["table"].sort_values("gap").head(12).iterrows():
            L.append(
                f"| {nri.loc[code, 'state']} | {_money_small(r['observed'])} | "
                f"{_money_small(r['expected'])} | {r['gap']:+.2f} | "
                f"{'yes' if r['flag_gap'] else ''} |"
            )
        if dl["missing"]:
            L += [
                "",
                f"Awards with no amount in the award records (counted as $0): {dl['missing']}.",
            ]

    pa = out.get("per_award")
    if pa is not None:
        pm, pflag = pa["moran"], flag_gaps(pa["table"])
        L += [
            "",
            "## Sensitivity: counting awards instead of projects",
            "",
            (
                "Every award counts, so a project with awards at three institutions counts three "
                f"times. State-award attributions: {int(pa['table']['observed'].sum()):,}. Spearman "
                f"rank correlation of state gap scores with the main analysis: {pa['rank_corr']:.3f}. "
                f"Moran's I = {pm['I']:.3f} (p = {pm['p_sim']:.3f}). Flagged gap states: "
                f"{', '.join(pflag[pflag].index) or 'none'}."
            ),
        ]
    if ps and ps["sibling_projects_compared"]:
        n = ps["sibling_projects_compared"]
        L += [
            "",
            "## Extraction consistency across sibling awards",
            "",
            (
                f"Sibling awards share an abstract, so the model should give them the same answer. "
                f"Of {n:,} multi-award projects with two or more successful extractions, siblings "
                f"disagree on is-hazard-research in {ps['sibling_disagree_is_hazard']:,} "
                f"({ps['sibling_disagree_is_hazard'] / n:.1%}) and on the set of U.S. states in "
                f"{ps['sibling_disagree_states']:,} ({ps['sibling_disagree_states'] / n:.1%}). "
                "The main analysis uses the lowest award ID in each project."
            ),
        ]

    L += ["", "## By hazard", "",
          (f"Counts are {U}s whose hazard list includes that hazard. A hazard with no located "
          f"{U}s has an empty row."), "",
          f"| Hazard | Located {U}s | Flagged gap states (high EAL, < 50% of expected) |",
          "|---|---|---|"]  # fmt: skip
    for hz, e in R.items():
        if hz == "all":
            continue
        t = e["table"]
        flagged = t[t["flag_gap"]].sort_values("gap")
        names = ", ".join(
            f"{c} ({int(r['observed'])} vs {r['expected']:.1f})" for c, r in flagged.iterrows()
        )
        L.append(f"| {hz} | {e['total_awards']} | {names or 'none'} |")

    L += ["", "## Spatial clustering of the gap score", "",
          (f"Hazards with fewer than {MIN_AWARDS_FOR_MORAN} located {U}s are skipped. "
          "p = 0.001 is the smallest value 999 permutations can give."), "",
          "| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for hz, e in R.items():
        m = e["moran"]
        if m is None:
            L.append(f"| {hz} | | skipped ({e['total_awards']} {U}s) | | | | |")
            continue
        loc = m["local"]
        sig = loc[loc["cluster"] != "ns"]
        clusters = "; ".join(
            f"{q}: {', '.join(sig[sig['cluster'] == q].index)}"
            for q in ["LL", "HH", "LH", "HL"]
            if (sig["cluster"] == q).any()
        )
        L.append(
            f"| {hz} | {m['n']} | {m['I']:.3f} | {m['EI']:.3f} | {m['z_sim']:.2f} | "
            f"{m['p_sim']:.3f} | {clusters or 'none'} |"
        )
    L += [
        "",
        (
            "LISA quadrants on the gap score: LL = a low-gap (under-researched) state among "
            "under-researched neighbors; HH = over-researched among over-researched; LH/HL = outliers. "
            "With 49 units and many hazards tested, individual LISA p-values are not corrected for "
            "multiple comparisons; read them as exploratory."
        ),
        "",
        *source_section(out, nri, U),
        "## Caveats",
        "",
        (
            f"- {U.capitalize()} counts are not funding or effort, and NSF is not all hazard research (no "
            "NOAA, USGS, DOE, DoD, or private work)."
            if only_nsf
            else f"- {U.capitalize()} counts are not funding or effort, and these sources are not all "
            "hazard research (no FEMA, DOE, DoD research offices, states, or private work). "
            + (
                "NOAA/USGS grants include non-research work (e.g. habitat restoration, land "
                "protection). "
                if {"noaa", "usgs"} & set(srcs)
                else ""
            )
            + (
                "SBIR awards are small-business product development and rarely state a location. "
                if "sbir" in srcs
                else ""
            )
            + "The extraction decides what counts as hazard research; it is unvalidated for "
            "sources other than NSF."
        ),
        (
            f"- Most hazard-research {U}s name no place, so they are not counted anywhere. A state "
            f"with few located {U}s may still benefit from national-scope research."
        ),
        (
            "- Location is where the abstract says the research is aimed, as read by the model, not "
            "the PI's institution."
        ),
        (
            "- EAL measures expected loss, not research need. Some hazards (e.g. drought, heat) have "
            "loss concentrated in agriculture or population terms that research may address "
            "nationally rather than by state."
        ),
        (
            "- Hazard mapping is approximate (e.g. model `flood` = NRI inland + coastal flooding; "
            "`winter_storm` = winter weather + ice storm + cold wave)."
        ),
        (
            "- Over-represented states may reflect field sites for basic geoscience (volcanoes, "
            "permafrost, Yellowstone, fault zones) more than loss-reduction research. Splitting by "
            "research type would test this, once that field is validated."
        ),
        (
            "- 49-51 states is a small sample for spatial statistics, and the state is a coarse unit: "
            "a gap here is a prompt for a closer look, not a finding about specific communities."
        ),
        (
            "- The model's state tags are a weak field: it misses some named places and has "
            "expanded broad regions into many states. See the gold-set agreement report for this "
            "model and prompt for current numbers. The fractional-counting check above limits the "
            "second problem; the first adds noise this analysis cannot correct."
        ),
        "- The sector field is not used here (see the known military over-tagging problem).",
        "",
    ]
    return "\n".join(L)


def plot_maps(out: dict, states_gdf, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch

    e = out["results"]["all"]
    g = states_gdf.drop(
        index=[c for c in states_gdf.index if c not in e["table"].index or c in NONCONTIGUOUS]
    )
    g = g.to_crs(5070).join(e["table"])
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    lim = float(max(abs(g["gap"].min()), abs(g["gap"].max())))
    g.plot(column="gap", cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), legend=True,
           edgecolor="white", linewidth=0.5, ax=axes[0],
           legend_kwds={"label": "gap score: ln((obs+1)/(exp+1))", "shrink": 0.7})  # fmt: skip
    axes[0].set_title(
        "Research vs. expected annual loss, 11 searched hazards\n(red = less research than loss share)"
    )
    if e["moran"] is not None:
        g = g.join(e["moran"]["local"][["cluster"]])
        colors = {
            "LL": "#b2182b",
            "HH": "#2166ac",
            "LH": "#f4a582",
            "HL": "#92c5de",
            "ns": "#e6e6e6",
        }
        g.plot(color=g["cluster"].map(colors), edgecolor="white", linewidth=0.5, ax=axes[1])
        axes[1].legend(
            handles=[Patch(color=c, label=k) for k, c in colors.items()],
            loc="lower right",
            fontsize=8,
        )
        m = e["moran"]
        axes[1].set_title(
            f"LISA clusters of gap score (p < 0.05)\nMoran's I = {m['I']:.3f}, p = {m['p_sim']:.3f}"
        )
    for ax in axes:
        ax.set_axis_off()
    unit = (
        "projects (awards sharing an abstract count once)"
        if out.get("unit") == "project"
        else "awards"
    )
    inp = out.get("inputs") or {}
    srcs = ", ".join(SOURCE_LABELS.get(k, k) for k in (inp.get("sources") or {"nsf": 0}))
    yrs = inp.get("years")
    span = f"{yrs[0] or ''}-{yrs[1] or ''}" if yrs else "2015+"
    fig.text(0.01, 0.01, f"Model extractions, not human-validated ({srcs} awards {span}, counted as {unit}). "
             "FEMA NRI v1.20. Contiguous US shown; AK/HI in report tables.", fontsize=8)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--preds", type=Path, default=DEFAULT_PREDS)
    ap.add_argument("--nri", type=Path, default=NRI_STATES_CSV)
    ap.add_argument("--states", type=Path, default=STATES_SHP)
    ap.add_argument("--awards", type=Path, default=AWARDS_PATH,
                    help="award records, used to group awards with identical abstracts")  # fmt: skip
    ap.add_argument("--geocheck", type=Path, default=None,
                    help="geocheck JSONL for the sensitivity check (default: "
                    "data/processed/geocheck_<model>_<prompt>.jsonl if it exists)")  # fmt: skip
    ap.add_argument(
        "--no-geocheck", action="store_true", help="skip the geocoder sensitivity check"
    )
    ap.add_argument("--no-dollars", action="store_true",
                    help="skip the dollar-weighted sensitivity check")  # fmt: skip
    ap.add_argument("--count-awards", action="store_true",
                    help="count every award instead of distinct projects (old behavior)")  # fmt: skip
    ap.add_argument("--add-source", nargs=2, action="append", metavar=("PREDS", "AWARDS"),
                    help="another extraction file and its award records (repeatable)")  # fmt: skip
    ap.add_argument("--min-year", type=int, help="keep awards starting in or after this year")
    ap.add_argument("--max-year", type=int, help="keep awards starting in or before this year")
    args = ap.parse_args(argv)

    rows = read_jsonl(args.preds)
    model, pv = rows[0]["model"], rows[0]["prompt_version"]
    nri = load_nri_states(args.nri)
    states_gdf = load_states_gdf(args.states)
    awards = load_awards(args.awards, min_year=0)
    files = [{"path": _rel(args.preds), "prompt_version": pv}]
    for preds, apath in args.add_source or []:
        extra = read_jsonl(Path(preds))
        if extra and extra[0]["model"] != model:
            raise SystemExit(f"{preds}: model {extra[0]['model']} differs from {model}")
        files.append({"path": _rel(Path(preds)),
                      "prompt_version": extra[0]["prompt_version"] if extra else "?"})  # fmt: skip
        rows += extra
        awards += load_awards(Path(apath), min_year=0)
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("the same award ID appears in more than one extraction file")
    by_id = {str(a["id"]): a for a in awards}
    windowed = args.min_year is not None or args.max_year is not None
    n_before = len(rows)
    if windowed:
        rows = [r for r in rows if in_window(start_year(by_id.get(str(r["id"])) or {}),
                                             args.min_year, args.max_year)]  # fmt: skip
    source_by_id = {i: source_of(by_id.get(i)) for i in ids}
    present = Counter(source_by_id[str(r["id"])] for r in rows)
    order = [k for k in ("nsf", "sbir", "noaa", "usgs") if k in present] + sorted(
        k for k in present if k not in ("nsf", "sbir", "noaa", "usgs"))  # fmt: skip
    sources = {k: present[k] for k in order}
    inputs = {"sources": sources, "files": files, "dropped_year": n_before - len(rows),
              "years": (args.min_year, args.max_year) if windowed else None}  # fmt: skip
    key_of = None if args.count_awards else project_groups(awards)
    amounts = None if args.no_dollars else {
        str(a["id"]): v for a in awards if (v := award_amount(a)) is not None
    }  # fmt: skip
    titles = {str(a["id"]): a.get("title", "") for a in awards}
    base_tag = f"{model.replace(':', '_')}_{pv}"
    tag = base_tag + output_suffix(args.min_year, args.max_year, list(sources))
    gpath = args.geocheck or PROJECT_ROOT / "data" / "processed" / f"geocheck_{base_tag}.jsonl"
    records = None
    if not args.no_geocheck and gpath.exists():
        records = read_jsonl(gpath)
    elif args.geocheck:
        raise SystemExit(f"geocheck file not found: {gpath}")
    out = analyze(rows, nri, states_gdf, key_of=key_of, geocheck_records=records,
                  amounts=amounts, titles=titles)  # fmt: skip
    if records is not None:
        out["geocheck_source"] = gpath.relative_to(PROJECT_ROOT).as_posix()
    out["inputs"] = inputs
    if args.add_source:
        nsf_rows = [r for r in rows if source_by_id[str(r["id"])] == "nsf"]
        base = analyze(nsf_rows, nri, states_gdf, key_of=key_of)
        out["source_comparison"] = source_comparison(out, base, source_by_id)

    csv_path = PROJECT_ROOT / "data" / "processed" / f"gap_state_{tag}.csv"
    long_table(out, nri).to_csv(csv_path, index=False)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md = RESULTS_DIR / f"gap_state_{tag}.md"
    md.write_text(format_report(out, nri, model, pv), encoding="utf-8")
    png = RESULTS_DIR / f"gap_state_{tag}.png"
    plot_maps(out, states_gdf, png)
    ids_path = PROJECT_ROOT / "data" / "processed" / f"gap_state_award_ids_{tag}.json"
    payload = {"unit": out["unit"], "by_state": out["stats"]["award_ids_by_state"]}
    if out["unit"] == "project":
        payload["project_award_ids"] = {
            r_id: ids for r_id, ids in out["stats"].get("project_award_ids", {}).items()
        }
    ids_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Wrote {csv_path}\nWrote {md}\nWrote {png}\nWrote {ids_path}")


if __name__ == "__main__":
    main()
