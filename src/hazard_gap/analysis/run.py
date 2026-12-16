"""State-level research gap analysis.

CLI:  python -m hazard_gap.analysis.run [--preds data/processed/extractions_qwen2.5_7b_v3.jsonl]
      [--count-awards]

Counting unit: by default awards that share an identical abstract (one NSF award per institution
in a collaborative project) count once, as one project; ``--count-awards`` counts every award.
Per-award counting is also reported as a sensitivity check.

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
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ..corpus import project_groups
from ..extract.run import AWARDS_PATH, load_awards
from ..validation.sets import read_jsonl
from .coverage import award_states, collapse_to_projects, state_coverage
from .gap import NONCONTIGUOUS, flag_gaps, gap_table, morans, queen_weights
from .nri import HAZARD_TO_NRI, NRI_STATES_CSV, load_nri_states

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PREDS = PROJECT_ROOT / "data" / "processed" / "extractions_qwen2.5_7b_v3.jsonl"
STATES_SHP = (
    PROJECT_ROOT / "data" / "raw" / "census" / "cb_2023_us_state_20m" / "cb_2023_us_state_20m.shp"
)
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
MIN_AWARDS_FOR_MORAN = 30  # skip spatial stats for hazards with too few located awards


def load_states_gdf(path: Path = STATES_SHP):
    import geopandas as gpd

    gdf = gpd.read_file(path)
    return gdf.set_index("STUSPS").sort_index()


def analyze(
    rows: list[dict],
    nri: pd.DataFrame,
    states_gdf,
    key_of: dict[str, str] | None = None,
    geocheck_records: list[dict] | None = None,
) -> dict:
    """Main analysis counts projects (awards sharing an abstract count once) when ``key_of``
    maps award IDs to project keys; per-award counting is then kept as a sensitivity check.
    ``geocheck_records`` (output of ``agent.geocheck``) adds a sensitivity check that uses the
    geocoder-corrected states."""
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

    per_award = None
    if award_counts is not None:
        t = gap_table(award_counts["n_all"], nri["eal_all"])
        per_award = {"table": t, "moran": morans(t["gap"], w)}
        per_award["rank_corr"] = float(base.rank().corr(t["gap"].rank()))
    return {"counts": counts, "stats": stats, "results": results, "sensitivity": sens,
            "fractional": frac, "per_award": per_award, "project_stats": project_stats,
            "geocheck": geo,
            "unit": "project" if key_of is not None else "award"}  # fmt: skip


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
    if ps:
        L.append(
            f"- NSF awards (start year 2015+) with extraction records: {ps['awards']:,}. NSF gives "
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
        "## Caveats",
        "",
        (
            f"- {U.capitalize()} counts are not funding or effort, and NSF is not all hazard research (no "
            "NOAA, USGS, DOE, DoD, or private work)."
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
    fig.text(0.01, 0.01, f"Model extractions, not human-validated (NSF awards 2015+, counted as {unit}). "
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
    ap.add_argument("--count-awards", action="store_true",
                    help="count every award instead of distinct projects (old behavior)")  # fmt: skip
    args = ap.parse_args(argv)

    rows = read_jsonl(args.preds)
    model, pv = rows[0]["model"], rows[0]["prompt_version"]
    nri = load_nri_states(args.nri)
    states_gdf = load_states_gdf(args.states)
    key_of = None if args.count_awards else project_groups(load_awards(args.awards, min_year=0))
    tag = f"{model.replace(':', '_')}_{pv}"
    gpath = args.geocheck or PROJECT_ROOT / "data" / "processed" / f"geocheck_{tag}.jsonl"
    records = None
    if not args.no_geocheck and gpath.exists():
        records = read_jsonl(gpath)
    elif args.geocheck:
        raise SystemExit(f"geocheck file not found: {gpath}")
    out = analyze(rows, nri, states_gdf, key_of=key_of, geocheck_records=records)
    if records is not None:
        out["geocheck_source"] = gpath.relative_to(PROJECT_ROOT).as_posix()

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
