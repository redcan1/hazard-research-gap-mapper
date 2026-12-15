"""State-level research gap analysis.

CLI:  python -m hazard_gap.analysis.run [--preds data/processed/extractions_qwen2.5_7b_v3.jsonl]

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

from ..validation.sets import read_jsonl
from .coverage import state_coverage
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


def analyze(rows: list[dict], nri: pd.DataFrame, states_gdf) -> dict:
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
    return {"counts": counts, "stats": stats, "results": results, "sensitivity": sens,
            "fractional": frac}  # fmt: skip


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
    L = [
        f"# State-level research gap analysis ({model}, prompt {pv})",
        "",
        (
            f"Generated {datetime.now(UTC).date().isoformat()} by `python -m hazard_gap.analysis.run`. "
            "Every number below comes from that run."
        ),
        "",
        (
            "> **Unvalidated.** Coverage counts come from model extractions that have not yet been "
            "checked against the hand-labeled gold set. Treat these results as provisional until "
            "validation accuracy is reported."
        ),
        "",
        "## Inputs",
        "",
        (
            f"- Successful extractions (NSF awards, start year 2015+): {s['awards'] - s['failed']:,} "
            "(failed extractions are not counted)."
        ),
        f"- Flagged as hazard research by the model: {s['hazard_research']:,}.",
        (
            f"- Of those, located in at least one of the 50 states or DC: {s['located_us_state']:,} "
            f"({s['located_us_state'] / s['hazard_research']:.0%}); with at least one hazard that maps "
            f"to the NRI: {s['counted']:,}. Only these enter the comparison."
        ),
        f"- State-award attributions (an award naming 2 states counts twice): {int(a['observed'].sum()):,}.",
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
            "For each state, expected awards = total awards x the state's share of national EAL. "
            "Gap score = ln((observed + 1) / (expected + 1)). Negative means less research than the "
            "state's share of loss implies. A state is flagged as a gap when its EAL is in the top "
            "third of states, it is expected to have at least 3 awards, and observed awards are under "
            "half of expected. Spatial clustering of the "
            "gap score uses the contiguous 48 states + DC (queen contiguity, row-standardized, 999 "
            "permutations); Alaska and Hawaii are excluded from spatial statistics only."
        ),
        "",
        "## All hazards: largest gaps",
        "",
        "| State | EAL | EAL share | Awards | Expected | Gap score | Flagged |",
        "|---|---|---|---|---|---|---|",
    ]
    for code, r in a.sort_values("gap").head(15).iterrows():
        L.append(
            f"| {nri.loc[code, 'state']} | {_money(r['eal'])} | {r['eal_share']:.1%} | "
            f"{int(r['observed'])} | {r['expected']:.1f} | {r['gap']:+.2f} | {'yes' if r['flag_gap'] else ''} |"
        )
    L += ["", "## All hazards: most over-represented", "",
          "| State | EAL share | Awards | Expected | Gap score |", "|---|---|---|---|---|"]  # fmt: skip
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
            "Same award counts, compared against EAL_VALT (all 18 NRI hazards). "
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
            f"{s.get('counted_5plus_states', 0)} located awards name 5 or more states (often a "
            'broad region such as "western US" expanded into states) and supply '
            f"{s.get('attributions_5plus_states', 0):,} of the {int(a['observed'].sum()):,} "
            "state attributions. Here each award adds 1/k to each of its k states instead of 1. "
            f"Spearman rank correlation of state gap scores with the main analysis: "
            f"{fr['rank_corr']:.3f}. Moran's I = {fm['I']:.3f} (p = {fm['p_sim']:.3f}). "
            f"LISA low-low: {fll}; high-high: {fhh}. Flagged gap states: "
            f"{', '.join(fflag[fflag].index) or 'none'}."
        ),
    ]

    L += ["", "## By hazard", "",
          ("Counts are awards whose hazard list includes that hazard. The model never assigned "
          "`winter_storm` to a hazard-research award, so that row is empty."), "",
          "| Hazard | Located awards | Flagged gap states (high EAL, < 50% of expected) |",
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
          (f"Hazards with fewer than {MIN_AWARDS_FOR_MORAN} located awards are skipped. "
          "p = 0.001 is the smallest value 999 permutations can give."), "",
          "| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for hz, e in R.items():
        m = e["moran"]
        if m is None:
            L.append(f"| {hz} | | skipped ({e['total_awards']} awards) | | | | |")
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
            "- Award counts are not funding or effort, and NSF is not all hazard research (no "
            "NOAA, USGS, DOE, DoD, or private work)."
        ),
        (
            "- Most hazard-research awards name no place, so they are not counted anywhere. A state "
            "with few located awards may still benefit from national-scope research."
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
            "- The model's state tags are the weakest field. On the 100-award gold set, agreement "
            "with LLM-written reference labels on U.S. state codes was low (see "
            "`data/gold/gold_report_*_vs_*.md`): the model misses some named places and expands "
            "broad regions into many states. The fractional-counting check above limits the "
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
    fig.text(0.01, 0.01, "Unvalidated model extractions (NSF awards 2015+). FEMA NRI v1.20. "
             "Contiguous US shown; AK/HI in report tables.", fontsize=8)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--preds", type=Path, default=DEFAULT_PREDS)
    ap.add_argument("--nri", type=Path, default=NRI_STATES_CSV)
    ap.add_argument("--states", type=Path, default=STATES_SHP)
    args = ap.parse_args(argv)

    rows = read_jsonl(args.preds)
    model, pv = rows[0]["model"], rows[0]["prompt_version"]
    nri = load_nri_states(args.nri)
    states_gdf = load_states_gdf(args.states)
    out = analyze(rows, nri, states_gdf)

    tag = f"{model.replace(':', '_')}_{pv}"
    csv_path = PROJECT_ROOT / "data" / "processed" / f"gap_state_{tag}.csv"
    long_table(out, nri).to_csv(csv_path, index=False)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md = RESULTS_DIR / f"gap_state_{tag}.md"
    md.write_text(format_report(out, nri, model, pv), encoding="utf-8")
    png = RESULTS_DIR / f"gap_state_{tag}.png"
    plot_maps(out, states_gdf, png)
    ids_path = PROJECT_ROOT / "data" / "processed" / f"gap_state_award_ids_{tag}.json"
    ids_path.write_text(json.dumps(out["stats"]["award_ids_by_state"]), encoding="utf-8")
    print(f"Wrote {csv_path}\nWrote {md}\nWrote {png}\nWrote {ids_path}")


if __name__ == "__main__":
    main()
