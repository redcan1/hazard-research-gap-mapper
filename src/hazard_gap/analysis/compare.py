"""Compare two extraction runs (e.g. prompt v3 vs v4): extraction output, gold-set agreement,
and the state-level gap analysis.

Both runs are counted by project (awards sharing an abstract count once), as in the main gap
analysis. Every number in the report comes from this run.

CLI:  python -m hazard_gap.analysis.compare \
          --base data/processed/extractions_qwen2.5_7b_v3.jsonl \
          --new data/processed/extractions_qwen2.5_7b_v4.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ..corpus import project_groups
from ..extract.run import load_awards
from ..validation.sets import GOLD_DIR, read_jsonl
from .coverage import award_states, collapse_to_projects
from .nri import NRI_STATES_CSV, load_nri_states
from .run import RESULTS_DIR, STATES_SHP, analyze, load_states_gdf

REFERENCE_ANNOTATOR = "claude-opus-5-5"


def tag_of(rows: list[dict]) -> tuple[str, str, str]:
    model, pv = rows[0]["model"], rows[0]["prompt_version"]
    return model, pv, f"{model.replace(':', '_')}_{pv}"


def extraction_summary(proj_rows: list[dict]) -> dict:
    ok = [r for r in proj_rows if r.get("extraction")]
    hz = [r for r in ok if r["extraction"].get("is_hazard_research")]
    located = [r for r in hz if award_states(r["extraction"])]
    n_states = [len(award_states(r["extraction"])) for r in located]
    return {
        "projects": len(proj_rows),
        "failed": len(proj_rows) - len(ok),
        "hazard_research": len(hz),
        "located": len(located),
        "located_5plus_states": sum(n >= 5 for n in n_states),
        "mean_states_per_located": (sum(n_states) / len(n_states)) if n_states else 0.0,
        "primary": Counter(r["extraction"].get("primary_hazard") or "none" for r in hz),
        "sectors": Counter(
            s for r in hz for s in r["extraction"].get("infrastructure_sectors") or []
        ),
        "research_types": Counter(
            t for r in hz for t in r["extraction"].get("research_types") or []
        ),
    }


def paired(base: list[dict], new: list[dict]) -> dict:
    """Project-level agreement between the two runs, on projects both extracted."""
    b = {str(r["id"]): r["extraction"] for r in base if r.get("extraction")}
    n = {str(r["id"]): r["extraction"] for r in new if r.get("extraction")}
    common = sorted(set(b) & set(n))
    flips = Counter(
        (bool(b[i].get("is_hazard_research")), bool(n[i].get("is_hazard_research"))) for i in common
    )
    both = [i for i in common if b[i].get("is_hazard_research") and n[i].get("is_hazard_research")]
    both_loc = [i for i in both if award_states(b[i]) or award_states(n[i])]
    same_states = sum(award_states(b[i]) == award_states(n[i]) for i in both_loc)
    return {"common": len(common), "flips": flips, "both_hazard": len(both),
            "both_hazard_located_either": len(both_loc), "same_states": same_states}  # fmt: skip


def gold_metrics(tag: str) -> dict | None:
    p = GOLD_DIR / f"gold_report_{tag}_vs_{REFERENCE_ANNOTATOR}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    st = d["us_state_codes_hazard"]["micro"]
    return {
        "is_hazard_acc": d["is_hazard_research"]["accuracy"],
        "is_hazard_p": d["is_hazard_research"]["precision"],
        "is_hazard_r": d["is_hazard_research"]["recall"],
        "primary_acc": d["primary_hazard"]["accuracy"],
        "states_p": st["precision"],
        "states_r": st["recall"],
        "states_f1": st["f1"],
    }


def _flags(out: dict) -> set[str]:
    t = out["results"]["all"]["table"]
    return set(t.index[t["flag_gap"]])


def _clusters(out: dict, q: str) -> set[str]:
    loc = out["results"]["all"]["moran"]["local"]
    return set(loc.index[loc["cluster"] == q])


def _pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.0%}"


def format_report(base: dict, new: dict) -> str:
    bs, ns = base["summary"], new["summary"]
    bo, no = base["gap"], new["gap"]
    bt, nt = bo["results"]["all"]["table"], no["results"]["all"]["table"]
    rho = float(bt["gap"].rank().corr(nt["gap"].rank()))
    bf, nf = _flags(bo), _flags(no)
    pr = new["paired"]
    L = [
        f"# Comparison: {base['label']} vs {new['label']}",
        "",
        (
            f"Generated {datetime.now(UTC).date().isoformat()} by `python -m hazard_gap.analysis.compare`. "
            "Counted by project (awards sharing an abstract count once). The extractions are not "
            "human-validated; the gold rows are agreement with LLM-written reference labels."
        ),
        "",
        "## Extraction output",
        "",
        f"| | {base['label']} | {new['label']} |",
        "|---|---|---|",
        f"| Projects | {bs['projects']:,} | {ns['projects']:,} |",
        f"| Failed extractions | {bs['failed']:,} | {ns['failed']:,} |",
        f"| Hazard research | {bs['hazard_research']:,} | {ns['hazard_research']:,} |",
        f"| ... located in a U.S. state (50 + DC) | {bs['located']:,} | {ns['located']:,} |",
        f"| ... naming 5+ states | {bs['located_5plus_states']:,} | {ns['located_5plus_states']:,} |",
        (
            f"| Mean states per located project | {bs['mean_states_per_located']:.2f} | "
            f"{ns['mean_states_per_located']:.2f} |"
        ),
        (
            f"| `military` sector tags (hazard projects) | {bs['sectors'].get('military', 0):,} | "
            f"{ns['sectors'].get('military', 0):,} |"
        ),
        "",
        "Primary hazard (hazard-research projects):",
        "",
        f"| Hazard | {base['label']} | {new['label']} |",
        "|---|---|---|",
    ]
    for h in sorted(
        set(bs["primary"]) | set(ns["primary"]), key=lambda h: -ns["primary"].get(h, 0)
    ):
        L.append(f"| {h} | {bs['primary'].get(h, 0):,} | {ns['primary'].get(h, 0):,} |")
    f = pr["flips"]
    L += [
        "",
        (
            f"Same projects, both runs ({pr['common']:,} with successful extractions in both): "
            f"hazard research in both {f[(True, True)]:,}; only {base['label']} {f[(True, False)]:,}; "
            f"only {new['label']} {f[(False, True)]:,}; neither {f[(False, False)]:,}. Of the "
            f"{pr['both_hazard_located_either']:,} projects that both call hazard research and at "
            f"least one locates, {pr['same_states']:,} "
            f"({pr['same_states'] / max(pr['both_hazard_located_either'], 1):.0%}) get the same states."
        ),
    ]
    bg, ng = base["gold"], new["gold"]
    if bg and ng:
        L += [
            "",
            f"## Gold-set agreement with {REFERENCE_ANNOTATOR} labels (100 awards)",
            "",
            f"| Metric | {base['label']} | {new['label']} |",
            "|---|---|---|",
            f"| Is hazard research: accuracy | {_pct(bg['is_hazard_acc'])} | {_pct(ng['is_hazard_acc'])} |",
            (
                f"| Is hazard research: precision / recall | {_pct(bg['is_hazard_p'])} / "
                f"{_pct(bg['is_hazard_r'])} | {_pct(ng['is_hazard_p'])} / {_pct(ng['is_hazard_r'])} |"
            ),
            f"| Primary hazard (reference-positive) | {_pct(bg['primary_acc'])} | {_pct(ng['primary_acc'])} |",
            (
                f"| U.S. states, reference-positive: P / R / F1 | {_pct(bg['states_p'])} / "
                f"{_pct(bg['states_r'])} / {_pct(bg['states_f1'])} | {_pct(ng['states_p'])} / "
                f"{_pct(ng['states_r'])} / {_pct(ng['states_f1'])} |"
            ),
        ]
    bm, nm = bo["results"]["all"]["moran"], no["results"]["all"]["moran"]
    L += [
        "",
        "## Gap analysis (all hazards)",
        "",
        f"| | {base['label']} | {new['label']} |",
        "|---|---|---|",
        f"| Located projects counted | {bo['stats']['counted']:,} | {no['stats']['counted']:,} |",
        f"| State attributions | {int(bt['observed'].sum()):,} | {int(nt['observed'].sum()):,} |",
        f"| Flagged gap states | {', '.join(sorted(bf)) or 'none'} | {', '.join(sorted(nf)) or 'none'} |",
        f"| Moran's I (p) | {bm['I']:.3f} ({bm['p_sim']:.3f}) | {nm['I']:.3f} ({nm['p_sim']:.3f}) |",
        (
            f"| LISA low-low | {', '.join(sorted(_clusters(bo, 'LL'))) or 'none'} | "
            f"{', '.join(sorted(_clusters(no, 'LL'))) or 'none'} |"
        ),
        (
            f"| LISA high-high | {', '.join(sorted(_clusters(bo, 'HH'))) or 'none'} | "
            f"{', '.join(sorted(_clusters(no, 'HH'))) or 'none'} |"
        ),
        "",
        (
            f"Spearman rank correlation of state gap scores between the runs: {rho:.3f}. "
            f"Flagged in both: {', '.join(sorted(bf & nf)) or 'none'}; only {base['label']}: "
            f"{', '.join(sorted(bf - nf)) or 'none'}; only {new['label']}: "
            f"{', '.join(sorted(nf - bf)) or 'none'}."
        ),
        "",
        "Largest changes in state gap score (new minus base):",
        "",
        "| State | Base projects | New projects | Base gap | New gap | Change |",
        "|---|---|---|---|---|---|",
    ]
    d = (nt["gap"] - bt["gap"]).sort_values(key=abs, ascending=False).head(10)
    for code, delta in d.items():
        L.append(
            f"| {code} | {int(bt.loc[code, 'observed'])} | {int(nt.loc[code, 'observed'])} | "
            f"{bt.loc[code, 'gap']:+.2f} | {nt.loc[code, 'gap']:+.2f} | {delta:+.2f} |"
        )
    return "\n".join(L) + "\n"


def run_side(path: Path, key_of: dict, nri, states_gdf) -> dict:
    rows = read_jsonl(path)
    model, pv, tag = tag_of(rows)
    proj, _ = collapse_to_projects(rows, key_of)
    gap = analyze(rows, nri, states_gdf, key_of=key_of)
    return {"label": f"{model} {pv}", "tag": tag, "rows": proj, "summary": extraction_summary(proj),
            "gold": gold_metrics(tag), "gap": gap}  # fmt: skip


def compare(base_path: Path, new_path: Path) -> tuple[str, Path]:
    key_of = project_groups(load_awards(min_year=0))
    nri = load_nri_states(NRI_STATES_CSV)
    states_gdf = load_states_gdf(STATES_SHP)
    base = run_side(base_path, key_of, nri, states_gdf)
    new = run_side(new_path, key_of, nri, states_gdf)
    new["paired"] = paired(base["rows"], new["rows"])
    report = format_report(base, new)
    out = RESULTS_DIR / f"compare_{base['tag']}_vs_{new['tag']}.md"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    return report, out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    args = ap.parse_args(argv)
    _, out = compare(args.base, args.new)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
