"""Summary of one extraction run: what the model said, by source, agency and program.

For a quick read on a new source (NOAA/USGS from USAspending, SBIR) before it goes into the gap
analysis. These are counts of unvalidated model output, not accuracy.

CLI:
  python -m hazard_gap.extract.summary \\
      --preds data/processed/extractions_usaspending_qwen2.5_7b_v4.jsonl \\
      --awards data/processed/usaspending_awards.jsonl
  python -m hazard_gap.extract.summary ... --spot 10     # also print 10 random positives and
                                                         # 10 negatives to read (console only)

Writes docs/results/extraction_summary_<preds stem without "extractions_">.md.

Sections: record status (ok, failed, copied from an identical input); hazard research by
source, agency and program (CFDA number for USAspending, phase for SBIR); hazards; locations.
For sources that record a place of performance (USAspending ``popStateCode``) or a company
state (SBIR ``awardeeStateCode``), it reports how often that state is among the model's
states. That is a consistency check, not validation: the study area and the place of
performance can differ.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from ..corpus import project_groups, source_of
from ..validation.sets import read_jsonl
from .run import load_awards

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
SOURCE_LABELS = {"nsf": "NSF", "sbir": "SBIR", "noaa": "NOAA", "usgs": "USGS"}


def program_of(award: dict) -> str:
    """CFDA number (USAspending), phase (SBIR), or empty."""
    if award.get("cfdaNumber"):
        return f"CFDA {award['cfdaNumber']}"
    return award.get("phase") or ""


def agency_of(award: dict) -> str:
    return award.get("agency") or SOURCE_LABELS.get(source_of(award), source_of(award))


def site_state(award: dict) -> str:
    """Place-of-performance state (USAspending) or company state (SBIR)."""
    return (award.get("popStateCode") or award.get("awardeeStateCode") or "").upper()


def us_states(ex: dict) -> set[str]:
    return {c for g in ex.get("geographic_focus") or [] for c in g.get("us_state_codes") or []}


def pct(n: int, d: int) -> str:
    return f"{n / d:.0%}" if d else "n/a"


def summarize(rows: list[dict], awards: dict[str, dict]) -> dict:
    key_of = project_groups(a for a in awards.values())
    status = Counter()
    groups: dict[str, Counter] = {"source": Counter(), "agency": Counter(), "program": Counter()}
    positives: dict[str, Counter] = {k: Counter() for k in groups}
    primary, types = Counter(), Counter()
    loc = Counter()
    state_counts = Counter()
    site = Counter()
    projects, hz_projects = set(), set()
    for r in rows:
        aid = str(r["id"])
        a = awards.get(aid, {})
        ex = r.get("extraction")
        status["records"] += 1
        status["missing award record"] += aid not in awards
        if r.get("copied_from"):
            status["copied from an identical input"] += 1
        if not ex:
            status["failed"] += 1
            continue
        status["ok"] += 1
        projects.add(key_of.get(aid, aid))
        keys = {"source": SOURCE_LABELS.get(source_of(a), source_of(a)),
                "agency": agency_of(a), "program": program_of(a) or "(none)"}  # fmt: skip
        for g, k in keys.items():
            groups[g][k] += 1
        if not ex.get("is_hazard_research"):
            continue
        hz_projects.add(key_of.get(aid, aid))
        for g, k in keys.items():
            positives[g][k] += 1
        primary[ex.get("primary_hazard") or "(none)"] += 1
        types.update(ex.get("hazard_types") or [])
        places = ex.get("geographic_focus") or []
        st = us_states(ex)
        loc["hazard research"] += 1
        loc["names a place"] += bool(places)
        loc["has a U.S. state"] += bool(st)
        loc["5+ states"] += len(st) >= 5
        state_counts.update(st)
        s = site_state(a)
        if st and s:
            site["located, with a site state"] += 1
            site["site state among the model's states"] += s in st
    return {"status": status, "groups": groups, "positives": positives, "primary": primary,
            "types": types, "loc": loc, "states": state_counts, "site": site,
            "projects": len(projects), "hz_projects": len(hz_projects)}  # fmt: skip


def format_report(s: dict, preds: Path, awards_path: Path, model: str, pv: str) -> str:
    st, loc = s["status"], s["loc"]
    ok, hz = st["ok"], loc["hazard research"]
    L = [
        f"# Extraction summary: `{preds.name}`",
        "",
        (
            f"Generated {datetime.now(UTC).date().isoformat()} by `python -m hazard_gap.extract.summary`"
            f" ({model}, prompt {pv}). Every number below comes from that run."
        ),
        "",
        (
            "> **Unvalidated model output.** These are counts of what the model said, not accuracy. "
            "Nothing from this source has been checked against human or reference labels."
        ),
        "",
        "## Records",
        "",
        f"- Extraction file: `{_rel(preds)}`; award records: `{_rel(awards_path)}`.",
        (
            f"- Records: {st['records']:,}; ok: {ok:,}; failed: {st['failed']:,}; copied from an "
            f"identical input: {st['copied from an identical input']:,}; with no award record: "
            f"{st['missing award record']:,}."
        ),
        f"- Distinct projects (identical text counts once) among ok records: {s['projects']:,}.",
        (
            f"- Hazard research: {hz:,} of {ok:,} ok records ({pct(hz, ok)}), "
            f"{s['hz_projects']:,} distinct projects."
        ),
        "",
    ]
    for g, title in (("source", "Source"), ("agency", "Agency"), ("program", "Program")):
        cnt, pos = s["groups"][g], s["positives"][g]
        if len(cnt) < 2 and g != "source":
            continue
        rows = cnt.most_common(20)
        L += [f"## Hazard research by {title.lower()}", "",
              f"| {title} | Records | Hazard research | Share |", "|---|---|---|---|"]  # fmt: skip
        L += [f"| {k} | {n:,} | {pos[k]:,} | {pct(pos[k], n)} |" for k, n in rows]
        if len(cnt) > 20:
            L.append(f"| ({len(cnt) - 20} more) | | | |")
        L.append("")
    L += ["## Hazards (hazard-research records)", "",
          "| Hazard | Primary | Any mention |", "|---|---|---|"]  # fmt: skip
    for h in sorted(set(s["primary"]) | set(s["types"]),
                    key=lambda h: (-s["primary"][h], -s["types"][h], h)):  # fmt: skip
        L.append(f"| {h} | {s['primary'][h]:,} | {s['types'][h]:,} |")
    L += [
        "",
        "## Locations (hazard-research records)",
        "",
        (
            f"- Name a place: {loc['names a place']:,} ({pct(loc['names a place'], hz)}); "
            f"get at least one U.S. state: {loc['has a U.S. state']:,} "
            f"({pct(loc['has a U.S. state'], hz)}); name 5 or more states: {loc['5+ states']:,}."
        ),
        "- Most frequent states: "
        + (", ".join(f"{c} {n}" for c, n in s["states"].most_common(15)) or "none")
        + ".",
    ]
    site = s["site"]
    if site["located, with a site state"]:
        n = site["located, with a site state"]
        k = site["site state among the model's states"]
        L += [
            (
                f"- Consistency check: of {n:,} located records with a recorded site state (place of "
                f"performance or company state), {k:,} ({pct(k, n)}) have that state among the "
                "model's states. Not validation: research can be done in one state about another."
            ),
        ]
    L.append("")
    return "\n".join(L)


def _rel(p: Path) -> str:
    p = p.resolve()
    return p.relative_to(PROJECT_ROOT).as_posix() if p.is_relative_to(PROJECT_ROOT) else p.name


def spot_check(rows: list[dict], awards: dict[str, dict], n: int, seed: int) -> str:
    """Random positives and negatives to read, as plain text (not written to the report)."""
    rng = random.Random(seed)
    ok = [r for r in rows if r.get("extraction") and not r.get("copied_from")]
    out = []
    for label, want in (("HAZARD RESEARCH", True), ("NOT HAZARD RESEARCH", False)):
        pool = [r for r in ok if bool(r["extraction"].get("is_hazard_research")) == want]
        out.append(f"=== {label}: {min(n, len(pool))} of {len(pool)} ===")
        for r in rng.sample(pool, min(n, len(pool))):
            a = awards.get(str(r["id"]), {})
            ex = r["extraction"]
            text = (a.get("title") or a.get("abstractText", ""))[:110]
            out.append(f"{r['id']} [{agency_of(a)} {program_of(a)}] {text}")
            out.append(f"    primary={ex.get('primary_hazard')} states={sorted(us_states(ex))} "
                       f"evidence: {(ex.get('hazard_evidence') or '')[:160]}")  # fmt: skip
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--awards", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="report path (default: docs/results/...)")
    ap.add_argument("--spot", type=int, default=0, help="print N random positives + negatives")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rows = read_jsonl(args.preds)
    if not rows:
        raise SystemExit(f"no records in {args.preds}")
    awards = {str(a["id"]): a for a in load_awards(args.awards, min_year=0)}
    s = summarize(rows, awards)
    report = format_report(s, args.preds, args.awards, rows[0]["model"], rows[0]["prompt_version"])
    out = args.out or RESULTS_DIR / (
        "extraction_summary_" + args.preds.stem.removeprefix("extractions_") + ".md"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    if args.spot:
        print(spot_check(rows, awards, args.spot, args.seed))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
