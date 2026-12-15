"""Score model extractions against human labels.

CLI:
  python -m hazard_gap.validation.score                 # gold set vs. qwen2.5:7b prompt v3
  python -m hazard_gap.validation.score --set dev

Writes a Markdown report next to the labels (data/gold/<set>_report_<model>_<prompt>.md).
Failed extractions are scored as an empty prediction (not hazard research, no fields), so they
count against the model rather than being dropped.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path

from .sets import GOLD_DIR, HumanLabel, labels_path, load_labels, read_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PREDS = PROJECT_ROOT / "data" / "processed" / "extractions_qwen2.5_7b_v3.jsonl"

EMPTY_PRED = {
    "is_hazard_research": False,
    "primary_hazard": None,
    "hazard_types": [],
    "infrastructure_sectors": [],
    "research_types": [],
    "geographic_focus": [],
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else math.nan
    r = tp / (tp + fn) if tp + fn else math.nan
    f = 2 * p * r / (p + r) if tp and (p + r) else (0.0 if (tp + fp + fn) else math.nan)
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def binary(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs of (human, model)."""
    tp = sum(h and m for h, m in pairs)
    fp = sum(m and not h for h, m in pairs)
    fn = sum(h and not m for h, m in pairs)
    correct = sum(h == m for h, m in pairs)
    return {"n": len(pairs), "accuracy": correct / len(pairs) if pairs else math.nan,
            "accuracy_ci": wilson(correct, len(pairs)), **prf(tp, fp, fn)}  # fmt: skip


def multilabel(pairs: list[tuple[set, set]], classes: Iterable[str] | None = None) -> dict:
    """Micro P/R/F1, exact-set-match rate, and per-class P/R/F1."""
    tp = sum(len(h & m) for h, m in pairs)
    fp = sum(len(m - h) for h, m in pairs)
    fn = sum(len(h - m) for h, m in pairs)
    exact = sum(h == m for h, m in pairs)
    seen = set(classes or ()) | {c for h, m in pairs for c in h | m}
    per_class = {
        c: prf(
            sum(c in h and c in m for h, m in pairs),
            sum(c in m and c not in h for h, m in pairs),
            sum(c in h and c not in m for h, m in pairs),
        )
        for c in sorted(seen)
    }
    return {"n": len(pairs), "micro": prf(tp, fp, fn), "exact_match": exact / len(pairs) if pairs else math.nan,
            "exact_match_ci": wilson(exact, len(pairs)), "per_class": per_class}  # fmt: skip


def pred_states(pred: dict) -> set[str]:
    return {
        c.upper() for g in pred.get("geographic_focus", []) for c in g.get("us_state_codes", [])
    }


def score(labels: dict[str, HumanLabel], preds: dict[str, dict | None]) -> dict:
    ids = sorted(labels)
    P = {i: (preds.get(i) or EMPTY_PRED) for i in ids}
    L = labels
    missing = [i for i in ids if not preds.get(i)]
    hz = [i for i in ids if L[i].is_hazard_research]  # human-positive items

    primary_correct = sum(P[i]["primary_hazard"] == L[i].primary_hazard for i in hz)
    return {
        "n_labeled": len(ids),
        "n_failed_extractions": len(missing),
        "failed_ids": missing,
        "n_unsure": sum(L[i].unsure for i in ids),
        "n_human_hazard": len(hz),
        "is_hazard_research": binary(
            [(L[i].is_hazard_research, P[i]["is_hazard_research"]) for i in ids]
        ),
        "primary_hazard": {
            "n": len(hz),
            "accuracy": primary_correct / len(hz) if hz else math.nan,
            "accuracy_ci": wilson(primary_correct, len(hz)),
            "note": "on items the human labeled as hazard research",
        },
        "hazard_types": multilabel(
            [(set(L[i].hazard_types), set(P[i]["hazard_types"])) for i in ids]
        ),
        "infrastructure_sectors": multilabel(
            [(set(L[i].infrastructure_sectors), set(P[i]["infrastructure_sectors"])) for i in ids]
        ),
        "research_types": multilabel(
            [(set(L[i].research_types), set(P[i]["research_types"])) for i in ids]
        ),
        "us_state_codes": multilabel([(set(L[i].us_state_codes), pred_states(P[i])) for i in ids]),
        # Sectors and research types on reference-positive items only: the gap analysis ignores
        # non-hazard awards, and the reference leaves these fields empty on them.
        "infrastructure_sectors_hazard": multilabel(
            [(set(L[i].infrastructure_sectors), set(P[i]["infrastructure_sectors"])) for i in hz]
        ),
        "research_types_hazard": multilabel(
            [(set(L[i].research_types), set(P[i]["research_types"])) for i in hz]
        ),
        # Location on reference-positive items only: the population the gap map uses, and
        # robust to a labeler who skipped location on non-hazard items.
        "us_state_codes_hazard": multilabel(
            [(set(L[i].us_state_codes), pred_states(P[i])) for i in hz]
        ),
        "has_us_location_hazard": binary(
            [(bool(L[i].us_state_codes), bool(pred_states(P[i]))) for i in hz]
        ),
        "has_us_location": binary(
            [(bool(L[i].us_state_codes), bool(pred_states(P[i]))) for i in ids]
        ),
    }


def _pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.0%}"


def _ci(ci: tuple[float, float]) -> str:
    return f"{_pct(ci[0])}–{_pct(ci[1])}"


def format_report(s: dict, title: str) -> str:
    lines = [f"# {title}", ""]
    lines.append(
        f"{s['n_labeled']} labeled awards ({s['n_human_hazard']} hazard research per reference label; "
        f"{s['n_unsure']} marked unsure). {s['n_failed_extractions']} failed extractions, "
        "scored as empty predictions."
    )
    b = s["is_hazard_research"]
    p = s["primary_hazard"]
    lines += [
        "",
        "| Field | Metric | Value | 95% CI |",
        "|---|---|---|---|",
        f"| Is hazard research | accuracy | {_pct(b['accuracy'])} | {_ci(b['accuracy_ci'])} |",
        f"| Is hazard research | precision / recall | {_pct(b['precision'])} / {_pct(b['recall'])} | |",
        f"| Primary hazard | accuracy (reference-positive items, n={p['n']}) | {_pct(p['accuracy'])} | {_ci(p['accuracy_ci'])} |",
    ]  # fmt: skip
    for key, name in [
        ("hazard_types", "Hazard types"),
        ("infrastructure_sectors", "Sectors"),
        ("research_types", "Research types"),
        ("us_state_codes", "U.S. states"),
    ]:
        m = s[key]
        lines.append(
            f"| {name} | micro P / R / F1 | {_pct(m['micro']['precision'])} / "
            f"{_pct(m['micro']['recall'])} / {_pct(m['micro']['f1'])} | |"
        )
        lines.append(
            f"| {name} | exact set match | {_pct(m['exact_match'])} | {_ci(m['exact_match_ci'])} |"
        )
    loc = s["has_us_location"]
    lines.append(
        f"| Has a U.S. location | accuracy | {_pct(loc['accuracy'])} | {_ci(loc['accuracy_ci'])} |"
    )
    for key, name in [
        ("infrastructure_sectors_hazard", "Sectors"),
        ("research_types_hazard", "Research types"),
    ]:
        if key not in s:  # reports saved before these rows existed
            continue
        m = s[key]
        lines.append(
            f"| {name}, reference-positive items (n={m['n']}) | micro P / R / F1 | "
            f"{_pct(m['micro']['precision'])} / {_pct(m['micro']['recall'])} / "
            f"{_pct(m['micro']['f1'])} | |"
        )
    m, loc = s["us_state_codes_hazard"], s["has_us_location_hazard"]
    lines += [
        f"| U.S. states, reference-positive items (n={m['n']}) | micro P / R / F1 | {_pct(m['micro']['precision'])} / {_pct(m['micro']['recall'])} / {_pct(m['micro']['f1'])} | |",
        f"| U.S. states, reference-positive items | exact set match | {_pct(m['exact_match'])} | {_ci(m['exact_match_ci'])} |",
        f"| Has a U.S. location, reference-positive items | accuracy | {_pct(loc['accuracy'])} | {_ci(loc['accuracy_ci'])} |",
    ]  # fmt: skip

    for key, name in [
        ("infrastructure_sectors", "Sector"),
        ("hazard_types", "Hazard type"),
        ("research_types", "Research type"),
    ]:
        lines += ["", f"## Per-class: {name}", "", "| Class | Precision | Recall | TP | FP | FN |", "|---|---|---|---|---|---|"]  # fmt: skip
        for c, v in s[key]["per_class"].items():
            lines.append(f"| {c} | {_pct(v['precision'])} | {_pct(v['recall'])} | {v['tp']} | {v['fp']} | {v['fn']} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def load_preds(path: Path) -> tuple[dict[str, dict | None], str, str]:
    rows = read_jsonl(path)
    preds = {r["id"]: r.get("extraction") for r in rows}
    model = rows[0]["model"] if rows else "?"
    pv = rows[0]["prompt_version"] if rows else "?"
    return preds, model, pv


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--set", default="gold", choices=["gold", "dev"])
    ap.add_argument("--preds", type=Path, default=DEFAULT_PREDS)
    ap.add_argument(
        "--annotator",
        default="human",
        help="whose labels to score against: human (default) or a model name, e.g. claude-opus-5-5",
    )
    args = ap.parse_args(argv)

    lpath = labels_path(args.set, annotator=args.annotator)
    labels = load_labels(lpath)
    if not labels:
        raise SystemExit(f"No labels yet in {lpath}")
    if {lb.annotator for lb in labels.values()} != {args.annotator}:
        raise SystemExit(f"{lpath} has labels from a different annotator than {args.annotator!r}")
    preds, model, pv = load_preds(args.preds)
    s = score(labels, preds)
    tag = f"{model.replace(':', '_')}_{pv}"
    if args.annotator == "human":
        title = f"Extraction accuracy: {args.set} set, {model}, prompt {pv}"
        report = format_report(s, title)
        out = GOLD_DIR / f"{args.set}_report_{tag}.md"
    else:
        title = f"Agreement with {args.annotator} labels: {args.set} set, {model}, prompt {pv}"
        caveat = (
            f"> **Not human validation.** The reference labels were written by {args.annotator}, "
            "an LLM, from the title and abstract under the same labeling guide, without seeing "
            f"{model}'s output. These numbers measure agreement between two models. Errors the "
            "two models share are invisible here, so treat agreement as an upper bound on accuracy "
            "until a human-labeled sample checks the reference labels."
        )
        negatives = [lb for lb in labels.values() if not lb.is_hazard_research]
        if negatives and not any(
            lb.infrastructure_sectors or lb.research_types or lb.us_state_codes for lb in negatives
        ):
            caveat += (
                "\n>\n> The reference leaves sectors, research types and location empty on items it "
                "marks as not hazard research, so any model tags on those items count as false "
                "positives. The rows limited to reference-positive items avoid this."
            )
        report = format_report(s, title).replace("\n\n", f"\n\n{caveat}\n\n", 1)
        out = GOLD_DIR / f"{args.set}_report_{tag}_vs_{args.annotator}.md"
    out.write_text(report, encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    print(report)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
