"""Post-extraction runbook: everything to run once a full extraction run has finished.

    python -m hazard_gap.finish                       # v4 vs v3, the defaults
    python -m hazard_gap.finish --new-pv v5 --base-pv v4

Steps (each writes its own outputs; see the module named in brackets):
  1. Check the run is complete: every 2015+ award has a record with this model and prompt
     version. Stops here unless --allow-partial.
  2. Score agreement with the Claude-written labels on the gold and dev sets
     [validation.score]. Gold is held out; dev was used for prompt tuning.
  3. Geocode the extracted places and cross-check the state tags [agent.geocheck]. This calls
     Nominatim at one request per second for any place not already cached (can take a while).
  4. State-level gap analysis, including the geocoder sensitivity check [analysis.run].
  5. Compare with the baseline run [analysis.compare].
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from .extract.run import load_awards, slug
from .validation.sets import labels_path, read_jsonl

log = logging.getLogger("hazard_gap.finish")
ROOT = Path(__file__).resolve().parents[2]
ANNOTATOR = "claude-opus-5-5"


def preds_path(model: str, pv: str) -> Path:
    return ROOT / "data" / "processed" / f"extractions_{slug(model)}_{pv}.jsonl"


def completeness(path: Path, model: str, pv: str) -> dict:
    expected = {str(a["id"]) for a in load_awards()}
    rows = read_jsonl(path) if path.exists() else []
    good = {str(r["id"]) for r in rows if r.get("model") == model and r.get("prompt_version") == pv}
    return {
        "expected": len(expected),
        "present": len(good & expected),
        "missing": len(expected - good),
        "failed": sum(1 for r in rows if str(r["id"]) in expected and not r.get("extraction")),
        "rows": len(rows),
    }


def step(name: str, fn, *args) -> None:
    log.info("== %s", name)
    t = time.time()
    fn(*args)
    log.info("   done in %.0f s", time.time() - t)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--new-pv", default="v4")
    ap.add_argument("--base-pv", default="v3")
    ap.add_argument("--allow-partial", action="store_true", help="run even if awards are missing")
    ap.add_argument("--skip-geocheck", action="store_true", help="skip step 3 (network)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    new = preds_path(args.model, args.new_pv)
    base = preds_path(args.model, args.base_pv)

    c = completeness(new, args.model, args.new_pv)
    log.info("== 1. completeness of %s: %s", new.name, c)
    if c["missing"] and not args.allow_partial:
        sys.exit(f"{c['missing']} awards have no {args.new_pv} record yet; rerun the extraction "
                 "(python -m hazard_gap.extract.run) or pass --allow-partial.")  # fmt: skip

    from .validation import score

    for set_name in ("gold", "dev"):
        if labels_path(set_name, annotator=ANNOTATOR).exists():
            step(f"2. agreement on {set_name} set", score.main,
                 ["--set", set_name, "--annotator", ANNOTATOR, "--preds", str(new)])  # fmt: skip

    if not args.skip_geocheck:
        from .agent import geocheck

        step("3. geocoding cross-check (network)", geocheck.main, ["--preds", str(new)])

    from .analysis import run as gap_run

    step("4. gap analysis", gap_run.main, ["--preds", str(new)])

    if base.exists():
        from .analysis import compare

        step(
            f"5. compare with {args.base_pv}",
            compare.main,
            ["--base", str(base), "--new", str(new)],
        )
    else:
        log.info("== 5. no baseline file %s; skipping comparison", base)
    log.info("Finished. Reports are in docs/results/ and data/gold/.")


if __name__ == "__main__":
    main()
