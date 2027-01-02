"""Runbook for a non-NSF source (default: NOAA/USGS from USAspending) after its extraction.

    python -m hazard_gap.finish_source                     # NOAA/USGS, 2022-2025
    python -m hazard_gap.finish_source --wait-pid 8404     # first wait for a running extraction
    python -m hazard_gap.finish_source --skip-agent        # no location agent (about 3 h)

Every step resumes from its cache or is cheap to repeat, so after an interruption the same
command picks up where it stopped.

Steps (each writes its own outputs; see the module named in brackets):
  0. With --wait-pid, wait for that process (the running extraction) to exit.
  1. Extraction [extract.run]: finishes any award without a current record, including awards
     whose text changed since they were extracted. Stops if any award still has no record.
  2. Summary of the extraction [extract.summary].
  3. RAG index rebuilt over NSF + SBIR + this source, with extraction metadata [rag.store]
     (about 15 min on CPU; the Ask tab is unavailable meanwhile).
  4. Location agent over the source's hazard-research projects [agent.locate] (GPU + Nominatim).
  5. Gap analysis over the year window, NSF alone vs NSF + this source [analysis.run]: once
     with first-pass states (v4) and, if step 4 ran, once with agent states (v4a1) on both sides.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from .extract.run import load_awards, slug
from .validation.sets import read_jsonl

log = logging.getLogger("hazard_gap.finish_source")
ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
AGENT_SUFFIX = "a1"


def wait_for_pid(pid: int, poll: float = 30.0) -> None:
    """Block until process ``pid`` exits (never signals it)."""
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not h:
            log.info("   process %d not running", pid)
            return
        try:
            k32.WaitForSingleObject(h, 0xFFFFFFFF)  # INFINITE
        finally:
            k32.CloseHandle(h)
        return
    while Path(f"/proc/{pid}").exists():
        time.sleep(poll)


def extraction_gaps(preds: Path, awards: list[dict], model: str, pv: str) -> dict:
    from .extract.run import input_hash

    rows = {str(r["id"]): r for r in read_jsonl(preds)} if preds.exists() else {}
    current = {
        str(a["id"]) for a in awards
        if (r := rows.get(str(a["id"]))) and r.get("model") == model
        and r.get("prompt_version") == pv and r.get("input_hash") == input_hash(a)
    }  # fmt: skip
    return {"awards": len(awards), "current": len(current), "missing": len(awards) - len(current),
            "failed": sum(1 for i in current if not rows[i].get("extraction"))}  # fmt: skip


def step(name: str, fn, *args) -> None:
    log.info("== %s", name)
    t = time.time()
    fn(*args)
    log.info("   done in %.0f s", time.time() - t)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--awards", type=Path, default=PROCESSED / "usaspending_awards.jsonl")
    ap.add_argument("--tag", default="usaspending", help="extraction --out-tag of the source")
    ap.add_argument("--rag-flag", default="usaspending", help="rag.store source flag")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--pv", default="v4")
    ap.add_argument("--min-year", type=int, default=2022)
    ap.add_argument("--max-year", type=int, default=2025)
    ap.add_argument("--wait-pid", type=int, help="wait for this process to exit first")
    ap.add_argument("--skip-rag", action="store_true")
    ap.add_argument("--skip-agent", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    log.info("finish_source: pid %d, %s", os.getpid(), vars(args))

    m = slug(args.model)
    preds = PROCESSED / f"extractions_{args.tag}_{m}_{args.pv}.jsonl"
    nsf = PROCESSED / f"extractions_{m}_{args.pv}.jsonl"
    awards_rel = str(args.awards)

    if args.wait_pid:
        step(f"0. wait for process {args.wait_pid}", wait_for_pid, args.wait_pid)

    from .extract import run as extract_run

    step("1. extraction (finish, redo changed inputs)", extract_run.main,
         ["--model", args.model, "--awards", awards_rel, "--out-tag", args.tag])  # fmt: skip
    awards = load_awards(args.awards)  # the same 2015+ filter the extraction applies
    gaps = extraction_gaps(preds, awards, args.model, args.pv)
    log.info("   %s: %s", preds.name, gaps)
    if gaps["missing"]:
        sys.exit(f"{gaps['missing']} awards have no current record; rerun this command.")

    from .extract import summary

    step("2. extraction summary", summary.main, ["--preds", str(preds), "--awards", awards_rel])

    if not args.skip_rag:
        from .rag import store

        rag_args = ["--extractions", str(nsf)]
        sbir = PROCESSED / f"extractions_sbir_{m}_{args.pv}.jsonl"
        if sbir.exists():
            rag_args += ["--sbir", "--sbir-extractions", str(sbir)]
        rag_args += [f"--{args.rag_flag}", f"--{args.rag_flag}-extractions", str(preds),
                     "--rebuild"]  # fmt: skip
        step("3. RAG index rebuild (CPU)", store.main, rag_args)

    runs = [(nsf, preds, args.pv)]
    if not args.skip_agent:
        from .agent import locate

        step("4. location agent", locate.main,
             ["--preds", str(preds), "--awards", awards_rel, "--model", args.model])  # fmt: skip
        nsf_a = nsf.with_name(f"{nsf.stem}{AGENT_SUFFIX}.jsonl")
        src_a = preds.with_name(f"{preds.stem}{AGENT_SUFFIX}.jsonl")
        if nsf_a.exists() and src_a.exists():
            runs.append((nsf_a, src_a, f"{args.pv}{AGENT_SUFFIX}"))
        else:
            log.info("   no agent outputs for both sides (%s, %s); skipping that gap run",
                     nsf_a.name, src_a.name)  # fmt: skip

    from .analysis import run as gap_run

    for base, extra, label in runs:
        step(f"5. gap analysis {args.min_year}-{args.max_year}, {label}", gap_run.main,
             ["--preds", str(base), "--min-year", str(args.min_year), "--max-year",
              str(args.max_year), "--add-source", str(extra), awards_rel])  # fmt: skip
    log.info("Finished. Reports are in docs/results/.")


if __name__ == "__main__":
    main()
