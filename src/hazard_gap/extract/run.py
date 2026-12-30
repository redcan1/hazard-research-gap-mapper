"""Run LLM extraction over NSF awards, with a per-award cache.

Cache: data/cache/extractions/<model>/<prompt_version>/<award_id>.json
Output: data/processed/extractions_<model>_<prompt_version>.jsonl

CLI:
  python -m hazard_gap.extract.run --sample 50          # quick prompt check
  python -m hazard_gap.extract.run                      # all awards starting 2015+
  python -m hazard_gap.extract.run --max-minutes 120    # one increment; re-run to resume
  python -m hazard_gap.extract.run --limit 500          # next 500 unfinished awards
  python -m hazard_gap.extract.run --status             # progress only
  python -m hazard_gap.extract.run --awards data/processed/sbir_awards.jsonl --out-tag sbir

Identical inputs: NSF gives each institution in a collaborative project its own award with the
same title and abstract. By default an award whose title + abstract exactly match an award
already extracted (same model and prompt) reuses that result instead of calling the model again;
the record gets ``copied_from: <source award id>``. ``--no-reuse`` extracts every award.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import requests
from pydantic import ValidationError

from ..collect.nsf import PROCESSED_PATH as AWARDS_PATH
from .backends import Backend, OllamaBackend
from .prompts import PROMPT_VERSION
from .schema import Extraction

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CACHE_ROOT = PROJECT_ROOT / "data" / "cache" / "extractions"
OUT_DIR = PROJECT_ROOT / "data" / "processed"


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.]+", "_", s).strip("_")


def start_year(award: dict) -> int | None:
    m = re.search(r"(\d{4})$", (award.get("startDate") or "").strip())
    return int(m.group(1)) if m else None


def load_awards(path: Path = AWARDS_PATH, min_year: int = 2015) -> list[dict]:
    awards = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            y = start_year(a)
            if y is not None and y >= min_year:
                awards.append(a)
    return awards


def input_hash(award: dict) -> str:
    text = f"{award.get('title', '')}\n{award['abstractText']}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def parse(raw: str) -> Extraction:
    return Extraction.model_validate_json(raw)


def load_cached(award: dict, cache_dir: Path) -> dict | None:
    """Return the cached record if it exists, matches the current input, and succeeded."""
    path = cache_dir / f"{award['id']}.json"
    if not path.exists():
        return None
    cached = json.loads(path.read_text(encoding="utf-8"))
    if cached.get("input_hash") == input_hash(award) and cached.get("extraction") is not None:
        return cached
    return None


def is_known_failure(award: dict, cache_dir: Path) -> bool:
    """True if this exact input already produced unparseable output.

    Temperature is 0, so retrying such an award gives the same result (e.g. the model loops on a
    list). Request errors (timeouts, Ollama down) are transient and are NOT treated as known.
    """
    path = cache_dir / f"{award['id']}.json"
    if not path.exists():
        return False
    cached = json.loads(path.read_text(encoding="utf-8"))
    return (
        cached.get("input_hash") == input_hash(award)
        and cached.get("extraction") is None
        and str(cached.get("error") or "").startswith("invalid output")
    )


def extract_one(backend: Backend, award: dict, cache_dir: Path, retries: int = 1) -> dict:
    """Return a cache record for one award, calling the backend only if not cached."""
    cached = load_cached(award, cache_dir)
    if cached is not None:
        return cached
    path = cache_dir / f"{award['id']}.json"
    h = input_hash(award)

    rec: dict = {
        "id": award["id"],
        "model": backend.model,
        "prompt_version": PROMPT_VERSION,
        **(getattr(backend, "runtime", None) or {}),  # Ollama version + model digest
        "input_hash": h,
        "extraction": None,
        "error": None,
        "raw": None,
    }
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            raw = backend.complete(award.get("title", ""), award["abstractText"])
            rec["raw"] = raw
            rec["extraction"] = parse(raw).model_dump()
            rec["error"] = None
        except (ValidationError, ValueError) as exc:
            rec["error"] = f"invalid output: {exc}"[:2000]
        except requests.RequestException as exc:
            rec["error"] = f"request failed: {exc}"[:2000]
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        if rec["extraction"] is not None:
            break
        log.warning("Award %s attempt %d failed: %s", award["id"], attempt + 1, rec["error"][:200])
    rec["extracted_at"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def copy_record(award: dict, source: dict, cache_dir: Path) -> dict:
    """Cache record for ``award`` reusing the extraction of an award with identical input."""
    rec = {
        "id": award["id"],
        "model": source["model"],
        "prompt_version": source["prompt_version"],
        "input_hash": input_hash(award),
        "extraction": source["extraction"],
        "error": None,
        "raw": None,
        "copied_from": source.get("copied_from") or source["id"],
        "seconds": 0.0,
        "extracted_at": datetime.now(UTC).isoformat(),
    }
    (cache_dir / f"{award['id']}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return rec


def cache_dir_for(model: str, cache_root: Path = CACHE_ROOT) -> Path:
    return cache_root / slug(model) / PROMPT_VERSION


def status(model: str, awards: list[dict], cache_root: Path = CACHE_ROOT) -> dict[str, int]:
    cache_dir = cache_dir_for(model, cache_root)
    done = sum(load_cached(a, cache_dir) is not None for a in awards)
    known = sum(is_known_failure(a, cache_dir) for a in awards)
    return {
        "total": len(awards),
        "done": done,
        "known_failures": known,
        "remaining": len(awards) - done - known,
    }


def run(
    backend: Backend,
    awards: Iterable[dict],
    cache_root: Path = CACHE_ROOT,
    out_dir: Path = OUT_DIR,
    max_new: int | None = None,
    max_minutes: float | None = None,
    max_consecutive_failures: int = 10,
    retry_failed: bool = False,
    reuse_identical: bool = True,
    out_tag: str = "",
) -> dict[str, int | str]:
    """Extract all awards, or stop early after ``max_new`` model calls / ``max_minutes``.

    Re-running resumes: cached awards are skipped. Awards whose output was unparseable are also
    skipped (they would fail identically) unless ``retry_failed``; request errors are always
    retried. The output JSONL holds every successful award so far, usable after each increment.
    Stops early if ``max_consecutive_failures`` awards fail in a row (e.g. Ollama is down).
    With ``reuse_identical``, an award whose input exactly matches an already-extracted award
    reuses that extraction (see module docstring) instead of calling the model.
    ``out_tag`` names a separate output file (``extractions_<tag>_<model>_<pv>.jsonl``) for
    another award set, e.g. SBIR, so it does not overwrite the NSF output.
    """
    awards = list(awards)
    cache_dir = cache_dir_for(backend.model, cache_root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{slug(out_tag)}_" if out_tag else ""
    out_path = out_dir / f"extractions_{prefix}{slug(backend.model)}_{PROMPT_VERSION}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    deadline = time.perf_counter() + max_minutes * 60 if max_minutes else None
    ok = failed = new = pending = streak = known = copied = 0
    aborted = False
    t0 = time.perf_counter()
    by_input: dict[str, dict] = {}  # input hash -> a successful record with that input
    if reuse_identical:
        for award in awards:
            cached = load_cached(award, cache_dir)
            if cached is not None:
                by_input.setdefault(cached["input_hash"], cached)
    with out_path.open("w", encoding="utf-8") as out:
        for award in awards:
            rec = load_cached(award, cache_dir)
            if rec is None and reuse_identical and input_hash(award) in by_input:
                rec = copy_record(award, by_input[input_hash(award)], cache_dir)
                copied += 1
            if rec is None and not retry_failed and is_known_failure(award, cache_dir):
                known += 1
                continue
            if rec is None:
                budget_left = (max_new is None or new < max_new) and (
                    deadline is None or time.perf_counter() < deadline
                )
                if aborted or not budget_left:
                    pending += 1
                    continue
                rec = extract_one(backend, award, cache_dir)
                new += 1
                if reuse_identical and rec["extraction"] is not None:
                    by_input.setdefault(rec["input_hash"], rec)
                streak = 0 if rec["extraction"] is not None else streak + 1
                if streak >= max_consecutive_failures:
                    log.error("%d awards failed in a row; stopping. Last error: %s", streak, rec["error"])
                    aborted = True
                if new % 25 == 0:
                    rate = (time.perf_counter() - t0) / new
                    log.info("new=%d  ok=%d failed=%d  %.1fs/award avg", new, ok, failed, rate)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok += rec["extraction"] is not None
            failed += rec["extraction"] is None
    return {
        "total": len(awards),
        "ok": ok,
        "failed": failed,
        "new_this_run": new,
        "copied_identical_input": copied,
        "known_failures": known,
        "remaining": pending + failed,
        "aborted": aborted,
        "output": str(out_path),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="qwen2.5:7b", help="Ollama model tag")
    ap.add_argument("--min-year", type=int, default=2015)
    ap.add_argument("--awards", type=Path, default=AWARDS_PATH,
                    help="awards JSONL (default: NSF); e.g. data/processed/sbir_awards.jsonl")
    ap.add_argument("--out-tag", default="",
                    help="output file tag, e.g. sbir -> extractions_sbir_<model>_<pv>.jsonl")
    ap.add_argument("--sample", type=int, help="random sample size (seeded)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, help="stop after this many new (uncached) awards")
    ap.add_argument("--max-minutes", type=float, help="stop after this many minutes")
    ap.add_argument("--status", action="store_true", help="report progress and exit")
    ap.add_argument(
        "--retry-failed", action="store_true", help="retry awards whose output was unparseable"
    )
    ap.add_argument(
        "--no-reuse", action="store_true",
        help="extract every award, even if another award has the identical title + abstract",
    )  # fmt: skip
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    awards = load_awards(args.awards, min_year=args.min_year)
    if args.sample:
        awards = random.Random(args.seed).sample(awards, min(args.sample, len(awards)))
    else:
        # Fixed shuffled order, so any partial run is a random cross-section of the corpus.
        awards.sort(key=lambda a: a["id"])
        random.Random(args.seed).shuffle(awards)

    if args.status:
        log.info("%s prompt %s: %s", args.model, PROMPT_VERSION, status(args.model, awards))
        return

    log.info("Extracting up to %d awards with %s (prompt %s)", len(awards), args.model, PROMPT_VERSION)
    summary = run(
        OllamaBackend(model=args.model), awards, max_new=args.limit,
        max_minutes=args.max_minutes,
        retry_failed=args.retry_failed,
        reuse_identical=not args.no_reuse,
        out_tag=args.out_tag,
    )
    log.info("Done: %s", summary)


if __name__ == "__main__":
    main()
