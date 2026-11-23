"""Run LLM extraction over NSF awards, with a per-award cache.

Cache: data/cache/extractions/<model>/<prompt_version>/<award_id>.json
Output: data/processed/extractions_<model>_<prompt_version>.jsonl

CLI:
  python -m hazard_gap.extract.run --sample 50          # quick prompt check
  python -m hazard_gap.extract.run                      # all awards starting 2015+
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


def extract_one(backend: Backend, award: dict, cache_dir: Path, retries: int = 1) -> dict:
    """Return a cache record for one award, calling the backend only if not cached."""
    path = cache_dir / f"{award['id']}.json"
    h = input_hash(award)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("input_hash") == h and cached.get("extraction") is not None:
            return cached

    rec: dict = {
        "id": award["id"],
        "model": backend.model,
        "prompt_version": PROMPT_VERSION,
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
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        if rec["extraction"] is not None:
            break
        log.warning("Award %s attempt %d failed: %s", award["id"], attempt + 1, rec["error"][:200])
    rec["extracted_at"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def run(
    backend: Backend,
    awards: Iterable[dict],
    cache_root: Path = CACHE_ROOT,
    out_dir: Path = OUT_DIR,
) -> dict[str, int | str]:
    awards = list(awards)
    cache_dir = cache_root / slug(backend.model) / PROMPT_VERSION
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"extractions_{slug(backend.model)}_{PROMPT_VERSION}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = failed = 0
    t0 = time.perf_counter()
    with out_path.open("w", encoding="utf-8") as out:
        for i, award in enumerate(awards, 1):
            rec = extract_one(backend, award, cache_dir)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok += rec["extraction"] is not None
            failed += rec["extraction"] is None
            if i % 25 == 0 or i == len(awards):
                rate = (time.perf_counter() - t0) / i
                log.info("%d/%d  ok=%d failed=%d  %.1fs/award avg", i, len(awards), ok, failed, rate)
    return {"total": len(awards), "ok": ok, "failed": failed, "output": str(out_path)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="qwen2.5:7b", help="Ollama model tag")
    ap.add_argument("--min-year", type=int, default=2015)
    ap.add_argument("--sample", type=int, help="random sample size (seeded)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    awards = load_awards(min_year=args.min_year)
    if args.sample:
        awards = random.Random(args.seed).sample(awards, min(args.sample, len(awards)))
    log.info("Extracting %d awards with %s (prompt %s)", len(awards), args.model, PROMPT_VERSION)
    summary = run(OllamaBackend(model=args.model), awards)
    log.info("Done: %s", summary)


if __name__ == "__main__":
    main()
