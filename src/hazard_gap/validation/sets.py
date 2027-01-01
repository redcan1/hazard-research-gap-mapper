"""Build the labeling sets and read/write human labels.

Sets (stored in data/gold/, committed to git):
  dev   - the 50 awards used for prompt iteration (same draw as `extract.run --sample 50 --seed 42`)
  gold  - 100 held-out awards, never used for prompt tuning; accuracy is reported only on these
  test  - 100 projects drawn 2027-01-01 for a second, human-only held-out check of the frozen
          pipeline (first pass + location agent). One award per project (the lowest ID), from
          projects with no award in dev or gold. Never look at these items or their model
          output while changing prompts, filters or rules; Claude does not label them.

Human verification (app/verify.py) labels gold items blind, in a fixed random order
(``verify_order``, seed VERIFY_SEED), and only the key fields the gap map uses (``fields="key"``:
hazard research, hazards, states, places). Stopping after any number of items leaves a
random sample of the gold set.

Each item snapshots the title and abstract, so the sets stay reproducible even if NSF edits text.

CLI:  python -m hazard_gap.validation.sets            # create dev + gold (refuses to overwrite)
      python -m hazard_gap.validation.sets --test     # create the test set (refuses to overwrite)
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field

from ..extract.run import input_hash, load_awards
from ..extract.schema import US_STATES, Hazard, ResearchType, Sector

PROJECT_ROOT = Path(__file__).resolve().parents[3]
GOLD_DIR = PROJECT_ROOT / "data" / "gold"
GUIDE_VERSION = "g1"  # bump with docs/LABELING_GUIDE.md

DEV_SEED, DEV_SIZE = 42, 50
GOLD_SEED, GOLD_SIZE = 2026, 100
TEST_SEED, TEST_SIZE = 2028, 100
VERIFY_SEED, VERIFY_TARGET = 2027, 30  # order and target size for human verification
KEY_FIELDS = ("is_hazard_research", "primary_hazard", "hazard_types", "us_state_codes",
              "place_names")  # fmt: skip

HAZARDS: list[str] = list(get_args(Hazard))
SECTORS: list[str] = list(get_args(Sector))
RESEARCH_TYPES: list[str] = list(get_args(ResearchType))
STATE_CODES: list[str] = sorted(set(US_STATES.values()))


class HumanLabel(BaseModel):
    id: str
    is_hazard_research: bool
    primary_hazard: Hazard | None = None
    hazard_types: list[Hazard] = Field(default_factory=list)
    infrastructure_sectors: list[Sector] = Field(default_factory=list)
    research_types: list[ResearchType] = Field(default_factory=list)
    us_state_codes: list[str] = Field(default_factory=list)
    place_names: list[str] = Field(default_factory=list)
    unsure: bool = False
    notes: str = ""
    guide_version: str = GUIDE_VERSION
    labeled_at: str = ""
    # "human" for labels from the app; otherwise the model that labeled (e.g. "claude-opus-5-5").
    # Non-human labels live in their own file and their reports say so.
    annotator: str = "human"
    # "all": every field labeled (label.py). "key": only KEY_FIELDS (verify.py); sectors and
    # research types are left empty and must not be scored.
    fields: Literal["all", "key"] = "all"


def verify_order(ids: list[str], seed: int = VERIFY_SEED) -> list[str]:
    """Fixed random order for human verification (independent of the file order)."""
    out = sorted(ids)
    random.Random(seed).shuffle(out)
    return out


def items_path(name: str, gold_dir: Path = GOLD_DIR) -> Path:
    return gold_dir / f"{name}_items.jsonl"


def labels_path(name: str, gold_dir: Path = GOLD_DIR, annotator: str = "human") -> Path:
    suffix = "" if annotator == "human" else f"_{annotator}"
    return gold_dir / f"{name}_labels{suffix}.jsonl"


def draw_sets(awards: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (dev, gold). Dev matches the extraction runner's --sample 50 --seed 42 draw."""
    dev = random.Random(DEV_SEED).sample(awards, DEV_SIZE)
    dev_ids = {a["id"] for a in dev}
    rest = [a for a in awards if a["id"] not in dev_ids]
    gold = random.Random(GOLD_SEED).sample(rest, GOLD_SIZE)
    return dev, gold


def draw_test(awards: list[dict], exclude_ids: set[str], seed: int = TEST_SEED,
              size: int = TEST_SIZE) -> list[dict]:  # fmt: skip
    """A random sample of projects (awards sharing an abstract count once, represented by the
    lowest award ID) with no award in ``exclude_ids``. Not conditioned on any model output."""
    from ..corpus import project_key

    by_key: dict[str, list[dict]] = {}
    for a in awards:
        by_key.setdefault(project_key(a), []).append(a)
    reps = [
        min(members, key=lambda a: str(a["id"]))
        for _, members in sorted(by_key.items())
        if not any(str(a["id"]) in exclude_ids for a in members)
    ]
    reps.sort(key=lambda a: str(a["id"]))
    return random.Random(seed).sample(reps, size)


def snapshot(award: dict) -> dict:
    return {
        "id": award["id"],
        "title": award.get("title", ""),
        "abstractText": award["abstractText"],
        "startDate": award.get("startDate"),
        "input_hash": input_hash(award),
    }


def write_items(path: Path, awards: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for a in awards:
            f.write(json.dumps(snapshot(a), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_labels(path: Path) -> dict[str, HumanLabel]:
    return {r["id"]: HumanLabel.model_validate(r) for r in read_jsonl(path)}


def save_label(path: Path, label: HumanLabel) -> None:
    """Insert or replace one label; rewrites the file sorted by id."""
    labels = load_labels(path)
    label.labeled_at = datetime.now(UTC).isoformat()
    label.us_state_codes = sorted({c.upper() for c in label.us_state_codes})
    labels[label.id] = label
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for lid in sorted(labels):
            f.write(labels[lid].model_dump_json() + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing item files")
    ap.add_argument("--test", action="store_true", help="create the test set instead")
    args = ap.parse_args(argv)

    awards = load_awards()
    if args.test:
        used = {str(it["id"]) for name in ("dev", "gold") for it in read_jsonl(items_path(name))}
        if not used:
            raise SystemExit("dev/gold item files are missing; the test set must exclude them")
        sets = (("test", draw_test(awards, used)),)
    else:
        sets = tuple(zip(("dev", "gold"), draw_sets(awards), strict=True))
    for name, items in sets:
        path = items_path(name)
        if path.exists() and not args.force:
            print(f"{path} exists; not overwriting (use --force, which invalidates its labels)")
            continue
        write_items(path, items)
        print(f"Wrote {len(items)} items to {path}")


if __name__ == "__main__":
    main()
