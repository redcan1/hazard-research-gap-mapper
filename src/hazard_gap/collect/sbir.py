"""Download SBIR/STTR awards from SBIR.gov's bulk CSV and keep the natural-hazard ones.

Why the bulk file: every SBIR.gov ``public/api`` endpoint returns HTTP 403 (checked 2026-12-15
and 2026-12-17); the bulk CSV is the only working access path. See docs/DATA_SOURCES.md.

Design:
  * The CSV is downloaded once to ``data/raw/sbir/award_data_<Last-Modified date>.csv`` with a
    sidecar ``.meta.json`` (URL, Last-Modified, ETag, size, sha256, download time) and never
    modified. A newer upstream file gets a new name; the old one stays.
  * ``build_dataset`` reads only the columns it needs. Personal data in the CSV (contact and PI
    names, titles, phones and emails; research-institution contact) and the company's street
    address and ZIP are never read, so they never reach ``data/processed/``. Company name, city
    and state are kept: they are business information, and the state is the *company's*
    location, not where the research is aimed (extraction decides that, as for NSF).
  * Filter: award year >= ``min_year`` and at least one hazard keyword in the title or
    abstract. The keywords are the NSF downloader's (``collect.nsf.DEFAULT_KEYWORDS``), matched
    case-insensitively at a word start ("flood" also matches "flooding", "floodplain"). This
    is not identical to NSF's server-side search, so the two sources' recall differs.
  * Records use the NSF field names the rest of the pipeline reads (``id``, ``title``,
    ``abstractText``, ``startDate`` ...) plus SBIR fields (agency, branch, phase, program).
  * Overlap with the NSF corpus: NSF's own SBIR/STTR awards are in both sources. A record is
    dropped as a duplicate when its abstract (``corpus.project_key``) or its title (lowercased,
    punctuation collapsed, phase kept, so a Phase II is not matched to its Phase I) equals an
    award in ``data/processed/nsf_awards.jsonl``. The summary lists each dropped ID with the
    NSF award it duplicates.
  * IDs: the CSV has no award ID column. ``id`` is ``sbir-`` + the first 12 hex digits of a
    sha1 over agency, agency tracking number, contract, phase, award year and title, so it is
    stable across downloads of the same record. Exact duplicate rows collapse to one record.

CLI:  python -m hazard_gap.collect.sbir              # download if needed, then build
      python -m hazard_gap.collect.sbir --build-only # rebuild from the newest cached CSV
      python -m hazard_gap.collect.sbir --refresh    # check for a newer upstream file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

from ..corpus import project_key
from .nsf import DEFAULT_KEYWORDS
from .nsf import PROCESSED_PATH as NSF_PATH

log = logging.getLogger(__name__)

CSV_URL = "https://data.www.sbir.gov/awarddatapublic/award_data.csv"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "sbir"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "sbir_awards.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "sbir_build_summary.json"

# Columns read from the CSV. Everything else (Contact *, PI *, RI *, Address1/2, Zip, Duns,
# Company Website, ownership flags) is deliberately not read.
USE_COLUMNS: tuple[str, ...] = (
    "Company",
    "Award Title",
    "Agency",
    "Branch",
    "Phase",
    "Program",
    "Agency Tracking Number",
    "Contract",
    "Proposal Award Date",
    "Contract End Date",
    "Solicitation Number",
    "Solicitation Year",
    "Topic Code",
    "Award Year",
    "Award Amount",
    "City",
    "State",
    "Abstract",
)
PII_COLUMNS: frozenset[str] = frozenset(
    {
        "Contact Name", "Contact Title", "Contact Phone", "Contact Email",
        "PI Name", "PI Title", "PI Phone", "PI Email",
        "RI Name", "RI POC Name", "RI POC Phone",
        "Address1", "Address2", "Zip",
    }
)  # fmt: skip
assert not PII_COLUMNS & set(USE_COLUMNS)

ID_FIELDS = ("Agency", "Agency Tracking Number", "Contract", "Phase", "Award Year", "Award Title")


def keyword_patterns(keywords=DEFAULT_KEYWORDS) -> dict[str, re.Pattern]:
    """Whole-phrase match at a word start; internal spaces match any whitespace or hyphen."""
    return {
        kw: re.compile(r"\b" + r"[\s-]+".join(map(re.escape, kw.split())), re.IGNORECASE)
        for kw in keywords
    }


def award_id(row: dict) -> str:
    key = "\x1f".join((row.get(f) or "").strip() for f in ID_FIELDS)
    return "sbir-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def parse_amount(text: str) -> float | None:
    t = (text or "").replace(",", "").replace("$", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def to_record(row: dict, matched: list[str]) -> dict:
    """One CSV row -> a record with NSF field names where they exist."""
    return {
        "id": award_id(row),
        "source": "sbir",
        "title": (row.get("Award Title") or "").strip(),
        "abstractText": (row.get("Abstract") or "").strip(),
        # MM/DD/YYYY like NSF, so extract.run.start_year works. Fall back to the award year.
        "startDate": (row.get("Proposal Award Date") or "").strip()
        or (f"01/01/{row['Award Year'].strip()}" if (row.get("Award Year") or "").strip() else ""),
        "expDate": (row.get("Contract End Date") or "").strip(),
        "awardeeName": (row.get("Company") or "").strip(),
        "awardeeCity": (row.get("City") or "").strip(),
        "awardeeStateCode": (row.get("State") or "").strip().upper(),
        "agency": (row.get("Agency") or "").strip(),
        "branch": (row.get("Branch") or "").strip(),
        "phase": (row.get("Phase") or "").strip(),
        "program": (row.get("Program") or "").strip(),
        "agencyTrackingNumber": (row.get("Agency Tracking Number") or "").strip(),
        "contract": (row.get("Contract") or "").strip(),
        "solicitationNumber": (row.get("Solicitation Number") or "").strip(),
        "topicCode": (row.get("Topic Code") or "").strip(),
        "awardYear": int(row["Award Year"])
        if (row.get("Award Year") or "").strip().isdigit()
        else None,
        "awardAmount": parse_amount(row.get("Award Amount", "")),
        "keywords": matched,
    }


def filter_rows(rows, min_year: int = 2015, keywords=DEFAULT_KEYWORDS) -> tuple[list[dict], dict]:
    """Hazard-keyword rows from min_year on, as records. Returns (records, stats)."""
    pats = keyword_patterns(keywords)
    stats: Counter = Counter()
    out: dict[str, dict] = {}
    for row in rows:
        stats["rows"] += 1
        year = (row.get("Award Year") or "").strip()
        if not year.isdigit() or int(year) < min_year:
            continue
        stats["rows_in_years"] += 1
        abstract = (row.get("Abstract") or "").strip()
        if not abstract:
            stats["no_abstract"] += 1
            continue
        text = f"{row.get('Award Title') or ''}\n{abstract}"
        matched = [kw for kw, p in pats.items() if p.search(text)]
        if not matched:
            continue
        rec = to_record(row, matched)
        if rec["id"] in out:
            stats["duplicate_rows"] += 1
            continue
        out[rec["id"]] = rec
        for kw in matched:
            stats[f"kw:{kw}"] += 1
    stats["kept"] = len(out)
    return sorted(out.values(), key=lambda r: r["id"]), dict(stats)


def download(
    session: requests.Session | None = None,
    raw_dir: Path = RAW_DIR,
    url: str = CSV_URL,
    refresh: bool = False,
    chunk: int = 1 << 20,
) -> Path:
    """Return the cached CSV, downloading it if none is cached (or if refresh finds a newer one)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(raw_dir.glob("award_data_*.csv"))
    if cached and not refresh:
        return cached[-1]
    session = session or requests.Session()
    head = session.head(url, timeout=60, allow_redirects=True)
    head.raise_for_status()
    last_mod = head.headers.get("Last-Modified")
    stamp = parsedate_to_datetime(last_mod).strftime("%Y-%m-%d") if last_mod else "unknown"
    dest = raw_dir / f"award_data_{stamp}.csv"
    if dest.exists():
        log.info("Already have %s", dest.name)
        return dest
    tmp = dest.with_suffix(".part")
    sha = hashlib.sha256()
    size = 0
    with session.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for block in resp.iter_content(chunk):
                f.write(block)
                sha.update(block)
                size += len(block)
                if size % (50 * chunk) < chunk:
                    log.info("downloaded %d MB", size // chunk)
    expected = head.headers.get("Content-Length")
    if expected and int(expected) != size:
        raise OSError(f"incomplete download: {size} of {expected} bytes")
    tmp.replace(dest)
    meta = {
        "url": url,
        "last_modified": last_mod,
        "etag": head.headers.get("ETag"),
        "bytes": size,
        "sha256": sha.hexdigest(),
        "downloaded": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Saved %s (%d bytes)", dest.name, size)
    return dest


def read_rows(csv_path: Path):
    """Rows as dicts of the USE_COLUMNS only (strings; empty cells are "")."""
    df = pd.read_csv(
        csv_path,
        usecols=list(USE_COLUMNS),
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
        encoding_errors="replace",
    )
    return df.to_dict("records")


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def drop_nsf_duplicates(records: list[dict], nsf_awards) -> tuple[list[dict], list[dict]]:
    """Split records into (kept, dropped). dropped items: {id, nsf_id, match}."""
    by_abstract: dict[str, str] = {}
    by_title: dict[str, str] = {}
    for a in nsf_awards:
        by_abstract.setdefault(project_key(a), str(a["id"]))
        by_title.setdefault(normalize_title(a.get("title", "")), str(a["id"]))
    kept, dropped = [], []
    for r in records:
        if (nid := by_abstract.get(project_key(r))) is not None:
            dropped.append({"id": r["id"], "nsf_id": nid, "match": "abstract"})
        elif (nid := by_title.get(normalize_title(r["title"]))) is not None:
            dropped.append({"id": r["id"], "nsf_id": nid, "match": "title"})
        else:
            kept.append(r)
    return kept, dropped


def read_nsf(path: Path = NSF_PATH) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_dataset(
    csv_path: Path,
    out_path: Path = PROCESSED_PATH,
    min_year: int = 2015,
    nsf_awards: list[dict] | None = None,
) -> dict:
    """nsf_awards: the NSF corpus to de-duplicate against (default: read NSF_PATH, all years)."""
    records, stats = filter_rows(read_rows(csv_path), min_year=min_year)
    nsf_awards = read_nsf() if nsf_awards is None else nsf_awards
    records, dropped = drop_nsf_duplicates(records, nsf_awards)
    stats["dropped_in_nsf_corpus"] = len(dropped)
    stats["kept"] = len(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "source_csv": csv_path.name,
        "min_year": min_year,
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        **stats,
        "by_agency": dict(Counter(r["agency"] for r in records).most_common()),
        "by_phase": dict(Counter(r["phase"] for r in records).most_common()),
        "by_year": dict(sorted(Counter(r["awardYear"] for r in records).items())),
    }
    summary["nsf_corpus_awards_checked"] = len(nsf_awards)
    summary["dropped_in_nsf_corpus_ids"] = dropped
    meta = csv_path.with_suffix(".meta.json")
    if meta.exists():
        summary["source_meta"] = json.loads(meta.read_text(encoding="utf-8"))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Download SBIR.gov awards and keep hazard ones.")
    ap.add_argument("--build-only", action="store_true", help="use the newest cached CSV")
    ap.add_argument("--refresh", action="store_true", help="download if upstream is newer")
    ap.add_argument("--min-year", type=int, default=2015)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.build_only:
        cached = sorted(RAW_DIR.glob("award_data_*.csv"))
        if not cached:
            raise SystemExit("no cached SBIR CSV; run without --build-only first")
        csv_path = cached[-1]
    else:
        csv_path = download(refresh=args.refresh)
    summary = build_dataset(csv_path, min_year=args.min_year)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    skip = ("dropped_in_nsf_corpus_ids", "source_meta")
    show = {k: v for k, v in summary.items() if not k.startswith("kw:") and k not in skip}
    print(json.dumps(show, indent=2))


if __name__ == "__main__":
    main()
