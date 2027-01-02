"""Download NOAA and USGS grants about natural hazards from USAspending.gov.

Why these two: they are the largest federal hazard-science funders outside NSF whose award
descriptions are long enough to extract from. FEMA's descriptions are program names ("FLOOD
MITIGATION ASSISTANCE"), and its grants fund mitigation, not research, so it is left out.

Why 2022 on: checked 2027-01-01, new NOAA and USGS grants before 2022 have one-line descriptions
(median about 100 characters); from 2022 most have abstract-length text (NOAA median about
1,000-1,600 characters, USGS about 3,000). See docs/DATA_SOURCES.md.

Design:
  * API: ``POST https://api.usaspending.gov/api/v2/search/spending_by_award/`` (no key). One
    query per agency x keyword (the NSF downloader's 16 keywords), grant award types 02-05, new
    awards in the date range, 100 per page, following ``page_metadata.hasNext``.
  * Every response page is cached as-is under
    ``data/raw/usaspending/<agency>/<keyword>_<start>_<end>/page_NNN.json`` with a
    ``query.json`` (request body, access time) and never modified. Cached queries are not
    re-downloaded unless ``--refresh``.
  * ``build_dataset`` reads only the cache. The server's keyword search covers other fields
    (e.g. recipient names), so a record is kept only if a keyword also matches its description,
    locally, the same way as the SBIR downloader. Descriptions shorter than ``min_chars`` (300)
    are dropped as too short to extract from, and counted.
  * Records use the NSF field names the pipeline reads (``id``, ``title``, ``abstractText``,
    ``startDate`` as MM/DD/YYYY, ``awardeeName``). ``id`` is ``noaa-`` / ``usgs-`` + the award
    ID (FAIN). USAspending has no title field; USGS descriptions often begin "PROJECT TITLE: ...",
    which is used, otherwise the title is empty. The place-of-performance state is kept as
    ``popStateCode``: like the awardee's state, it is where work is done, not where the research
    is aimed, and extraction never sees it.
  * Descriptions are usually ALL CAPS as reported by the agencies; they are kept as published,
    except that HTML entities (``&QUOT;``, ``&#699;``) are decoded.
  * No personal data: only award-level fields are requested (no officer compensation, which is
    on the award detail endpoint and never fetched).

CLI:  python -m hazard_gap.collect.usaspending            # download what's missing, then build
      python -m hazard_gap.collect.usaspending --build-only
      python -m hazard_gap.collect.usaspending --refresh  # re-download every query
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import requests

from .nsf import DEFAULT_KEYWORDS, slugify
from .sbir import keyword_patterns

log = logging.getLogger(__name__)

API_URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "usaspending"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "usaspending_awards.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "usaspending_build_summary.json"

AGENCIES = {
    "noaa": ("Department of Commerce", "National Oceanic and Atmospheric Administration"),
    "usgs": ("Department of the Interior", "U.S. Geological Survey"),
}
GRANT_TYPES = ["02", "03", "04", "05"]  # block, formula, project grants; cooperative agreements
FIELDS = [
    "Award ID", "Recipient Name", "Description", "Award Amount", "Start Date", "End Date",
    "Awarding Agency", "Awarding Sub Agency", "Place of Performance State Code", "CFDA Number",
    "generated_internal_id",
]  # fmt: skip
START, END = "2022-01-01", "2025-12-31"
PAGE_SIZE = 100
MIN_CHARS = 300


def query_body(agency: str, keyword: str, start: str, end: str, page: int) -> dict:
    top, sub = AGENCIES[agency]
    return {
        "filters": {
            "award_type_codes": GRANT_TYPES,
            "keywords": [keyword],
            "agencies": [{"type": "awarding", "tier": "subtier", "name": sub, "toptier_name": top}],
            "time_period": [{"start_date": start, "end_date": end, "date_type": "new_awards_only"}],
        },
        "fields": FIELDS,
        "limit": PAGE_SIZE,
        "page": page,
        "sort": "Award ID",
        "order": "asc",
    }


def query_dir(agency: str, keyword: str, start: str, end: str, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / agency / f"{slugify(keyword)}_{start}_{end}"


def download_query(agency: str, keyword: str, start: str = START, end: str = END,
                   raw_dir: Path = RAW_DIR, session=None, refresh: bool = False,
                   pause: float = 0.5, max_pages: int = 200) -> int:  # fmt: skip
    """Fetch every page of one query into the cache; returns the number of records cached."""
    d = query_dir(agency, keyword, start, end, raw_dir)
    done = d / "query.json"
    if done.exists() and not refresh:
        return sum(len(json.loads(p.read_text(encoding="utf-8")).get("results", []))
                   for p in sorted(d.glob("page_*.json")))  # fmt: skip
    session = session or requests.Session()
    d.mkdir(parents=True, exist_ok=True)
    n, page = 0, 1
    while page <= max_pages:
        body = query_body(agency, keyword, start, end, page)
        for attempt in range(4):
            try:
                r = session.post(API_URL, json=body, timeout=120)
                r.raise_for_status()
                data = r.json()
                break
            except (requests.RequestException, ValueError) as exc:
                if attempt == 3:
                    raise
                log.warning("%s %s page %d: %s; retrying", agency, keyword, page, exc)
                time.sleep(5 * (attempt + 1))
        (d / f"page_{page:03d}.json").write_text(json.dumps(data), encoding="utf-8")
        n += len(data.get("results", []))
        if not (data.get("page_metadata") or {}).get("hasNext"):
            break
        page += 1
        time.sleep(pause)
    # Written last, so an interrupted query is re-fetched next time.
    done.write_text(json.dumps({"url": API_URL, "body": query_body(agency, keyword, start, end, 1),
                                "pages": page, "records": n,
                                "accessed": datetime.now(UTC).isoformat(timespec="seconds")},
                               indent=2), encoding="utf-8")  # fmt: skip
    log.info("%s %-16s %4d records, %d pages", agency, keyword, n, page)
    return n


_TITLE = re.compile(
    r"^\s*PROJECT TITLE:\s*(.+?)\s*(?=PROJECT PERIOD:|PLAIN LANGUAGE|PURPOSE:|ABSTRACT:|\n|$)",
    re.IGNORECASE,
)


def title_of(description: str) -> str:
    m = _TITLE.match(description or "")
    return m.group(1).strip()[:300] if m else ""


def mmddyyyy(iso: str | None) -> str:
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", iso or "")
    return f"{m.group(2)}/{m.group(3)}/{m.group(1)}" if m else ""


_ENTITY = re.compile(r"&(#\d+|#[xX][0-9a-fA-F]+|[A-Za-z]+);")


def description(row: dict) -> str:
    """The award description with HTML entities decoded. Named entities are matched in lower
    case, because ALL CAPS descriptions upper-case them too ("&QUOT;"); unknown ones are kept."""

    def dec(m: re.Match) -> str:
        e = m.group(1)
        ent = f"&{e if e.startswith('#') else e.lower()};"
        out = html.unescape(ent)
        return m.group(0) if out == ent else out

    return _ENTITY.sub(dec, row.get("Description") or "").strip()


def to_record(agency: str, row: dict, matched: list[str]) -> dict:
    desc = description(row)
    return {
        "id": f"{agency}-{(row.get('Award ID') or '').strip()}",
        "source": "usaspending",
        "agency": agency.upper(),
        "title": title_of(desc),
        "abstractText": desc,
        "startDate": mmddyyyy(row.get("Start Date")),
        "expDate": mmddyyyy(row.get("End Date")),
        "awardeeName": (row.get("Recipient Name") or "").strip(),
        "popStateCode": (row.get("Place of Performance State Code") or "").strip().upper(),
        "cfdaNumber": (row.get("CFDA Number") or "").strip(),
        "awardAmount": row.get("Award Amount"),
        "generatedId": row.get("generated_internal_id"),
        "keywords": matched,
    }


def iter_cached(raw_dir: Path = RAW_DIR, start: str = START, end: str = END):
    """(agency, row) for every cached result of complete queries in the date range."""
    for agency in AGENCIES:
        for d in sorted((raw_dir / agency).glob(f"*_{start}_{end}")):
            if not (d / "query.json").exists():
                continue
            for p in sorted(d.glob("page_*.json")):
                for row in json.loads(p.read_text(encoding="utf-8")).get("results", []):
                    yield agency, row


def build_records(rows, keywords=DEFAULT_KEYWORDS, min_chars: int = MIN_CHARS):
    """Dedupe by award, keep rows whose description matches a keyword and is long enough."""
    pats = keyword_patterns(keywords)
    stats: Counter = Counter()
    seen: dict[str, tuple[str, dict]] = {}
    for agency, row in rows:
        stats["rows"] += 1
        key = row.get("generated_internal_id") or f"{agency}:{row.get('Award ID')}"
        if key in seen:
            continue
        seen[key] = (agency, row)
    out = []
    for agency, row in seen.values():
        stats[f"awards:{agency}"] += 1
        desc = description(row)
        if len(desc) < min_chars:
            stats[f"too_short:{agency}"] += 1
            continue
        matched = [kw for kw, p in pats.items() if p.search(desc)]
        if not matched:
            stats[f"no_keyword_in_description:{agency}"] += 1
            continue
        out.append(to_record(agency, row, matched))
        stats[f"kept:{agency}"] += 1
    out.sort(key=lambda r: r["id"])
    return out, dict(stats)


def build_dataset(raw_dir: Path = RAW_DIR, out_path: Path = PROCESSED_PATH,
                  start: str = START, end: str = END, min_chars: int = MIN_CHARS) -> dict:  # fmt: skip
    records, stats = build_records(iter_cached(raw_dir, start, end), min_chars=min_chars)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    years = Counter(r["startDate"][-4:] for r in records)
    return {
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "new_awards_between": [start, end],
        "min_description_chars": min_chars,
        **stats,
        "kept": len(records),
        "with_title": sum(bool(r["title"]) for r in records),
        "by_start_year": dict(sorted(years.items())),
        "by_keyword": dict(Counter(k for r in records for k in r["keywords"]).most_common()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-download cached queries")
    ap.add_argument("--agencies", nargs="*", default=list(AGENCIES), choices=list(AGENCIES))
    ap.add_argument("--keywords", nargs="*", default=list(DEFAULT_KEYWORDS))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if not args.build_only:
        session = requests.Session()
        for agency in args.agencies:
            for kw in args.keywords:
                download_query(agency, kw, session=session, refresh=args.refresh)
    summary = build_dataset()
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
