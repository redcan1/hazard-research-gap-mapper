"""Download natural-hazard award abstracts from the NSF Award Search API.

API docs: https://www.research.gov/common/webapi/awardapisearch-v1.htm

Design:
  * Raw API pages are cached under ``data/raw/nsf/pages/<keyword>/`` and never mutated;
    re-running skips pages already on disk.
  * ``build_dataset`` merges all cached pages into one de-duplicated JSONL file in
    ``data/processed/nsf_awards.jsonl``, recording which keywords matched each award.

CLI:  python -m hazard_gap.collect.nsf --max-per-keyword 200
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

log = logging.getLogger(__name__)

API_URL = "https://api.nsf.gov/services/v1/awards.json"
PAGE_SIZE = 25  # API maximum for ``rpp``

DEFAULT_KEYWORDS: tuple[str, ...] = (
    "hurricane",
    "tropical cyclone",
    "storm surge",
    "wildfire",
    "flood",
    "flooding",
    "earthquake",
    "seismic hazard",
    "extreme heat",
    "heat wave",
    "tornado",
    "drought",
    "landslide",
    "tsunami",
    "winter storm",
    "volcanic eruption",
)

# Fields kept in the processed dataset (the API returns many more).
KEEP_FIELDS: tuple[str, ...] = (
    "id",
    "title",
    "abstractText",
    "awardeeName",
    "awardeeCity",
    "awardeeStateCode",
    "perfLocation",
    "perfCity",
    "perfStateCode",
    "perfZipCode",
    "startDate",
    "expDate",
    "date",
    "fundsObligatedAmt",
    "estimatedTotalAmt",
    "fundProgramName",
    "program",
    "dirAbbr",
    "divAbbr",
    "transType",
    "pdPIName",
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "nsf" / "pages"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "nsf_awards.jsonl"


class NSFAPIError(RuntimeError):
    """The API returned a FATAL service notification or an unusable response."""


def slugify(keyword: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", keyword.lower()).strip("_")


@dataclass
class NSFClient:
    """Thin, polite wrapper around the NSF Award Search API."""

    session: requests.Session
    delay: float = 0.3  # seconds between live requests
    retries: int = 4
    timeout: float = 60.0

    def fetch_page(
        self,
        keyword: str,
        offset: int,
        date_start: str | None = None,
        date_end: str | None = None,
    ) -> dict:
        """Fetch one page. ``offset`` is 1-based (API convention). Dates are MM/DD/YYYY."""
        params = {"keyword": f'"{keyword}"', "rpp": PAGE_SIZE, "offset": offset}
        if date_start:
            params["dateStart"] = date_start
        if date_end:
            params["dateEnd"] = date_end

        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.session.get(API_URL, params=params, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                body = resp.json()["response"]
                notes = body.get("serviceNotification")
                if notes:
                    msgs = "; ".join(n.get("notificationMessage", "") for n in notes)
                    raise NSFAPIError(f"NSF API notification for offset={offset}: {msgs}")
                time.sleep(self.delay)
                return body
            except NSFAPIError:
                raise
            except (requests.RequestException, ValueError, KeyError) as exc:
                last_err = exc
                wait = 2**attempt
                log.warning("Request failed (%s); retry %d in %ds", exc, attempt + 1, wait)
                time.sleep(wait)
        raise NSFAPIError(f"Giving up on keyword={keyword!r} offset={offset}: {last_err}")


def download_keyword(
    client: NSFClient,
    keyword: str,
    max_awards: int | None = None,
    date_start: str | None = None,
    date_end: str | None = None,
    raw_dir: Path = RAW_DIR,
) -> int:
    """Download (and cache) all pages for one keyword. Returns the number of awards cached."""
    out_dir = raw_dir / slugify(keyword)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_cached = 0
    offset = 1
    total_count: int | None = None

    while True:
        if max_awards is not None and offset > max_awards:
            break
        if total_count is not None and offset > total_count:
            break

        path = out_dir / f"offset_{offset:06d}.json"
        if path.exists():
            body = json.loads(path.read_text(encoding="utf-8"))
        else:
            body = client.fetch_page(keyword, offset, date_start, date_end)
            body["_fetched_at"] = datetime.now(UTC).isoformat()
            body["_query"] = {
                "keyword": keyword,
                "offset": offset,
                "date_start": date_start,
                "date_end": date_end,
            }
            path.write_text(json.dumps(body), encoding="utf-8")

        awards = body.get("award", [])
        total_count = body.get("metadata", {}).get("totalCount", total_count)
        if not awards:
            break
        total_cached += len(awards)
        offset += PAGE_SIZE

    log.info("%-20s totalCount=%s cached_awards=%d", keyword, total_count, total_cached)
    return total_cached


def iter_cached_awards(keywords: Iterable[str], raw_dir: Path = RAW_DIR) -> Iterable[tuple[str, dict]]:
    for kw in keywords:
        for page in sorted((raw_dir / slugify(kw)).glob("offset_*.json")):
            body = json.loads(page.read_text(encoding="utf-8"))
            for award in body.get("award", []):
                yield kw, award


def build_dataset(
    keywords: Iterable[str],
    raw_dir: Path = RAW_DIR,
    out_path: Path = PROCESSED_PATH,
    require_abstract: bool = True,
) -> dict[str, int]:
    """Merge cached pages into one de-duplicated JSONL. Returns summary counts."""
    records: dict[str, dict] = {}
    seen = 0
    no_abstract: set[str] = set()
    for kw, award in iter_cached_awards(keywords, raw_dir):
        seen += 1
        award_id = str(award.get("id", "")).strip()
        if not award_id:
            continue
        if award_id in no_abstract:
            continue
        if award_id in records:
            if kw not in records[award_id]["matched_keywords"]:
                records[award_id]["matched_keywords"].append(kw)
            continue
        abstract = (award.get("abstractText") or "").strip()
        if require_abstract and not abstract:
            no_abstract.add(award_id)
            continue
        rec = {k: award.get(k) for k in KEEP_FIELDS}
        rec["id"] = award_id
        rec["abstractText"] = abstract
        rec["matched_keywords"] = [kw]
        rec["source"] = "NSF"
        records[award_id] = rec

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in sorted(records.values(), key=lambda r: r["id"]):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {
        "award_rows_seen": seen,
        "unique_awards": len(records),
        "skipped_no_abstract": len(no_abstract),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--keywords", nargs="+", default=list(DEFAULT_KEYWORDS))
    ap.add_argument("--max-per-keyword", type=int, default=None, help="cap awards fetched per keyword")
    ap.add_argument("--date-start", help="MM/DD/YYYY (award date filter)")
    ap.add_argument("--date-end", help="MM/DD/YYYY")
    ap.add_argument("--build-only", action="store_true", help="skip downloading; rebuild JSONL from cache")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not args.build_only:
        session = requests.Session()
        session.headers["User-Agent"] = "hazard-gap-research-client"
        client = NSFClient(session)
        for kw in args.keywords:
            download_keyword(client, kw, args.max_per_keyword, args.date_start, args.date_end)

    summary = build_dataset(args.keywords)
    log.info("Wrote %s: %s", PROCESSED_PATH, summary)


if __name__ == "__main__":
    main()
