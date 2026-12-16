"""Geocoding tool for the agent: place name -> coordinates and U.S. state.

Backend: OpenStreetMap Nominatim (free, no key). Its usage policy allows at most one request
per second, requires an identifying User-Agent, and asks clients to cache results:
https://operations.osmfoundation.org/policies/nominatim/
  * Raw responses are cached under ``data/cache/geocode/nominatim/`` (one JSON file per
    normalized query) and never mutated; repeat queries never hit the network.
  * Requests are spaced at least ``min_interval`` seconds apart.
  * Every call, cached or not, is written to the agent audit log (``agent/audit.py``).
Set ``NOMINATIM_URL`` to use a self-hosted instance and ``NOMINATIM_USER_AGENT`` to change the
User-Agent string.

The U.S. state comes from Nominatim's ``ISO3166-2-lvl4`` address field (e.g. ``US-AZ``).
OSM files Puerto Rico and the other territories under their own country codes, so those are
mapped to their two-letter territory codes.

CLI:  python -m hazard_gap.agent.geocode "Glen Canyon Dam" "Harris County, Texas"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel

from .audit import ToolCallLog

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "data" / "cache" / "geocode" / "nominatim"
NOMINATIM_URL = os.environ.get("NOMINATIM_URL", "https://nominatim.openstreetmap.org/search")
USER_AGENT = os.environ.get("NOMINATIM_USER_AGENT", "hazard-gap-mapper/0.1 (research prototype)")
TOOL_NAME = "geocode_place"

# OSM country codes for U.S. territories (they are not "us" in OSM).
TERRITORIES = {"pr": "PR", "gu": "GU", "vi": "VI", "as": "AS", "mp": "MP", "um": "UM"}


class GeocodeCandidate(BaseModel):
    name: str
    display_name: str
    lat: float
    lon: float
    country_code: str | None
    us_state_code: str | None
    county: str | None
    category: str | None
    type: str | None
    place_rank: int | None
    importance: float | None


class GeocodeResult(BaseModel):
    query: str
    candidates: list[GeocodeCandidate]
    source: str = "nominatim"
    cached: bool = False
    error: str | None = None

    @property
    def best(self) -> GeocodeCandidate | None:
        return self.candidates[0] if self.candidates else None


def normalize(query: str) -> str:
    return re.sub(r"\s+", " ", query).strip().lower()


LANGUAGE = "en"  # result names in English where OSM has them (else the local name)


def cache_key(query: str, limit: int) -> str:
    return hashlib.sha1(f"{normalize(query)}|{limit}|{LANGUAGE}".encode()).hexdigest()


def us_state_code(item: dict[str, Any]) -> str | None:
    addr = item.get("address") or {}
    cc = (addr.get("country_code") or "").lower()
    if cc in TERRITORIES:
        return TERRITORIES[cc]
    iso = addr.get("ISO3166-2-lvl4") or ""
    if cc == "us" and iso.upper().startswith("US-"):
        return iso[3:].upper()
    return None


def parse_candidates(raw: list[dict[str, Any]]) -> list[GeocodeCandidate]:
    out = []
    for item in raw:
        addr = item.get("address") or {}
        out.append(
            GeocodeCandidate(
                name=item.get("name") or item.get("display_name", "").split(",")[0],
                display_name=item.get("display_name", ""),
                lat=float(item["lat"]),
                lon=float(item["lon"]),
                country_code=(addr.get("country_code") or "").lower() or None,
                us_state_code=us_state_code(item),
                county=addr.get("county"),
                category=item.get("category") or item.get("class"),
                type=item.get("type"),
                place_rank=item.get("place_rank"),
                importance=item.get("importance"),
            )
        )
    return out


class Geocoder:
    def __init__(
        self,
        cache_dir: Path = CACHE_DIR,
        audit: ToolCallLog | None = None,
        session: requests.Session | None = None,
        min_interval: float = 1.0,
        timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.audit = audit or ToolCallLog()
        self.session = session or requests.Session()
        self.min_interval = min_interval
        self.timeout = timeout
        self._clock = clock
        self._sleep = sleep
        self._last_request: float | None = None

    def _wait_turn(self) -> None:
        if self._last_request is not None:
            wait = self.min_interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def _fetch(self, query: str, limit: int) -> list[dict[str, Any]]:
        self._wait_turn()
        resp = self.session.get(
            NOMINATIM_URL,
            params={
                "q": query,
                "format": "jsonv2",
                "addressdetails": 1,
                "limit": limit,
                "accept-language": LANGUAGE,
            },
            headers={"User-Agent": USER_AGENT},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def geocode(self, query: str, *, award_id: str | None = None, limit: int = 3) -> GeocodeResult:
        """Look up a place name. Network errors are returned (and logged), not raised."""
        args = {"query": query, "limit": limit}
        path = self.cache_dir / f"{cache_key(query, limit)}.json"
        cached = path.exists()
        error = None
        raw: list[dict[str, Any]] = []
        if not normalize(query):
            error = "empty query"
        elif cached:
            raw = json.loads(path.read_text(encoding="utf-8"))["response"]
        else:
            try:
                raw = self._fetch(query, limit)
            except (requests.RequestException, ValueError) as exc:
                error = f"request failed: {exc}"[:500]
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                rec = {"query": query, "limit": limit, "url": NOMINATIM_URL,
                       "fetched_at": datetime.now(UTC).isoformat(), "response": raw}  # fmt: skip
                path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        result = GeocodeResult(
            query=query, candidates=parse_candidates(raw), cached=cached, error=error
        )
        self.audit.record(
            TOOL_NAME,
            args,
            tool_output(result),
            award_id=award_id,
            cached=cached,
            error=error,
        )
        return result


def tool_output(result: GeocodeResult) -> dict[str, Any]:
    """Compact form returned to the LLM and stored in the audit log."""
    return {
        "query": result.query,
        "error": result.error,
        "candidates": [
            {
                "display_name": c.display_name,
                "lat": round(c.lat, 5),
                "lon": round(c.lon, 5),
                "country_code": c.country_code,
                "us_state_code": c.us_state_code,
                "type": c.type,
            }
            for c in result.candidates
        ],
    }


# Tool definition in the function-calling format Ollama's /api/chat accepts.
GEOCODE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Look up a named place (city, county, park, river, dam, region, or country) and "
            "return up to 3 candidate matches with coordinates, country, and U.S. state code. "
            "Use it when an abstract names a place, to find which U.S. state (if any) it is in."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The place as written, plus any context from the abstract "
                    "that disambiguates it (e.g. 'Harris County, Texas').",
                }
            },
            "required": ["query"],
        },
    },
}


def run_tool(geocoder: Geocoder, arguments: dict[str, Any], award_id: str | None = None) -> str:
    """Execute a geocode tool call from the LLM; returns the JSON string to send back."""
    result = geocoder.geocode(str(arguments.get("query", "")), award_id=award_id)
    return json.dumps(tool_output(result), ensure_ascii=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Geocode place names (cached, rate-limited, logged).")
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    g = Geocoder()
    for q in args.queries:
        r = g.geocode(q, limit=args.limit)
        print(json.dumps(tool_output(r) | {"cached": r.cached}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
