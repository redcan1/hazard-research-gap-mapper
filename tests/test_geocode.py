import json

import requests

from hazard_gap.agent import geocode as gc
from hazard_gap.agent.audit import ToolCallLog

GLEN_CANYON = {
    "lat": "36.9371150", "lon": "-111.4841507", "category": "waterway", "type": "dam",
    "place_rank": 20, "importance": 0.41, "name": "Glen Canyon Dam",
    "display_name": "Glen Canyon Dam, Coconino County, Arizona, United States",
    "address": {"county": "Coconino County", "state": "Arizona", "ISO3166-2-lvl4": "US-AZ",
                "country": "United States", "country_code": "us"},
}  # fmt: skip
SAN_JUAN = {
    "lat": "18.46", "lon": "-66.10", "name": "San Juan", "display_name": "San Juan, Puerto Rico",
    "address": {"country": "Puerto Rico", "country_code": "pr"},
}  # fmt: skip
LIMA = {
    "lat": "-12.06", "lon": "-77.04", "name": "Lima", "display_name": "Lima, Peru",
    "address": {"ISO3166-2-lvl4": "PE-LIM", "country": "Peru", "country_code": "pe"},
}  # fmt: skip


class FakeResp:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status}")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def make(tmp_path, responses, clock=None):
    clock = clock or FakeClock()
    session = FakeSession(responses)
    g = gc.Geocoder(
        cache_dir=tmp_path / "cache", audit=ToolCallLog(tmp_path / "log.jsonl"),
        session=session, clock=clock.now, sleep=clock.sleep,
    )  # fmt: skip
    return g, session, clock


def test_state_codes_from_osm_addresses():
    assert gc.us_state_code(GLEN_CANYON) == "AZ"
    assert gc.us_state_code(SAN_JUAN) == "PR"
    assert gc.us_state_code(LIMA) is None
    assert gc.us_state_code({"address": {}}) is None


def test_geocode_parses_caches_and_logs(tmp_path):
    g, session, _ = make(tmp_path, [FakeResp([GLEN_CANYON])])
    r = g.geocode("Glen Canyon Dam", award_id="2241893")
    assert r.best.us_state_code == "AZ" and r.best.county == "Coconino County"
    assert not r.cached and r.error is None
    assert session.calls[0]["headers"]["User-Agent"] == gc.USER_AGENT
    assert session.calls[0]["params"]["addressdetails"] == 1

    # Same query, different spacing/case: served from cache, no new request.
    r2 = g.geocode("  glen  canyon DAM ", award_id="2241893")
    assert r2.cached and r2.best.us_state_code == "AZ"
    assert len(session.calls) == 1

    entries = g.audit.read()
    assert [e["cached"] for e in entries] == [False, True]
    assert entries[0]["tool"] == gc.TOOL_NAME and entries[0]["award_id"] == "2241893"
    assert entries[0]["result"]["candidates"][0]["us_state_code"] == "AZ"


def test_requests_are_rate_limited(tmp_path):
    g, _, clock = make(tmp_path, [FakeResp([LIMA]), FakeResp([SAN_JUAN])])
    g.geocode("Lima")
    clock.t += 0.25
    g.geocode("San Juan")
    assert clock.slept == [0.75]


def test_errors_are_returned_logged_and_not_cached(tmp_path):
    g, session, _ = make(
        tmp_path, [requests.ConnectionError("down"), FakeResp([], status=503), FakeResp([LIMA])]
    )
    r = g.geocode("Lima")
    assert r.error and "down" in r.error and r.candidates == []
    assert g.geocode("Lima").error  # HTTP 503
    assert g.geocode("Lima").best.country_code == "pe"  # retried, not served a cached failure
    assert len(session.calls) == 3
    assert [bool(e["error"]) for e in g.audit.read()] == [True, True, False]


def test_empty_query_makes_no_request(tmp_path):
    g, session, _ = make(tmp_path, [])
    assert g.geocode("   ").error == "empty query"
    assert session.calls == []


def test_run_tool_returns_json_for_the_llm(tmp_path):
    g, _, _ = make(tmp_path, [FakeResp([SAN_JUAN, LIMA])])
    out = json.loads(gc.run_tool(g, {"query": "San Juan"}, award_id="1"))
    assert [c["us_state_code"] for c in out["candidates"]] == ["PR", None]
    assert gc.GEOCODE_TOOL["function"]["name"] == gc.TOOL_NAME
