import json

from hazard_gap.collect import usaspending as us


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class FakeSession:
    """Serves two pages for any query and records the request bodies."""

    def __init__(self, pages):
        self.pages, self.bodies = pages, []

    def post(self, url, json=None, timeout=None):
        self.bodies.append(json)
        return FakeResponse(self.pages[json["page"] - 1])


def row(aid, desc, gid=None, start="2023-03-01"):
    return {"Award ID": aid, "Description": desc, "Start Date": start, "End Date": "2025-02-28",
            "Recipient Name": "SOME UNIVERSITY", "Place of Performance State Code": "ca",
            "CFDA Number": "15.807", "Award Amount": 1000.0,
            "generated_internal_id": gid or f"ASST_{aid}"}  # fmt: skip


LONG = "X" * 300


def test_download_follows_pages_caches_and_skips_done_queries(tmp_path):
    pages = [
        {"results": [row("A1", LONG)], "page_metadata": {"hasNext": True}},
        {"results": [row("A2", LONG)], "page_metadata": {"hasNext": False}},
    ]
    s = FakeSession(pages)
    n = us.download_query("usgs", "flood", raw_dir=tmp_path, session=s, pause=0)
    assert n == 2 and [b["page"] for b in s.bodies] == [1, 2]
    body = s.bodies[0]["filters"]
    assert body["keywords"] == ["flood"] and body["award_type_codes"] == us.GRANT_TYPES
    assert body["agencies"][0]["name"] == "U.S. Geological Survey"
    d = us.query_dir("usgs", "flood", us.START, us.END, tmp_path)
    assert json.loads((d / "query.json").read_text())["records"] == 2
    s2 = FakeSession(pages)
    assert us.download_query("usgs", "flood", raw_dir=tmp_path, session=s2) == 2
    assert s2.bodies == []  # cached


def test_build_dedupes_filters_and_maps_fields():
    title_desc = ("PROJECT TITLE: LIQUEFACTION HAZARD MAPPING IN SEATTLEPROJECT PERIOD: 1 1 2024 "
                  "THROUGH 12 31 2024 EARTHQUAKE SHAKING AND LIQUEFACTION " + LONG)  # fmt: skip
    rows = [
        ("usgs", row("G1", title_desc, gid="g1")),
        ("usgs", row("G1", title_desc, gid="g1")),  # same award from another keyword query
        ("noaa", row("N1", "PURPOSE: FLOODING OF COASTAL ROADS. " + LONG)),
        ("noaa", row("N2", "FLOOD")),  # too short
        ("noaa", row("N3", "FISHERIES MANAGEMENT " + LONG)),  # server matched another field
    ]
    recs, stats = us.build_records(rows)
    assert [r["id"] for r in recs] == ["noaa-N1", "usgs-G1"]
    assert stats["too_short:noaa"] == 1 and stats["no_keyword_in_description:noaa"] == 1
    g = recs[1]
    assert g["title"] == "LIQUEFACTION HAZARD MAPPING IN SEATTLE"
    assert g["startDate"] == "03/01/2023" and g["popStateCode"] == "CA"
    assert g["keywords"] == ["earthquake"] and recs[0]["title"] == ""
    assert recs[0]["keywords"] == ["flood", "flooding"]  # word-start match, as for SBIR


def test_description_decodes_html_entities():
    row = {"Description": "  ML BASED &QUOT;NOWCASTS&QUOT; OF FIRE; KA&#699;U; A &GT; B; &BOGUS; "}
    assert us.description(row) == 'ML BASED "NOWCASTS" OF FIRE; KAʻU; A > B; &BOGUS;'
