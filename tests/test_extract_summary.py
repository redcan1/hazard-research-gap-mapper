from hazard_gap.extract import summary as S


def rec(i, hz, states=(), primary=None, copied=None, failed=False):
    ex = None if failed else {
        "is_hazard_research": hz, "primary_hazard": primary,
        "hazard_types": [primary] if primary else [],
        "geographic_focus": [{"name": "X", "us_state_codes": list(states)}] if states else [],
    }  # fmt: skip
    return {"id": i, "extraction": ex, "copied_from": copied}


def test_summarize_counts_by_agency_program_and_site_state():
    awards = {
        "noaa-1": {"id": "noaa-1", "source": "usaspending", "agency": "NOAA", "cfdaNumber": "11.431",
                   "abstractText": "A", "popStateCode": "CA"},
        "noaa-2": {"id": "noaa-2", "source": "usaspending", "agency": "NOAA", "cfdaNumber": "11.431",
                   "abstractText": "A", "popStateCode": "CA"},
        "usgs-1": {"id": "usgs-1", "source": "usaspending", "agency": "USGS", "cfdaNumber": "15.807",
                   "abstractText": "B", "popStateCode": "WA"},
        "usgs-2": {"id": "usgs-2", "source": "usaspending", "agency": "USGS", "cfdaNumber": "15.807",
                   "abstractText": "C"},
    }  # fmt: skip
    rows = [
        rec("noaa-1", True, ["CA"], "flood"),
        rec("noaa-2", True, ["CA"], "flood", copied="noaa-1"),
        rec("usgs-1", True, ["OR"], "earthquake"),
        rec("usgs-2", False, failed=True),
    ]
    s = S.summarize(rows, awards)
    assert s["status"]["ok"] == 3 and s["status"]["failed"] == 1
    assert s["status"]["copied from an identical input"] == 1
    assert s["projects"] == 2 and s["hz_projects"] == 2  # noaa-1/2 share text
    assert s["groups"]["source"]["NOAA"] == 2 and s["positives"]["program"]["CFDA 15.807"] == 1
    assert s["primary"]["flood"] == 2 and s["states"]["CA"] == 2
    assert s["site"]["located, with a site state"] == 3
    assert s["site"]["site state among the model's states"] == 2  # usgs-1 is WA vs OR
    md = S.format_report(s, S.PROJECT_ROOT / "x.jsonl", S.PROJECT_ROOT / "a.jsonl", "m", "v4")
    assert "Unvalidated model output" in md and "| CFDA 11.431 | 2 | 2 | 100% |" in md
