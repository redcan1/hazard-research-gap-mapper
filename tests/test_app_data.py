import pandas as pd

from hazard_gap.app import data as D

REPORT = """# report

## By hazard

| hazard | 228 | CT (0 vs 3.4) |

## Spatial clustering of the gap score

| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |
|---|---|---|---|---|---|---|
| all | 49 | 0.433 | -0.021 | 4.74 | 0.001 | LL: IA, IL |
| wildfire | 49 | -0.065 | -0.021 | -0.49 | 0.322 | LL: NM |
| tornado | | skipped (20 projects) | | | | |

## Caveats
| all | 49 | 9.9 | 0 | 0 | 0.5 | not a clustering row |
"""


def test_moran_by_hazard_reads_only_the_clustering_table():
    assert D.moran_by_hazard(REPORT) == {
        "all": {"n": 49, "moran_i": 0.433, "p": 0.001},
        "wildfire": {"n": 49, "moran_i": -0.065, "p": 0.322},
    }


def test_award_url_only_for_nsf_ids():
    assert D.award_url("1760653") == "https://www.nsf.gov/awardsearch/show-award/?AWD_ID=1760653"
    assert D.award_url("sbir-0a1b2c3d4e5f") is None


def test_hazards_in_lists_all_first_and_drops_empty_hazards():
    t = pd.DataFrame(
        {"hazard": ["all", "flood", "winter_storm", "drought"], "observed": [5, 3, 0, 2]}
    )
    assert D.hazards_in(t) == ["all", "drought", "flood"]


def test_state_projects_uses_counted_ids_and_filters_by_hazard():
    ids = {"by_state": {"MO": ["1000001", "1000002"]},
           "project_award_ids": {"1000001": ["1000001", "1000009"]}}  # fmt: skip
    ex = {
        "1000001": {"hazard_types": ["flood"], "primary_hazard": "flood",
                    "geographic_focus": [{"name": "St. Louis", "us_state_codes": ["mo"]},
                                         {"name": "Iowa", "us_state_codes": ["IA"]}]},
        "1000002": {"hazard_types": ["earthquake"], "primary_hazard": "earthquake",
                    "geographic_focus": [{"name": "New Madrid", "us_state_codes": ["MO"]}]},
    }  # fmt: skip
    awards = {"1000001": {"title": " Flood A ", "startDate": "01/01/2019"},
              "1000002": {"title": "Quake B", "startDate": "01/01/2022"}}  # fmt: skip
    all_ = D.state_projects("MO", "all", ids, ex, awards)
    assert all_["award_id"].tolist() == ["1000002", "1000001"]  # newest first
    flood = D.state_projects("MO", "flood", ids, ex, awards)
    assert flood.to_dict("records") == [{
        "award_id": "1000001", "award_ids": ["1000001", "1000009"], "title": "Flood A",
        "start_year": 2019, "primary_hazard": "flood", "hazards": "flood",
        "places": "St. Louis", "url": D.award_url("1000001"),
    }]  # fmt: skip
    assert D.state_projects("TX", "all", ids, ex, awards).empty


def test_abstract_is_trimmed_at_a_word():
    text = D.abstract_of({"abstractText": "word " * 400}, max_chars=50)
    assert text.endswith(" ...") and len(text) <= 54


def test_artifacts_report_missing_files(tmp_path):
    art = D.Artifacts(tag="m_v9", processed=tmp_path, results=tmp_path, awards=tmp_path / "a.jsonl")
    assert {p.name for p in art.missing()} == {
        "gap_state_m_v9.csv", "gap_state_award_ids_m_v9.json", "extractions_m_v9.jsonl", "a.jsonl",
    }  # fmt: skip


def test_available_runs_and_flagged_states(tmp_path):
    import pandas as pd

    from hazard_gap.app import data as D

    proc, res = tmp_path / "processed", tmp_path / "results"
    proc.mkdir()
    res.mkdir()
    awards = tmp_path / "awards.jsonl"
    awards.write_text("", encoding="utf-8")
    for tag in ("qwen2.5_7b_v4a1",):  # only the agent run is complete
        for p in D.Artifacts(tag, proc, res, awards).missing():
            p.write_text("", encoding="utf-8")
    (proc / "gap_state_qwen2.5_7b_v4.csv").write_text("", encoding="utf-8")
    assert D.available_runs(proc, res, awards) == ["qwen2.5_7b_v4a1"]
    t = pd.DataFrame({"code": ["IL", "MO", "CA", "IL"], "hazard": ["all", "all", "all", "flood"],
                      "flag_gap": [True, True, False, False]})  # fmt: skip
    assert D.flagged_states(t) == ["IL", "MO"]
    assert D.flagged_states(t, "flood") == []
