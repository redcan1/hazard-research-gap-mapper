import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from hazard_gap.analysis import coverage, gap, nri


def row(i, states, hazards=("flood",), hazard=True, failed=False):
    if failed:
        return {"id": str(i), "extraction": None}
    return {
        "id": str(i),
        "extraction": {
            "is_hazard_research": hazard,
            "hazard_types": list(hazards),
            "geographic_focus": [{"name": "x", "level": "state", "us_state_codes": list(states)}],
        },
    }


def test_state_coverage_counts_and_filters():
    rows = [
        row(1, ["TX", "la"], hazards=["flood", "hurricane"]),
        row(2, ["TX"], hazards=["wildfire"]),
        row(3, ["TX"], hazard=False),  # not hazard research
        row(4, ["PR"]),  # territory: excluded
        row(5, [], hazards=["flood"]),  # no location
        row(6, ["CA"], hazards=["other"]),  # no mapped hazard
        row(7, [], failed=True),
    ]
    counts, stats = coverage.state_coverage(rows)
    assert counts.loc["TX", "n_all"] == 2 and counts.loc["LA", "n_all"] == 1
    assert counts.loc["TX", "n_flood"] == 1 and counts.loc["TX", "n_wildfire"] == 1
    assert counts.loc["LA", "n_hurricane"] == 1
    assert counts.loc["CA", "n_all"] == 0
    assert stats == {**stats, "awards": 7, "failed": 1, "hazard_research": 5,
                     "located_us_state": 3, "counted": 2}  # fmt: skip
    assert stats["award_ids_by_state"]["TX"] == ["1", "2"]


def test_load_nri_states_maps_hazards(tmp_path):
    cols = {f"{p}_EALT": [1.0, 2.0, 5.0] for ps in nri.HAZARD_TO_NRI.values() for p in ps}
    cols["HAIL_EALT"] = [100.0, 100.0, 100.0]
    df = pd.DataFrame({"STATE": ["Texas", "Alaska", "Puerto Rico"], "STATEABBRV": ["TX", "AK", "PR"],
                       "STATEFIPS": ["48", "2", "72"], "POPULATION": [1, 2, 3],
                       "EAL_VALT": [999.0, 999.0, 999.0], **cols})  # fmt: skip
    df.loc[0, "CFLD_EALT"] = np.nan  # missing -> 0
    p = tmp_path / "nri.csv"
    df.to_csv(p, index=False)
    out = nri.load_nri_states(p)
    assert list(out.index) == ["AK", "TX"]  # territory dropped, sorted
    assert out.loc["AK", "fips"] == "02"
    assert out.loc["TX", "eal_flood"] == 1.0  # IFLD 1 + CFLD NaN
    assert out.loc["AK", "eal_winter_storm"] == 6.0  # WNTW + ISTM + CWAV
    n_prefixes = sum(len(v) for v in nri.HAZARD_TO_NRI.values())
    assert out.loc["AK", "eal_all"] == 2.0 * n_prefixes  # hail not included
    assert out.loc["AK", "eal_nri_composite"] == 999.0


def test_gap_table_and_flags():
    counts = pd.Series({"A": 0, "B": 10, "C": 90})
    eal = pd.Series({"A": 50.0, "B": 25.0, "C": 25.0})
    t = gap.gap_table(counts, eal)
    assert t["expected"].tolist() == [50.0, 25.0, 25.0]
    assert t.loc["A", "gap"] == pytest.approx(math.log(1 / 51))
    assert t.loc["C", "gap"] > 0
    flags = gap.flag_gaps(t)
    assert flags.tolist() == [True, False, False]
    # tiny expectations are never flagged
    small = gap.gap_table(pd.Series({"A": 0, "B": 4}), pd.Series({"A": 0.5, "B": 99.5}))
    assert not gap.flag_gaps(small, top_frac=0.5).loc["A"]


def test_morans_detects_clustering_on_grid():
    cells = [(i, j) for i in range(6) for j in range(6)]
    gdf = gpd.GeoDataFrame(
        geometry=[box(i, j, i + 1, j + 1) for i, j in cells],
        index=[f"S{i}{j}" for i, j in cells],
    )
    w = gap.queen_weights(gdf)
    clustered = pd.Series({f"S{i}{j}": float(i < 3) for i, j in cells})
    m = gap.morans(clustered, w, permutations=199)
    assert m["I"] > 0.5 and m["p_sim"] < 0.05
    assert set(m["local"]["cluster"]) <= {"HH", "LL", "HL", "LH", "ns"}


def test_fractional_counts_split_multi_state_awards():
    rows = [row(1, ["TX", "LA", "MS", "AL", "FL"]), row(2, ["TX"])]
    counts, stats = coverage.state_coverage(rows)
    assert counts.loc["TX", "n_all"] == 2
    assert counts.loc["TX", "w_all"] == pytest.approx(1.2)
    assert counts["w_all"].sum() == pytest.approx(2.0)
    assert stats["counted_5plus_states"] == 1 and stats["attributions_5plus_states"] == 5


def test_project_key_groups_identical_abstracts():
    from hazard_gap.corpus import project_groups, project_members

    awards = [
        {"id": "2", "abstractText": "2000002\r\nStudy  of floods."},
        {"id": "1", "abstractText": "study of FLOODS."},
        {"id": "3", "abstractText": "Study of fires."},
        {"id": "4", "abstractText": ""},
        {"id": "5", "abstractText": "  "},
    ]
    key_of = project_groups(awards)
    assert key_of["1"] == key_of["2"] != key_of["3"]
    assert key_of["4"] != key_of["5"]  # empty abstracts are not grouped together
    assert sorted(project_members(key_of).values()) == [["1", "2"], ["3"], ["4"], ["5"]]


def test_collapse_to_projects_counts_each_project_once():
    rows = [
        row(10, ["TX"], failed=True),  # failed sibling: skipped as representative
        row(11, ["TX"]),
        row(12, ["TX", "LA"]),  # sibling disagrees on states
        row(20, ["CA"]),
        row(21, ["CA"], hazard=False),  # sibling disagrees on is-hazard
        row(30, ["OR"]),
        row(40, [], failed=True),  # all-failed project kept, still counts as failed
    ]
    key_of = {"10": "a", "11": "a", "12": "a", "20": "b", "21": "b", "30": "c", "40": "d"}
    proj, stats = coverage.collapse_to_projects(rows, key_of)
    assert [r["id"] for r in proj] == ["11", "20", "30", "40"]
    assert proj[0]["project_award_ids"] == ["10", "11", "12"]
    assert stats == {**stats, "awards": 7, "projects": 4, "multi_award_projects": 2,
                     "awards_in_multi_award_projects": 5, "sibling_projects_compared": 2,
                     "sibling_disagree_is_hazard": 1, "sibling_disagree_states": 1}  # fmt: skip

    counts, cstats = coverage.state_coverage(proj)
    assert counts.loc["TX", "n_all"] == 1 and counts.loc["LA", "n_all"] == 0
    assert counts.loc["CA", "n_all"] == 1
    assert cstats["failed"] == 1
    assert cstats["project_award_ids"]["11"] == ["10", "11", "12"]
    award_counts, _ = coverage.state_coverage(rows)
    assert award_counts.loc["TX", "n_all"] == 2  # per-award counting double-counts the project


def test_states_override_replaces_model_states():
    rows = [row(1, ["CO"]), row(2, ["TX"]), row(3, [], hazards=["flood"])]
    counts, stats = coverage.state_coverage(rows, states_override={"1": {"AZ"}, "3": {"AK", "PR"}})
    assert counts.loc["AZ", "n_all"] == 1 and counts.loc["CO", "n_all"] == 0
    assert counts.loc["TX", "n_all"] == 1  # not overridden
    assert counts.loc["AK", "n_all"] == 1  # PR dropped: not one of the 50 states + DC
    assert stats["located_us_state"] == 3


def test_compare_summary_and_paired_agreement():
    from hazard_gap.analysis import compare

    base = [
        row(1, ["TX"]),
        row(2, ["CO", "UT", "WY", "NV", "ID"]),
        row(3, ["CA"]),
        row(4, [], failed=True),
    ]
    new = [row(1, ["TX"]), row(2, ["UT"]), row(3, ["CA"], hazard=False), row(4, ["OR"])]
    s = compare.extraction_summary(base)
    assert (s["projects"], s["failed"], s["hazard_research"], s["located"]) == (4, 1, 3, 3)
    assert s["located_5plus_states"] == 1
    p = compare.paired(base, new)
    assert p["common"] == 3
    assert p["flips"][(True, True)] == 2 and p["flips"][(True, False)] == 1
    assert (p["both_hazard_located_either"], p["same_states"]) == (2, 1)


def test_project_dollars_sum_member_awards_and_split_across_states():
    a = row(1, ["TX", "LA"]) | {"project_award_ids": ["1", "7"]}
    b = row(2, ["TX"])
    amounts = {"1": 300.0, "7": 100.0, "2": 50.0}
    dol = coverage.project_dollars([a, b], amounts)
    assert dol == {"1": 400.0, "2": 50.0}
    counts, _ = coverage.state_coverage([a, b], weights={"d_all": dol})
    assert counts.loc["TX", "d_all"] == pytest.approx(250.0)
    assert counts.loc["LA", "d_all"] == pytest.approx(200.0)
    assert counts["d_all"].sum() == pytest.approx(450.0)


def test_gap_table_pseudo_count_replaces_plus_one():
    t = gap.gap_table(
        pd.Series({"A": 0.0, "B": 1000.0}), pd.Series({"A": 1.0, "B": 1.0}), pseudo=500
    )
    assert t.loc["A", "gap"] == pytest.approx(math.log(500 / 1000))
    assert t.loc["B", "gap"] == pytest.approx(math.log(1500 / 1000))


def test_source_helpers_for_multi_source_runs():
    from hazard_gap.analysis import run

    assert run.source_of({"source": "NSF"}) == "nsf"
    assert run.source_of({"id": "2212345"}) == "nsf"
    assert run.source_of({"source": "usaspending", "agency": "NOAA"}) == "noaa"
    assert run.source_of({"source": "sbir"}) == "sbir"
    assert run.source_of(None) == "unknown"
    assert run.award_amount({"estimatedTotalAmt": "1500.5"}) == 1500.5
    assert run.award_amount({"awardAmount": 2000}) == 2000.0
    assert run.award_amount({"estimatedTotalAmt": ""}) is None
    assert run.in_window(2022, 2022, 2025) and not run.in_window(2021, 2022, 2025)
    assert run.in_window(2030, 2022, None) and not run.in_window(None, 2022, None)
    assert run.in_window(None, None, None)
    assert run.output_suffix(None, None, ["nsf"]) == ""
    assert run.output_suffix(2022, 2025, ["nsf"]) == "_2022-2025"
    assert run.output_suffix(2022, None, ["nsf", "noaa", "usgs"]) == "_2022-_nsf+noaa+usgs"
