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
