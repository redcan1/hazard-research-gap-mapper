import math

import pytest

from hazard_gap.validation import score as sc
from hazard_gap.validation import sets


def award(i):
    return {
        "id": str(i),
        "title": f"T{i}",
        "abstractText": f"abstract {i}",
        "startDate": "01/01/2020",
    }


def test_sets_are_disjoint_and_dev_matches_runner_draw():
    import random

    awards = [award(i) for i in range(500)]
    dev, gold = sets.draw_sets(awards)
    assert len(dev) == 50 and len(gold) == 100
    assert not {a["id"] for a in dev} & {a["id"] for a in gold}
    # Same draw as `extract.run --sample 50 --seed 42`.
    assert dev == random.Random(42).sample(awards, 50)


def test_save_label_upserts(tmp_path):
    p = tmp_path / "labels.jsonl"
    sets.save_label(p, sets.HumanLabel(id="2", is_hazard_research=False))
    sets.save_label(p, sets.HumanLabel(id="1", is_hazard_research=True, primary_hazard="flood",
                                       us_state_codes=["tx", "TX", "la"]))  # fmt: skip
    sets.save_label(p, sets.HumanLabel(id="2", is_hazard_research=True, primary_hazard="wildfire"))
    labels = sets.load_labels(p)
    assert list(labels) == ["1", "2"]
    assert labels["1"].us_state_codes == ["LA", "TX"]
    assert labels["2"].primary_hazard == "wildfire"
    assert labels["2"].guide_version == sets.GUIDE_VERSION


def test_wilson_interval():
    lo, hi = sc.wilson(80, 100)
    assert 0.70 < lo < 0.72 and 0.86 < hi < 0.88
    assert all(math.isnan(x) for x in sc.wilson(0, 0))


def test_score_counts_failures_against_model():
    L = {
        "1": sets.HumanLabel(id="1", is_hazard_research=True, primary_hazard="flood", hazard_types=["flood"],
                             infrastructure_sectors=["water"], us_state_codes=["TX"]),
        "2": sets.HumanLabel(id="2", is_hazard_research=False),
        "3": sets.HumanLabel(id="3", is_hazard_research=True, primary_hazard="wildfire",
                             hazard_types=["wildfire"]),
    }  # fmt: skip
    P = {
        "1": {"is_hazard_research": True, "primary_hazard": "flood", "hazard_types": ["flood"],
              "infrastructure_sectors": ["water", "military"], "research_types": [],
              "geographic_focus": [{"name": "Texas", "level": "state", "us_state_codes": ["TX"]}]},
        "2": {"is_hazard_research": True, "primary_hazard": "drought", "hazard_types": ["drought"],
              "infrastructure_sectors": [], "research_types": [], "geographic_focus": []},
        "3": None,  # failed extraction
    }  # fmt: skip
    s = sc.score(L, P)
    assert s["n_failed_extractions"] == 1 and s["failed_ids"] == ["3"]
    b = s["is_hazard_research"]
    assert (b["tp"], b["fp"], b["fn"]) == (1, 1, 1)
    assert b["accuracy"] == pytest.approx(1 / 3)
    assert s["primary_hazard"]["accuracy"] == pytest.approx(0.5)
    mil = s["infrastructure_sectors"]["per_class"]["military"]
    assert (mil["tp"], mil["fp"]) == (0, 1)
    assert s["us_state_codes"]["micro"]["f1"] == pytest.approx(1.0)
    report = sc.format_report(s, "t")
    assert "Is hazard research" in report and "military" in report


def test_labels_path_separates_annotators(tmp_path):
    assert sets.labels_path("gold", tmp_path).name == "gold_labels.jsonl"
    p = sets.labels_path("gold", tmp_path, annotator="claude-opus-5-5")
    assert p.name == "gold_labels_claude-opus-5-5.jsonl"
    sets.save_label(
        p, sets.HumanLabel(id="1", is_hazard_research=False, annotator="claude-opus-5-5")
    )
    assert sets.load_labels(p)["1"].annotator == "claude-opus-5-5"
    assert sets.HumanLabel(id="2", is_hazard_research=False).annotator == "human"


def test_location_scored_on_reference_positive_items():
    L = {
        "1": sets.HumanLabel(id="1", is_hazard_research=True, primary_hazard="flood",
                             hazard_types=["flood"], us_state_codes=["TX"]),
        "2": sets.HumanLabel(id="2", is_hazard_research=False),  # location left empty
    }  # fmt: skip
    geo = lambda c: [{"name": c, "level": "state", "us_state_codes": [c]}]
    P = {
        "1": {**sc.EMPTY_PRED, "is_hazard_research": True, "primary_hazard": "flood",
              "hazard_types": ["flood"], "geographic_focus": geo("TX")},
        "2": {**sc.EMPTY_PRED, "geographic_focus": geo("CO")},
    }  # fmt: skip
    s = sc.score(L, P)
    assert s["us_state_codes"]["micro"]["precision"] == pytest.approx(0.5)
    assert s["us_state_codes_hazard"]["micro"]["f1"] == pytest.approx(1.0)
    assert s["has_us_location_hazard"]["n"] == 1


def test_sectors_and_research_types_scored_on_reference_positive_items():
    L = {
        "1": sets.HumanLabel(id="1", is_hazard_research=True, primary_hazard="flood",
                             hazard_types=["flood"], research_types=["modeling"],
                             infrastructure_sectors=["water"]),
        "2": sets.HumanLabel(id="2", is_hazard_research=False),  # fields left empty
    }  # fmt: skip
    P = {
        "1": {**sc.EMPTY_PRED, "is_hazard_research": True, "primary_hazard": "flood",
              "hazard_types": ["flood"], "research_types": ["modeling"],
              "infrastructure_sectors": ["water"]},
        "2": {**sc.EMPTY_PRED, "research_types": ["basic_science"],
              "infrastructure_sectors": ["military"]},
    }  # fmt: skip
    s = sc.score(L, P)
    assert s["research_types"]["micro"]["precision"] == pytest.approx(0.5)
    assert s["research_types_hazard"]["micro"]["f1"] == pytest.approx(1.0)
    assert s["infrastructure_sectors_hazard"]["n"] == 1
    assert "Research types, reference-positive items (n=1)" in sc.format_report(s, "t")
