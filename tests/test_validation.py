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


def test_verify_order_is_fixed_and_independent_of_input_order():
    ids = [str(i) for i in range(100)]
    a = sets.verify_order(ids)
    assert a == sets.verify_order(list(reversed(ids)))
    assert sorted(a) == sorted(ids) and a != sorted(ids)


def test_key_field_labels_skip_sectors_and_research_types():
    L = {
        "1": sets.HumanLabel(id="1", is_hazard_research=True, primary_hazard="flood",
                             hazard_types=["flood"], us_state_codes=["TX"], fields="key"),
        "2": sets.HumanLabel(id="2", is_hazard_research=True, primary_hazard="wildfire",
                             hazard_types=["wildfire"], infrastructure_sectors=["power_grid"],
                             research_types=["modeling"]),
    }  # fmt: skip
    pred = {"is_hazard_research": True, "primary_hazard": "flood", "hazard_types": ["flood"],
            "infrastructure_sectors": ["water"], "research_types": ["sensing"],
            "geographic_focus": [{"us_state_codes": ["TX"]}]}  # fmt: skip
    s = sc.score(L, {"1": pred, "2": {**pred, "infrastructure_sectors": ["power_grid"]}})
    assert s["n_key_only"] == 1
    # Only item 2 counts for sectors: its power_grid is a hit, item 1's "water" is not a miss.
    assert s["infrastructure_sectors"]["n"] == 1
    assert s["infrastructure_sectors"]["micro"]["fp"] == 0
    assert s["us_state_codes"]["n"] == 2
    report = sc.format_report(sc.score({"1": L["1"]}, {"1": pred}), "t")
    assert "Sectors" not in report and "Research type" not in report and "U.S. states" in report


def test_compare_annotator_scores_llm_labels_against_human_and_drops_contaminated():
    human = {
        "1644500": sets.HumanLabel(id="1644500", is_hazard_research=True, primary_hazard="wildfire",
                                   hazard_types=["wildfire"]),
        "2": sets.HumanLabel(id="2", is_hazard_research=True, primary_hazard="flood",
                             hazard_types=["flood"], us_state_codes=["LA"], fields="key"),
        "3": sets.HumanLabel(id="3", is_hazard_research=False, fields="key"),
        "4": sets.HumanLabel(id="4", is_hazard_research=False, fields="key"),  # Claude lacks it
    }  # fmt: skip
    claude = {
        i: sets.HumanLabel(id=i, is_hazard_research=True, primary_hazard="flood",
                           hazard_types=["flood"], us_state_codes=["LA", "MS"],
                           annotator="claude-opus-5-5")
        for i in ("1644500", "2", "3")
    }  # fmt: skip
    s, excluded = sc.compare_annotator(human, claude, "claude-opus-5-5")
    assert excluded == ["1644500"] and s["n_labeled"] == 2
    assert s["is_hazard_research"]["accuracy"] == 0.5  # item 3: Claude yes, human no
    assert s["primary_hazard"]["accuracy"] == 1.0
    m = s["us_state_codes_hazard"]["micro"]
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 0)


def test_recheck_note_lists_revised_labels():
    HumanLabel, recheck_note = sets.HumanLabel, sc.recheck_note

    a = HumanLabel(id="1", is_hazard_research=False, notes="x [Rechecked 2026-12-30 ...]")
    b = HumanLabel(id="2", is_hazard_research=True, primary_hazard="flood", hazard_types=["flood"])
    assert recheck_note({"2": b}) == ""
    note = recheck_note({"1": a, "2": b})
    assert "1 label(s)" in note and ": 1." in note


def test_draw_test_samples_projects_outside_excluded_ones():
    awards = [
        {"id": "1", "title": "A", "abstractText": "same text"},
        {"id": "2", "title": "A", "abstractText": "same text"},  # sibling of 1
        {"id": "3", "title": "B", "abstractText": "other"},
        {"id": "4", "title": "C", "abstractText": "third"},
        {"id": "5", "title": "D", "abstractText": "fourth"},
    ]
    out = sets.draw_test(awards, exclude_ids={"2"}, seed=0, size=3)
    assert sorted(a["id"] for a in out) == ["3", "4", "5"]  # project {1, 2} excluded via sibling
    again = sets.draw_test(list(reversed(awards)), exclude_ids={"2"}, seed=0, size=3)
    assert [a["id"] for a in again] == [a["id"] for a in out]  # independent of input order
