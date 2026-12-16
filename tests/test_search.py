import json

from hazard_gap.agent import search as sr
from hazard_gap.agent.audit import ToolCallLog

AWARDS = [
    {"id": "1", "title": "Reservoir dead pool and hydropower under drought",
     "abstractText": "1000001\r\nWe model dead pool risk at Glen Canyon Dam and Lake Powell.",
     "startDate": "09/01/2022", "awardeeName": "Some University"},
    {"id": "2", "title": "Hydropower operations during drought",
     "abstractText": "Drought reduces hydropower; we study reservoir operations in the Colorado basin.",
     "startDate": "01/01/2019"},
    {"id": "3", "title": "Post-wildfire carbon at H.J. Andrews",
     "abstractText": "Wildfire burned the H.J. Andrews Experimental Forest in Oregon.",
     "startDate": "06/01/2024"},
    {"id": "4", "title": "Coral reef runoff after Hurricane Harvey",
     "abstractText": "Flood runoff from Harvey reached the Flower Garden Banks.",
     "startDate": "01/01/2018"},
]  # fmt: skip


def test_tokenize_drops_stopwords_and_keeps_hyphenated_terms():
    assert sr.tokenize("The post-wildfire carbon of a forest") == [
        "post-wildfire",
        "carbon",
        "forest",
    ]


def test_bm25_ranks_relevant_awards_first():
    idx = sr.BM25Index(AWARDS)
    hits = idx.search("hydropower drought reservoir", k=3)
    assert {h.award_id for h in hits} == {"1", "2"}  # 3 and 4 share no terms: no hit
    assert {h.award_id: h.start_year for h in hits}["1"] == 2022
    hit1 = next(h for h in hits if h.award_id == "1")
    assert "1000001" not in hit1.snippet and hit1.snippet.startswith("We model")


def test_results_leave_out_institution():
    hit = sr.BM25Index(AWARDS).search("dead pool")[0]
    assert set(hit.model_dump()) == {
        "award_id",
        "title",
        "start_year",
        "score",
        "snippet",
        "same_abstract_ids",
    }


def test_more_like_excludes_itself():
    hits = sr.BM25Index(AWARDS).more_like("1", k=2)
    assert hits[0].award_id == "2"
    assert "1" not in {h.award_id for h in hits}


def test_snippet_centers_on_query_terms():
    text = " ".join(["filler"] * 200) + " the Glen Canyon Dam dead pool " + " ".join(["more"] * 200)
    s = sr.snippet(text, {"glen", "canyon", "dam"}, width=80)
    assert "Glen Canyon Dam" in s and s.startswith("…")


def test_tool_logs_excludes_current_award_and_clamps_k(tmp_path):
    log = ToolCallLog(tmp_path / "log.jsonl")
    tool = sr.RelatedAbstractSearch(sr.BM25Index(AWARDS), audit=log)
    out = json.loads(sr.run_tool(tool, {"query": "hydropower drought", "k": 50}, award_id="1"))
    assert [r["award_id"] for r in out["results"]] == ["2"]
    entry = log.read()[0]
    assert entry["tool"] == sr.TOOL_NAME and entry["award_id"] == "1"
    assert entry["args"]["k"] == sr.MAX_K
    assert entry["result"]["results"][0]["award_id"] == "2"


def test_empty_query_is_an_error_not_a_crash(tmp_path):
    tool = sr.RelatedAbstractSearch(sr.BM25Index(AWARDS), audit=ToolCallLog(tmp_path / "l.jsonl"))
    out = tool("the of and")
    assert out["error"] == "empty query" and out["results"] == []
    assert sr.SEARCH_TOOL["function"]["name"] == sr.TOOL_NAME


def test_collaborative_awards_with_same_abstract_collapse_to_one_hit():
    twin = {**AWARDS[1], "id": "5"}  # same abstract, other institution
    idx = sr.BM25Index([*AWARDS, twin])
    hits = idx.search("hydropower drought", k=5)
    assert [h.award_id for h in hits].count("5") + [h.award_id for h in hits].count("2") == 1
    assert next(h for h in hits if h.award_id in {"2", "5"}).same_abstract_ids in (["5"], ["2"])
    # Excluding one twin excludes the other too.
    assert {h.award_id for h in idx.search("hydropower drought", exclude_ids=["2"])} == {"1"}
