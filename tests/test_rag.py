"""RAG store and cited answers. Uses a deterministic fake embedder and in-memory Chroma."""

from __future__ import annotations

import hashlib
import math
import re
import uuid

import chromadb
import pytest

from hazard_gap.agent.audit import ToolCallLog
from hazard_gap.agent.search import BM25Index, SearchHit
from hazard_gap.rag.answer import (
    NO_COVERAGE,
    answer_question,
    check_citations,
    cited_ids,
    format_answer,
    place_terms,
    source_label,
    unsupported_places,
    user_prompt,
)
from hazard_gap.rag.store import (
    HybridSearch,
    VectorSearch,
    build_index,
    chunk_words,
    collection_sources,
    extraction_metadata,
    project_docs,
    strip_boilerplate,
    where_filter,
)

BOILER = (
    "This award reflects NSF's statutory mission and has been deemed worthy of support through "
    "evaluation using the Foundation's intellectual merit and broader impacts review criteria."
)


class FakeEmbedder:
    """Hashed bag of words, L2-normalized: shared words -> higher cosine similarity."""

    name = "fake-bow-64"

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 64
            for w in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FakeGenerator:
    model = "fake-llm"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        return self.reply


def award(aid, title, abstract, date="01/01/2020"):
    return {"id": aid, "title": title, "abstractText": abstract, "startDate": date}


AWARDS = [
    award(
        "2000001",
        "Wildfire ignition from power lines",
        "wildfire ignition power grid lines arizona " + BOILER,
    ),
    # Collaborative sibling: same abstract, different ID.
    award(
        "2000002",
        "Collaborative: Wildfire ignition from power lines",
        "wildfire ignition power grid lines arizona " + BOILER,
    ),
    award(
        "2000003",
        "Hurricane storm surge on coastal roads",
        "hurricane storm surge coastal transportation florida",
    ),
    award(
        "2000004",
        "Earthquake ground motion in basins",
        "earthquake ground motion sedimentary basins seismic",
    ),
]
EXTRACTIONS = {
    "2000001": None,  # failed; the sibling's extraction is used
    "2000002": {"is_hazard_research": True, "primary_hazard": "wildfire", "hazard_types": ["wildfire"],
                "geographic_focus": [{"name": "Arizona", "level": "state", "us_state_codes": ["AZ"]}]},
    "2000003": {"is_hazard_research": True, "primary_hazard": "hurricane", "hazard_types": ["hurricane", "flood"],
                "geographic_focus": [{"name": "Florida", "level": "state", "us_state_codes": ["FL"]}]},
    "2000004": {"is_hazard_research": False, "primary_hazard": None, "hazard_types": [],
                "geographic_focus": []},
}  # fmt: skip


@pytest.fixture
def client():
    return chromadb.EphemeralClient()


def make_search(client, extractions=EXTRACTIONS, tag="fake v0"):
    name = f"test-{uuid.uuid4().hex[:8]}"
    docs = project_docs(AWARDS, extractions)
    build_index(docs, FakeEmbedder(), name=name, extractions_tag=tag, client=client)
    return VectorSearch(client.get_collection(name, embedding_function=None), FakeEmbedder())


def test_strip_boilerplate_including_line_break_variant():
    assert strip_boilerplate(f"Study floods. {BOILER}") == "Study floods."
    wrapped = BOILER.replace("merit and", "merit\r\nand")
    assert strip_boilerplate(f"Study floods. {wrapped}") == "Study floods."


def test_chunk_words_overlap_and_coverage():
    assert chunk_words("a b c", size=10) == ["a b c"]
    assert chunk_words("", size=10) == []
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_words(" ".join(words), size=10, overlap=3)
    assert chunks[0].split()[:10] == words[:10]
    assert chunks[1].split()[0] == "w7"  # step 7 = size - overlap
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(words)
    # A short tail (< size/3) is merged into the previous window rather than standing alone.
    tail = chunk_words(" ".join(words[:12]), size=10, overlap=3)
    assert len(tail) == 1 or len(tail[-1].split()) >= 4


def test_project_docs_collapse_siblings_and_use_first_successful_extraction():
    docs = project_docs(AWARDS, EXTRACTIONS)
    reps = {d.metadata["award_id"] for d in docs}
    assert reps == {"2000001", "2000003", "2000004"}
    d = next(d for d in docs if d.metadata["award_id"] == "2000001")
    assert d.id == "2000001#0"
    assert d.metadata["award_ids"] == "2000001,2000002"
    assert d.metadata["aid_2000002"] is True
    assert d.metadata["hz_wildfire"] is True and d.metadata["st_AZ"] is True
    assert d.text.startswith("Wildfire ignition from power lines. ")
    assert "statutory" not in d.text


def test_extraction_metadata_flags():
    assert extraction_metadata(None) == {"ex_ok": False}
    m = extraction_metadata(
        {"is_hazard_research": True, "primary_hazard": None, "hazard_types": ["flood"],
         "geographic_focus": [{"us_state_codes": ["tx", "ZZ"]}]}
    )  # fmt: skip
    assert m["hz_flood"] and m["st_TX"] and "st_ZZ" not in m and m["primary_hazard"] == ""


def test_where_filter():
    assert where_filter() is None
    assert where_filter(states=["az"]) == {"st_AZ": True}
    w = where_filter(hazard="wildfire", states=["AZ", "NM"], hazard_research_only=True)
    assert w == {"$and": [{"is_hazard_research": True}, {"hz_wildfire": True},
                          {"$or": [{"st_AZ": True}, {"st_NM": True}]}]}  # fmt: skip
    with pytest.raises(ValueError):
        where_filter(states=["XX"])


def test_search_groups_projects_filters_and_excludes(client):
    s = make_search(client)
    hits = s.projects("wildfire power lines", k=3)
    assert hits[0].award_id == "2000001"
    assert hits[0].award_ids == ["2000001", "2000002"]
    assert len({h.award_id for h in hits}) == len(hits)
    # Excluding a sibling excludes the whole project.
    assert "2000001" not in {
        h.award_id for h in s.projects("wildfire power lines", exclude_ids=["2000002"])
    }
    fl = s.projects("wildfire power lines", where=where_filter(states=["FL"]))
    assert [h.award_id for h in fl] == ["2000003"]
    # Searcher protocol
    hit = s.search("hurricane surge", k=1)[0]
    assert hit.award_id == "2000003" and hit.same_abstract_ids == []
    like = s.more_like("2000002", k=3)
    assert "2000001" not in {h.award_id for h in like}


def test_build_index_resumes_and_refuses_mixed_settings(client):
    name = f"test-{uuid.uuid4().hex[:8]}"
    docs = project_docs(AWARDS, EXTRACTIONS)
    first = build_index(docs, FakeEmbedder(), name=name, extractions_tag="fake v0", client=client)
    assert first["chunks_added"] == len(docs) and first["projects"] == 3
    again = build_index(docs, FakeEmbedder(), name=name, extractions_tag="fake v0", client=client)
    assert again["chunks_added"] == 0
    with pytest.raises(ValueError, match="extractions"):
        build_index(docs, FakeEmbedder(), name=name, extractions_tag="other", client=client)
    redo = build_index(docs, FakeEmbedder(), name=name, extractions_tag="other", client=client,
                       rebuild=True)  # fmt: skip
    assert redo["chunks_added"] == len(docs)


def test_cited_ids_and_check_citations(client):
    s = make_search(client)
    hits = s.projects("wildfire power lines", k=2)
    assert cited_ids("Ignition [2000002]; see also [2000003, 9999999]. In 2021 1234567 x") == [
        "2000002", "2000003", "9999999",
    ]  # fmt: skip
    valid, invalid, reps = check_citations("A [2000002]. B [9999999].", hits)
    assert valid == ["2000002"] and invalid == ["9999999"] and reps == {"2000001"}


def test_answer_question_checks_citations_and_logs(client, tmp_path):
    s = make_search(client)
    audit = ToolCallLog(tmp_path / "log.jsonl")
    gen = FakeGenerator("Power-line ignition is studied [2000002]. Also [1111111].")
    a = answer_question("wildfire power lines", s, gen, k=2, audit=audit)
    assert a.citations == ["2000002"] and a.invalid_citations == ["1111111"]
    assert a.sources[0].award_id == "2000001" and a.sources[0].cited
    assert any("not retrieved" in w for w in a.warnings)
    system, user = gen.prompts[0]
    assert "[2000001]" in user and "Cite only IDs" in system
    entry = audit.read()[0]
    assert entry["tool"] == "rag_answer" and entry["error"]

    none = answer_question("wildfire power lines", s, FakeGenerator("Nothing here."), k=2)
    assert "answer cites no retrieved award" in none.warnings

    ro = answer_question("hurricane", s, None, k=1)
    assert ro.answer is None and ro.model is None and len(ro.sources) == 1


def test_filters_need_extraction_metadata(client):
    s = make_search(client, extractions=None, tag="none")
    with pytest.raises(ValueError, match="--extractions"):
        answer_question("wildfire", s, None, states=["AZ"])


def test_user_prompt_lists_each_source_once(client):
    s = make_search(client)
    hits = s.projects("wildfire power lines hurricane", k=3)
    prompt = user_prompt("q?", hits)
    assert prompt.count("[2000001]") == 1 and "Wildfire ignition from power lines" in prompt


def test_place_terms_prefer_longest():
    assert place_terms("wildfire in the Pacific Northwest") == ["pacific northwest"]
    assert place_terms("floods in West Virginia and the southwestern US") == [
        "west virginia",
        "southwest",
    ]
    assert place_terms("grid resilience") == []


def test_unsupported_places_flags_place_copied_from_question(client):
    s = make_search(client)
    hits = s.projects("wildfire power lines hurricane", k=3)
    q = "What research covers wildfire threats to the power grid in the Southwest?"
    # 2000001's text names Arizona (a Southwest state): supported. 2000003 names only Florida.
    ans = (
        "- [2000002] Studies power-line ignition in the Southwest.\n"
        "- [2000003] Covers storm surge. It focuses on the Southwest region.\n"
        "- [2000003] Does not state a location in the Southwest."
    )
    assert unsupported_places(q, ans, hits) == [("southwest", "2000003")]
    assert unsupported_places("wildfire research?", ans, hits) == []


def test_no_coverage_reply_is_not_flagged(client):
    s = make_search(client)
    a = answer_question("wildfire power lines", s, FakeGenerator(NO_COVERAGE), k=2)
    assert a.warnings == [] and a.citations == []
    flagged = answer_question(
        "wildfire power lines in the Southwest",
        s,
        FakeGenerator("[2000003] Storm surge work in the Southwest."),
        k=3,
    )
    assert any("'southwest' to [2000003]" in w for w in flagged.warnings)


class StubBM25:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=5, exclude_ids=()):
        return [
            SearchHit(award_id=i, title="", start_year=None, score=1.0, snippet="")
            for i in self.ids
            if i not in set(exclude_ids)
        ][:k]


def hybrid(client, bm25):
    v = make_search(client)
    return HybridSearch(v.col, FakeEmbedder(), bm25)


def test_hybrid_fuses_rankings_and_maps_siblings(client):
    # BM25 puts 2000004 first and finds the wildfire project through its sibling 2000002.
    h = hybrid(client, StubBM25(["2000004", "2000002"]))
    hits = h.projects("wildfire power lines", k=3)
    by_id = {x.award_id: x for x in hits}
    assert by_id["2000001"].ranks == {"vector": 1, "bm25": 2}
    assert by_id["2000004"].ranks["bm25"] == 1
    # Found by both retrievers beats found by one.
    assert hits[0].award_id in {"2000001", "2000004"}
    assert all(x.passages for x in hits)


def test_hybrid_applies_filters_to_bm25_hits(client):
    h = hybrid(client, StubBM25(["2000004", "2000002", "2000003"]))
    hits = h.projects("wildfire power lines", k=3, where=where_filter(states=["FL"]))
    assert [x.award_id for x in hits] == ["2000003"]
    assert h.projects("wildfire", k=3, exclude_ids=["2000001"])[0].award_id != "2000001"
    assert "2000001" not in {
        x.award_id for x in h.projects("wildfire", k=3, exclude_ids=["2000002"])
    }


def test_hybrid_with_real_bm25(client):
    h = hybrid(client, BM25Index(AWARDS))
    hits = h.projects("earthquake ground motion basins", k=2)
    assert hits[0].award_id == "2000004" and set(hits[0].ranks) == {"vector", "bm25"}


SBIR = {
    "id": "sbir-0a1b2c3d4e5f", "source": "sbir", "title": "Wildfire detection for utility lines",
    "abstractText": "wildfire detection sensors utility power lines", "startDate": "06/01/2019",
    "agency": "Department of Energy", "phase": "Phase II",
}  # fmt: skip
SBIR_EX = {"is_hazard_research": True, "primary_hazard": "wildfire", "hazard_types": ["wildfire"],
           "geographic_focus": []}  # fmt: skip


def mixed_search(client, sources=("nsf", "sbir")):
    name = f"test-{uuid.uuid4().hex[:8]}"
    awards = [{**a, "source": "nsf"} for a in AWARDS] + [SBIR]
    docs = project_docs(awards, {**EXTRACTIONS, SBIR["id"]: SBIR_EX})
    build_index(docs, FakeEmbedder(), name=name, extractions_tag="fake v0", sources=sources,
                client=client)  # fmt: skip
    return VectorSearch(client.get_collection(name, embedding_function=None), FakeEmbedder())


def test_sbir_awards_are_indexed_labeled_filtered_and_citable(client):
    s = mixed_search(client)
    assert collection_sources(s.col) == ["nsf", "sbir"]
    hits = s.projects("wildfire power lines", k=4)
    sb = next(h for h in hits if h.award_id == SBIR["id"])
    assert sb.metadata["source"] == "sbir" and sb.metadata["agency"] == "Department of Energy"
    assert next(h for h in hits if h.award_id == "2000001").metadata["source"] == "nsf"
    only = s.projects("wildfire power lines", where=where_filter(source="sbir"))
    assert [h.award_id for h in only] == [SBIR["id"]]
    assert source_label(2019, sb.metadata) == " (2019, SBIR Phase II, Department of Energy)"
    assert source_label(2020, {"source": "nsf"}) == " (2020)"
    assert "[sbir-0a1b2c3d4e5f] (2019, SBIR Phase II, Department of Energy)" in user_prompt(
        "q", [sb]
    )
    assert cited_ids("Sensors [sbir-0a1b2c3d4e5f] and [2000001]; not sbir-0a1b2c3d4e5fff") == [
        "sbir-0a1b2c3d4e5f", "2000001",
    ]  # fmt: skip
    gen = FakeGenerator("- Utility-line wildfire sensors [sbir-0a1b2c3d4e5f].")
    a = answer_question("wildfire power lines", s, gen, k=4, source="sbir")
    assert a.citations == [SBIR["id"]] and not a.warnings
    assert a.sources[0].source == "sbir" and "SBIR/Department of Energy" in format_answer(a)
    with pytest.raises(ValueError):
        where_filter(source="nih")


def test_source_filter_needs_sbir_in_store_and_sources_must_match(client):
    s = make_search(client)  # NSF only
    assert collection_sources(s.col) == ["nsf"]
    with pytest.raises(ValueError, match="no sbir awards"):
        answer_question("wildfire", s, None, source="sbir")
    with pytest.raises(ValueError, match="sources"):
        build_index(project_docs(AWARDS, EXTRACTIONS), FakeEmbedder(), name=s.col.name,
                    extractions_tag="fake v0", sources=("nsf", "sbir"), client=client)  # fmt: skip


NOAA = {
    "id": "noaa-NA00ABC1234567", "source": "usaspending", "agency": "NOAA", "title": "",
    "abstractText": "IMPROVING STORM SURGE FORECASTS FOR COASTAL FLOODING WITH NEW OCEAN DATA",
    "startDate": "09/01/2023", "cfdaNumber": "11.431", "generatedId": "ASST_NON_NA00ABC1234567_1330",
}  # fmt: skip


def test_usaspending_grants_are_indexed_without_title_and_citable(client):
    name = f"test-{uuid.uuid4().hex[:8]}"
    awards = [{**a, "source": "nsf"} for a in AWARDS] + [NOAA]
    docs = project_docs(awards, EXTRACTIONS)
    nd = [d for d in docs if d.metadata["award_id"] == NOAA["id"]]
    assert nd[0].text == NOAA["abstractText"]  # no ". " title prefix when there is no title
    assert (
        nd[0].metadata["title"]
        == "IMPROVING STORM SURGE FORECASTS FOR COASTAL FLOODING WITH NEW OCEAN DATA"
    )
    assert nd[0].metadata["agency"] == "NOAA" and nd[0].metadata["cfda"] == "11.431"
    assert nd[0].metadata["url"].endswith("/award/ASST_NON_NA00ABC1234567_1330")
    nsf_docs = project_docs([{**a, "source": "nsf"} for a in AWARDS], EXTRACTIONS)
    assert [d.text for d in docs if d.metadata["source"] == "nsf"] == [d.text for d in nsf_docs]
    build_index(docs, FakeEmbedder(), name=name, extractions_tag="fake v0",
                sources=("nsf", "usaspending"), client=client)  # fmt: skip
    s = VectorSearch(client.get_collection(name, embedding_function=None), FakeEmbedder())
    only = s.projects("storm surge coastal flooding", where=where_filter(source="usaspending"))
    assert [h.award_id for h in only] == [NOAA["id"]]
    assert source_label(2023, only[0].metadata) == " (2023, NOAA grant)"
    assert cited_ids("Surge [noaa-NA00ABC1234567]; [usgs-G23AC00248, 2000001].") == [
        "noaa-NA00ABC1234567", "usgs-G23AC00248", "2000001",
    ]  # fmt: skip
    gen = FakeGenerator("- Storm surge forecasts [noaa-NA00ABC1234567].")
    a = answer_question("storm surge", s, gen, k=3, source="usaspending")
    assert a.citations == [NOAA["id"]] and a.sources[0].url == nd[0].metadata["url"]
    assert "  NOAA  " in format_answer(a)
