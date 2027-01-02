import json

from hazard_gap.agent import locate as lc
from hazard_gap.agent.audit import ToolCallLog
from hazard_gap.agent.geocode import GeocodeCandidate, GeocodeResult


class FakeGeocoder:
    def __init__(self, table):
        self.table = table
        self.queries = []

    def geocode(self, query, *, award_id=None, limit=3):
        self.queries.append(query)
        cands = [
            GeocodeCandidate(
                name=query,
                display_name=f"{query}, {st}",
                lat=0.0,
                lon=0.0,
                country_code="us",
                county=None,
                place_rank=None,
                importance=None,
                us_state_code=st,
                category="natural",
                type="peak",
            )
            for st in self.table.get(query, [])
        ]
        return GeocodeResult(query=query, candidates=cands, cached=True, error=None)


class FakeChat:
    """Replays scripted assistant messages; records what it was sent."""

    model = "fake:1b"

    def __init__(self, script):
        self.script = list(script)
        self.sent = []

    def __call__(self, messages, tools=None, schema=None):
        self.sent.append(
            {"n_messages": len(messages), "tools": bool(tools), "schema": bool(schema)}
        )
        return self.script.pop(0)


def call(tool, **args):
    return {"function": {"name": tool, "arguments": args}}


def answer(*places):
    return {"role": "assistant", "content": json.dumps({"places": list(places)})}


AWARD = {
    "id": "1",
    "title": "Debris flows below the Grand Canyon",
    "abstractText": "We study post-fire debris flows in the Grand Canyon and the Gulf Coast. "
    "The team at Example University in Ohio will analyze samples.",
}
EXTRACTION = {"is_hazard_research": True,
              "geographic_focus": [{"name": "Grand Canyon", "level": "national", "us_state_codes": []}]}  # fmt: skip


def tools(tmp_path, table=None):
    audit = ToolCallLog(tmp_path / "audit.jsonl")
    return lc.Tools(FakeGeocoder(table or {"Grand Canyon": ["AZ"]}), None, audit), audit


def test_region_lookup_normalizes_and_refuses_broad_regions():
    assert lc.lookup_region("the U.S. Pacific Northwest region")["us_state_codes"] == ["OR", "WA"]
    assert lc.lookup_region("Lower Mississippi River Basin")["us_state_codes"] == ["AR", "LA", "MS"]
    broad = lc.lookup_region("the western United States")
    assert broad["found"] and broad["us_state_codes"] == []
    assert not lc.lookup_region("Narnia")["found"]


def test_text_states_finds_names_and_postal_codes():
    assert lc.text_states("Floods in Houston, TX and in New Mexico") == {"TX", "NM"}
    assert lc.text_states("no places here") == set()


def test_locate_uses_tools_and_drops_unsupported_states(tmp_path):
    t, audit = tools(tmp_path)
    chat = FakeChat([
        {"role": "assistant", "content": "",
         "tool_calls": [call("geocode_place", query="Grand Canyon"),
                        call("lookup_region", name="Gulf Coast")]},
        {"role": "assistant", "content": "DONE"},
        answer({"name": "Grand Canyon", "level": "site", "us_state_codes": ["AZ", "UT"]},
               {"name": "Gulf Coast", "level": "region", "us_state_codes": ["TX", "LA"]},
               {"name": "Mars", "level": "site", "us_state_codes": ["XX"]}),
    ])  # fmt: skip
    rec = lc.locate(AWARD, EXTRACTION, chat, t)
    assert rec["ok"] and rec["rounds"] == 1
    assert rec["states"] == ["AZ", "LA", "TX"]
    assert {(d["code"], d["reason"]) for d in rec["dropped"]} == {
        ("UT", "no supporting evidence"),
        ("XX", "not a U.S. code"),
    }
    assert rec["first_pass_states"] == []
    # tools offered while exploring, schema (and no tools) on the final call
    assert chat.sent[0]["tools"] and not chat.sent[0]["schema"]
    assert chat.sent[-1]["schema"] and not chat.sent[-1]["tools"]
    assert [e["tool"] for e in audit.read()] == ["lookup_region"]  # geocoder fake logs nothing


def test_state_named_in_abstract_counts_as_evidence(tmp_path):
    t, _ = tools(tmp_path)
    chat = FakeChat([{"role": "assistant", "content": "DONE"},
                     answer({"name": "Ohio", "level": "state", "us_state_codes": ["OH"]})])  # fmt: skip
    rec = lc.locate(AWARD, EXTRACTION, chat, t)
    assert rec["states"] == ["OH"] and rec["rounds"] == 0


def test_round_cap_forces_final_answer(tmp_path):
    t, _ = tools(tmp_path)
    loop = {"role": "assistant", "content": "", "tool_calls": [call("geocode_place", query="x")]}
    chat = FakeChat([loop] * lc.MAX_ROUNDS + [answer()])
    rec = lc.locate(AWARD, EXTRACTION, chat, t)
    assert rec["ok"] and rec["rounds"] == lc.MAX_ROUNDS and rec["states"] == []


def test_bad_final_json_is_a_failed_record_not_an_exception(tmp_path):
    t, _ = tools(tmp_path)
    chat = FakeChat([{"role": "assistant", "content": "DONE"},
                     {"role": "assistant", "content": "not json"}])  # fmt: skip
    rec = lc.locate(AWARD, EXTRACTION, chat, t)
    assert rec["ok"] is False and "ValidationError" in rec["error"]


def test_run_caches_by_input_and_merges(tmp_path):
    t, _ = tools(tmp_path)
    rows = [{"id": "1", "extraction": EXTRACTION}]
    chat = FakeChat([{"role": "assistant", "content": "DONE"},
                     answer({"name": "Grand Canyon", "level": "site", "us_state_codes": ["AZ"]})])  # fmt: skip
    t.geocoder.table = {}
    out = lc.run(rows, {"1": AWARD}, chat, t, ["1"], cache_root=tmp_path, log=lambda s: None)
    # AZ is unsupported here (no geocode call, not in text, not in first pass), so it's dropped
    assert out["1"]["states"] == []
    again = lc.run(
        rows, {"1": AWARD}, FakeChat([]), t, ["1"], cache_root=tmp_path, log=lambda s: None
    )
    assert again["1"] == out["1"]  # served from cache: the empty script was never called
    merged = lc.merged_extraction(EXTRACTION, out["1"])
    assert merged["geographic_focus"] == out["1"]["places"] and merged["is_hazard_research"]


def test_postfilter_drops_institutions_storms_and_invented_places():
    assert lc.is_institution("Oregon State University")
    assert not lc.is_institution("Los Angeles", "University of California-Los Angeles")
    assert lc.is_storm_name("Sandy", "damage from Hurricane Sandy and Superstorm Sandy")
    assert not lc.is_storm_name("Sandy", "Hurricane Sandy hit Sandy, Utah")
    listed = "Only four hurricanes \u2013 Katrina, Sandy, Maria, and Harvey \u2013 cost more"
    assert all(lc.is_storm_name(n, listed) for n in ("Katrina", "Sandy", "Harvey"))
    assert not lc.is_storm_name("Puerto Rico", "Hurricane Maria struck Puerto Rico")
    assert lc.in_text("H.J. Andrews Experimental Forest", "the H. J. Andrews Experimental Forest")
    assert not lc.in_text("Gulf Coast", "hurricane boundary layers over the ocean")
    text = "Lab tests at Oregon State University; Hurricane Harvey damage near Galveston, Texas."
    raw = [
        {"name": "Oregon State University", "level": "site", "us_state_codes": ["OR"]},
        {"name": "Harvey", "level": "city", "us_state_codes": ["TX"]},
        {"name": "Gulf Coast", "level": "region", "us_state_codes": ["LA", "TX"]},
        {"name": "Galveston", "level": "city", "us_state_codes": ["TX"]},
    ]
    rec = {"ok": True, "places": raw, "states": ["LA", "OR", "TX"],
           "dropped": [{"place": "x", "code": "UT", "reason": "no supporting evidence"}]}  # fmt: skip
    out = lc.postfilter(rec, text, "Oregon State University")
    assert out["states"] == ["TX"] and [p["name"] for p in out["places"]] == ["Galveston"]
    reasons = {(d["place"], d["reason"]) for d in out["dropped"]}
    assert ("Oregon State University", "institution") in reasons
    assert ("Harvey", "storm name") in reasons and ("Gulf Coast", "not in abstract") in reasons
    assert ("x", "no supporting evidence") in reasons
    assert lc.postfilter(out, text, "Oregon State University") == out  # idempotent


def test_postfilter_drops_places_named_only_in_institutions_and_national_states():
    text = (
        "Scientists at the University of California-Riverside and the University of New Mexico "
        "and the New Mexico Institute of Mining and Technology, with Oregon State University "
        "and Texas A&M University. Specimens are tested at the University of Notre Dame. "
        "Results transfer to the United States. Field work in the Valles Caldera, New Mexico."
    )
    for name in ("California", "Notre Dame", "Oregon", "Texas"):
        assert lc.only_in_institution_names(name, text), name
    assert not lc.only_in_institution_names("New Mexico", text)  # also a real field site here
    raw = [
        {"name": "California", "level": "state", "us_state_codes": ["CA"]},
        {"name": "United States", "level": "national", "us_state_codes": ["TX"]},
        {"name": "Valles Caldera", "level": "site", "us_state_codes": ["NM"]},
    ]
    out = lc.postfilter({"ok": True, "places": raw, "dropped": [], "states": []}, text, None)
    assert out["states"] == ["NM"] and out["postfilter"] == lc.POSTFILTER_VERSION
    assert {(d["place"], d["reason"]) for d in out["dropped"]} == {
        ("California", "institution name"),
        ("United States", "national"),
    }


def test_postfilter_f3_diacritics_and_kept_state():
    assert lc.in_text("Kīlauea", "fault friction at Kilauea Volcano, Hawaii")
    assert lc.in_text("Kaʻū", "the Kau district")
    assert lc.state_named("CO", "Community Recovery and Colorado's Extreme Floods of 2013")
    assert not lc.state_named("CO", "students at Colorado State University")
    assert not lc.state_named("WA", "a workshop in Washington, D.C.")
    assert not lc.state_named("IL", "floodplains of the Mississippi, Ohio, and Illinois Rivers")
    assert not lc.state_named("MS", "the Mississippi/Atchafalaya plume")
    assert lc.state_named("MS", "the Mississippi River and coastal Mississippi")
    text = "Colorado's floods of 2013; partners at Oregon State University."
    raw = [
        {"name": "Boulder County", "level": "county", "us_state_codes": ["CO"]},
        {"name": "Weld County", "level": "county", "us_state_codes": ["CO"]},
        {"name": "Corvallis", "level": "city", "us_state_codes": ["OR"]},
    ]
    out = lc.postfilter({"ok": True, "places": raw, "dropped": [], "states": []}, text, None)
    assert out["states"] == ["CO"]  # OR is named only inside an institution name
    assert [p["kept_state_of"] for p in out["places"]] == ["Boulder County"]
    assert lc.postfilter(out, text, None) == out  # idempotent


def test_postfilter_f4_all_caps_text():
    caps = "THE UNIVERSITY OF WASHINGTON WILL STUDY FLOODS IN COLORADO'S FRONT RANGE, IN ADDITION"
    assert lc.recase(caps).startswith(
        "the University of Washington Will Study Floods in Colorado's"
    )
    assert lc.recase("Mixed case stays, IN particular") == "Mixed case stays, IN particular"
    assert lc.text_states(caps) == {"CO", "WA"}  # ", IN ADDITION" is not Indiana
    assert lc.text_states("SAMPLING NEAR HOUSTON, TX AND ALONG THE GULF COAST") == {"TX"}
    text = (
        "RESEARCHERS AT OREGON STATE UNIVERSITY WILL ASSESS COLORADO'S FLOOD RISK. "
        "LESSONS FROM HURRICANE SANDY AND THE MISSISSIPPI, OHIO, AND ILLINOIS RIVERS."
    )
    raw = [
        {"name": "Boulder County", "level": "county", "us_state_codes": ["CO"]},
        {"name": "Oregon", "level": "state", "us_state_codes": ["OR"]},
        {"name": "Sandy", "level": "city", "us_state_codes": ["UT"]},
        {"name": "Illinois", "level": "state", "us_state_codes": ["IL"]},
        {"name": "Peoria", "level": "city", "us_state_codes": ["IL"]},
    ]
    out = lc.postfilter({"ok": True, "places": raw, "dropped": [], "states": []}, text, None)
    reasons = {d["place"]: d["reason"] for d in out["dropped"]}
    assert reasons["Oregon"] == "institution name"
    assert reasons["Sandy"] == "storm name"
    assert reasons["Peoria"] == "not in abstract" and "state_kept" not in out["dropped"][-1]
    # Illinois is named (as a river), so it is kept as a place; only dropped places use f3
    assert out["states"] == ["CO", "IL"]
    assert lc.postfilter(out, text, None) == out


def test_main_other_source_picks_targets_from_awards_file(tmp_path, monkeypatch, capsys):
    import hazard_gap.extract.run as er

    def write(path, recs):
        path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")

    nsf = tmp_path / "nsf.jsonl"
    write(nsf, [{"id": "2200001", "title": "T", "abstractText": "Flood study.",
                 "startDate": "01/01/2022"}])  # fmt: skip
    src = tmp_path / "usaspending_awards.jsonl"
    same = "FLOOD FORECASTING IN IOWA."
    write(src, [
        {"id": "noaa-A1", "title": "", "abstractText": same, "startDate": "01/01/2023"},
        {"id": "noaa-A2", "title": "", "abstractText": same, "startDate": "01/01/2023"},
        {"id": "usgs-B1", "title": "", "abstractText": "LAND PURCHASE.", "startDate": "01/01/2023"},
    ])  # fmt: skip
    preds = tmp_path / "extractions_usaspending_qwen2.5_7b_v4.jsonl"
    ex = {"is_hazard_research": True, "geographic_focus": []}
    write(preds, [
        {"id": "noaa-A1", "model": "qwen2.5:7b", "prompt_version": "v4", "extraction": ex},
        {"id": "noaa-A2", "model": "qwen2.5:7b", "prompt_version": "v4", "extraction": ex},
        {"id": "usgs-B1", "model": "qwen2.5:7b", "prompt_version": "v4",
         "extraction": {"is_hazard_research": False, "geographic_focus": []}},
    ])  # fmt: skip
    monkeypatch.setattr(er, "AWARDS_PATH", nsf)
    seen = {}

    def fake_run(rows, awards, chat, tools, targets, **kw):
        seen["targets"], seen["ids"] = targets, tools.search.searcher.ids
        return {t: {"id": t, "ok": False} for t in targets}

    monkeypatch.setattr(lc, "run", fake_run)
    lc.main(["--preds", str(preds), "--awards", str(src)])
    assert seen["targets"] == ["noaa-A1"]  # one per project, hazard research only
    assert seen["ids"] == ["2200001", "noaa-A1", "noaa-A2", "usgs-B1"]  # NSF + source
    merged = [json.loads(x) for x in (tmp_path / "extractions_usaspending_qwen2.5_7b_v4a1.jsonl")
              .read_text(encoding="utf-8").splitlines()]  # fmt: skip
    assert [r["prompt_version"] for r in merged] == ["v4a1"] * 3
