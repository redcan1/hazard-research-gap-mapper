from hazard_gap.agent import geocheck as gk
from hazard_gap.agent.geocode import GeocodeCandidate, GeocodeResult
from hazard_gap.validation.sets import HumanLabel


def cand(state, country="us", name="x"):
    return GeocodeCandidate(
        name=name, display_name=name, lat=0, lon=0, country_code=country, us_state_code=state,
        county=None, category=None, type=None, place_rank=None, importance=None,
    )  # fmt: skip


def res(*cands, error=None):
    return GeocodeResult(query="x", candidates=list(cands), error=error)


def test_classify_outcomes():
    assert gk.classify(["AZ"], res(cand("AZ"))) == ("agree", "AZ")
    assert gk.classify(["VA"], res(cand("IL"), cand("VA"))) == ("agree_ambiguous", "IL")
    assert gk.classify(["CO"], res(cand("AZ"))) == ("conflict", "AZ")
    assert gk.classify(["CA"], res(cand(None, "cr"))) == ("model_us_geo_foreign", None)
    assert gk.classify([], res(cand("AK"))) == ("model_missed", "AK")
    assert gk.classify([], res(cand(None, "np"))) == ("agree_no_state", None)
    assert gk.classify(["TX"], res()) == ("not_found", None)
    assert gk.classify(["TX"], res(error="request failed")) == ("not_found", None)


def test_is_state_name():
    assert (
        gk.is_state_name("Texas") and gk.is_state_name("tx") and gk.is_state_name("New York State")
    )
    assert not gk.is_state_name("Harris County") and not gk.is_state_name("Washington, DC area")


def row(i, entries, hazard=True):
    geo = [{"name": n, "level": lv, "us_state_codes": codes} for n, lv, codes in entries]
    return {"id": str(i), "extraction": {"is_hazard_research": hazard, "geographic_focus": geo}}


class FakeGeocoder:
    def __init__(self, table):
        self.table, self.calls = table, []

    def geocode(self, query, award_id=None, limit=3):
        self.calls.append(query)
        r = self.table.get(query, res())
        # Placeholder candidates ("x") take the place name (the query before any ", State"
        # hint) so they pass the name check, as a real geocoder's match name would.
        place = query.split(", ")[0]
        cands = [c.model_copy(update={"name": place}) if c.name == "x" else c for c in r.candidates]
        return GeocodeResult(query=query, candidates=cands, error=r.error)


ROWS = [
    row(1, [("Glen Canyon Dam", "site", ["CO"]), ("western U.S.", "region", ["CA", "CO"])]),
    row(2, [("Nicoya peninsula", "county", ["CA"]), ("United States", "national", [])]),
    row(3, [("Denali fault", "site", []), ("Texas", "state", ["TX"])]),
    row(4, [("Southeast Alaska", "region", [])]),
    row(5, [("Somewhere", "city", ["OR"])], hazard=False),  # not hazard research: ignored
]
GEO = FakeGeocoder({
    "Glen Canyon Dam": res(cand("AZ")),
    "western U.S.": res(cand("UT")),
    "Nicoya peninsula": res(cand(None, "cr")),
    "Denali fault": res(cand("AK")),
    "Alaska": res(cand("AK")),  # "Southeast Alaska" is sent as "Alaska"
})  # fmt: skip


def test_check_skips_national_and_state_names_and_non_hazard_rows():
    recs = gk.check(ROWS, GEO)
    out = {(r["award_id"], r["name"]): r["outcome"] for r in recs}
    assert out[("1", "Glen Canyon Dam")] == "conflict"
    assert out[("1", "western U.S.")] == "not_found"  # sent as "U.S."; regions never corrected
    assert out[("2", "Nicoya peninsula")] == "model_us_geo_foreign"
    assert out[("2", "United States")] == "skipped_national"
    assert out[("3", "Texas")] == "skipped_state_name"
    assert out[("4", "Southeast Alaska")] == "model_missed"
    assert ("5", "Somewhere") not in out
    assert "Texas" not in GEO.calls and "United States" not in GEO.calls


def test_adjusted_states_only_correct_point_places():
    recs = gk.check(ROWS, GEO)
    adj = gk.adjusted_states(ROWS, recs)
    assert adj["1"] == {"AZ", "CA", "CO"}  # dam corrected to AZ; region codes kept as is
    assert adj["2"] == set()  # Nicoya is in Costa Rica
    assert adj["3"] == {"AK", "TX"}  # missed site state added
    assert adj["4"] == set()  # region: geocoder not trusted


def test_score_compares_model_and_adjusted_states():
    labels = {
        "1": HumanLabel(id="1", is_hazard_research=True, us_state_codes=["AZ"]),
        "2": HumanLabel(id="2", is_hazard_research=True, us_state_codes=[]),
        "3": HumanLabel(id="3", is_hazard_research=True, us_state_codes=["AK", "TX"]),
        "4": HumanLabel(id="4", is_hazard_research=False),
    }
    s = gk.score(ROWS, gk.check(ROWS, GEO), labels)
    assert s["n"] == 3
    assert s["adjusted"]["micro"]["f1"] > s["model"]["micro"]["f1"]
    assert "Model + geocoder corrections" in gk.format_report(
        gk.check(ROWS, GEO), {"model": "m", "prompt_version": "v", "source": "s", "unit": "award",
                              "n_rows": 4, "labels": "gold"}, s,
    )  # fmt: skip


def test_business_matches_ignored_and_state_hint_confirms_model():
    office = cand(None, "fi", name="Houston Inc.")
    office.category = "office"
    geo = FakeGeocoder({
        "Houston": res(office),
        "Houston, Texas": res(cand("TX")),
        "Twomile Run": res(cand("OH")),
        "Twomile Run, Virginia": res(cand("VA")),
        "Nicoya peninsula": res(cand(None, "cr")),
    })  # fmt: skip
    rows = [
        row(1, [("Houston metropolitan area", "city", ["TX"])]),
        row(2, [("Twomile Run", "site", ["VA"])]),
        row(3, [("Nicoya peninsula", "county", ["CA"])]),
    ]
    out = {r["name"]: r["outcome"] for r in gk.check(rows, geo)}
    assert out == {
        "Houston metropolitan area": "agree_with_hint",
        "Twomile Run": "agree_with_hint",
        "Nicoya peninsula": "model_us_geo_foreign",  # no match in California either
    }
    assert "Nicoya peninsula, California" in geo.calls


def test_query_normalization_and_generic_names():
    assert gk.query_name("Houston metropolitan region") == "Houston"
    assert gk.query_name("Moloka‘i") == "Molokai"
    assert gk.query_name("San Francisco Bay Area") == "San Francisco Bay"
    assert gk.is_generic("Urban communities") and gk.is_generic("forests")
    assert not gk.is_generic("Gulf Coast") and not gk.is_generic("coastal Louisiana")


def test_street_matches_ignored_and_us_without_state_is_unverifiable():
    street = cand("OH", name="Himalayan Mountains")
    street.category = "highway"
    assert gk.classify([], res(street)) == ("not_found", None)
    park = cand(None, "us")  # a U.S. match with no state
    assert gk.classify(["AK"], res(park)) == ("not_found", None)
    assert gk.classify(["AK"], res(cand(None, "ca"), park)) == ("not_found", None)
    geo = FakeGeocoder({"Houston": res(cand("TX"))})
    out = gk.check([row(1, [("Houston metropolitan area", "city", ["TX"]),
                            ("Urban communities", "city", [])])], geo)  # fmt: skip
    assert [r["outcome"] for r in out] == ["agree", "skipped_generic"]
    assert geo.calls == ["Houston"]


def test_foreign_top_match_with_us_runner_up_is_not_a_conflict():
    assert gk.classify(["VI"], res(cand(None, "gb"), cand("IN"))) == ("not_found", None)


def named(state, name, country="us", category=None):
    c = cand(state, country, name=name)
    c.category = category
    return c


def test_abbreviations_parks_and_street_only_hints_keep_the_model_state():
    # Cases from the full v4 run where the geocoder overruled a correct model state.
    geo = FakeGeocoder({
        "St. George": res(named("UT", "St. George")),
        "St. George, Maine": res(named("ME", "Saint George")),  # OSM spells it out
        "Onslow Bay": res(named(None, "Onslow Street Reserve", "au", "leisure")),
        "Buena Vista": res(named("IA", "Buena Vista County")),
        "Buena Vista, Nevada": res(named("NV", "Buena Vista", category="highway")),
    })  # fmt: skip
    rows = [
        row(1, [("St. George", "city", ["ME"])]),
        row(2, [("Onslow Bay", "site", ["NC"])]),
        row(3, [("Buena Vista", "city", ["NV"])]),
    ]
    out = gk.check(rows, geo)
    assert {r["name"]: r["outcome"] for r in out} == {
        "St. George": "agree_with_hint",
        "Onslow Bay": "not_found",
        "Buena Vista": "conflict_unverified",
    }
    assert gk.adjusted_states(rows, out) == {"1": {"ME"}, "2": {"NC"}, "3": {"NV"}}
    assert gk.name_matches("Mt. Rainier", "Mount Rainier")
