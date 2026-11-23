import json

from hazard_gap.extract import run as runmod
from hazard_gap.extract.schema import Extraction

GOOD = json.dumps(
    {
        "hazard_evidence": "Studies wildfire risk to power lines.",
        "is_hazard_research": True,
        "primary_hazard": "wildfire",
        "hazard_types": ["wildfire"],
        "infrastructure_sectors": ["power_grid"],
        "research_types": ["modeling"],
        "geographic_focus": [{"name": "Southern California", "level": "region", "us_state_codes": ["CA"]}],
    }
)


class FakeBackend:
    model = "fake:1b"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def complete(self, title, abstract):
        self.calls += 1
        return self.outputs.pop(0)


def award(i="1", start="01/01/2020"):
    return {"id": i, "title": "T", "abstractText": "wildfire grid", "startDate": start}


def test_schema_parses_and_rejects_bad_labels():
    assert Extraction.model_validate_json(GOOD).primary_hazard == "wildfire"
    bad = json.loads(GOOD)
    bad["primary_hazard"] = "meteor"
    try:
        Extraction.model_validate(bad)
        raise AssertionError("expected validation error")
    except ValueError:
        pass


def test_state_codes_filled_from_name():
    from hazard_gap.extract.schema import GeoFocus

    assert GeoFocus(name="AK", level="state").us_state_codes == ["AK"]
    assert GeoFocus(name="Puerto Rico", level="state").us_state_codes == ["PR"]
    assert GeoFocus(name="Gulf Coast", level="region", us_state_codes=["tx", "LA"]).us_state_codes == [
        "LA",
        "TX",
    ]
    assert GeoFocus(name="Chile", level="national").us_state_codes == []


def test_start_year_filter(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(
        "\n".join(json.dumps(award(str(i), s)) for i, s in enumerate(["05/01/2014", "05/01/2015", ""]))
        + "\n",
        encoding="utf-8",
    )
    assert [a["id"] for a in runmod.load_awards(p, 2015)] == ["1"]


def test_cache_and_retry(tmp_path):
    backend = FakeBackend(["not json", GOOD])
    summary = runmod.run(backend, [award()], cache_root=tmp_path / "c", out_dir=tmp_path / "o")
    assert summary["ok"] == 1 and backend.calls == 2  # one retry after invalid output

    # Cached: no new calls.
    runmod.run(backend, [award()], cache_root=tmp_path / "c", out_dir=tmp_path / "o")
    assert backend.calls == 2

    # Changed abstract invalidates the cache.
    changed = award()
    changed["abstractText"] = "different"
    backend.outputs.append(GOOD)
    runmod.run(backend, [changed], cache_root=tmp_path / "c", out_dir=tmp_path / "o")
    assert backend.calls == 3


def test_failure_recorded(tmp_path):
    backend = FakeBackend(["x", "y"])
    summary = runmod.run(backend, [award()], cache_root=tmp_path / "c", out_dir=tmp_path / "o")
    assert summary == {**summary, "ok": 0, "failed": 1}
