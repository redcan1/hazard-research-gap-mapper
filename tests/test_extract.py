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
        "geographic_focus": [
            {"name": "Southern California", "level": "region", "us_state_codes": ["CA"]}
        ],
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
    assert GeoFocus(
        name="Gulf Coast", level="region", us_state_codes=["tx", "LA"]
    ).us_state_codes == [
        "LA",
        "TX",
    ]
    assert GeoFocus(name="Chile", level="national").us_state_codes == []


def test_start_year_filter(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(
        "\n".join(
            json.dumps(award(str(i), s)) for i, s in enumerate(["05/01/2014", "05/01/2015", ""])
        )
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


def test_increments_resume(tmp_path):
    awards = [award(str(i)) for i in range(5)]
    backend = FakeBackend([GOOD] * 5)
    # Identical test awards; turn off reuse so this tests increments, not copying.
    kw = {"cache_root": tmp_path / "c", "out_dir": tmp_path / "o", "reuse_identical": False}

    s1 = runmod.run(backend, awards, max_new=2, **kw)
    assert (s1["new_this_run"], s1["ok"], s1["remaining"]) == (2, 2, 3)
    assert len((tmp_path / "o").glob("*.jsonl").__next__().read_text().splitlines()) == 2

    s2 = runmod.run(backend, awards, **kw)
    assert (s2["new_this_run"], s2["ok"], s2["remaining"]) == (3, 5, 0)
    assert backend.calls == 5
    assert runmod.status(backend.model, awards, tmp_path / "c")["remaining"] == 0


def test_request_errors_do_not_crash_and_abort_after_streak(tmp_path):
    import requests

    class Down:
        model = "fake:1b"
        calls = 0

        def complete(self, title, abstract):
            self.calls += 1
            raise requests.ReadTimeout("timed out")

    backend = Down()
    awards = [award(str(i)) for i in range(10)]
    s = runmod.run(
        backend,
        awards,
        cache_root=tmp_path / "c",
        out_dir=tmp_path / "o",
        max_consecutive_failures=3,
    )
    assert s["aborted"] is True
    assert s["new_this_run"] == 3 and s["failed"] == 3 and s["remaining"] == 10
    assert backend.calls == 6  # 3 awards x (1 try + 1 retry)


def test_known_failures_skipped_unless_requested(tmp_path):
    import requests

    kw = {"cache_root": tmp_path / "c", "out_dir": tmp_path / "o"}
    bad = FakeBackend(["x", "y"])  # unparseable twice -> known failure
    runmod.run(bad, [award("1")], **kw)

    # Second run: not retried, no model call.
    good = FakeBackend([GOOD])
    s = runmod.run(good, [award("1")], **kw)
    assert good.calls == 0 and s["known_failures"] == 1
    assert runmod.status(good.model, [award("1")], tmp_path / "c")["remaining"] == 0

    # Explicit retry calls the model again.
    s = runmod.run(good, [award("1")], retry_failed=True, **kw)
    assert good.calls == 1 and s["ok"] == 1

    # Request errors are transient: retried on the next run.
    class Down:
        model = "fake:1b"

        def complete(self, title, abstract):
            raise requests.ReadTimeout("t")

    kw2 = {"cache_root": tmp_path / "c2", "out_dir": tmp_path / "o2"}
    runmod.run(Down(), [award("2")], **kw2)
    again = FakeBackend([GOOD])
    runmod.run(again, [award("2")], **kw2)
    assert again.calls == 1


def test_failure_recorded(tmp_path):
    backend = FakeBackend(["x", "y"])
    summary = runmod.run(backend, [award()], cache_root=tmp_path / "c", out_dir=tmp_path / "o")
    assert summary == {**summary, "ok": 0, "failed": 1}


def test_non_us_state_codes_dropped():
    from hazard_gap.extract.schema import GeoFocus

    assert GeoFocus(name="Peru", level="international", us_state_codes=["PE"]).us_state_codes == []
    assert GeoFocus(name="x", level="region", us_state_codes=["WA", "XX", "VI"]).us_state_codes == [
        "VI",
        "WA",
    ]


def test_list_caps_only_shape_the_generation_schema():
    props = Extraction.model_json_schema()["properties"]
    assert props["infrastructure_sectors"]["maxItems"] == 4
    # Not enforced on parse, so older cached outputs with longer lists still load.
    e = Extraction(
        hazard_evidence="x", primary_hazard=None, is_hazard_research=False,
        research_types=["sensing", "modeling", "hardening", "recovery"],
    )  # fmt: skip
    assert len(e.research_types) == 4


def test_repeated_list_items_deduped():
    e = Extraction(
        hazard_evidence="x", primary_hazard="earthquake", is_hazard_research=True,
        hazard_types=["earthquake"], infrastructure_sectors=["buildings"] * 4,
    )  # fmt: skip
    assert e.infrastructure_sectors == ["buildings"]


def test_identical_inputs_reuse_one_extraction(tmp_path):
    other = {**award("3"), "abstractText": "flood levee"}
    awards = [award("1"), award("2"), other]  # 1 and 2: identical title + abstract
    backend = FakeBackend([GOOD, GOOD])
    s = runmod.run(backend, awards, cache_root=tmp_path / "c", out_dir=tmp_path / "o")
    assert backend.calls == 2 and s["copied_identical_input"] == 1 and s["ok"] == 3
    rows = [
        json.loads(x) for x in (tmp_path / "o").glob("*.jsonl").__next__().read_text().splitlines()
    ]
    copy = next(r for r in rows if r["id"] == "2")
    assert copy["copied_from"] == "1" and copy["extraction"] == rows[0]["extraction"]

    # A resumed run reuses an earlier run's cache, and copies chain to the original source.
    s = runmod.run(FakeBackend([]), [award("4")] + awards, cache_root=tmp_path / "c",
                   out_dir=tmp_path / "o")  # fmt: skip
    assert s["copied_identical_input"] == 1
    rec4 = json.loads((tmp_path / "c" / "fake_1b" / runmod.PROMPT_VERSION / "4.json").read_text())
    assert rec4["copied_from"] == "1"


def test_no_reuse_extracts_every_award(tmp_path):
    backend = FakeBackend([GOOD, GOOD])
    s = runmod.run(backend, [award("1"), award("2")], cache_root=tmp_path / "c",
                   out_dir=tmp_path / "o", reuse_identical=False)  # fmt: skip
    assert backend.calls == 2 and s["copied_identical_input"] == 0


def test_out_tag_names_a_separate_output_file(tmp_path):
    backend = FakeBackend([GOOD])
    s = runmod.run(backend, [award("sbir-abc123")], cache_root=tmp_path / "c",
                   out_dir=tmp_path / "o", out_tag="sbir")  # fmt: skip
    assert s["output"].endswith(
        f"extractions_sbir_{runmod.slug(backend.model)}_{runmod.PROMPT_VERSION}.jsonl"
    )
    assert any((tmp_path / "c").rglob("sbir-abc123.json"))


def test_ollama_runtime_reads_version_and_digest_and_survives_errors():
    import requests

    from hazard_gap.extract.backends import ollama_runtime

    class Resp:
        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    class Session:
        def get(self, url, timeout):
            if url.endswith("/api/version"):
                return Resp({"version": "0.40.26"})
            return Resp({"models": [{"name": "qwen2.5:7b", "digest": "845dbda0"}]})

    class Down:
        def get(self, url, timeout):
            raise requests.ConnectionError("down")

    assert ollama_runtime("h", "qwen2.5:7b", Session()) == {
        "ollama_version": "0.40.26",
        "model_digest": "845dbda0",
    }
    assert ollama_runtime("h", "other:1b", Session())["model_digest"] is None
    assert ollama_runtime("h", "qwen2.5:7b", Down()) == {
        "ollama_version": None,
        "model_digest": None,
    }
