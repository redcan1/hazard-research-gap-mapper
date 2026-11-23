import json

import pytest

from hazard_gap.collect import nsf


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return {"response": self._body}


class FakeSession:
    """Serves 3 awards total, 2 per page (page size is ignored by the fake)."""

    def __init__(self, awards):
        self.awards = awards
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(params["offset"])
        start = params["offset"] - 1
        page = self.awards[start : start + 2]
        return FakeResponse({"award": page, "metadata": {"totalCount": len(self.awards)}})


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(nsf, "PAGE_SIZE", 2)
    monkeypatch.setattr(nsf.time, "sleep", lambda s: None)


def make_awards():
    return [
        {"id": "1", "title": "A", "abstractText": "wildfire power grid"},
        {"id": "2", "title": "B", "abstractText": ""},
        {"id": "3", "title": "C", "abstractText": "flood model"},
    ]


def test_slugify():
    assert nsf.slugify("Tropical Cyclone") == "tropical_cyclone"


def test_download_paginates_and_caches(tmp_path):
    session = FakeSession(make_awards())
    client = nsf.NSFClient(session)
    n = nsf.download_keyword(client, "wildfire", raw_dir=tmp_path)
    assert n == 3
    assert session.calls == [1, 3]

    # Second run is served entirely from cache.
    session.calls.clear()
    nsf.download_keyword(client, "wildfire", raw_dir=tmp_path)
    assert session.calls == []


def test_build_dataset_dedupes_and_filters(tmp_path):
    raw = tmp_path / "raw"
    client = nsf.NSFClient(FakeSession(make_awards()))
    nsf.download_keyword(client, "wildfire", raw_dir=raw)
    nsf.download_keyword(client, "flood", raw_dir=raw)
    out = tmp_path / "out.jsonl"
    summary = nsf.build_dataset(["wildfire", "flood"], raw_dir=raw, out_path=out)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["1", "3"]  # award 2 has no abstract
    assert rows[0]["matched_keywords"] == ["wildfire", "flood"]
    assert summary["unique_awards"] == 2
    assert summary["skipped_no_abstract"] == 1


def test_fatal_notification_raises():
    class Bad(FakeSession):
        def get(self, url, params, timeout):
            return FakeResponse({"serviceNotification": [{"notificationMessage": "boom"}]})

    with pytest.raises(nsf.NSFAPIError):
        nsf.NSFClient(Bad([])).fetch_page("x", 1)
