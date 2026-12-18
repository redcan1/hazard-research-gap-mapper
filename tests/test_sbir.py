"""SBIR bulk-CSV ingest: filtering, IDs, PII exclusion, cached download. No network."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest

from hazard_gap.collect.sbir import (
    PII_COLUMNS,
    USE_COLUMNS,
    award_id,
    build_dataset,
    download,
    drop_nsf_duplicates,
    filter_rows,
    keyword_patterns,
    parse_amount,
)

ALL_COLUMNS = [
    "Company", "Award Title", "Agency", "Branch", "Phase", "Program", "Agency Tracking Number",
    "Contract", "Proposal Award Date", "Contract End Date", "Solicitation Number",
    "Solicitation Year", "Solicitation Close Date", "Proposal Receipt Date",
    "Date of Notification", "Topic Code", "Award Year", "Award Amount", "Duns", "HUBZone Owned",
    "Socially and Economically Disadvantaged", "Women Owned", "Number Employees",
    "Company Website", "Address1", "Address2", "City", "State", "Zip", "Abstract",
    "Contact Name", "Contact Title", "Contact Phone", "Contact Email", "PI Name", "PI Title",
    "PI Phone", "PI Email", "RI Name", "RI POC Name", "RI POC Phone",
]  # fmt: skip


def row(**kw) -> dict:
    base = {c: "" for c in ALL_COLUMNS}
    base.update(
        {
            "Company": "ACME SENSORS LLC",
            "Award Title": "Flood sensing for bases",
            "Agency": "Department of Defense",
            "Branch": "Army",
            "Phase": "Phase I",
            "Program": "SBIR",
            "Agency Tracking Number": "A21-001",
            "Contract": "W911-21-C-0001",
            "Proposal Award Date": "03/15/2021",
            "Award Year": "2021",
            "Award Amount": "$149,980.00",
            "City": "Tampa",
            "State": "fl",
            "Abstract": "Low-cost sensors detect flash flooding at installations.",
            "Contact Name": "Jane Roe",
            "Contact Email": "jane@example.com",
            "PI Name": "John Doe",
            "PI Phone": "(555) 555-0100",
            "Address1": "1 Main St",
            "Zip": "33601",
        }
    )
    base.update(kw)
    return base


def test_keyword_patterns_word_start_and_hyphens():
    p = keyword_patterns(["flood", "heat wave", "seismic hazard"])
    assert p["flood"].search("Floodplain mapping") and p["flood"].search("flash flooding")
    assert not p["flood"].search("bloodflood")  # not at a word start
    assert p["heat wave"].search("a heat-wave index") and p["heat wave"].search("HEAT\nWAVES")
    assert not p["seismic hazard"].search("seismic imaging hazards")


def test_award_id_stable_and_distinct():
    a = row()
    assert award_id(a) == award_id(dict(a)) and award_id(a).startswith("sbir-")
    assert award_id(a) != award_id(row(Phase="Phase II"))
    assert award_id(a) == award_id(row(Abstract="different text"))  # abstract not in the key


def test_parse_amount():
    assert parse_amount("$1,234.50") == 1234.5
    assert parse_amount("") is None and parse_amount("n/a") is None


def test_filter_rows_year_keyword_abstract_and_duplicates():
    rows = [
        row(),
        row(),  # exact duplicate
        row(**{"Award Year": "2014", "Agency Tracking Number": "old"}),
        row(**{"Agency Tracking Number": "x2", "Abstract": ""}),
        row(**{"Agency Tracking Number": "x3", "Award Title": "Battery chemistry",
               "Abstract": "Improves cathode materials."}),
        row(**{"Agency Tracking Number": "x4", "Award Title": "Wildfire smoke drones",
               "Abstract": "UAVs map smoke plumes.", "Proposal Award Date": ""}),
    ]  # fmt: skip
    recs, stats = filter_rows(rows, min_year=2015)
    assert stats["rows"] == 6 and stats["rows_in_years"] == 5
    assert stats["no_abstract"] == 1 and stats["duplicate_rows"] == 1 and stats["kept"] == 2
    by_title = {r["title"]: r for r in recs}
    flood = by_title["Flood sensing for bases"]
    assert flood["keywords"] == ["flood", "flooding"]
    assert flood["awardeeStateCode"] == "FL" and flood["awardAmount"] == 149980.0
    assert flood["startDate"] == "03/15/2021" and flood["source"] == "sbir"
    # Missing award date falls back to the award year so start_year() still works.
    assert by_title["Wildfire smoke drones"]["startDate"] == "01/01/2021"


def test_records_carry_no_personal_data():
    recs, _ = filter_rows([row()])
    text = json.dumps(recs)
    for value in ("Jane Roe", "jane@example.com", "John Doe", "555-0100", "1 Main St", "33601"):
        assert value not in text
    assert not PII_COLUMNS & set(USE_COLUMNS)


def test_build_dataset_reads_only_allowed_columns(tmp_path):
    src = tmp_path / "award_data_2026-01-01.csv"
    with src.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
        w.writeheader()
        w.writerow(row())
        w.writerow(row(**{"Agency Tracking Number": "z", "Award Title": "Grid software",
                          "Abstract": "Scheduling tools."}))  # fmt: skip
    out = tmp_path / "sbir.jsonl"
    summary = build_dataset(src, out, min_year=2015, nsf_awards=[])
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and summary["kept"] == 1
    assert "jane@example.com" not in out.read_text(encoding="utf-8")
    assert summary["by_agency"] == {"Department of Defense": 1}


class FakeResp:
    def __init__(self, headers=None, body=b""):
        self.headers = headers or {}
        self.body = body

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        for i in range(0, len(self.body), n):
            yield self.body[i : i + n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeSession:
    def __init__(self, body: bytes, length: int | None = None):
        self.body = body
        self.length = len(body) if length is None else length
        self.gets = 0

    def head(self, url, **kw):
        return FakeResp(
            {"Last-Modified": "Thu, 01 Jan 2026 08:11:06 GMT", "ETag": '"abc"',
             "Content-Length": str(self.length)}
        )  # fmt: skip

    def get(self, url, **kw):
        self.gets += 1
        return FakeResp(body=self.body)


def test_download_caches_with_metadata(tmp_path):
    body = b"Company,Award Title\nA,B\n" * 100
    s = FakeSession(body)
    path = download(s, raw_dir=tmp_path, chunk=64)
    assert path.name == "award_data_2026-01-01.csv" and path.read_bytes() == body
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    assert meta["sha256"] == hashlib.sha256(body).hexdigest() and meta["bytes"] == len(body)
    assert download(s, raw_dir=tmp_path) == path and s.gets == 1  # cached
    assert download(s, raw_dir=tmp_path, refresh=True) == path and s.gets == 1  # same upstream


def test_download_rejects_truncated_file(tmp_path):
    with pytest.raises(OSError, match="incomplete"):
        download(FakeSession(b"abc", length=10), raw_dir=tmp_path)
    assert not list(tmp_path.glob("*.csv"))


def test_drop_nsf_duplicates_by_abstract_or_title_with_phase():
    recs, _ = filter_rows(
        [
            row(**{"Award Title": "SBIR Phase I: Flood Radar", "Abstract": "Radar for flood depth."}),
            row(**{"Agency Tracking Number": "b", "Award Title": "SBIR Phase II: Flood Radar",
                   "Abstract": "Radar for flood depth, phase two."}),
            row(**{"Agency Tracking Number": "c", "Award Title": "Levee drones",
                   "Abstract": "Drones inspect levees for flood damage."}),
        ]
    )  # fmt: skip
    nsf = [
        {"id": "2100001", "title": "SBIR Phase I:  Flood radar", "abstractText": "other text"},
        {"id": "2100002", "title": "Unrelated", "abstractText": "Drones inspect levees for flood damage."},
    ]  # fmt: skip
    kept, dropped = drop_nsf_duplicates(recs, nsf)
    assert [r["title"] for r in kept] == ["SBIR Phase II: Flood Radar"]  # phase kept in title
    assert sorted((d["nsf_id"], d["match"]) for d in dropped) == [
        ("2100001", "title"),
        ("2100002", "abstract"),
    ]
