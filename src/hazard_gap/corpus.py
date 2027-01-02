"""Corpus helpers shared across the pipeline: abstract cleanup and project grouping.

NSF gives each institution in a collaborative project its own award ID, and every one of those
awards carries the same abstract. A "project" here is the set of awards with an identical
abstract (after whitespace and case normalization). 46% of the 2015+ awards share an abstract
with at least one other award, so counting awards instead of projects counts a
multi-institution project once per institution.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable


def clean_abstract(text: str) -> str:
    """Drop a leading 7-digit award ID line (some NSF abstracts have one); collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"^\s*\d{7}\s*", "", text or "")).strip()


def project_key(award: dict) -> str:
    """Key shared by awards with the same abstract. Falls back to the award ID if it is empty."""
    text = clean_abstract(award.get("abstractText", "")).lower()
    if not text:
        return f"id:{award['id']}"
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def project_groups(awards: Iterable[dict]) -> dict[str, str]:
    """Map award ID -> project key."""
    return {str(a["id"]): project_key(a) for a in awards}


def project_members(key_of: dict[str, str]) -> dict[str, list[str]]:
    """Map project key -> sorted award IDs."""
    out: dict[str, list[str]] = defaultdict(list)
    for aid, key in key_of.items():
        out[key].append(aid)
    return {k: sorted(v) for k, v in out.items()}


def source_of(award: dict | None) -> str:
    """nsf, sbir, or the USAspending agency (noaa, usgs); "unknown" without a record."""
    if not award:
        return "unknown"
    src = (award.get("source") or "nsf").lower()
    return (award.get("agency") or src).lower() if src == "usaspending" else src
