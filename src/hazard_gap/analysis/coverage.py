"""Count research awards per state from model extractions.

An award counts toward a state when the model flagged it as hazard research and listed that
state's code in geographic_focus. Awards naming several states count once for each (so state
counts sum to more than the number of awards). Awards with no U.S. state are not counted.

This is a count of awards (or of projects, after ``collapse_to_projects``), not funding or
effort, and the location is where the abstract says the research is aimed (not the PI's
institution).
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .nri import HAZARD_TO_NRI, STATES_50_DC


def award_states(extraction: dict) -> set[str]:
    codes = {
        c.upper()
        for g in extraction.get("geographic_focus") or []
        for c in g.get("us_state_codes") or []
    }
    return codes & set(STATES_50_DC)


def collapse_to_projects(rows: Iterable[dict], key_of: dict[str, str]) -> tuple[list[dict], dict]:
    """Keep one extraction row per project (awards sharing an identical abstract).

    The representative is the lowest award ID with a successful extraction (the lowest ID
    overall if every extraction failed). It gains ``project_award_ids`` listing all awards in
    the project that have extraction rows. Awards missing from ``key_of`` are their own project.

    Sibling awards differ only in title (usually not even that), so stats also report how often
    the model gave siblings different answers: a free consistency check on the extraction.
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(key_of.get(str(r["id"]), f"id:{r['id']}"), []).append(r)
    out = []
    stats = {"awards": 0, "projects": len(groups), "multi_award_projects": 0,
             "awards_in_multi_award_projects": 0, "sibling_projects_compared": 0,
             "sibling_disagree_is_hazard": 0, "sibling_disagree_states": 0}  # fmt: skip
    for members in groups.values():
        members = sorted(members, key=lambda r: str(r["id"]))
        stats["awards"] += len(members)
        ok = [r for r in members if r.get("extraction")]
        rep = dict(ok[0] if ok else members[0])
        rep["project_award_ids"] = [str(r["id"]) for r in members]
        out.append(rep)
        if len(members) > 1:
            stats["multi_award_projects"] += 1
            stats["awards_in_multi_award_projects"] += len(members)
            # Compare only independent extractions: a record copied from an identical-input
            # sibling ("copied_from") agrees with it by construction.
            indep = [r for r in ok if not r.get("copied_from")]
            if len(indep) > 1:
                first = indep[0]["extraction"]
                stats["sibling_projects_compared"] += 1
                if any(bool(r["extraction"].get("is_hazard_research"))
                       != bool(first.get("is_hazard_research")) for r in indep[1:]):  # fmt: skip
                    stats["sibling_disagree_is_hazard"] += 1
                if any(award_states(r["extraction"]) != award_states(first) for r in indep[1:]):
                    stats["sibling_disagree_states"] += 1
    out.sort(key=lambda r: str(r["id"]))
    return out, stats


def project_dollars(rows: Iterable[dict], amounts: dict[str, float]) -> dict[str, float]:
    """Row ID -> NSF dollars: the sum over the row's ``project_award_ids`` (each institution's
    award in a collaborative project holds its own share), or the row's own award."""
    return {
        str(r["id"]): sum(amounts.get(str(i), 0.0) for i in r.get("project_award_ids", [r["id"]]))
        for r in rows
    }


def state_coverage(
    rows: Iterable[dict],
    states_override: dict[str, set[str]] | None = None,
    weights: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Return (counts, stats).

    states_override: award ID -> U.S. states to use instead of the model's (e.g. the
      geocoder-corrected states from ``agent.geocheck``); rows not in it keep the model's.

    counts: index = 50 states + DC, columns n_all and n_<hazard> for each mapped hazard.
      n_all counts hazard-research awards with at least one mapped hazard (so it matches the
      eal_all baseline); n_<hazard> counts awards with that hazard anywhere in hazard_types.
      w_all is fractional: an award naming k states adds 1/k to each, so it sums to the
      number of located awards (a sensitivity check against broad multi-state tags).
      weights: column name -> {row ID: weight}, e.g. dollars. Each adds a column where a counted
      row naming k states adds weight/k to each (fractional, like w_all); missing IDs add 0.
    stats: how many awards were seen, flagged, located, etc.
    """
    counts = pd.DataFrame(0, index=pd.Index(STATES_50_DC, name="code"),
                          columns=["n_all"] + [f"n_{h}" for h in HAZARD_TO_NRI])  # fmt: skip
    counts["w_all"] = 0.0
    weights = weights or {}
    for col in weights:
        counts[col] = 0.0
    stats = {"awards": 0, "failed": 0, "hazard_research": 0, "located_us_state": 0, "counted": 0}
    award_ids: dict[str, list[str]] = {c: [] for c in STATES_50_DC}
    for r in rows:
        stats["awards"] += 1
        ex = r.get("extraction")
        if not ex:
            stats["failed"] += 1
            continue
        if not ex.get("is_hazard_research"):
            continue
        stats["hazard_research"] += 1
        if states_override is not None and str(r["id"]) in states_override:
            states = set(states_override[str(r["id"])]) & set(STATES_50_DC)
        else:
            states = award_states(ex)
        if not states:
            continue
        stats["located_us_state"] += 1
        hazards = set(ex.get("hazard_types") or []) & set(HAZARD_TO_NRI)
        if not hazards:
            continue
        stats["counted"] += 1
        if "project_award_ids" in r:
            stats.setdefault("project_award_ids", {})[str(r["id"])] = r["project_award_ids"]
        if len(states) >= 5:
            stats["counted_5plus_states"] = stats.get("counted_5plus_states", 0) + 1
            stats["attributions_5plus_states"] = stats.get("attributions_5plus_states", 0) + len(
                states
            )
        for s in states:
            counts.loc[s, "n_all"] += 1
            counts.loc[s, "w_all"] += 1 / len(states)
            for col, wt in weights.items():
                counts.loc[s, col] += wt.get(str(r["id"]), 0.0) / len(states)
            award_ids[s].append(r["id"])
            for h in hazards:
                counts.loc[s, f"n_{h}"] += 1
    stats["award_ids_by_state"] = award_ids
    return counts, stats
