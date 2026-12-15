"""Count research awards per state from model extractions.

An award counts toward a state when the model flagged it as hazard research and listed that
state's code in geographic_focus. Awards naming several states count once for each (so state
counts sum to more than the number of awards). Awards with no U.S. state are not counted.

This is award count, not funding or effort, and the location is where the abstract says the
research is aimed (not the PI's institution).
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


def state_coverage(rows: Iterable[dict]) -> tuple[pd.DataFrame, dict]:
    """Return (counts, stats).

    counts: index = 50 states + DC, columns n_all and n_<hazard> for each mapped hazard.
      n_all counts hazard-research awards with at least one mapped hazard (so it matches the
      eal_all baseline); n_<hazard> counts awards with that hazard anywhere in hazard_types.
      w_all is fractional: an award naming k states adds 1/k to each, so it sums to the
      number of located awards (a sensitivity check against broad multi-state tags).
    stats: how many awards were seen, flagged, located, etc.
    """
    counts = pd.DataFrame(0, index=pd.Index(STATES_50_DC, name="code"),
                          columns=["n_all"] + [f"n_{h}" for h in HAZARD_TO_NRI])  # fmt: skip
    counts["w_all"] = 0.0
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
        states = award_states(ex)
        if not states:
            continue
        stats["located_us_state"] += 1
        hazards = set(ex.get("hazard_types") or []) & set(HAZARD_TO_NRI)
        if not hazards:
            continue
        stats["counted"] += 1
        if len(states) >= 5:
            stats["counted_5plus_states"] = stats.get("counted_5plus_states", 0) + 1
            stats["attributions_5plus_states"] = stats.get("attributions_5plus_states", 0) + len(
                states
            )
        for s in states:
            counts.loc[s, "n_all"] += 1
            counts.loc[s, "w_all"] += 1 / len(states)
            award_ids[s].append(r["id"])
            for h in hazards:
                counts.loc[s, f"n_{h}"] += 1
    stats["award_ids_by_state"] = award_ids
    return counts, stats
