"""FEMA National Risk Index (NRI) state table: load and map to the extraction hazard vocabulary.

Source: NRI v1.20 (December 2025), OpenFEMA table download
  https://www.fema.gov/about/reports-and-data/openfema/nri/v120/NRI_Table_States.zip

The v1.20 state table has Expected Annual Loss (EAL) but no composite risk score, social
vulnerability, or community resilience fields, so EAL in dollars is the risk measure here.
EAL total ("_EALT") combines building, population (dollarized), and agriculture losses.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NRI_STATES_CSV = PROJECT_ROOT / "data" / "raw" / "nri" / "NRI_Table_States" / "NRI_Table_States.csv"

# Extraction hazard -> NRI hazard prefixes whose EAL totals are summed.
# "other" has no NRI counterpart. NRI hazards with no extraction label (avalanche, hail,
# lightning, strong wind) are left out of the per-hazard comparison but stay in EAL_VALT.
HAZARD_TO_NRI: dict[str, list[str]] = {
    "hurricane": ["HRCN"],
    "flood": ["IFLD", "CFLD"],
    "wildfire": ["WFIR"],
    "earthquake": ["ERQK"],
    "tsunami": ["TSUN"],
    "landslide": ["LNDS"],
    "drought": ["DRGT"],
    "extreme_heat": ["HWAV"],
    "tornado": ["TRND"],
    "winter_storm": ["WNTW", "ISTM", "CWAV"],
    "volcanic": ["VLCN"],
}

# 50 states + DC. Territories are in the NRI table but are excluded from the comparison.
STATES_50_DC = [
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI", "IA", "ID", "IL",
    "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE",
    "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
    "VA", "VT", "WA", "WI", "WV", "WY",
]  # fmt: skip


def load_nri_states(path: Path = NRI_STATES_CSV) -> pd.DataFrame:
    """One row per state (50 + DC), indexed by postal code.

    Columns: state, fips, population, eal_<hazard> for each extraction hazard in HAZARD_TO_NRI,
    eal_all (sum of those mapped hazards, the main baseline), and eal_nri_composite (EAL_VALT,
    all 18 NRI hazards, including hail, strong wind, lightning and avalanche, which the award
    search did not cover; used only as a sensitivity check).
    """
    raw = pd.read_csv(path, dtype={"STATEFIPS": str}, encoding="utf-8-sig")
    raw = raw[raw["STATEABBRV"].isin(STATES_50_DC)].set_index("STATEABBRV").sort_index()
    out = pd.DataFrame(
        {
            "state": raw["STATE"],
            "fips": raw["STATEFIPS"].str.zfill(2),
            "population": raw["POPULATION"],
        }
    )
    for hz, prefixes in HAZARD_TO_NRI.items():
        out[f"eal_{hz}"] = sum(raw[f"{p}_EALT"].fillna(0.0) for p in prefixes)
    out["eal_all"] = out[[f"eal_{hz}" for hz in HAZARD_TO_NRI]].sum(axis=1)
    out["eal_nri_composite"] = raw["EAL_VALT"].fillna(0.0)
    out.index.name = "code"
    return out
