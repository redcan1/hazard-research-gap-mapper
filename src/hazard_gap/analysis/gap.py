"""Gap scores and spatial clustering at state level.

Gap score (per state, per hazard or for all hazards):
    expected_s = total_awards * eal_s / sum(eal)        # awards if research tracked loss
    gap_s      = log((observed_s + 1) / (expected_s + 1))
Negative = less research than the state's share of expected annual loss implies; positive =
more. The +1 keeps states with zero awards or near-zero loss finite and shrinks small counts
toward zero. For dollar weights the pseudo-count is one typical project's dollars instead.

Spatial clustering uses the contiguous 48 states + DC (Alaska and Hawaii have no neighbors)
with queen contiguity, row-standardized weights, global Moran's I, and local Moran (LISA),
both with permutation inference.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

NONCONTIGUOUS = {"AK", "HI"}


def gap_table(counts: pd.Series, eal: pd.Series, pseudo: float = 1.0) -> pd.DataFrame:
    """counts and eal share an index of state codes. ``pseudo`` replaces the +1 in the gap
    score (use a typical project's dollars when counts are dollars)."""
    eal = eal.reindex(counts.index).fillna(0.0).clip(lower=0.0)
    total_awards = counts.sum()
    total_eal = eal.sum()
    eal_share = eal / total_eal if total_eal > 0 else eal * 0.0
    expected = total_awards * eal_share
    out = pd.DataFrame(
        {
            "observed": counts,
            "eal": eal,
            "eal_share": eal_share,
            "award_share": counts / total_awards if total_awards else counts * 0.0,
            "expected": expected,
        }
    )
    out["gap"] = np.log((out["observed"] + pseudo) / (out["expected"] + pseudo))
    return out


def flag_gaps(
    table: pd.DataFrame, top_frac: float = 1 / 3, ratio: float = 0.5, min_expected: float = 3.0
) -> pd.Series:
    """High-risk, low-research: EAL in the top third of states, expected >= min_expected awards
    (so tiny expectations aren't flagged), and observed < ratio * expected."""
    high_risk = table["eal"] >= table["eal"].quantile(1 - top_frac)
    enough = table["expected"] >= min_expected
    return high_risk & enough & (table["observed"] < ratio * table["expected"])


def queen_weights(states_gdf):
    """Row-standardized queen contiguity weights for a GeoDataFrame indexed by state code."""
    from libpysal.weights import Queen

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # island warnings; caller drops AK/HI first
        w = Queen.from_dataframe(states_gdf, use_index=True)
    w.transform = "r"
    return w


def morans(values: pd.Series, w, permutations: int = 999, seed: int = 2026) -> dict:
    """Global Moran's I and LISA for values aligned to w.id_order."""
    from esda.moran import Moran, Moran_Local

    y = values.reindex(w.id_order).to_numpy(dtype=float)
    np.random.seed(seed)  # esda uses the global numpy RNG for permutations
    mi = Moran(y, w, permutations=permutations)
    np.random.seed(seed)
    lisa = Moran_Local(y, w, permutations=permutations, seed=seed)
    quad = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
    local = pd.DataFrame(
        {
            "Ii": lisa.Is,
            "p_sim": lisa.p_sim,
            "quadrant": [quad[q] for q in lisa.q],
        },
        index=pd.Index(w.id_order, name="code"),
    )
    local["cluster"] = np.where(local["p_sim"] < 0.05, local["quadrant"], "ns")
    return {"I": float(mi.I), "EI": float(mi.EI), "z_sim": float(mi.z_sim),
            "p_sim": float(mi.p_sim), "permutations": permutations, "n": len(y),
            "local": local}  # fmt: skip
