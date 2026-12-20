# Comparison: qwen2.5:7b v3 vs qwen2.5:7b v4

Generated 2026-12-20 by `python -m hazard_gap.analysis.compare`. Counted by project (awards sharing an abstract count once). The extractions are not human-validated; the gold rows are agreement with LLM-written reference labels.

## Extraction output

| | qwen2.5:7b v3 | qwen2.5:7b v4 |
|---|---|---|
| Projects | 4,619 | 4,621 |
| Failed extractions | 1 | 0 |
| Hazard research | 3,025 | 2,027 |
| ... located in a U.S. state (50 + DC) | 874 | 903 |
| ... naming 5+ states | 43 | 24 |
| Mean states per located project | 1.56 | 1.49 |
| `military` sector tags (hazard projects) | 664 | 2 |

Primary hazard (hazard-research projects):

| Hazard | qwen2.5:7b v3 | qwen2.5:7b v4 |
|---|---|---|
| earthquake | 800 | 492 |
| flood | 552 | 368 |
| hurricane | 553 | 334 |
| wildfire | 455 | 298 |
| none | 92 | 201 |
| drought | 369 | 164 |
| extreme_heat | 85 | 52 |
| tornado | 33 | 37 |
| tsunami | 23 | 33 |
| landslide | 35 | 33 |
| volcanic | 28 | 15 |

Same projects, both runs (4,618 with successful extractions in both): hazard research in both 1,973; only qwen2.5:7b v3 1,052; only qwen2.5:7b v4 51; neither 1,542. Of the 977 projects that both call hazard research and at least one locates, 491 (50%) get the same states.

## Gold-set agreement with claude-opus-5-5 labels (100 awards)

| Metric | qwen2.5:7b v3 | qwen2.5:7b v4 |
|---|---|---|
| Is hazard research: accuracy | 81% | 84% |
| Is hazard research: precision / recall | 84% / 85% | 98% / 76% |
| Primary hazard (reference-positive) | 74% | 61% |
| U.S. states, reference-positive: P / R / F1 | 35% / 37% / 36% | 84% / 60% / 70% |

## Gap analysis (all hazards)

| | qwen2.5:7b v3 | qwen2.5:7b v4 |
|---|---|---|
| Located projects counted | 859 | 888 |
| State attributions | 1,338 | 1,331 |
| Flagged gap states | IL, MI, MO, NJ, NY, OH, PA, TN | IL, MO, NJ, OH, PA, TN |
| Moran's I (p) | 0.594 (0.001) | 0.433 (0.001) |
| LISA low-low | IA, IL, IN, KY, MI, MO, NY, OH, PA, WI, WV | IA, IL, IN, KY, MI, MO, OH, TN, VA, WI, WV |
| LISA high-high | AZ, CO, ID, MT, NM, NV, OR, UT, WA, WY | ID, MT, NH, UT, WA, WY |

Spearman rank correlation of state gap scores between the runs: 0.868. Flagged in both: IL, MO, NJ, OH, PA, TN; only qwen2.5:7b v3: MI, NY; only qwen2.5:7b v4: none.

Largest changes in state gap score (new minus base):

| State | Base projects | New projects | Base gap | New gap | Change |
|---|---|---|---|---|---|
| MI | 4 | 13 | -1.63 | -0.60 | +1.03 |
| ME | 4 | 13 | +0.06 | +1.09 | +1.03 |
| VT | 2 | 7 | +0.01 | +0.99 | +0.98 |
| IN | 4 | 10 | -1.46 | -0.67 | +0.79 |
| NV | 36 | 17 | +0.98 | +0.27 | -0.72 |
| NM | 44 | 21 | +1.53 | +0.82 | -0.71 |
| NH | 2 | 5 | -0.54 | +0.16 | +0.70 |
| RI | 3 | 7 | +0.29 | +0.99 | +0.70 |
| DC | 1 | 0 | -0.60 | -1.29 | -0.69 |
| AZ | 42 | 21 | +0.23 | -0.44 | -0.67 |
