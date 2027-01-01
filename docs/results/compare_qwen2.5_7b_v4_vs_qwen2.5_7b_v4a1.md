# Comparison: qwen2.5:7b v4 vs qwen2.5:7b v4a1

Generated 2027-01-01 by `python -m hazard_gap.analysis.compare`. Counted by project (awards sharing an abstract count once). The extractions are not human-validated; the gold rows are agreement with LLM-written reference labels.

## Extraction output

| | qwen2.5:7b v4 | qwen2.5:7b v4a1 |
|---|---|---|
| Projects | 4,621 | 4,621 |
| Failed extractions | 0 | 0 |
| Hazard research | 2,027 | 2,027 |
| ... located in a U.S. state (50 + DC) | 903 | 948 |
| ... naming 5+ states | 24 | 17 |
| Mean states per located project | 1.49 | 1.41 |
| `military` sector tags (hazard projects) | 2 | 2 |

Primary hazard (hazard-research projects):

| Hazard | qwen2.5:7b v4 | qwen2.5:7b v4a1 |
|---|---|---|
| earthquake | 492 | 492 |
| flood | 368 | 368 |
| hurricane | 334 | 334 |
| wildfire | 298 | 298 |
| none | 201 | 201 |
| drought | 164 | 164 |
| extreme_heat | 52 | 52 |
| tornado | 37 | 37 |
| tsunami | 33 | 33 |
| landslide | 33 | 33 |
| volcanic | 15 | 15 |

Same projects, both runs (4,621 with successful extractions in both): hazard research in both 2,027; only qwen2.5:7b v4 0; only qwen2.5:7b v4a1 0; neither 2,594. Of the 1,020 projects that both call hazard research and at least one locates, 770 (75%) get the same states.

## Gap analysis (all hazards)

| | qwen2.5:7b v4 | qwen2.5:7b v4a1 |
|---|---|---|
| Located projects counted | 888 | 933 |
| State attributions | 1,331 | 1,320 |
| Flagged gap states | IL, MO, NJ, OH, PA, TN | IL, MI, MO, NJ, OH, PA, TN |
| Moran's I (p) | 0.433 (0.001) | 0.404 (0.001) |
| LISA low-low | IA, IL, IN, KY, MI, MO, OH, TN, VA, WI, WV | IA, IL, IN, KY, MI, MO, OH, TN, VA, WI, WV |
| LISA high-high | ID, MT, NH, UT, WA, WY | ID, OR, UT, WA |

Spearman rank correlation of state gap scores between the runs: 0.936. Flagged in both: IL, MO, NJ, OH, PA, TN; only qwen2.5:7b v4: none; only qwen2.5:7b v4a1: MI.

Largest changes in state gap score (new minus base):

| State | Base projects | New projects | Base gap | New gap | Change |
|---|---|---|---|---|---|
| SD | 6 | 2 | -0.08 | -0.92 | -0.84 |
| MD | 8 | 4 | -0.13 | -0.71 | -0.58 |
| WY | 20 | 11 | +1.76 | +1.21 | -0.55 |
| TN | 11 | 6 | -0.84 | -1.37 | -0.53 |
| MT | 12 | 7 | +0.53 | +0.05 | -0.48 |
| KS | 6 | 10 | -0.78 | -0.32 | +0.46 |
| CO | 46 | 30 | +1.08 | +0.67 | -0.41 |
| NH | 5 | 3 | +0.16 | -0.24 | -0.40 |
| UT | 20 | 13 | +0.35 | -0.05 | -0.40 |
| VT | 7 | 5 | +0.99 | +0.71 | -0.28 |
