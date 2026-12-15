# State-level research gap analysis (qwen2.5:7b, prompt v3)

Generated 2026-12-15 by `python -m hazard_gap.analysis.run`. Every number below comes from that run.

> **Unvalidated.** Coverage counts come from model extractions that have not yet been checked against the hand-labeled gold set. Treat these results as provisional until validation accuracy is reported.

## Inputs

- Successful extractions (NSF awards, start year 2015+): 6,369 (failed extractions are not counted).
- Flagged as hazard research by the model: 4,222.
- Of those, located in at least one of the 50 states or DC: 1,239 (29%); with at least one hazard that maps to the NRI: 1,220. Only these enter the comparison.
- State-award attributions (an award naming 2 states counts twice): 1,956.
- Risk: FEMA National Risk Index v1.20 (December 2025), Expected Annual Loss total (building + dollarized population + agriculture). The all-hazards baseline sums EAL over the 11 hazards that the award search and extraction cover (hurricane, inland + coastal flooding, wildfire, earthquake, tsunami, landslide, drought, heat wave, tornado, winter weather + ice storm + cold wave, volcanic). Hail, strong wind, lightning and avalanche are left out because no award search targeted them; the full NRI composite is reported as a sensitivity check below.

## Method

For each state, expected awards = total awards x the state's share of national EAL. Gap score = ln((observed + 1) / (expected + 1)). Negative means less research than the state's share of loss implies. A state is flagged as a gap when its EAL is in the top third of states, it is expected to have at least 3 awards, and observed awards are under half of expected. Spatial clustering of the gap score uses the contiguous 48 states + DC (queen contiguity, row-standardized, 999 permutations); Alaska and Hawaii are excluded from spatial statistics only.

## All hazards: largest gaps

| State | EAL | EAL share | Awards | Expected | Gap score | Flagged |
|---|---|---|---|---|---|---|
| Michigan | $2.60B | 1.8% | 5 | 35.9 | -1.82 | yes |
| Illinois | $6.13B | 4.3% | 19 | 84.7 | -1.45 | yes |
| New Jersey | $2.93B | 2.1% | 9 | 40.4 | -1.42 | yes |
| Missouri | $3.65B | 2.6% | 12 | 50.4 | -1.37 | yes |
| Pennsylvania | $3.90B | 2.8% | 14 | 53.9 | -1.30 | yes |
| Indiana | $2.18B | 1.5% | 8 | 30.1 | -1.24 |  |
| Ohio | $2.82B | 2.0% | 11 | 38.9 | -1.20 | yes |
| Arkansas | $1.65B | 1.2% | 7 | 22.8 | -1.09 |  |
| Iowa | $1.56B | 1.1% | 7 | 21.6 | -1.04 |  |
| Kentucky | $2.15B | 1.5% | 10 | 29.7 | -1.03 |  |
| Tennessee | $2.86B | 2.0% | 14 | 39.4 | -0.99 | yes |
| District of Columbia | $280M | 0.2% | 1 | 3.9 | -0.89 |  |
| Wisconsin | $2.35B | 1.7% | 13 | 32.4 | -0.87 |  |
| New York | $4.10B | 2.9% | 26 | 56.7 | -0.76 | yes |
| Minnesota | $2.27B | 1.6% | 15 | 31.4 | -0.71 |  |

## All hazards: most over-represented

| State | EAL share | Awards | Expected | Gap score |
|---|---|---|---|---|
| Alaska | 0.6% | 97 | 12.1 | +2.01 |
| Wyoming | 0.2% | 34 | 3.8 | +1.98 |
| New Mexico | 0.7% | 55 | 12.7 | +1.40 |
| Idaho | 0.5% | 36 | 9.7 | +1.24 |
| Hawaii | 0.7% | 52 | 14.6 | +1.22 |
| Oregon | 1.8% | 102 | 34.4 | +1.07 |
| Montana | 0.5% | 30 | 9.8 | +1.06 |
| Colorado | 1.1% | 57 | 22.1 | +0.92 |
| Nevada | 1.0% | 46 | 18.7 | +0.87 |
| Utah | 1.0% | 47 | 20.3 | +0.81 |

## Sensitivity: full NRI composite EAL

Same award counts, compared against EAL_VALT (all 18 NRI hazards). Spearman rank correlation of state gap scores with the main baseline: 0.996. Moran's I = 0.528 (p = 0.001). Flagged gap states: IL, MI, MO, NJ, NY, OH, PA, TN (main baseline: IL, MI, MO, NJ, NY, OH, PA, TN).

## Sensitivity: fractional counting

64 located awards name 5 or more states (often a broad region such as "western US" expanded into states) and supply 475 of the 1,956 state attributions. Here each award adds 1/k to each of its k states instead of 1. Spearman rank correlation of state gap scores with the main analysis: 0.914. Moran's I = 0.608 (p = 0.001). LISA low-low: DE, IA, IL, IN, KY, MI, MO, NY, OH, PA, WI, WV; high-high: AZ, CO, ID, MT, NM, NV, OR, UT, WA, WY. Flagged gap states: IL, MI, MO, NJ, NY, OH, PA, TN.

## By hazard

Counts are awards whose hazard list includes that hazard. The model never assigned `winter_storm` to a hazard-research award, so that row is empty.

| Hazard | Located awards | Flagged gap states (high EAL, < 50% of expected) |
|---|---|---|
| hurricane | 440 | none |
| flood | 381 | NJ (1 vs 12.4), AZ (1 vs 11.5), IN (1 vs 7.0), PA (4 vs 15.8), CA (20 vs 67.8), OH (3 vs 11.3), MI (3 vs 8.8) |
| wildfire | 325 | SD (0 vs 3.5), KS (1 vs 4.1) |
| earthquake | 444 | TN (1 vs 12.9), AR (1 vs 5.7), MO (2 vs 8.0), CA (123 vs 257.5), IL (4 vs 8.1), KY (2 vs 4.2), NY (2 vs 4.1) |
| tsunami | 18 | CA (1 vs 4.8) |
| landslide | 21 | CA (1 vs 10.8) |
| drought | 475 | VA (0 vs 13.6), IA (3 vs 39.5), TX (20 vs 72.9), CA (66 vs 177.6), IL (7 vs 14.8) |
| extreme_heat | 59 | MO (0 vs 5.9), PA (0 vs 3.0) |
| tornado | 27 | TX (0 vs 5.5) |
| winter_storm | 0 | none |
| volcanic | 13 | WA (0 vs 4.9) |

## Spatial clustering of the gap score

Hazards with fewer than 30 located awards are skipped. p = 0.001 is the smallest value 999 permutations can give.

| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |
|---|---|---|---|---|---|---|
| all | 49 | 0.521 | -0.021 | 5.63 | 0.001 | LL: IA, IL, IN, KY, MI, MO, OH, WI; HH: AZ, CO, ID, MT, NV, UT, WA, WY; HL: DE |
| hurricane | 49 | -0.013 | -0.021 | 0.05 | 0.465 | LH: MA, PA |
| flood | 49 | 0.256 | -0.021 | 2.82 | 0.003 | LL: DE, NV, OH; HH: MN, SD |
| wildfire | 49 | 0.061 | -0.021 | 0.83 | 0.198 | LL: KS; HH: AL, GA, ID, NC, SC; LH: FL; HL: IA, OK, WY |
| earthquake | 49 | -0.004 | -0.021 | 0.19 | 0.420 | LL: AL, MS, TN; HH: CO; HL: LA, NC, OK |
| tsunami | | skipped (18 awards) | | | | |
| landslide | | skipped (21 awards) | | | | |
| drought | 49 | 0.486 | -0.021 | 5.47 | 0.001 | LL: DC, DE, KY, MD, MO, PA, WV; HH: AZ, ID, MT, NV, OR, UT, WA, WY; LH: CA |
| extreme_heat | 49 | 0.150 | -0.021 | 1.73 | 0.053 | LL: KS; HH: GA, MT, NC; LH: AZ, NV; HL: DE, IA |
| tornado | | skipped (27 awards) | | | | |
| winter_storm | | skipped (0 awards) | | | | |
| volcanic | | skipped (13 awards) | | | | |

LISA quadrants on the gap score: LL = a low-gap (under-researched) state among under-researched neighbors; HH = over-researched among over-researched; LH/HL = outliers. With 49 units and many hazards tested, individual LISA p-values are not corrected for multiple comparisons; read them as exploratory.

## Caveats

- Award counts are not funding or effort, and NSF is not all hazard research (no NOAA, USGS, DOE, DoD, or private work).
- Most hazard-research awards name no place, so they are not counted anywhere. A state with few located awards may still benefit from national-scope research.
- Location is where the abstract says the research is aimed, as read by the model, not the PI's institution.
- EAL measures expected loss, not research need. Some hazards (e.g. drought, heat) have loss concentrated in agriculture or population terms that research may address nationally rather than by state.
- Hazard mapping is approximate (e.g. model `flood` = NRI inland + coastal flooding; `winter_storm` = winter weather + ice storm + cold wave).
- Over-represented states may reflect field sites for basic geoscience (volcanoes, permafrost, Yellowstone, fault zones) more than loss-reduction research. Splitting by research type would test this, once that field is validated.
- 49-51 states is a small sample for spatial statistics, and the state is a coarse unit: a gap here is a prompt for a closer look, not a finding about specific communities.
- The model's state tags are the weakest field. On the 100-award gold set, agreement with LLM-written reference labels on U.S. state codes was low (see `data/gold/gold_report_*_vs_*.md`): the model misses some named places and expands broad regions into many states. The fractional-counting check above limits the second problem; the first adds noise this analysis cannot correct.
- The sector field is not used here (see the known military over-tagging problem).
