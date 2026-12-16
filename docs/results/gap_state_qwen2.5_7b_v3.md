# State-level research gap analysis (qwen2.5:7b, prompt v3)

Generated 2026-12-16 by `python -m hazard_gap.analysis.run`. Every number below comes from that run.

> **Not human-validated.** The extractions have been checked only by agreement with LLM-written reference labels on a 100-award gold set (see `data/gold/gold_report_qwen2.5_7b_v3_vs_claude-opus-5-5.md`), not against human labels. Treat these results as provisional.

## Inputs

- NSF awards (start year 2015+) with extraction records: 6,370. NSF gives each institution in a collaborative project its own award ID with the same abstract, so awards with an identical abstract are counted as one project: 4,619 projects, of which 1,155 have more than one award (2,906 awards).
- Successful extractions (projects): 4,618 (failed extractions are not counted).
- Flagged as hazard research by the model: 3,025 projects.
- Of those, located in at least one of the 50 states or DC: 874 (29%); with at least one hazard that maps to the NRI: 859. Only these enter the comparison.
- State-project attributions (a project naming 2 states counts twice): 1,338.
- Risk: FEMA National Risk Index v1.20 (December 2025), Expected Annual Loss total (building + dollarized population + agriculture). The all-hazards baseline sums EAL over the 11 hazards that the award search and extraction cover (hurricane, inland + coastal flooding, wildfire, earthquake, tsunami, landslide, drought, heat wave, tornado, winter weather + ice storm + cold wave, volcanic). Hail, strong wind, lightning and avalanche are left out because no award search targeted them; the full NRI composite is reported as a sensitivity check below.

## Method

The counting unit is the project. For each state, expected projects = total projects x the state's share of national EAL. Gap score = ln((observed + 1) / (expected + 1)). Negative means less research than the state's share of loss implies. A state is flagged as a gap when its EAL is in the top third of states, it is expected to have at least 3 projects, and observed projects are under half of expected. Spatial clustering of the gap score uses the contiguous 48 states + DC (queen contiguity, row-standardized, 999 permutations); Alaska and Hawaii are excluded from spatial statistics only.

## All hazards: largest gaps

| State | EAL | EAL share | Projects | Expected | Gap score | Flagged |
|---|---|---|---|---|---|---|
| Michigan | $2.60B | 1.8% | 4 | 24.6 | -1.63 | yes |
| New Jersey | $2.93B | 2.1% | 5 | 27.6 | -1.56 | yes |
| Ohio | $2.82B | 2.0% | 5 | 26.6 | -1.53 | yes |
| Missouri | $3.65B | 2.6% | 7 | 34.4 | -1.49 | yes |
| Indiana | $2.18B | 1.5% | 4 | 20.6 | -1.46 |  |
| Illinois | $6.13B | 4.3% | 14 | 57.9 | -1.37 | yes |
| Pennsylvania | $3.90B | 2.8% | 9 | 36.8 | -1.33 | yes |
| Iowa | $1.56B | 1.1% | 4 | 14.8 | -1.15 |  |
| Kentucky | $2.15B | 1.5% | 6 | 20.3 | -1.11 |  |
| Arkansas | $1.65B | 1.2% | 5 | 15.6 | -1.02 |  |
| Wisconsin | $2.35B | 1.7% | 8 | 22.1 | -0.94 |  |
| Tennessee | $2.86B | 2.0% | 10 | 27.0 | -0.93 | yes |
| New York | $4.10B | 2.9% | 18 | 38.8 | -0.74 | yes |
| Minnesota | $2.27B | 1.6% | 10 | 21.5 | -0.71 |  |
| West Virginia | $959M | 0.7% | 4 | 9.1 | -0.70 |  |

## All hazards: most over-represented

| State | EAL share | Projects | Expected | Gap score |
|---|---|---|---|---|
| Wyoming | 0.2% | 25 | 2.6 | +1.97 |
| Alaska | 0.6% | 54 | 8.3 | +1.78 |
| New Mexico | 0.7% | 44 | 8.7 | +1.53 |
| Idaho | 0.5% | 27 | 6.6 | +1.30 |
| Hawaii | 0.7% | 37 | 10.0 | +1.24 |
| Oregon | 1.8% | 71 | 23.5 | +1.08 |
| Colorado | 1.1% | 44 | 15.1 | +1.03 |
| Nevada | 1.0% | 36 | 12.8 | +0.98 |
| Montana | 0.5% | 19 | 6.7 | +0.96 |
| Utah | 1.0% | 36 | 13.9 | +0.91 |

## Sensitivity: full NRI composite EAL

Same project counts, compared against EAL_VALT (all 18 NRI hazards). Spearman rank correlation of state gap scores with the main baseline: 0.997. Moran's I = 0.601 (p = 0.001). Flagged gap states: IL, MI, MO, NJ, NY, OH, PA, TN (main baseline: IL, MI, MO, NJ, NY, OH, PA, TN).

## Sensitivity: fractional counting

43 located projects name 5 or more states (often a broad region such as "western US" expanded into states) and supply 313 of the 1,338 state attributions. Here each project adds 1/k to each of its k states instead of 1. Spearman rank correlation of state gap scores with the main analysis: 0.950. Moran's I = 0.606 (p = 0.001). LISA low-low: DE, IA, IL, IN, KY, MI, MO, NY, OH, PA, WI, WV; high-high: AZ, CA, CO, ID, MT, NM, NV, OR, UT, WA, WY. Flagged gap states: IL, MI, MO, NJ, NY, OH, PA, TN.

## Sensitivity: counting awards instead of projects

Every award counts, so a project with awards at three institutions counts three times. State-award attributions: 1,956. Spearman rank correlation of state gap scores with the main analysis: 0.969. Moran's I = 0.521 (p = 0.001). Flagged gap states: IL, MI, MO, NJ, NY, OH, PA, TN.

## Extraction consistency across sibling awards

Sibling awards share an abstract, so the model should give them the same answer. Of 1,155 multi-award projects with two or more successful extractions, siblings disagree on is-hazard-research in 24 (2.1%) and on the set of U.S. states in 42 (3.6%). The main analysis uses the lowest award ID in each project.

## By hazard

Counts are projects whose hazard list includes that hazard. A hazard with no located projects has an empty row.

| Hazard | Located projects | Flagged gap states (high EAL, < 50% of expected) |
|---|---|---|
| hurricane | 262 | VA (1 vs 4.5), NJ (1 vs 3.9), PA (1 vs 3.6), MA (2 vs 4.1) |
| flood | 273 | IN (0 vs 5.0), NJ (1 vs 8.9), AZ (1 vs 8.2), OH (1 vs 8.1), PA (3 vs 11.3), CA (16 vs 48.6), MI (2 vs 6.3) |
| wildfire | 258 | KS (1 vs 3.3) |
| earthquake | 284 | TN (1 vs 8.3), AR (1 vs 3.7), MO (2 vs 5.1) |
| tsunami | 12 | CA (1 vs 3.2) |
| landslide | 16 | CA (1 vs 8.2) |
| drought | 335 | IA (1 vs 27.8), VA (0 vs 9.6), TX (14 vs 51.4), IL (3 vs 10.4), CA (51 vs 125.3), OK (5 vs 12.1), NE (6 vs 12.9) |
| extreme_heat | 49 | MO (0 vs 4.9) |
| tornado | 15 | TX (0 vs 3.1) |
| winter_storm | 0 | none |
| volcanic | 9 | WA (0 vs 3.4) |

## Spatial clustering of the gap score

Hazards with fewer than 30 located projects are skipped. p = 0.001 is the smallest value 999 permutations can give.

| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |
|---|---|---|---|---|---|---|
| all | 49 | 0.594 | -0.021 | 6.31 | 0.001 | LL: IA, IL, IN, KY, MI, MO, NY, OH, PA, WI, WV; HH: AZ, CO, ID, MT, NM, NV, OR, UT, WA, WY; LH: CA; HL: DE |
| hurricane | 49 | 0.031 | -0.021 | 0.58 | 0.258 | LL: DC, DE, MD; HH: AR; LH: MO, NM; HL: NY, WV |
| flood | 49 | 0.294 | -0.021 | 3.14 | 0.004 | LL: IN, KY, MI, OH; HH: GA; HL: NV |
| wildfire | 49 | 0.110 | -0.021 | 1.32 | 0.100 | LL: KS, MO, OK; HH: AL, GA, ID, NC, SC; LH: FL; HL: IA |
| earthquake | 49 | -0.074 | -0.021 | -0.55 | 0.288 | LL: MS, TN; HH: CO; HL: AL, LA, OK |
| tsunami | | skipped (12 projects) | | | | |
| landslide | | skipped (16 projects) | | | | |
| drought | 49 | 0.490 | -0.021 | 5.48 | 0.001 | LL: DC, DE, KY, MD, MO, WV; HH: AZ, ID, MT, NV, OR, UT, WA, WY; LH: CA; HL: WI |
| extreme_heat | 49 | 0.147 | -0.021 | 1.72 | 0.052 | LL: DE, KS, OK; HH: GA, MT, NC; LH: NV; HL: IA |
| tornado | | skipped (15 projects) | | | | |
| winter_storm | | skipped (0 projects) | | | | |
| volcanic | | skipped (9 projects) | | | | |

LISA quadrants on the gap score: LL = a low-gap (under-researched) state among under-researched neighbors; HH = over-researched among over-researched; LH/HL = outliers. With 49 units and many hazards tested, individual LISA p-values are not corrected for multiple comparisons; read them as exploratory.

## Caveats

- Project counts are not funding or effort, and NSF is not all hazard research (no NOAA, USGS, DOE, DoD, or private work).
- Most hazard-research projects name no place, so they are not counted anywhere. A state with few located projects may still benefit from national-scope research.
- Location is where the abstract says the research is aimed, as read by the model, not the PI's institution.
- EAL measures expected loss, not research need. Some hazards (e.g. drought, heat) have loss concentrated in agriculture or population terms that research may address nationally rather than by state.
- Hazard mapping is approximate (e.g. model `flood` = NRI inland + coastal flooding; `winter_storm` = winter weather + ice storm + cold wave).
- Over-represented states may reflect field sites for basic geoscience (volcanoes, permafrost, Yellowstone, fault zones) more than loss-reduction research. Splitting by research type would test this, once that field is validated.
- 49-51 states is a small sample for spatial statistics, and the state is a coarse unit: a gap here is a prompt for a closer look, not a finding about specific communities.
- The model's state tags are a weak field: it misses some named places and has expanded broad regions into many states. See the gold-set agreement report for this model and prompt for current numbers. The fractional-counting check above limits the second problem; the first adds noise this analysis cannot correct.
- The sector field is not used here (see the known military over-tagging problem).
