# State-level research gap analysis (qwen2.5:7b, prompt v4a1)

Generated 2027-01-01 by `python -m hazard_gap.analysis.run`. Every number below comes from that run.

> **Not human-validated.** The extractions have been checked only by agreement with LLM-written reference labels on a 100-award gold set (see `data/gold/gold_report_qwen2.5_7b_v4a1_vs_claude-opus-5-5.md`), not against human labels. Treat these results as provisional.

## Inputs

- NSF awards (start year 2015+) with extraction records: 6,375. NSF gives each institution in a collaborative project its own award ID with the same abstract, so awards with an identical abstract are counted as one project: 4,621 projects, of which 1,156 have more than one award (2,910 awards).
- Successful extractions (projects): 4,621 (failed extractions are not counted).
- Flagged as hazard research by the model: 2,027 projects.
- Of those, located in at least one of the 50 states or DC: 948 (47%); with at least one hazard that maps to the NRI: 933. Only these enter the comparison.
- State-project attributions (a project naming 2 states counts twice): 1,320.
- Risk: FEMA National Risk Index v1.20 (December 2025), Expected Annual Loss total (building + dollarized population + agriculture). The all-hazards baseline sums EAL over the 11 hazards that the award search and extraction cover (hurricane, inland + coastal flooding, wildfire, earthquake, tsunami, landslide, drought, heat wave, tornado, winter weather + ice storm + cold wave, volcanic). Hail, strong wind, lightning and avalanche are left out because no award search targeted them; the full NRI composite is reported as a sensitivity check below.

## Method

The counting unit is the project. For each state, expected projects = total projects x the state's share of national EAL. Gap score = ln((observed + 1) / (expected + 1)). Negative means less research than the state's share of loss implies. A state is flagged as a gap when its EAL is in the top third of states, it is expected to have at least 3 projects, and observed projects are under half of expected. Spatial clustering of the gap score uses the contiguous 48 states + DC (queen contiguity, row-standardized, 999 permutations); Alaska and Hawaii are excluded from spatial statistics only.

## All hazards: largest gaps

| State | EAL | EAL share | Projects | Expected | Gap score | Flagged |
|---|---|---|---|---|---|---|
| Missouri | $3.65B | 2.6% | 6 | 34.0 | -1.61 | yes |
| Tennessee | $2.86B | 2.0% | 6 | 26.6 | -1.37 | yes |
| Illinois | $6.13B | 4.3% | 15 | 57.1 | -1.29 | yes |
| District of Columbia | $280M | 0.2% | 0 | 2.6 | -1.28 |  |
| Kentucky | $2.15B | 1.5% | 6 | 20.0 | -1.10 |  |
| Ohio | $2.82B | 2.0% | 9 | 26.2 | -1.00 | yes |
| Wisconsin | $2.35B | 1.7% | 8 | 21.8 | -0.93 |  |
| South Dakota | $700M | 0.5% | 2 | 6.5 | -0.92 |  |
| New Jersey | $2.93B | 2.1% | 11 | 27.3 | -0.86 | yes |
| Arkansas | $1.65B | 1.2% | 6 | 15.4 | -0.85 |  |
| Pennsylvania | $3.90B | 2.8% | 15 | 36.3 | -0.85 | yes |
| Iowa | $1.56B | 1.1% | 6 | 14.6 | -0.80 |  |
| Maryland | $986M | 0.7% | 4 | 9.2 | -0.71 |  |
| Michigan | $2.60B | 1.8% | 12 | 24.2 | -0.66 | yes |
| Indiana | $2.18B | 1.5% | 10 | 20.3 | -0.66 |  |

## All hazards: most over-represented

| State | EAL share | Projects | Expected | Gap score |
|---|---|---|---|---|
| Alaska | 0.6% | 87 | 8.2 | +2.26 |
| Oregon | 1.8% | 92 | 23.2 | +1.35 |
| Hawaii | 0.7% | 37 | 9.9 | +1.25 |
| Wyoming | 0.2% | 11 | 2.6 | +1.21 |
| Maine | 0.3% | 11 | 3.7 | +0.95 |
| Idaho | 0.5% | 16 | 6.5 | +0.81 |
| Vermont | 0.1% | 5 | 1.9 | +0.71 |
| Rhode Island | 0.1% | 5 | 2.0 | +0.70 |
| Washington | 3.3% | 86 | 43.3 | +0.67 |
| Colorado | 1.1% | 30 | 14.9 | +0.67 |

## Sensitivity: full NRI composite EAL

Same project counts, compared against EAL_VALT (all 18 NRI hazards). Spearman rank correlation of state gap scores with the main baseline: 0.996. Moran's I = 0.425 (p = 0.001). Flagged gap states: IL, MI, MO, NJ, OH, PA, TN (main baseline: IL, MI, MO, NJ, OH, PA, TN).

## Sensitivity: fractional counting

17 located projects name 5 or more states (often a broad region such as "western US" expanded into states) and supply 121 of the 1,320 state attributions. Here each project adds 1/k to each of its k states instead of 1. Spearman rank correlation of state gap scores with the main analysis: 0.934. Moran's I = 0.423 (p = 0.001). LISA low-low: IA, IL, IN, KY, MI, MO, OH, WI; high-high: CO, ID, NM, NV, OR, UT, WA. Flagged gap states: GA, IL, MI, MO, NJ, OH, PA, TN.

## Sensitivity: NSF dollars instead of counts

Each counted project's NSF dollars (`estimatedTotalAmt`, the planned total, summed over its awards; not inflation-adjusted) are split evenly across its states. 933 projects, $723M in total; median project $274k, which replaces the +1 in the gap score, and a state is flagged only if it should have at least 3 x that. The 10 largest projects hold 24% of the dollars.

| Variant | Spearman vs main | vs fractional counts | Moran's I (p) | LISA low-low | Flagged gap states |
|---|---|---|---|---|---|
| Dollars | 0.820 | 0.823 | 0.167 (0.025) | IA, IL, MI, WI | AZ, GA, IL, MI, MO, NJ, OH, PA, SC, TN |
| Dollars, each project capped at the 95th percentile ($2.8M; 47 capped) | 0.897 | 0.897 | 0.261 (0.002) | IA, IL, MI, MO, WI | AZ, GA, IL, MO, NJ, OH, PA, SC, TN |

Largest projects by dollars:

| Project | Dollars | States | Title |
|---|---|---|---|
| 1556770 | $20.0M | VT | RII Track-1 Lake Champlain Basin Resilience to Extreme Events |
| 2148788 | $20.0M | NV | RII Track-1: Harnessing the Data Revolution for Fire Science |
| 2209284 | $20.0M | FL | Large-scale CoPe: Strong Coasts: Developing Solutions with Nature and People |
| 2242802 | $20.0M | MT | Research Infrastructure: RII Track 1: Integrating Montana's Environmental Research with Smart Sensors (IMERSS) |
| 2344533 | $20.0M | KY | RII Track-1: Climate Resilience through Multidisciplinary Big Data Learning, Prediction & Building Response Systems (CLIMBS) |
| 1840870 | $16.3M | CA | Natural Hazards Engineering Research Infrastructure: Upgrade of the Large High Performance Outdoor Shake Table to Six Degrees of Freedom |
| 2209190 | $16.2M | NC, TX | Large-scale CoPe: Coastal Hazards, Economic prosperity, and Resilience |
| 2315760 | $15.0M | CO, WY | NSF Engines: Colorado - Wyoming Climate Resilience Engine |
| 1600087 | $14.9M | CA | Southern California Earthquake Center: Research Program in Earthquake System Science, 2017-2022 |
| 2225286 | $14.5M | CA, OR, WA | Center Operations: Cascadia Region Earthquake Science Center (CRESCENT) |

Dollars by state (all hazards), largest shortfalls first:

| State | Dollars | Expected | Gap score | Flagged |
|---|---|---|---|---|
| Missouri | $488k | $18.6M | -3.21 | yes |
| Wisconsin | $502k | $12.0M | -2.76 |  |
| Indiana | $753k | $11.1M | -2.40 |  |
| Arkansas | $554k | $8.4M | -2.35 |  |
| Tennessee | $1.2M | $14.6M | -2.31 | yes |
| Illinois | $3.3M | $31.3M | -2.18 | yes |
| Minnesota | $1.2M | $11.6M | -2.06 |  |
| Connecticut | $687k | $6.1M | -1.89 |  |
| Ohio | $2.0M | $14.4M | -1.88 | yes |
| District of Columbia | $0k | $1.4M | -1.83 |  |
| New Hampshire | $164k | $2.2M | -1.75 |  |
| New Jersey | $2.7M | $14.9M | -1.64 | yes |

## Sensitivity: counting awards instead of projects

Every award counts, so a project with awards at three institutions counts three times. State-award attributions: 1,931. Spearman rank correlation of state gap scores with the main analysis: 0.975. Moran's I = 0.349 (p = 0.001). Flagged gap states: IL, MI, MO, NJ, OH, PA, TN.

## Extraction consistency across sibling awards

Sibling awards share an abstract, so the model should give them the same answer. Of 497 multi-award projects with two or more successful extractions, siblings disagree on is-hazard-research in 12 (2.4%) and on the set of U.S. states in 8 (1.6%). The main analysis uses the lowest award ID in each project.

## By hazard

Counts are projects whose hazard list includes that hazard. A hazard with no located projects has an empty row.

| Hazard | Located projects | Flagged gap states (high EAL, < 50% of expected) |
|---|---|---|
| hurricane | 227 | PA (0 vs 3.1), CT (1 vs 3.4), MS (2 vs 5.4), LA (13 vs 28.2), SC (10 vs 21.7) |
| flood | 377 | AZ (2 vs 11.4), MO (2 vs 9.0), CA (21 vs 67.1), GA (3 vs 9.1), NJ (5 vs 12.2) |
| wildfire | 219 | FL (2 vs 6.3), AZ (5 vs 12.8) |
| earthquake | 371 | TN (3 vs 10.8), IL (2 vs 6.8), MO (2 vs 6.7), KY (1 vs 3.5), UT (6 vs 12.6) |
| tsunami | 52 | HI (0 vs 7.4) |
| landslide | 30 | CA (4 vs 15.4) |
| drought | 148 | IA (0 vs 12.3), VA (0 vs 4.2), NE (2 vs 5.7), GA (1 vs 3.1), IL (2 vs 4.6) |
| extreme_heat | 55 | MO (0 vs 5.5) |
| tornado | 13 | none |
| winter_storm | 0 | none |
| volcanic | 11 | WA (1 vs 4.1) |

## Spatial clustering of the gap score

Hazards with fewer than 30 located projects are skipped. p = 0.001 is the smallest value 999 permutations can give.

| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |
|---|---|---|---|---|---|---|
| all | 49 | 0.404 | -0.021 | 4.46 | 0.001 | LL: IA, IL, IN, KY, MI, MO, OH, TN, VA, WI, WV; HH: ID, OR, UT, WA; LH: NH |
| hurricane | 49 | 0.277 | -0.021 | 3.32 | 0.002 | LL: DC, DE, MD, PA, WV; HH: CO, MO; LH: IA, KS, NM; HL: NY |
| flood | 49 | -0.002 | -0.021 | 0.17 | 0.405 | LL: AZ, KY, MO, NV |
| wildfire | 49 | 0.155 | -0.021 | 1.87 | 0.040 | HH: MI, NJ, OH, PA, WI; LH: CT, KY, VT; HL: AL, WY |
| earthquake | 49 | 0.277 | -0.021 | 3.20 | 0.001 | LL: AL, IL, IN, KY, MI, OH, TN, VA, WV; HH: NM, TX |
| tsunami | 49 | 0.021 | -0.021 | 0.42 | 0.307 | LL: ME; LH: GA, SC; HL: OR |
| landslide | 49 | -0.066 | -0.021 | -0.45 | 0.340 | LL: AZ, WY; LH: CA |
| drought | 49 | 0.356 | -0.021 | 4.04 | 0.001 | LL: AR, DC, IA, IL, KY, MO, TN, VA, WV; HH: ID, MT, UT, WA, WY; HL: WI |
| extreme_heat | 49 | 0.320 | -0.021 | 3.48 | 0.001 | LL: AR, IA, KS, MO, NE, OK; HH: CT, MA, NH, NY, RI, VT; HL: ID |
| tornado | | skipped (13 projects) | | | | |
| winter_storm | | skipped (0 projects) | | | | |
| volcanic | | skipped (11 projects) | | | | |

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
