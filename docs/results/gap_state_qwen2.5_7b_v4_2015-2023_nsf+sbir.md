# State-level research gap analysis (qwen2.5:7b, prompt v4)

Generated 2027-01-02 by `python -m hazard_gap.analysis.run`. Every number below comes from that run.

> **Not human-validated.** The extractions have been checked only by agreement with LLM-written reference labels on a 100-award gold set (see `data/gold/gold_report_qwen2.5_7b_v4_vs_claude-opus-5-5.md`), not against human labels. Treat these results as provisional.

## Inputs

- Sources: NSF, SBIR; awards with start year 2015-2023 (1,304 extraction records outside the window left out). Extraction files: `data/processed/extractions_qwen2.5_7b_v4.jsonl` (prompt v4); `data/processed/extractions_sbir_qwen2.5_7b_v4.jsonl` (prompt v4).
- Awards (start year 2015-2023; NSF 5,071, SBIR 400) with extraction records: 5,471. NSF gives each institution in a collaborative project its own award ID with the same abstract, so awards with an identical abstract are counted as one project: 4,104 projects, of which 909 have more than one award (2,276 awards).
- Successful extractions (projects): 4,104 (failed extractions are not counted).
- Flagged as hazard research by the model: 1,696 projects.
- Of those, located in at least one of the 50 states or DC: 705 (42%); with at least one hazard that maps to the NRI: 692. Only these enter the comparison.
- State-project attributions (a project naming 2 states counts twice): 1,010.
- Risk: FEMA National Risk Index v1.20 (December 2025), Expected Annual Loss total (building + dollarized population + agriculture). The all-hazards baseline sums EAL over the 11 hazards that the award search and extraction cover (hurricane, inland + coastal flooding, wildfire, earthquake, tsunami, landslide, drought, heat wave, tornado, winter weather + ice storm + cold wave, volcanic). Hail, strong wind, lightning and avalanche are left out because no award search targeted them; the full NRI composite is reported as a sensitivity check below.

## Method

The counting unit is the project. For each state, expected projects = total projects x the state's share of national EAL. Gap score = ln((observed + 1) / (expected + 1)). Negative means less research than the state's share of loss implies. A state is flagged as a gap when its EAL is in the top third of states, it is expected to have at least 3 projects, and observed projects are under half of expected. Spatial clustering of the gap score uses the contiguous 48 states + DC (queen contiguity, row-standardized, 999 permutations); Alaska and Hawaii are excluded from spatial statistics only.

## All hazards: largest gaps

| State | EAL | EAL share | Projects | Expected | Gap score | Flagged |
|---|---|---|---|---|---|---|
| Kentucky | $2.15B | 1.5% | 3 | 15.3 | -1.41 |  |
| Missouri | $3.65B | 2.6% | 6 | 26.0 | -1.35 | yes |
| Illinois | $6.13B | 4.3% | 11 | 43.7 | -1.32 | yes |
| Pennsylvania | $3.90B | 2.8% | 8 | 27.8 | -1.16 | yes |
| Tennessee | $2.86B | 2.0% | 6 | 20.4 | -1.12 | yes |
| Iowa | $1.56B | 1.1% | 3 | 11.2 | -1.11 |  |
| District of Columbia | $280M | 0.2% | 0 | 2.0 | -1.10 |  |
| New Jersey | $2.93B | 2.1% | 7 | 20.9 | -1.01 | yes |
| Wisconsin | $2.35B | 1.7% | 6 | 16.7 | -0.93 |  |
| Kansas | $1.52B | 1.1% | 4 | 10.8 | -0.86 |  |
| Arkansas | $1.65B | 1.2% | 5 | 11.8 | -0.76 |  |
| Ohio | $2.82B | 2.0% | 9 | 20.1 | -0.75 | yes |
| West Virginia | $959M | 0.7% | 3 | 6.8 | -0.67 |  |
| Minnesota | $2.27B | 1.6% | 8 | 16.2 | -0.65 |  |
| Nebraska | $925M | 0.7% | 3 | 6.6 | -0.64 |  |

## All hazards: most over-represented

| State | EAL share | Projects | Expected | Gap score |
|---|---|---|---|---|
| Alaska | 0.6% | 56 | 6.3 | +2.06 |
| Wyoming | 0.2% | 13 | 2.0 | +1.55 |
| Hawaii | 0.7% | 26 | 7.5 | +1.15 |
| Maine | 0.3% | 11 | 2.8 | +1.15 |
| Oregon | 1.8% | 56 | 17.8 | +1.11 |
| Colorado | 1.1% | 36 | 11.4 | +1.09 |
| Vermont | 0.1% | 6 | 1.5 | +1.03 |
| Idaho | 0.5% | 14 | 5.0 | +0.92 |
| Rhode Island | 0.1% | 5 | 1.5 | +0.87 |
| New Mexico | 0.7% | 15 | 6.6 | +0.75 |

## Sensitivity: full NRI composite EAL

Same project counts, compared against EAL_VALT (all 18 NRI hazards). Spearman rank correlation of state gap scores with the main baseline: 0.996. Moran's I = 0.499 (p = 0.001). Flagged gap states: IL, MO, NJ, OH, PA, TN (main baseline: IL, MO, NJ, OH, PA, TN).

## Sensitivity: fractional counting

19 located projects name 5 or more states (often a broad region such as "western US" expanded into states) and supply 162 of the 1,010 state attributions. Here each project adds 1/k to each of its k states instead of 1. Spearman rank correlation of state gap scores with the main analysis: 0.915. Moran's I = 0.407 (p = 0.001). LISA low-low: DE, IA, IL, IN, KY, MI, MO, OH, WI, WV; high-high: AZ, ID, NM, NV, OR, UT, WA. Flagged gap states: GA, IL, MI, MO, NJ, OH, PA, TN.

## Sensitivity: geocoder-corrected states

States re-checked by geocoding the places the model extracted (`python -m hazard_gap.agent.geocheck`, file `data/processed/geocheck_qwen2.5_7b_v4.jsonl`). Only cities, counties, and sites are corrected; regions keep the model's states. Projects whose state set changed: 5. State-project attributions: 1,014 (main: 1,010). Spearman rank correlation of state gap scores with the main analysis: 0.999. Moran's I = 0.494 (p = 0.001). Flagged gap states: IL, MO, NJ, OH, PA, TN.

## Sensitivity: award dollars instead of counts

Each counted project's dollars (NSF `estimatedTotalAmt`, the planned total; `awardAmount` for the other sources, which for USAspending is the amount obligated so far, so not the same measure; summed over its awards; not inflation-adjusted) are split evenly across its states. 692 projects, $547M in total; median project $200k, which replaces the +1 in the gap score, and a state is flagged only if it should have at least 3 x that. The 10 largest projects hold 32% of the dollars.

| Variant | Spearman vs main | vs fractional counts | Moran's I (p) | LISA low-low | Flagged gap states |
|---|---|---|---|---|---|
| Dollars | 0.835 | 0.830 | 0.290 (0.001) | IA, IL, IN, KY, MO, WI, WV | GA, IL, LA, MO, NJ, NY, OH, PA, SC, TN |
| Dollars, each project capped at the 95th percentile ($2.7M; 35 capped) | 0.868 | 0.870 | 0.349 (0.001) | IA, IL, IN, KY, MO, TN, WV | GA, IL, MO, NJ, OH, PA, SC, TN |

Largest projects by dollars:

| Project | Dollars | States | Title |
|---|---|---|---|
| 1556770 | $20.0M | VT | RII Track-1 Lake Champlain Basin Resilience to Extreme Events |
| 2148788 | $20.0M | NV | RII Track-1: Harnessing the Data Revolution for Fire Science |
| 2209284 | $20.0M | FL | Large-scale CoPe: Strong Coasts: Developing Solutions with Nature and People |
| 2242802 | $20.0M | MT | Research Infrastructure: RII Track 1: Integrating Montana's Environmental Research with Smart Sensors (IMERSS) |
| 2103713 | $18.9M | CA, OR, WA | Large-Scale CoPe: The Cascadia Coastlines and People Hazards Research Hub |
| 1840870 | $16.3M | CA | Natural Hazards Engineering Research Infrastructure: Upgrade of the Large High Performance Outdoor Shake Table to Six Degrees of Freedom |
| 2209190 | $16.2M | NC, TX | Large-scale CoPe: Coastal Hazards, Economic prosperity, and Resilience |
| 2022469 | $15.5M | CA, TX, WA | Natural Hazards Engineering Research Infrastructure: Cyberinfrastructure (DesignSafe) 2020-2025 |
| 1600087 | $14.9M | CA | Southern California Earthquake Center: Research Program in Earthquake System Science, 2017-2022 |
| 2131961 | $12.8M | FL | Mid-scale RI-1 (M1:DP): National Full-Scale Testing Infrastructure for Community Hardening in Extreme Wind, Surge, and Wave Events (NICHE) |

Dollars by state (all hazards), largest shortfalls first:

| State | Dollars | Expected | Gap score | Flagged |
|---|---|---|---|---|
| Kentucky | $121k | $8.3M | -3.28 |  |
| Missouri | $351k | $14.1M | -3.25 | yes |
| Wisconsin | $342k | $9.0M | -2.84 |  |
| Tennessee | $694k | $11.0M | -2.53 | yes |
| Illinois | $2.7M | $23.7M | -2.12 | yes |
| New Jersey | $1.3M | $11.3M | -2.05 | yes |
| Maryland | $318k | $3.8M | -2.04 |  |
| Iowa | $645k | $6.0M | -2.00 |  |
| Minnesota | $1.1M | $8.8M | -1.96 |  |
| District of Columbia | $0k | $1.1M | -1.86 |  |
| Connecticut | $571k | $4.6M | -1.83 |  |
| Pennsylvania | $2.8M | $15.1M | -1.64 | yes |

## Sensitivity: counting awards instead of projects

Every award counts, so a project with awards at three institutions counts three times. State-award attributions: 1,396. Spearman rank correlation of state gap scores with the main analysis: 0.985. Moran's I = 0.497 (p = 0.001). Flagged gap states: IL, MI, MO, NJ, OH, PA, TN.

## Extraction consistency across sibling awards

Sibling awards share an abstract, so the model should give them the same answer. Of 395 multi-award projects with two or more successful extractions, siblings disagree on is-hazard-research in 10 (2.5%) and on the set of U.S. states in 9 (2.3%). The main analysis uses the lowest award ID in each project.

## By hazard

Counts are projects whose hazard list includes that hazard. A hazard with no located projects has an empty row.

| Hazard | Located projects | Flagged gap states (high EAL, < 50% of expected) |
|---|---|---|
| hurricane | 188 | VA (0 vs 3.2), AL (1 vs 7.0), LA (10 vs 23.4), SC (8 vs 18.0), MS (2 vs 4.5) |
| flood | 282 | CA (15 vs 50.2), AZ (2 vs 8.5), MO (2 vs 6.7), OH (3 vs 8.3), KY (2 vs 5.4), PA (5 vs 11.7), IL (6 vs 12.5) |
| wildfire | 155 | FL (0 vs 4.4), AZ (4 vs 9.1), TX (2 vs 5.0) |
| earthquake | 244 | MO (1 vs 4.4), TN (3 vs 7.1), UT (4 vs 8.3), IL (2 vs 4.5) |
| tsunami | 36 | HI (0 vs 5.2) |
| landslide | 25 | CA (6 vs 12.8) |
| drought | 140 | IA (0 vs 11.6), VA (0 vs 4.0), NE (1 vs 5.4), TX (8 vs 21.5), KS (2 vs 5.3), OK (2 vs 5.0), CA (26 vs 52.4), IL (2 vs 4.3) |
| extreme_heat | 32 | MO (0 vs 3.2), TX (1 vs 3.6) |
| tornado | 18 | none |
| winter_storm | 0 | none |
| volcanic | 9 | WA (1 vs 3.4), HI (2 vs 4.3) |

## Spatial clustering of the gap score

Hazards with fewer than 30 located projects are skipped. p = 0.001 is the smallest value 999 permutations can give.

| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |
|---|---|---|---|---|---|---|
| all | 49 | 0.488 | -0.021 | 5.27 | 0.001 | LL: IA, IL, IN, KY, MD, MO, OH, TN, VA, WI, WV; HH: ID, MT, NH, UT, WA, WY; LH: AZ; HL: DE |
| hurricane | 49 | 0.272 | -0.021 | 3.15 | 0.004 | LL: DC, DE, MD, MS, RI, WV; HH: CO, IA, KS, NE, NM, NV, OK, OR; HL: NY |
| flood | 49 | 0.181 | -0.021 | 2.04 | 0.025 | LL: KS, KY, MO; HH: NH; LH: MT |
| wildfire | 49 | 0.148 | -0.021 | 1.84 | 0.040 | LL: AL, MO, NM, TX; HH: MT; LH: KY |
| earthquake | 49 | 0.270 | -0.021 | 3.11 | 0.001 | LL: AL, IL, KY, TN, WV; HH: MA, NH, NM, TX; HL: FL, IN, NC |
| tsunami | 49 | -0.010 | -0.021 | 0.12 | 0.405 | LL: AZ; LH: AR, SC; HL: OR |
| landslide | | skipped (25 projects) | | | | |
| drought | 49 | 0.368 | -0.021 | 4.15 | 0.001 | LL: AR, DC, KY, MO, TN; HH: ID, MT, NV, UT, WA, WY; LH: CA |
| extreme_heat | 49 | 0.457 | -0.021 | 4.81 | 0.001 | LL: AR, IA, IL, KS, KY, LA, MO, OK; HH: CT, MA, NH, NY, RI, VT |
| tornado | | skipped (18 projects) | | | | |
| winter_storm | | skipped (0 projects) | | | | |
| volcanic | | skipped (9 projects) | | | | |

LISA quadrants on the gap score: LL = a low-gap (under-researched) state among under-researched neighbors; HH = over-researched among over-researched; LH/HL = outliers. With 49 units and many hazards tested, individual LISA p-values are not corrected for multiple comparisons; read them as exploratory.

## NSF alone vs all sources (same years)

The same analysis on NSF projects only: 680 counted (all sources: 692). State attributions by source: NSF 995, SBIR 15.

- Flagged, NSF alone: IL, MO, NJ, OH, PA, TN.
- Flagged, all sources: IL, MO, NJ, OH, PA, TN.
- Spearman rank correlation of state gap scores: 0.999.
- Moran's I: NSF alone 0.473 (p = 0.001), all sources 0.488 (p = 0.001).

States flagged in either run, or whose gap score moves by 0.5 or more:

| State | NSF projects | SBIR projects | Gap, NSF alone | Gap, all sources | Flagged (NSF / all) |
|---|---|---|---|---|---|
| Missouri | 6 | 0 | -1.34 | -1.35 | yes / yes |
| Illinois | 11 | 0 | -1.30 | -1.32 | yes / yes |
| Pennsylvania | 7 | 1 | -1.27 | -1.16 | yes / yes |
| Tennessee | 6 | 0 | -1.10 | -1.12 | yes / yes |
| New Jersey | 7 | 0 | -0.99 | -1.01 | yes / yes |
| Ohio | 9 | 0 | -0.73 | -0.75 | yes / yes |

Expected counts are rescaled in each run (each run's total times the state's EAL share), so adding sources can move a state's gap score even where its own count doesn't change.

## Caveats

- Project counts are not funding or effort, and these sources are not all hazard research (no FEMA, DOE, DoD research offices, states, or private work). SBIR awards are small-business product development and rarely state a location. The extraction decides what counts as hazard research; it is unvalidated for sources other than NSF.
- Most hazard-research projects name no place, so they are not counted anywhere. A state with few located projects may still benefit from national-scope research.
- Location is where the abstract says the research is aimed, as read by the model, not the PI's institution.
- EAL measures expected loss, not research need. Some hazards (e.g. drought, heat) have loss concentrated in agriculture or population terms that research may address nationally rather than by state.
- Hazard mapping is approximate (e.g. model `flood` = NRI inland + coastal flooding; `winter_storm` = winter weather + ice storm + cold wave).
- Over-represented states may reflect field sites for basic geoscience (volcanoes, permafrost, Yellowstone, fault zones) more than loss-reduction research. Splitting by research type would test this, once that field is validated.
- 49-51 states is a small sample for spatial statistics, and the state is a coarse unit: a gap here is a prompt for a closer look, not a finding about specific communities.
- The model's state tags are a weak field: it misses some named places and has expanded broad regions into many states. See the gold-set agreement report for this model and prompt for current numbers. The fractional-counting check above limits the second problem; the first adds noise this analysis cannot correct.
- The sector field is not used here (see the known military over-tagging problem).
