# State-level research gap analysis (qwen2.5:7b, prompt v4)

Generated 2027-01-02 by `python -m hazard_gap.analysis.run`. Every number below comes from that run.

> **Not human-validated.** The extractions have been checked only by agreement with LLM-written reference labels on a 100-award gold set (see `data/gold/gold_report_qwen2.5_7b_v4_vs_claude-opus-5-5.md`), not against human labels. Treat these results as provisional.

## Inputs

- Sources: NSF; awards with start year 2022-2025 (4,279 extraction records outside the window left out). Extraction files: `data/processed/extractions_qwen2.5_7b_v4.jsonl` (prompt v4).
- NSF awards (start year 2022-2025) with extraction records: 2,096. NSF gives each institution in a collaborative project its own award ID with the same abstract, so awards with an identical abstract are counted as one project: 1,535 projects, of which 361 have more than one award (922 awards).
- Successful extractions (projects): 1,535 (failed extractions are not counted).
- Flagged as hazard research by the model: 730 projects.
- Of those, located in at least one of the 50 states or DC: 343 (47%); with at least one hazard that maps to the NRI: 340. Only these enter the comparison.
- State-project attributions (a project naming 2 states counts twice): 537.
- Risk: FEMA National Risk Index v1.20 (December 2025), Expected Annual Loss total (building + dollarized population + agriculture). The all-hazards baseline sums EAL over the 11 hazards that the award search and extraction cover (hurricane, inland + coastal flooding, wildfire, earthquake, tsunami, landslide, drought, heat wave, tornado, winter weather + ice storm + cold wave, volcanic). Hail, strong wind, lightning and avalanche are left out because no award search targeted them; the full NRI composite is reported as a sensitivity check below.

## Method

The counting unit is the project. For each state, expected projects = total projects x the state's share of national EAL. Gap score = ln((observed + 1) / (expected + 1)). Negative means less research than the state's share of loss implies. A state is flagged as a gap when its EAL is in the top third of states, it is expected to have at least 3 projects, and observed projects are under half of expected. Spatial clustering of the gap score uses the contiguous 48 states + DC (queen contiguity, row-standardized, 999 permutations); Alaska and Hawaii are excluded from spatial statistics only.

## All hazards: largest gaps

| State | EAL | EAL share | Projects | Expected | Gap score | Flagged |
|---|---|---|---|---|---|---|
| Missouri | $3.65B | 2.6% | 2 | 13.8 | -1.60 | yes |
| Illinois | $6.13B | 4.3% | 4 | 23.2 | -1.58 | yes |
| Wisconsin | $2.35B | 1.7% | 3 | 8.9 | -0.91 |  |
| New Jersey | $2.93B | 2.1% | 4 | 11.1 | -0.88 | yes |
| Ohio | $2.82B | 2.0% | 4 | 10.7 | -0.85 | yes |
| Indiana | $2.18B | 1.5% | 3 | 8.3 | -0.84 |  |
| Pennsylvania | $3.90B | 2.8% | 6 | 14.8 | -0.81 | yes |
| District of Columbia | $280M | 0.2% | 0 | 1.1 | -0.72 |  |
| Arizona | $3.53B | 2.5% | 6 | 13.4 | -0.72 | yes |
| Massachusetts | $1.44B | 1.0% | 3 | 5.4 | -0.48 |  |
| California | $30.13B | 21.3% | 72 | 114.2 | -0.46 |  |
| New York | $4.10B | 2.9% | 10 | 15.6 | -0.41 |  |
| Arkansas | $1.65B | 1.2% | 4 | 6.3 | -0.37 |  |
| Georgia | $3.13B | 2.2% | 8 | 11.9 | -0.36 |  |
| North Carolina | $4.23B | 3.0% | 11 | 16.0 | -0.35 |  |

## All hazards: most over-represented

| State | EAL share | Projects | Expected | Gap score |
|---|---|---|---|---|
| Alaska | 0.6% | 27 | 3.3 | +1.87 |
| Wyoming | 0.2% | 11 | 1.1 | +1.77 |
| Hawaii | 0.7% | 27 | 4.0 | +1.72 |
| Colorado | 1.1% | 22 | 6.1 | +1.18 |
| Oregon | 1.8% | 30 | 9.4 | +1.09 |
| Maine | 0.3% | 6 | 1.5 | +1.03 |
| Montana | 0.5% | 9 | 2.7 | +1.00 |
| New Mexico | 0.7% | 10 | 3.5 | +0.89 |
| Rhode Island | 0.1% | 3 | 0.8 | +0.80 |
| Idaho | 0.5% | 7 | 2.7 | +0.78 |

## Sensitivity: full NRI composite EAL

Same project counts, compared against EAL_VALT (all 18 NRI hazards). Spearman rank correlation of state gap scores with the main baseline: 0.990. Moran's I = 0.332 (p = 0.001). Flagged gap states: AZ, IL, MO, NJ, OH, PA (main baseline: AZ, IL, MO, NJ, OH, PA).

## Sensitivity: fractional counting

9 located projects name 5 or more states (often a broad region such as "western US" expanded into states) and supply 106 of the 537 state attributions. Here each project adds 1/k to each of its k states instead of 1. Spearman rank correlation of state gap scores with the main analysis: 0.862. Moran's I = 0.265 (p = 0.003). LISA low-low: IL, IN, KY, MO, TN; high-high: ID, MT, NV, UT, WA, WY. Flagged gap states: AZ, GA, IL, MO, NJ, OH, PA, TN.

## Sensitivity: geocoder-corrected states

States re-checked by geocoding the places the model extracted (`python -m hazard_gap.agent.geocheck`, file `data/processed/geocheck_qwen2.5_7b_v4.jsonl`). Only cities, counties, and sites are corrected; regions keep the model's states. Projects whose state set changed: 3. State-project attributions: 538 (main: 537). Spearman rank correlation of state gap scores with the main analysis: 0.998. Moran's I = 0.332 (p = 0.001). Flagged gap states: AZ, IL, MO, NJ, OH, PA.

## Sensitivity: NSF dollars instead of counts

Each counted project's NSF dollars (`estimatedTotalAmt`, the planned total, summed over its awards; not inflation-adjusted) are split evenly across its states. 340 projects, $383M in total; median project $330k, which replaces the +1 in the gap score, and a state is flagged only if it should have at least 3 x that. The 10 largest projects hold 40% of the dollars.

| Variant | Spearman vs main | vs fractional counts | Moran's I (p) | LISA low-low | Flagged gap states |
|---|---|---|---|---|---|
| Dollars | 0.795 | 0.839 | 0.136 (0.047) | IA, IL, WI | AZ, GA, IL, MO, NJ, NY, OH, PA, TN |
| Dollars, each project capped at the 95th percentile ($5.6M; 17 capped) | 0.821 | 0.852 | 0.147 (0.038) | IA, IL, WI | AZ, GA, IL, MO, NJ, NY, OH, PA, TN |

Largest projects by dollars:

| Project | Dollars | States | Title |
|---|---|---|---|
| 2148788 | $20.0M | NV | RII Track-1: Harnessing the Data Revolution for Fire Science |
| 2209284 | $20.0M | FL | Large-scale CoPe: Strong Coasts: Developing Solutions with Nature and People |
| 2242802 | $20.0M | MT | Research Infrastructure: RII Track 1: Integrating Montana's Environmental Research with Smart Sensors (IMERSS) |
| 2344533 | $20.0M | KY | RII Track-1: Climate Resilience through Multidisciplinary Big Data Learning, Prediction & Building Response Systems (CLIMBS) |
| 2209190 | $16.2M | NC, TX | Large-scale CoPe: Coastal Hazards, Economic prosperity, and Resilience |
| 2315760 | $15.0M | CO, WY | NSF Engines: Colorado - Wyoming Climate Resilience Engine |
| 2131961 | $12.8M | FL | Mid-scale RI-1 (M1:DP): National Full-Scale Testing Infrastructure for Community Hardening in Extreme Wind, Surge, and Wave Events (NICHE) |
| 2318375 | $11.9M | AK | NNA Collaboratory: Collaborative Research: ACTION - Alaska Coastal Cooperative for Co-producing Transformative Ideas and Opportunities in the North |
| 2329819 | $10.7M | CA, OR, WA | Research Infrastructure: Mid-scale RI-1 (M1:IP): Creating an Offshore Subduction Zone Observatory in Cascadia with the Ocean Observatories Initiative Regional Cabled Array |
| 2228180 | $7.2M | NM, TX | Implementation Grant: Community-driven Inclusive Excellence and Leadership Opportunities in the Geosciences (CIELO-G) |

Dollars by state (all hazards), largest shortfalls first:

| State | Dollars | Expected | Gap score | Flagged |
|---|---|---|---|---|
| Illinois | $104k | $16.6M | -3.66 | yes |
| Missouri | $391k | $9.9M | -2.65 | yes |
| Wisconsin | $152k | $6.3M | -2.63 |  |
| Indiana | $226k | $5.9M | -2.41 |  |
| Georgia | $669k | $8.4M | -2.17 | yes |
| New Jersey | $643k | $7.9M | -2.14 | yes |
| Minnesota | $657k | $6.1M | -1.88 |  |
| Connecticut | $235k | $3.2M | -1.83 |  |
| Tennessee | $1.2M | $7.7M | -1.69 | yes |
| Maryland | $243k | $2.7M | -1.65 |  |
| Arizona | $1.6M | $9.5M | -1.63 | yes |
| Ohio | $1.5M | $7.6M | -1.49 | yes |

## Sensitivity: counting awards instead of projects

Every award counts, so a project with awards at three institutions counts three times. State-award attributions: 802. Spearman rank correlation of state gap scores with the main analysis: 0.955. Moran's I = 0.232 (p = 0.006). Flagged gap states: AZ, IL, MO, NJ, OH, PA.

## Extraction consistency across sibling awards

Sibling awards share an abstract, so the model should give them the same answer. Of 136 multi-award projects with two or more successful extractions, siblings disagree on is-hazard-research in 5 (3.7%) and on the set of U.S. states in 0 (0.0%). The main analysis uses the lowest award ID in each project.

## By hazard

Counts are projects whose hazard list includes that hazard. A hazard with no located projects has an empty row.

| Hazard | Located projects | Flagged gap states (high EAL, < 50% of expected) |
|---|---|---|
| hurricane | 72 | LA (2 vs 9.0), SC (3 vs 6.9) |
| flood | 182 | MO (0 vs 4.3), IL (1 vs 8.1), CA (7 vs 32.4), OH (1 vs 5.4), NJ (2 vs 5.9), IN (1 vs 3.3), AZ (2 vs 5.5) |
| wildfire | 112 | AZ (1 vs 6.6), CA (24 vs 51.4), WA (2 vs 5.0) |
| earthquake | 97 | UT (1 vs 3.3) |
| tsunami | 16 | none |
| landslide | 8 | CA (1 vs 4.1) |
| drought | 87 | IA (0 vs 7.2), CA (8 vs 32.5), TX (3 vs 13.4), KS (1 vs 3.3) |
| extreme_heat | 13 | none |
| tornado | 3 | none |
| winter_storm | 0 | none |
| volcanic | 3 | none |

## Spatial clustering of the gap score

Hazards with fewer than 30 located projects are skipped. p = 0.001 is the smallest value 999 permutations can give.

| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |
|---|---|---|---|---|---|---|
| all | 49 | 0.329 | -0.021 | 3.67 | 0.001 | LL: IA, IL, IN, KY, MI, MO, TN, WI; HH: CO, ID, MT, SD, UT, WA, WY |
| hurricane | 49 | 0.164 | -0.021 | 1.99 | 0.030 | LL: DE, RI; HH: AZ, KS, NE, NM, OK, WY; HL: NY |
| flood | 49 | 0.069 | -0.021 | 0.98 | 0.155 | LL: IL, NY; HH: ID, MT, SD, WY; HL: IA, KY, MI |
| wildfire | 49 | -0.031 | -0.021 | -0.15 | 0.449 | LL: AZ, CA, NM, NV; LH: FL, MS, NE; HL: OR |
| earthquake | 49 | 0.249 | -0.021 | 2.80 | 0.009 | LL: IL, IN, KY, TN; HH: MA, NH; HL: IA |
| tsunami | | skipped (16 projects) | | | | |
| landslide | | skipped (8 projects) | | | | |
| drought | 49 | 0.245 | -0.021 | 2.77 | 0.006 | LL: DC, MO; HH: ID, MT, ND, UT, WA, WY |
| extreme_heat | | skipped (13 projects) | | | | |
| tornado | | skipped (3 projects) | | | | |
| winter_storm | | skipped (0 projects) | | | | |
| volcanic | | skipped (3 projects) | | | | |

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
