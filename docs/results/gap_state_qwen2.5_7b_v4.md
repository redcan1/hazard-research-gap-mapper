# State-level research gap analysis (qwen2.5:7b, prompt v4)

Generated 2026-12-30 by `python -m hazard_gap.analysis.run`. Every number below comes from that run.

> **Not human-validated.** The extractions have been checked only by agreement with LLM-written reference labels on a 100-award gold set (see `data/gold/gold_report_qwen2.5_7b_v4_vs_claude-opus-5-5.md`), not against human labels. Treat these results as provisional.

## Inputs

- NSF awards (start year 2015+) with extraction records: 6,375. NSF gives each institution in a collaborative project its own award ID with the same abstract, so awards with an identical abstract are counted as one project: 4,621 projects, of which 1,156 have more than one award (2,910 awards).
- Successful extractions (projects): 4,621 (failed extractions are not counted).
- Flagged as hazard research by the model: 2,027 projects.
- Of those, located in at least one of the 50 states or DC: 903 (45%); with at least one hazard that maps to the NRI: 888. Only these enter the comparison.
- State-project attributions (a project naming 2 states counts twice): 1,331.
- Risk: FEMA National Risk Index v1.20 (December 2025), Expected Annual Loss total (building + dollarized population + agriculture). The all-hazards baseline sums EAL over the 11 hazards that the award search and extraction cover (hurricane, inland + coastal flooding, wildfire, earthquake, tsunami, landslide, drought, heat wave, tornado, winter weather + ice storm + cold wave, volcanic). Hail, strong wind, lightning and avalanche are left out because no award search targeted them; the full NRI composite is reported as a sensitivity check below.

## Method

The counting unit is the project. For each state, expected projects = total projects x the state's share of national EAL. Gap score = ln((observed + 1) / (expected + 1)). Negative means less research than the state's share of loss implies. A state is flagged as a gap when its EAL is in the top third of states, it is expected to have at least 3 projects, and observed projects are under half of expected. Spatial clustering of the gap score uses the contiguous 48 states + DC (queen contiguity, row-standardized, 999 permutations); Alaska and Hawaii are excluded from spatial statistics only.

## All hazards: largest gaps

| State | EAL | EAL share | Projects | Expected | Gap score | Flagged |
|---|---|---|---|---|---|---|
| Illinois | $6.13B | 4.3% | 12 | 57.6 | -1.51 | yes |
| Missouri | $3.65B | 2.6% | 8 | 34.3 | -1.37 | yes |
| District of Columbia | $280M | 0.2% | 0 | 2.6 | -1.29 |  |
| Kentucky | $2.15B | 1.5% | 6 | 20.2 | -1.11 |  |
| Pennsylvania | $3.90B | 2.8% | 12 | 36.7 | -1.06 | yes |
| Wisconsin | $2.35B | 1.7% | 7 | 22.0 | -1.06 |  |
| New Jersey | $2.93B | 2.1% | 9 | 27.5 | -1.05 | yes |
| Ohio | $2.82B | 2.0% | 10 | 26.4 | -0.91 | yes |
| Tennessee | $2.86B | 2.0% | 11 | 26.8 | -0.84 | yes |
| Minnesota | $2.27B | 1.6% | 9 | 21.4 | -0.80 |  |
| Kansas | $1.52B | 1.1% | 6 | 14.3 | -0.78 |  |
| Arkansas | $1.65B | 1.2% | 7 | 15.5 | -0.73 |  |
| Iowa | $1.56B | 1.1% | 7 | 14.7 | -0.67 |  |
| Indiana | $2.18B | 1.5% | 10 | 20.5 | -0.67 |  |
| Michigan | $2.60B | 1.8% | 13 | 24.4 | -0.60 |  |

## All hazards: most over-represented

| State | EAL share | Projects | Expected | Gap score |
|---|---|---|---|---|
| Alaska | 0.6% | 77 | 8.3 | +2.13 |
| Wyoming | 0.2% | 20 | 2.6 | +1.76 |
| Hawaii | 0.7% | 40 | 9.9 | +1.32 |
| Oregon | 1.8% | 77 | 23.4 | +1.16 |
| Maine | 0.3% | 13 | 3.7 | +1.09 |
| Colorado | 1.1% | 46 | 15.0 | +1.08 |
| Idaho | 0.5% | 20 | 6.6 | +1.02 |
| Vermont | 0.1% | 7 | 2.0 | +0.99 |
| Rhode Island | 0.1% | 7 | 2.0 | +0.99 |
| New Mexico | 0.7% | 21 | 8.7 | +0.82 |

## Sensitivity: full NRI composite EAL

Same project counts, compared against EAL_VALT (all 18 NRI hazards). Spearman rank correlation of state gap scores with the main baseline: 0.996. Moran's I = 0.445 (p = 0.001). Flagged gap states: IL, MO, NJ, OH, PA, TN (main baseline: IL, MO, NJ, OH, PA, TN).

## Sensitivity: fractional counting

24 located projects name 5 or more states (often a broad region such as "western US" expanded into states) and supply 225 of the 1,331 state attributions. Here each project adds 1/k to each of its k states instead of 1. Spearman rank correlation of state gap scores with the main analysis: 0.907. Moran's I = 0.393 (p = 0.001). LISA low-low: IA, IL, IN, KY, MI, MO, OH, WI; high-high: AZ, CO, ID, NM, NV, OR, UT, WA. Flagged gap states: GA, IL, MI, MO, NJ, OH, PA, TN.

## Sensitivity: geocoder-corrected states

States re-checked by geocoding the places the model extracted (`python -m hazard_gap.agent.geocheck`, file `data/processed/geocheck_qwen2.5_7b_v4.jsonl`). Only cities, counties, and sites are corrected; regions keep the model's states. Projects whose state set changed: 8. State-project attributions: 1,336 (main: 1,331). Spearman rank correlation of state gap scores with the main analysis: 0.999. Moran's I = 0.436 (p = 0.001). Flagged gap states: IL, MO, NJ, OH, PA, TN.

## Sensitivity: NSF dollars instead of counts

Each counted project's NSF dollars (`estimatedTotalAmt`, the planned total, summed over its awards; not inflation-adjusted) are split evenly across its states. 888 projects, $729M in total; median project $250k, which replaces the +1 in the gap score, and a state is flagged only if it should have at least 3 x that. The 10 largest projects hold 25% of the dollars.

| Variant | Spearman vs main | vs fractional counts | Moran's I (p) | LISA low-low | Flagged gap states |
|---|---|---|---|---|---|
| Dollars | 0.814 | 0.810 | 0.179 (0.022) | IA, IL, MI, WI | GA, IL, MI, MO, NJ, NY, OH, PA, SC, TN |
| Dollars, each project capped at the 95th percentile ($2.9M; 45 capped) | 0.885 | 0.891 | 0.284 (0.002) | IA, IL, KY, MO, WI | GA, IL, MO, NJ, NY, OH, PA, TN |

Largest projects by dollars:

| Project | Dollars | States | Title |
|---|---|---|---|
| 1556770 | $20.0M | VT | RII Track-1 Lake Champlain Basin Resilience to Extreme Events |
| 2148788 | $20.0M | NV | RII Track-1: Harnessing the Data Revolution for Fire Science |
| 2209284 | $20.0M | FL | Large-scale CoPe: Strong Coasts: Developing Solutions with Nature and People |
| 2242802 | $20.0M | MT | Research Infrastructure: RII Track 1: Integrating Montana's Environmental Research with Smart Sensors (IMERSS) |
| 2344533 | $20.0M | KY | RII Track-1: Climate Resilience through Multidisciplinary Big Data Learning, Prediction & Building Response Systems (CLIMBS) |
| 2103713 | $18.9M | CA, OR, WA | Large-Scale CoPe: The Cascadia Coastlines and People Hazards Research Hub |
| 1840870 | $16.3M | CA | Natural Hazards Engineering Research Infrastructure: Upgrade of the Large High Performance Outdoor Shake Table to Six Degrees of Freedom |
| 2209190 | $16.2M | NC, TX | Large-scale CoPe: Coastal Hazards, Economic prosperity, and Resilience |
| 2022469 | $15.5M | CA, TX, WA | Natural Hazards Engineering Research Infrastructure: Cyberinfrastructure (DesignSafe) 2020-2025 |
| 2315760 | $15.0M | CO, WY | NSF Engines: Colorado - Wyoming Climate Resilience Engine |

Dollars by state (all hazards), largest shortfalls first:

| State | Dollars | Expected | Gap score | Flagged |
|---|---|---|---|---|
| Missouri | $742k | $18.8M | -2.95 | yes |
| Wisconsin | $442k | $12.1M | -2.88 |  |
| Illinois | $2.7M | $31.5M | -2.39 | yes |
| Minnesota | $1.1M | $11.7M | -2.21 |  |
| New Jersey | $1.5M | $15.1M | -2.18 | yes |
| Tennessee | $1.4M | $14.7M | -2.18 | yes |
| District of Columbia | $0k | $1.4M | -1.91 |  |
| Connecticut | $734k | $6.1M | -1.87 |  |
| Ohio | $2.3M | $14.5M | -1.74 | yes |
| New Hampshire | $212k | $2.3M | -1.69 |  |
| Georgia | $3.2M | $16.1M | -1.56 | yes |
| Arkansas | $1.8M | $8.5M | -1.45 |  |

## Sensitivity: counting awards instead of projects

Every award counts, so a project with awards at three institutions counts three times. State-award attributions: 1,905. Spearman rank correlation of state gap scores with the main analysis: 0.984. Moran's I = 0.383 (p = 0.001). Flagged gap states: IL, MI, MO, NJ, OH, PA, TN.

## Extraction consistency across sibling awards

Sibling awards share an abstract, so the model should give them the same answer. Of 497 multi-award projects with two or more successful extractions, siblings disagree on is-hazard-research in 12 (2.4%) and on the set of U.S. states in 9 (1.8%). The main analysis uses the lowest award ID in each project.

## By hazard

Counts are projects whose hazard list includes that hazard. A hazard with no located projects has an empty row.

| Hazard | Located projects | Flagged gap states (high EAL, < 50% of expected) |
|---|---|---|
| hurricane | 228 | CT (0 vs 3.4), PA (0 vs 3.1), LA (11 vs 28.3), VA (1 vs 3.9), SC (9 vs 21.8), MA (1 vs 3.5), NJ (1 vs 3.4), MS (2 vs 5.4) |
| flood | 406 | CA (18 vs 72.2), MO (2 vs 9.7), AZ (4 vs 12.2), OH (4 vs 12.0), IL (7 vs 18.0), NJ (6 vs 13.2) |
| wildfire | 229 | AZ (4 vs 13.4), FL (3 vs 6.6) |
| earthquake | 309 | MO (1 vs 5.6), TN (3 vs 9.0), IL (2 vs 5.7), UT (5 vs 10.5) |
| tsunami | 45 | HI (1 vs 6.4) |
| landslide | 32 | CA (6 vs 16.4) |
| drought | 169 | IA (0 vs 14.0), VA (0 vs 4.8), GA (0 vs 3.5), NE (2 vs 6.5), KS (2 vs 6.4), TX (10 vs 25.9), IL (2 vs 5.2), CA (31 vs 63.2) |
| extreme_heat | 45 | MO (0 vs 4.5) |
| tornado | 20 | none |
| winter_storm | 0 | none |
| volcanic | 11 | WA (1 vs 4.1) |

## Spatial clustering of the gap score

Hazards with fewer than 30 located projects are skipped. p = 0.001 is the smallest value 999 permutations can give.

| Hazard | n | Moran's I | E[I] | z (perm.) | p (perm.) | LISA clusters (p < 0.05) |
|---|---|---|---|---|---|---|
| all | 49 | 0.433 | -0.021 | 4.74 | 0.001 | LL: IA, IL, IN, KY, MI, MO, OH, TN, VA, WI, WV; HH: ID, MT, NH, UT, WA, WY |
| hurricane | 49 | 0.361 | -0.021 | 4.11 | 0.001 | LL: DC, DE, MD, RI, WV; HH: CA, CO, KS, MO, NE, NM, NV, OK, OR; HL: NY |
| flood | 49 | 0.129 | -0.021 | 1.55 | 0.074 | LL: IL, IN, KY, MO; HH: MT; HL: IA, MI |
| wildfire | 49 | -0.065 | -0.021 | -0.49 | 0.322 | LL: NM; HH: NC; LH: KY |
| earthquake | 49 | 0.268 | -0.021 | 3.09 | 0.002 | LL: AL, IL, IN, KY, TN, WV; HH: MA, NH, NM, TX; HL: FL, NC |
| tsunami | 49 | -0.005 | -0.021 | 0.17 | 0.381 | HH: LA; LH: AR, GA, SC; HL: OR |
| landslide | 49 | 0.037 | -0.021 | 0.67 | 0.252 | LL: KY, VA; HH: ID, UT, WA; LH: CA |
| drought | 49 | 0.356 | -0.021 | 4.04 | 0.001 | LL: AR, DC, KY, MO, WV; HH: ID, MT, NV, UT, WA, WY; LH: CA; HL: TN |
| extreme_heat | 49 | 0.324 | -0.021 | 3.40 | 0.001 | LL: AR, IA, IL, KS, KY, MO, NE, OK; HH: CT, MA, NH, NY, RI, VT |
| tornado | | skipped (20 projects) | | | | |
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
