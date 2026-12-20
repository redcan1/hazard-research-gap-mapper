# Geocoding cross-check of state tags (qwen2.5:7b, prompt v4)

Generated 2026-12-20 by `python -m hazard_gap.agent.geocheck` from `C:\PersonalProjects\Hazard Reaserch Gap Mapper\data\processed\extractions_qwen2.5_7b_v4.jsonl`. Every number below comes from that run.

- Hazard-research projects checked: 2,027; place entries: 2,298; geocoded: 1,556 (unique queries are cached).
- Geocoder: OpenStreetMap Nominatim, top 3 candidates per place name as written by the model. Its top match can itself be wrong for ambiguous names, so a conflict is a flag for review, not proof the model is wrong.

## Outcomes by place level

| Level | agree | agree_ambiguous | agree_with_hint | conflict | conflict_unverified | model_us_geo_foreign | model_missed | agree_no_state | not_found | skipped_state_name | skipped_generic | skipped_national |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| city | 264 | 20 | 13 | 0 | 2 | 0 | 5 | 59 | 34 | 2 | 6 | 0 |
| county | 77 | 14 | 2 | 0 | 2 | 1 | 0 | 4 | 10 | 1 | 4 | 0 |
| international | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 119 | 30 | 8 | 1 | 0 |
| national | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 225 |
| region | 49 | 1 | 4 | 2 | 4 | 3 | 48 | 53 | 322 | 0 | 35 | 0 |
| site | 63 | 9 | 10 | 0 | 3 | 2 | 6 | 19 | 130 | 0 | 4 | 0 |
| state | 70 | 4 | 3 | 2 | 3 | 12 | 0 | 21 | 54 | 455 | 1 | 0 |
| **all** | **523** | **48** | **32** | **4** | **14** | **18** | **62** | **275** | **580** | **466** | **51** | **225** |

Point-like places (city, county, site) geocoded: 749. Agree (incl. ambiguous, with hint): 63%; conflict: 0%; model says U.S. but geocoder says foreign: 0%; model missed a U.S. state: 1%; not found: 23%. Only these places are corrected in the adjusted states.

## Corrections applied: point-like places (14)

Region and state-level entries are never corrected (the geocoder returns one point for a region), so they are not listed here; see the JSONL output.

| Award | Place (as extracted) | Level | Model states | Outcome | Geocoder top match |
|---|---|---|---|---|---|
| 2423275 | El Paso | city | - | model_missed | El Paso, El Paso County, Texas, United States |
| 1735609 | New Orleans | city | - | model_missed | New Orleans, Orleans Parish, Louisiana, United States |
| 1463093 | New York City | city | - | model_missed | New York, United States |
| 1735609 | New York City | city | - | model_missed | New York, United States |
| 2022720 | New York City | city | - | model_missed | New York, United States |
| 1660244 | Amite River | site | - | model_missed | Amite River, Louisiana, United States |
| 1801367 | Galveston Bay | site | - | model_missed | Galveston Bay, Chambers County, Texas, United States |
| 2324988 | Konza Prairie Biological Station | site | - | model_missed | Konza Prairie Biological Station, Riley County, Kansas, United States |
| 2544796 | San Andreas fault | site | - | model_missed | San Andreas Fault, San Mateo County, California, United States |
| 1614218 | Sierra Nevada | site | - | model_missed | Sierra Nevada, Tulare County, California, United States |
| 1638434 | Taan Fiord | site | - | model_missed | Taan Fiord, Yakutat, Alaska, United States |
| 2314270 | Nicoya peninsula | county | CA | model_us_geo_foreign | Nicoya Peninsula, Guanacaste, Costa Rica |
| 1801845 | Anegada | site | VI | model_us_geo_foreign | Anegada, British Virgin Islands |
| 1927216 | Dead Sea | site | IL | model_us_geo_foreign | Dead Sea, Area C, Judea and Samaria, Palestinian Territories |
