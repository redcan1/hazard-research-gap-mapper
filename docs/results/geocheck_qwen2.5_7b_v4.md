# Geocoding cross-check of state tags (qwen2.5:7b, prompt v4)

Generated 2026-12-16 by `python -m hazard_gap.agent.geocheck` from `data\cache\extractions\qwen2.5_7b\v4 (cache, 2103 records)`. Every number below comes from that run.

- Hazard-research projects checked: 791; place entries: 903; geocoded: 620 (unique queries are cached).
- Geocoder: OpenStreetMap Nominatim, top 3 candidates per place name as written by the model. Its top match can itself be wrong for ambiguous names, so a conflict is a flag for review, not proof the model is wrong.

## Outcomes by place level

| Level | agree | agree_ambiguous | agree_with_hint | conflict | model_us_geo_foreign | model_missed | agree_no_state | not_found | skipped_state_name | skipped_generic | skipped_national |
|---|---|---|---|---|---|---|---|---|---|---|---|
| city | 111 | 10 | 4 | 0 | 0 | 2 | 29 | 12 | 2 | 3 | 0 |
| county | 28 | 8 | 3 | 0 | 1 | 0 | 1 | 5 | 0 | 1 | 0 |
| international | 0 | 0 | 0 | 0 | 0 | 1 | 53 | 16 | 4 | 0 | 0 |
| national | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 98 |
| region | 12 | 1 | 1 | 1 | 4 | 13 | 19 | 134 | 0 | 13 | 0 |
| site | 32 | 3 | 2 | 0 | 2 | 2 | 6 | 45 | 0 | 2 | 0 |
| state | 24 | 1 | 1 | 2 | 6 | 0 | 12 | 13 | 159 | 1 | 0 |
| **all** | **207** | **23** | **11** | **3** | **13** | **18** | **120** | **225** | **165** | **20** | **98** |

Point-like places (city, county, site) geocoded: 306. Agree (incl. ambiguous, with hint): 66%; conflict: 0%; model says U.S. but geocoder says foreign: 1%; model missed a U.S. state: 1%; not found: 20%. Only these places are corrected in the adjusted states.

## Corrections applied: point-like places (7)

Region and state-level entries are never corrected (the geocoder returns one point for a region), so they are not listed here; see the JSONL output.

| Award | Place (as extracted) | Level | Model states | Outcome | Geocoder top match |
|---|---|---|---|---|---|
| 1463093 | New York City | city | - | model_missed | New York, United States |
| 2022720 | New York City | city | - | model_missed | New York, United States |
| 1801367 | Galveston Bay | site | - | model_missed | Galveston Bay, Chambers County, Texas, United States |
| 1638931 | Taan Fiord | site | - | model_missed | Taan Fiord, Yakutat, Alaska, United States |
| 2314272 | Nicoya peninsula | county | CA | model_us_geo_foreign | Nicoya Peninsula, Guanacaste, Costa Rica |
| 1801845 | Anegada | site | VI | model_us_geo_foreign | Anegada, British Virgin Islands |
| 1927216 | Dead Sea | site | IL | model_us_geo_foreign | Dead Sea, Area C, Judea and Samaria, Palestinian Territories |
