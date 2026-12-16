# Geocoding cross-check of state tags (qwen2.5:7b, prompt v4)

Generated 2026-12-16 by `python -m hazard_gap.agent.geocheck` from `data\processed\extractions_gold_qwen2.5_7b_v4.jsonl`. Every number below comes from that run.

- Hazard-research awards checked: 48; place entries: 53; geocoded: 32 (unique queries are cached).
- Geocoder: OpenStreetMap Nominatim, top 3 candidates per place name as written by the model. Its top match can itself be wrong for ambiguous names, so a conflict is a flag for review, not proof the model is wrong.

## Outcomes by place level

| Level | agree | agree_ambiguous | agree_with_hint | conflict | model_us_geo_foreign | model_missed | agree_no_state | not_found | skipped_state_name | skipped_generic | skipped_national |
|---|---|---|---|---|---|---|---|---|---|---|---|
| city | 4 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 1 | 0 | 0 |
| county | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| international | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 2 | 0 | 0 | 0 |
| national | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| region | 2 | 0 | 0 | 0 | 0 | 1 | 1 | 8 | 0 | 2 | 0 |
| site | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| state | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 8 | 0 | 0 |
| **all** | **9** | **0** | **1** | **0** | **1** | **1** | **7** | **13** | **9** | **2** | **10** |

Point-like places (city, county, site) geocoded: 13. Agree (incl. ambiguous, with hint): 54%; conflict: 0%; model says U.S. but geocoder says foreign: 8%; model missed a U.S. state: 0%; not found: 15%. Only these places are corrected in the adjusted states.

## Effect on agreement with reference labels (gold set, claude-opus-5-5)

U.S. states (50 + DC) on the 62 items the reference labels as hazard research. Agreement with LLM-written labels, not accuracy.

| States from | Precision | Recall | F1 | Exact set match |
|---|---|---|---|---|
| Model | 83% | 59% | 69% | 85% |
| Model + geocoder corrections | 87% | 59% | 70% | 87% |

## Corrections applied: point-like places (1)

Region and state-level entries are never corrected (the geocoder returns one point for a region), so they are not listed here; see the JSONL output.

| Award | Place (as extracted) | Level | Model states | Outcome | Geocoder top match |
|---|---|---|---|---|---|
| 2314272 | Nicoya peninsula | county | CA | model_us_geo_foreign | Nicoya Peninsula, Guanacaste, Costa Rica |
