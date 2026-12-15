# Data Sources

Record each source, URL, access date, and any caveats.

| Source | Use | URL | Accessed | Notes |
|---|---|---|---|---|
| NSF Award Search API | Award abstracts | https://www.research.gov/common/webapi/awardapisearch-v1.htm | — | Free, no key |
| SBIR.gov awards | DoD-funded projects | https://www.sbir.gov/api | — | Verify API works before relying on it |
| FEMA National Risk Index v1.20 (Dec 2025), state table | Expected Annual Loss by state and hazard | https://www.fema.gov/about/reports-and-data/openfema/nri/v120/NRI_Table_States.zip (listed on https://www.fema.gov/about/openfema/data-sets/national-risk-index-data) | 2026-12-14 | The old hazards.fema.gov/nri download links now redirect to the RAPT page. The v1.20 state table has EAL fields but no composite risk score, social vulnerability, or resilience fields. Saved to `data/raw/nri/` |
| Census cartographic boundary file, states, 2023, 1:20M | State polygons for contiguity weights and maps | https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip | 2026-12-14 | Saved to `data/raw/census/` |
| Geocoder (TBD) | Place → coordinates | — | — | e.g. Nominatim (mind rate limits) or Census geocoder |
