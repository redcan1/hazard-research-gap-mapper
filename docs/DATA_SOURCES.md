# Data Sources

Record each source, URL, access date, and any caveats.

| Source | Use | URL | Accessed | Notes |
|---|---|---|---|---|
| NSF Award Search API | Award abstracts | https://www.research.gov/common/webapi/awardapisearch-v1.htm | — | Free, no key |
| SBIR.gov awards | DoD-funded projects | API: https://api.www.sbir.gov/public/api/awards ; bulk CSV: https://data.www.sbir.gov/awarddatapublic/award_data.csv | 2026-12-15 | **API unusable:** every `public/api` endpoint (awards, solicitations, firm) returns HTTP 403 `Forbidden`, also with a browser User-Agent. The bulk CSV works (367,551,355 bytes, Last-Modified 2026-01-01) and includes `Abstract`, `Agency`, `Branch`, `Phase`, `Award Year`, `Award Amount`, and the company's `State`. It also holds PI and contact names, emails, and phones: drop those columns on ingest. Not downloaded yet |
| FEMA National Risk Index v1.20 (Dec 2025), state table | Expected Annual Loss by state and hazard | https://www.fema.gov/about/reports-and-data/openfema/nri/v120/NRI_Table_States.zip (listed on https://www.fema.gov/about/openfema/data-sets/national-risk-index-data) | 2026-12-14 | The old hazards.fema.gov/nri download links now redirect to the RAPT page. The v1.20 state table has EAL fields but no composite risk score, social vulnerability, or resilience fields. Saved to `data/raw/nri/` |
| Census cartographic boundary file, states, 2023, 1:20M | State polygons for contiguity weights and maps | https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip | 2026-12-14 | Saved to `data/raw/census/` |
| OpenStreetMap Nominatim | Agent geocoding tool: place name → coordinates, U.S. state | https://nominatim.openstreetmap.org/search (policy: https://operations.osmfoundation.org/policies/nominatim/) | 2026-12-15 | Data © OpenStreetMap contributors, ODbL 1.0. Max 1 request/s, identifying User-Agent, results cached in `data/cache/geocode/nominatim/` (requests use `accept-language=en`; the language is part of the cache key). State from the `ISO3166-2-lvl4` address field; territories have their own OSM country codes |
