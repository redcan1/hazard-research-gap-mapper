# Methods

How the Hazard Research Gap Mapper turns NSF award abstracts into a state-level map of research gaps, and how far the output can be trusted. Results live in [`docs/results/`](results/) and the agreement reports in `data/gold/`. This document describes the procedure, not the findings.

Status (2026-12-19): every stage below is built. The full prompt v4 extraction finished (6,375 of 6,375 awards, no failures) and the finish script has run on it, and the RAG index carries v4 metadata. SBIR awards are extracted and in the RAG index, but not in the gap analysis. Not built yet: the LLM agent loop (milestone 4).

## 1. Corpus

**Source.** NSF Award Search API (`api.nsf.gov/services/v1/awards.json`), with no API key. Code: `hazard_gap.collect.nsf`.

**Query.** 16 keyword searches: hurricane, tropical cyclone, storm surge, wildfire, flood, flooding, earthquake, seismic hazard, extreme heat, heat wave, tornado, drought, landslide, tsunami, winter storm, volcanic eruption. Each raw API page is cached once and never modified. The merged dataset de-duplicates awards by ID and records which keywords matched each one.

**Size.** 14,874 unique awards with abstracts (1,252 hits had no abstract and were dropped). Award start years run from 1984 to 2027.

**Scope.** Awards starting in 2015 or later: **6,375 awards**.

**Projects, not awards.** NSF gives each institution in a collaborative project its own award ID with the same abstract. A *project* is the set of awards whose abstracts are identical after removing a leading award-ID line, collapsing whitespace and lowercasing (`hazard_gap.corpus.project_key`).
- 2,910 of the 6,375 awards (46%) share an abstract with at least one other award.
- That leaves 4,621 distinct projects.
- The gap analysis counts projects. Per-award counting is kept as a sensitivity check (§5.4).

**Known biases of the corpus**
- Keyword search is relevance-ranked and matches passing mentions. Many hits are not hazard research, so the extraction step has to judge that (§2).
- The keywords decide which hazards are covered at all. Hail, lightning, strong wind and avalanche were not searched.
- "Earthquake" alone returned about 7,400 of the raw hits, so the corpus skews toward seismic work.
- NSF funds mostly basic and university research. It is not all U.S. hazard research: mission agencies (NOAA, USGS, DoD, DOE, FEMA) and private work are missing.

**SBIR/STTR awards** (`hazard_gap.collect.sbir`; extracted and searchable through RAG, not in the gap analysis). These add small-business work funded by DoD, DOE, USDA, NASA, NOAA and others. The SBIR.gov API returns HTTP 403, so the source is the bulk CSV (see `DATA_SOURCES.md`).
- **Filter.** Award year 2015 or later, a non-empty abstract, and at least one of the same 16 keywords in the title or abstract. Keywords are matched locally, case-insensitively, at a word start, so recall differs from NSF's server-side search.
- **Personal data.** Contact and PI names, phones and emails, and company street addresses are never read.
- **IDs.** The CSV has no award ID, so `id` is `sbir-` plus a hash of agency, tracking number, contract, phase, year and title.
- **Overlap with NSF.** NSF's own SBIR awards appear in both sources, so a record is dropped when its abstract or its title (with the phase kept) matches an NSF corpus award.
- **Result.** 207,731 rows → 56,443 from 2015 on → 467 with a keyword → **402** after dropping 65 NSF duplicates. Of the 402: DoD 109 (Air Force 58, Navy 24), DOE 88, USDA 67, NASA 41, Commerce 33, HHS 23, NSF 15, DHS 13, EPA 8, DOT 5.
- **Caveats.**
  - The bulk file has almost nothing after 2023.
  - Many keyword hits are passing mentions (e.g. drought-tolerant crops, a VR collaboration tool built for a hurricane-related solicitation). Extraction decides what counts as hazard research, as for NSF.
  - SBIR abstracts rarely name a study location. The company's state is not used as one.
- **Extraction** (qwen2.5:7b, prompt v4, 2026-12-20; 400 of the 402 pass the 2015 start-date filter; unvalidated, no SBIR items in the gold set). 134 of 400 are flagged as hazard research. Primary hazard: wildfire 69, flood 23, earthquake 12, hurricane 10, drought 7, extreme heat 6, none 5. Rate by agency: DoD 14/107, DOE 20/88, USDA 30/67, NASA 23/41, Commerce 19/33. Only 31 of the 134 name any place and 13 a U.S. state, so SBIR adds almost nothing to the state map. A spot check of 12 looked plausible except a DoD seismic-source cataloging project tagged earthquake, which is likely explosion monitoring. Reading all 14 DoD awards flagged as hazard research finds at least 4 more false positives: hypersonic-vehicle ablation, F-35 air-conditioning equipment and carbon/carbon cooling structures tagged extreme heat (engineered heat, not a natural hazard), and a nuclear/seismic event discriminator tagged earthquake.

## 2. Structured extraction

**Model.** `qwen2.5:7b` (Q4_K_M, 7.6B parameters), run locally with Ollama on a 6 GB GPU. Ollama digest at the time of writing: `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`. Code: `hazard_gap.extract`.

**Input.** The award title and abstract only. The model does not see the institution, the PI or the NSF program, so a location it extracts reflects what the abstract says the work is aimed at, not where the PI works.

**Output schema** (Pydantic, `extract/schema.py`). Ollama's structured-output mode turns the schema into a generation grammar, so every reply is JSON in schema field order:

| Field | Values |
|---|---|
| `hazard_evidence` | One sentence naming the hazards and whether one is a main research question. Generated first, so the later fields follow from it |
| `hazard_types`, `primary_hazard` | hurricane, flood, wildfire, earthquake, tsunami, landslide, drought, extreme_heat, tornado, winter_storm, volcanic, other |
| `infrastructure_sectors` | power_grid, water, transportation, communications, buildings, military, healthcare, agriculture, other |
| `research_types` | sensing, modeling, hardening, recovery, basic_science, social_behavioral, education, other |
| `geographic_focus` | List of {name as written, level (state/region/county/city/site/national/international), U.S. state codes} |
| `is_hazard_research` | true if a natural hazard is a main topic. Generated last |

**Deterministic post-processing at parse time**
- List fields are de-duplicated, keeping their order.
- A place whose name is a U.S. state gets that state's code if the model left the codes empty.
- Codes that aren't U.S. states or territories are dropped. For example, the model sometimes writes "CR" for Costa Rica.
- `maxItems` caps (5 hazards, 4 sectors, 3 research types, 8 places) apply only to the generation grammar, where they stop repetition loops. They are not enforced when parsing.

**Decoding settings.** Temperature 0, 4,096-token context, at most 768 output tokens. A reply that fails schema validation is recorded as a failure. Retrying it is pointless at temperature 0, so failures are cached and skipped unless `--retry-failed` is given.

**Prompt versions** (`extract/prompts.py`; each version's change is described in the file):
- **v1 → v3** were tuned on a 50-award development sample. v3 added the `hazard_evidence` field.
- **v4** does four things:
  - Spells out the labeling guide's borderline rules (§4.1).
  - Restricts `military` to abstracts that name military bases, the armed forces or DoD.
  - Asks for only the main research types.
  - Adds location rules: every named U.S. place gets its state; a named region spanning one to three states gets those states; broad areas ("the western U.S.") and foreign places get no codes.
- The v4 location rules were written after seeing v3's location errors on the gold set, so v4's location agreement on gold is **not fully held out** (§4.3). The prompt's examples use places that appear in no dev or gold item.

**Caching and provenance**
- Every result is cached per award under `data/cache/extractions/<model>/<prompt version>/`.
- Each cached record stores the model tag, prompt version, a hash of the input text, the raw reply, the time taken and a UTC timestamp.
- A cached record is reused only if the input hash still matches.
- Awards whose title and abstract are identical to one already extracted reuse that result and are marked `copied_from`. Records copied this way are left out of consistency checks between sibling awards (§5.4).
- Records made before 2026-12-30 do **not** store the Ollama server version. Ollama updated itself from 0.40.16 (installed 2026-11-23) to 0.40.23 and then 0.40.26 at unknown dates, so the v4 run may straddle versions. From 2026-12-30, extraction and agent records store `ollama_version` and `model_digest`, read from the server once per run.

## 3. Location checking (agentic tools)

The project plan calls for an agent that geocodes named places and searches related abstracts when a hazard or place is ambiguous. The tools below are used two ways: deterministically by the geocoder cross-check, and by an LLM tool-calling loop that re-decides locations (§3.1).

**Geocoding tool** (`agent/geocode.py`)
- Uses OpenStreetMap Nominatim, at most 1 request per second, with English names (`accept-language=en`) and up to 5 candidates per query.
- The U.S. state comes from the `ISO3166-2-lvl4` address field.
- Raw responses are cached, and every call goes to an append-only audit log (`data/processed/agent_tool_calls.jsonl`).

**Related-abstract search** (`agent/search.py`)
- BM25 over title and abstract.
- It never returns the award being decided on or that award's sibling awards in the same project.
- It deliberately leaves out the awardee institution, so it cannot leak a location.
- Offered to the location agent (§3.1) for places that are still ambiguous after geocoding.

**Geocoder cross-check of state tags** (`agent/geocheck.py`)
- Geocodes every place the model listed for a hazard-research project.
- Skips national entries, bare state names and generic phrases such as "urban communities".
- Compares the geocoder's candidates with the model's state codes and classifies the result as agree, agree_ambiguous, agree_with_hint, conflict, conflict_unverified, model_us_geo_foreign, model_missed, agree_no_state or not_found.

Corrections are applied only to point-like places (city, county, site). A geocoder returns one point for a region, which says nothing about the states it spans. Several safeguards guard against geocoder errors:
- Ignore matches that are businesses, streets, parks, airports or tourist attractions.
- Require the match name to contain the query's distinctive words (with St./Mt./Ft. read as Saint/Mount/Fort, as OSM spells them).
- Strip metro-area suffixes and direction words from the query.
- Re-query "*place*, *model's state*" before calling a conflict. If that finds only a street or facility of that name in the model's state, the entry becomes conflict_unverified and the model's state is kept.
- Treat foreign or state-less matches as unverifiable rather than as corrections.

These rules were refined by hand-checking corrections on the partial v4 corpus. That is iteration on corpus data, not on gold:
- First rule set: 21 corrections, 12 of them wrong.
- Second: 9 corrections, 2 wrong.
- Third: 7 corrections, all judged correct on review.
- On the full v4 corpus the third rule set made 20 corrections; 5 were wrong (St. George ME x2 and St. Paul Island AK lost to OSM's "Saint" spelling, Onslow Bay NC matched a park in Sydney, the Buena Vista valley NV matched Buena Vista County IA). The fourth rule set (abbreviations, parks, conflict_unverified) makes 14 corrections, all judged correct on review. It costs one: the FL tag on a Grand Bahama project is now kept because a "Grand Bahama Lane" exists in Florida.

The geocoder is not assumed to be right. `geocheck --labels gold` scores the model's states and the corrected states against the reference labels. Corrected states feed only a sensitivity check (§5.4), never the main analysis.

### 3.1 Location agent (`agent/locate.py`, version a1)

The human check (§4.1) showed the first pass's state tags are precise but incomplete: it misses named regions (v4 gives them no states), gives some places no state (Grand Canyon, Valles Caldera), and skips some places entirely. The agent is a second pass on **location only**, for awards the first pass flagged as hazard research. Hazard decisions are not changed.

**Loop.**
1. `qwen2.5:7b` gets the title, abstract and the first pass's places (with their states), and three tools in Ollama's function-calling format:
   - `geocode_place` (the Nominatim tool above),
   - `lookup_region`, a fixed hand-written table of named U.S. regions with conventional state sets (26 names, including spelling variants) (e.g. Pacific Northwest → OR, WA; New Madrid seismic zone → AR, IL, KY, MO, TN). Broad regions ("the Southwest", "the western US") deliberately return no states,
   - `search_related_abstracts` (BM25 above).
2. It may call tools for up to 4 rounds (12 calls at most). A prototype without a cap kept calling tools and never answered.
3. A final call with a JSON schema and no tools returns the places and their states.

**Checks in code** (the model's answer is not trusted):
- **Evidence.** A state is kept only if something in that conversation supports it: a geocoder candidate, a region-table entry, the state's name or ", XX" postal code in the title or abstract, or the first pass. Otherwise it is dropped and recorded.
- **Post-filter** (re-applied to cached answers, so rule changes need no GPU rerun). Drop a place if it is:
  - a university or college, or exactly the grant's awardee (from the award record, which the model never sees). City names that are part of the awardee's name are kept: UCLA's "Los Angeles" is a real study area;
  - a storm name: every mention follows "Hurricane", "Superstorm" etc., including lists like "hurricanes Katrina, Sandy, and Harvey" (the model had geocoded "Sandy" to New Jersey);
  - not in the title or abstract at all (the model once invented a "Gulf Coast");
  - **added in post-filter f2:** named only inside an institution's name ("University of New Mexico", "New Mexico Institute of Mining and Technology", "University of Notre Dame"), or the whole country given a state ("United States" → TX);
  - **added in post-filter f3:** place names match the text regardless of diacritics and modifier letters ("Kīlauea" matches "Kilauea"). When a place is dropped as not in the text but the text names its state outside an institution's name, the state is kept as a state-level place (`kept_state_of` records the dropped place). Mentions followed by River, Delta, Basin, Valley and similar ("the Mississippi, Ohio, and Illinois Rivers"), "Mississippi/…" and "Washington, D.C." don't count as naming the state.
  - **added in post-filter f4:** text that is ALL CAPS (USAspending NOAA/USGS descriptions) is title-cased before the rules above run, since the institution, storm and river rules rely on capitalization ("UNIVERSITY OF WASHINGTON" becomes "University of Washington"). Small words go lower case. Two-letter state codes stay upper case unless they are also English words (AS, HI, ID, IN, ME, OK, OR), so ", AS WELL" and ", IN ADDITION" are no longer read as American Samoa or Indiana: in the raw NOAA/USGS text, 149 ", AS", 81 ", IN" and 61 ", OR" matches would otherwise have counted as state evidence. Mixed-case text is unchanged (none of the 2,053 NSF texts the agent checked is recased), so NSF results are the same as under f3.

Every tool call goes to the audit log. Each award's record keeps the calls, the raw final answer, every dropped state and its reason, run time, and the Ollama version and model digest. Records are cached per award, keyed by a hash of the title, abstract and first-pass places, so a stopped run resumes.

**Tuning and testing.** The prompt, the round cap, the region table and the post-filter rules were developed on the 50-award **dev** set (21 items the first pass flags as hazard research), looking at each changed item. On dev, against Claude's labels, state P/R/F1 on hazard items went from 60/60/60% to 80/80/80% (exact state set 70% → 85%). These are in-sample numbers. Two region-table entries (New England, Lower Mississippi) were also chosen after seeing first-pass misses on the gold set, so gold location results for the agent are not fully held out either.

**Post-gold change (f2).** The first gold run (post-filter f1) raised recall but added five false states, all from institution or national names. The f2 rules above were added **after seeing those gold errors**, at the project owner's decision, so gold numbers for f2 are not held out. Both are reported. No agent rerun was needed; f2 re-filters the cached answers. Gold, states on hazard items, P / R / F1:

| Reference | First pass (v4) | Agent, f1 | Agent, f2 |
|---|---|---|---|
| Claude labels (62 items) | 84 / 60 / 70% | 79 / 74 / 76% | 93 / 74 / 83% |
| Human labels (17 items) | 100 / 58 / 74% | 77 / 83 / 80% | 83 / 83 / 83% |

Dev with f2: 86 / 80 / 83% (first pass 60 / 60 / 60%). The f1 reports are kept as `agent_locate_<set>_..._filter1.md`. f2 also fixes the dev wave-flume case (the agent's "Oregon" appears only in "Oregon State University"). With f2, the human-label false positives are AR and LA on a Lower Mississippi River Basin project, where the labeling guide's region rule gives AR, LA, MS and the human gave MS.

**Full-corpus change (f3).** f3 came from reading the full-corpus run's output (the 52 states the first pass had, the abstract names, and the agent dropped), not from gold items. A first f3 draft matched river names as states and gave 3 projects wrong states; the river rule was added after reading all 10 projects it changed. Final f3 keeps 7 states on 7 projects, all judged correct on reading (e.g. Colorado's 2013 floods, Houston, Texas). It changes no dev or gold score.

**Full-corpus run.** 2,032 projects (the lowest-ID hazard-research award of each), 2026-12-30 to 2027-01-01, about 20 s each, over several sessions (resumed from the cache). 2,031 finished; 2435046 fails every time (the final answer lists nearly every state for "agricultural sector" and hits the 512-token output limit) and keeps its first-pass places. 264 projects' states change; 948 hazard projects are located in a state or DC (first pass: 903). Of the kept states, about three quarters are named in the title or abstract; only 5 rest on related-abstract search alone. The evidence check and post-filter drop 2,443 proposed state codes, mostly places the abstract never names. Known remaining errors include outreach locations read as study areas (talks in Austin and Atlanta on an Antarctic project). The gap analysis on the agent's states is a sensitivity check (RESULTS.md, "Location agent check"); the main results stay on the first pass.

**Outputs.** `extractions_<model>_<pv>a1.jsonl` is the first-pass file with `geographic_focus` replaced on agent-processed awards (scoreable with `validation.score`, usable by `analysis.run`); `agent_locations_<...>a1.jsonl` holds one record per agent run. `python -m hazard_gap.agent.locate_eval` scores first pass vs agent and lists every item whose states changed (`docs/results/agent_locate_<set>_<model>_<pv>.md`). On the full corpus the agent runs once per project (lowest award ID) and its result applies to the project's sibling awards.

## 4. Validation

### 4.1 Labeling protocol

- **Rules.** `docs/LABELING_GUIDE.md`, version g1. Its five borderline rules (basic geoscience, hazard as background, ecological impacts, general climate change, education) were confirmed by the project owner on 2026-12-09, before any labeling.
- **Blind labeling.** Labels are made from the title and abstract only, never looking at the model's answer. The labeling app (`app/label.py`) never shows model output.
- **Human verification sample** (`app/verify.py`, set up 2026-12-21). The project owner labels gold items blind (no qwen output, no Claude labels), in a fixed random order (`verify_order`, seed 2027), and only the key fields the gap map uses: hazard research, hazards and U.S. states (`fields="key"`; sector and research type are not scored on these). The target is the first 30 in that order; stopping early still leaves a random sample. Two uses: qwen's accuracy against human labels (`validation.score`), and how well Claude's reference labels match the human ones (`validation.score --compare-annotator claude-opus-5-5`), which says how far the Claude-label agreement on the full 100 can be trusted. Item 1644500 is excluded from the Claude comparison because Claude saw its human label.
- **Held-out test set** (`data/gold/test_items.jsonl`, locked 2027-01-01). 100 projects (seed 2028, one award per project, no project shared with dev or gold), drawn without looking at model output. Only a human labels it, in the same app (`app/verify.py`, open with `?set=test`; all 100 items in a fixed random order, key fields only), and nobody opens its items, model output or labels while prompts, filters or rules change. It is scored once the pipeline is frozen: `python -m hazard_gap.validation.score --set test --preds <file>` (the scorer refuses non-human annotators for this set). No test labels exist yet.
  - **Done 2026-12-30** (30 items, plus 1644500 from earlier). The labeler's notes field holds a short AI-generated summary of each abstract; the labeler read every abstract and made every call.
  - **State-code fix.** The first version of the app's state picker showed bare postal codes, and 5 labels had a wrong code (AR for the Grand Canyon, MO for Montana, MI for Mississippi, VI and MA for Virginia and Maryland). Claude corrected them at the labeler's request, with a note in each label, and the picker now shows names.
  - **Recheck.** On 8 items the labeler said "hazard research" and both qwen and Claude said no. The labeler was told this and reread them in the app's recheck mode (`?recheck=ID,...`), which shows only the abstract and the earlier label and appends "[Rechecked <date> … before: <answer>]" to the notes on save. 7 were re-saved that way (6 changed to "no"); 2113367 was re-saved unchanged without the note. Knowing that the models disagreed can only pull labels toward them, so results are reported both before and after the recheck, and the scorer adds a caveat listing rechecked labels.

### 4.2 Sets

| Set | Size | Draw | Use |
|---|---|---|---|
| dev | 50 | seed 42 from 2015+ awards | Prompt iteration |
| gold | 100 | seed 2026, disjoint from dev | Reporting only |

Items snapshot the title and abstract, so the sets don't change if NSF edits a record.

### 4.3 Who labeled, and what the numbers mean

**The reference labels were written by an LLM, not a human.** The project owner chose this on 2026-12-15 because hand-labeling took too long.
- Claude (`claude-opus-5-5`) labeled all 100 gold items and all 50 dev items under guide g1, without seeing qwen's output.
- Before labeling, it saw the owner's single human label (gold item 1644500).
- The gold labels contain 62 hazard-research items, 23 of them marked "unsure".

Scores against these labels measure **agreement between two LLMs, not accuracy**. Shared blind spots, such as both models misreading the same kind of abstract, are invisible to them. Reports scored against a non-human annotator are titled "Agreement with …" and carry that caveat. Human labels on 30 of the gold items (§4.1) now check both: on is-hazard-research, Claude's labels match the human 67% of the time before the recheck and 87% after; on states for hazard items, precision is 78%. See [RESULTS.md](RESULTS.md#human-check-30-awards).

**Other caveats**
- **Held-out status.** Prompts were tuned only on dev, with one exception: the v4 location rules were informed by v3's gold errors, so v4 location agreement on gold is partly in-sample. Hazard, sector and research-type rules came from the guide and dev errors.
- **Small n.** With 100 items (62 positive), confidence intervals are wide.

### 4.4 Metrics (`validation/score.py`)

- **is_hazard_research:** agreement, precision, recall and F1, with 95% Wilson intervals.
- **primary_hazard:** exact-match agreement on reference-positive items.
- **List fields** (hazard types, sectors, research types, U.S. states): micro precision, recall and F1, exact-set match, and per-class precision/recall/F1. Sectors, research types and states are scored on reference-positive items, because the gold labels leave those fields empty on non-hazard items.
- **Failed extractions** are scored as empty predictions, so they count against the model instead of being dropped.

## 5. Gap analysis

### 5.1 Unit and risk baseline

**Unit.** The 50 states plus DC. Extracted locations are almost all state-level (in the v3 run only 5 place entries were county-level), so a county map would rest on almost no data. U.S. territories are in the NRI table but are left out of the comparison.

**Risk.** FEMA National Risk Index v1.20 (December 2025) state table, from OpenFEMA. That table has Expected Annual Loss (EAL) but no composite risk score. The baseline is EAL in dollars (building, dollarized population and agriculture losses), summed over the 11 NRI hazards that correspond to searched hazards:
- hurricane (HRCN); flood (IFLD + CFLD); wildfire (WFIR); earthquake (ERQK); tsunami (TSUN); landslide (LNDS)
- drought (DRGT); extreme heat (HWAV); tornado (TRND); winter storm (WNTW + ISTM + CWAV); volcanic (VLCN)

### 5.2 Coverage

A project counts toward a state when all three of these hold:
- the model flagged it as hazard research;
- it lists a code for that state;
- it has at least one hazard type that maps to the NRI.

A project naming *k* states counts once in each (§5.4 has a fractional alternative). Projects with no U.S. state are not counted. Per-hazard counts use any hazard in `hazard_types`, not only the primary one.

### 5.3 Gap score and flags (`analysis/gap.py`)

For state *s*, with *N* counted projects in total:

```
expected_s = N × EAL_s / Σ EAL
gap_s      = ln((observed_s + 1) / (expected_s + 1))
```

A negative gap means less research than the state's share of loss implies. The +1 terms keep zero counts finite and pull small counts toward zero.

A state is **flagged** as high-risk and low-research when all three hold:
- its EAL is in the top third of states;
- it has expected ≥ 3;
- observed < 0.5 × expected.

**Spatial clustering**
- Queen contiguity on the contiguous 48 states plus DC (Alaska and Hawaii have no neighbors), with row-standardized weights.
- Global Moran's I and local Moran (LISA), each with 999 permutations and seed 2026.
- LISA clusters are reported at p < 0.05, unadjusted for multiple comparisons.

### 5.4 Sensitivity checks (all in the same report)

| Check | Question it answers |
|---|---|
| Full NRI composite EAL (all 18 hazards) | Does the choice of risk baseline matter? |
| Fractional counting (1/*k* per state) | Do broad multi-state tags drive the result? |
| Per-award counting | Does collapsing collaborative projects matter? |
| Geocoder-corrected states (§3) | Do the model's location errors move the flagged states? |
| NSF dollars instead of counts, plus a version capped at the 95th percentile | Do a few large awards, or many small ones, drive the result? |
| Sibling-award consistency | Does the model give identical abstracts the same answer? (independent extractions only) |

The report gives, for each check that reruns the gap, the Spearman rank correlation of state gap scores with the main analysis and what happens to the flagged states.

**Dollar weighting** (`--no-dollars` skips it). A project's dollars are the sum of `estimatedTotalAmt` (NSF's planned total, not inflation-adjusted) over its awards, since each institution's award in a collaborative project holds its own share. Dollars are split evenly across the project's states, so a multi-state project isn't multiplied. In the gap score the +1 becomes the median counted project's dollars (one "typical project"), and a state must expect at least 3 × that to be flagged. The capped variant limits each project to the 95th percentile of counted projects, so a single $20M award can't decide a state. `fundsObligatedAmt` (obligated so far) is not used because it is partial for ongoing awards.

### 5.5 Comparing runs

`analysis/compare.py` puts two extraction runs side by side, for example v3 and v4. It compares extraction totals, agreement with the gold labels, gap results and per-state changes. `python -m hazard_gap.finish` runs the whole post-extraction sequence. It refuses to run on an incomplete extraction unless `--allow-partial` is given.

## 6. Question answering with citations (RAG)

Code: `hazard_gap.rag`. The aim is to answer questions such as "What research covers wildfire threats to the power grid in the Southwest?" from the abstracts themselves, with every claim tied to an award ID.

### 6.1 Index (`rag/store.py`)

- **Store.** Chroma 1.5.9 (persistent, `data/vectorstore/chroma/`), cosine distance.
- **Documents.** One entry per project (§1), keyed by its lowest award ID, with every award ID of the project stored, so citing any of a collaborative project's awards counts as citing that project.
- **Text.** Title + abstract, with NSF's closing boilerplate sentence ("This award reflects NSF's statutory mission …") removed. It appears in nearly every abstract and says nothing about the topic.
- **Chunking.** The embedding model reads at most 256 tokens, so the text is split into 140-word windows overlapping by 30 words. Each chunk starts with the title.
- **Embeddings.** all-MiniLM-L6-v2 (384 dimensions) through Chroma's bundled ONNX runtime, on the CPU, so indexing doesn't compete with Ollama for the GPU. Embeddings are computed by the project's code and passed to Chroma, behind a small `Embedder` interface. The collection records the embedder's name and refuses queries or additions made with a different one.
- **Sources.** NSF awards, and with `--sbir` also the SBIR/STTR awards from §1 (IDs `sbir-<hash>`). Each chunk records its `source`; SBIR chunks also record the funding agency and phase. The collection records which sources it holds, and hybrid search builds its BM25 index over the same awards. SBIR extraction tags are as unvalidated as NSF's, and no SBIR award is in the gold set.
- **Optional filter metadata.** With `--extractions`, each chunk also carries the extraction's is-hazard-research flag, hazard types and U.S. states, so a question can be restricted (for example, to AZ/NM/NV/UT for "the Southwest"). These tags are **unvalidated LLM output** (§4): a filter can drop relevant projects the model mis-tagged. They are off by default. The collection records which extraction run they came from.

### 6.2 Retrieval

**Hybrid retrieval** (`HybridSearch`, the default) merges two rankings by reciprocal rank fusion (score = Σ 1/(60 + rank)):
- the vector ranking from Chroma;
- the BM25 keyword ranking from the related-abstract search tool (§3).

`--source nsf|sbir` restricts retrieval to one source. BM25 hits are looked up in Chroma, which applies the same filters and supplies each project's best-matching passages.

Hybrid retrieval was added after a test question exposed a miss. For "What research addresses hurricane impacts on hospitals and healthcare on the Gulf Coast?", vector search returned six Gulf hurricane projects and missed *Evacuation Decision-making process of Hospital Administrators in Hurricane Harvey* (1760653), which BM25 ranks third. With fusion, that award is retrieved. `--vector-only` turns fusion off. Each retrieved source records its rank in each retriever.

The vector store also implements the related-abstract `Searcher` interface (§3), so the agent tools can use it instead of BM25 alone.

### 6.3 Answering (`rag/answer.py`)

1. Retrieve the top-*k* projects (default 6), with up to two passages each.
2. Send the passages, each labeled with its award ID and year (and, for SBIR awards, phase and funding agency), to the local LLM (`qwen2.5:7b`, temperature 0, same 4,096-token context as extraction). The instructions:
   - use only the sources, and cite an award ID in brackets after every statement;
   - include a source only if it directly addresses the question, and never speculate about how a source "could" relate;
   - never carry a place from the question over to a source;
   - say which part of the question the sources don't cover, or reply "The retrieved awards do not cover this question."
3. **Citation check.** Bracketed award IDs (7-digit NSF IDs and `sbir-` IDs) are matched against the retrieved projects. A cited ID that wasn't retrieved is reported as invalid, and the answer is flagged. An answer that cites nothing, other than the no-coverage reply, is flagged too.
4. **Place check.** If the question names a U.S. state or one of 13 regions, every answer sentence that repeats that place next to a citation is checked against the cited source's text. The source must name the place or, for a region, one of a short list of its member states or features. Otherwise the answer is flagged. The check is a heuristic:
   - a sentence inherits its line's citations;
   - sentences with a negation are skipped;
   - it covers only places named in the question.
5. Each answer (question, filters, sources with ranks, citations, warnings, model, prompt version, retriever, embedder) is appended to the audit log as tool `rag_answer`.

**Prompt iterations.** Prompt versions r1–r3 were tuned on four ad-hoc questions. There is no labeled question-answer set:
- r1 cited loosely related awards with "could be relevant" speculation, including for a question about asteroid impacts on satellites.
- r2 stopped the speculation but told readers a power-grid project "focuses on the Southwest region", though its abstract names no place.
- r3 added the place rule. On the same question, qwen still attributed "the Southwest" to two grid projects whose abstracts name no place. The place check flagged both.
- r3 also refused the hospital question even after hybrid retrieval supplied the relevant award. With a 7B model, prompt rules alone don't prevent either error, which is why the place check is deterministic code.
- r4 (2026-12-20) only describes the two sources and the SBIR ID form for the SBIR index; the rules are unchanged. Spot checks on r4: SBIR IDs are cited and validated correctly, and `--source sbir` answers an early-wildfire-detection question from two relevant USDA and DOE SBIR awards. For "What DoD-funded work addresses hurricanes or flooding at military bases?" the answer padded a correct "not covered" with three loosely related bullets (the speculation r2 was meant to stop), and the one relevant award (*Rapidly deployable highly resistant maintenance structures*, Air Force) ranked about 10th, outside the top 6. The agency is metadata, not text, so "DoD-funded" in a question does not help retrieval; that award ranks first for "hurricane-resistant structures for Air Force bases" with `--source sbir`.
- r5 (2027-01-01) adds NOAA and USGS grants (USAspending) to the source description, with made-up example IDs of the `noaa-`/`usgs-` form; the rules are unchanged. USAspending chunks carry `agency`, `cfda` and `url` (the award's USAspending page). Most of these grants have no title, so their chunks are embedded without one and list views show the description's first 12 words. NSF and SBIR chunks are unchanged. Not yet spot-checked: the index with NOAA/USGS is built by `hazard_gap.finish_source` after the NOAA/USGS extraction.

### 6.4 What this does and doesn't guarantee

- **Every cited ID was retrieved.** That much is guaranteed. Whether the cited abstract supports the sentence is **not** checked, apart from the place check above. Read the cited abstracts before relying on an answer.
- **"Not covered" can be wrong in two ways.** A project the retriever misses can't be cited, and the model can also decline to use a relevant source it was given (as in the hospital example).
- **Region questions** rely on the abstract naming the place (or on the unvalidated state filter). The embedding model has no notion of which states make up "the Southwest".
- **Retrieval quality is unmeasured.** There is no labeled set of questions with known relevant awards, so no recall or precision figures exist. The examples above are spot checks.

## 7. Limitations

1. **Count is not effort.** A project counts as 1 regardless of its funding, length or team size. The dollar check (§5.4) weights by planned NSF funding instead, but that is not effort either. It includes EPSCoR capacity-building and facility money, which is allocated by program rules rather than hazard focus.
2. **NSF is not all research.** Mission-agency, DoD, state, private and international work is missing. A "gap" means a gap in NSF-funded work that names a place.
3. **Most projects name no place.** Only located projects enter the map. Work aimed at "coastal communities" or "the western U.S." is invisible at state level by design. If some hazards or states are written about in placeless terms more often than others, that biases the map.
4. **Location is what the abstract says.** A field site is not where results are applied. Basic-geoscience field sites (e.g. in Alaska, Wyoming, New Mexico, Hawaii) can make a state look well covered for loss-reduction purposes when the work there is not about reducing loss.
5. **LLM extraction is imperfect and validated only against another LLM** (§4.3). State tags are the weakest field. The geocoder check (§3) and the fractional-counting check (§5.4) bound their influence but don't remove it.
6. **Keyword recall is unmeasured.** Hazard research that uses none of the 16 keywords was never downloaded.
7. **EAL is one view of risk.** It is in dollars, so wealthy states with expensive exposure dominate. The NRI's social-vulnerability and resilience components are not in the v1.20 state table and are not used.
8. **Spatial statistics on 49 units** have little power. LISA p-values are not adjusted for multiple comparisons.

## 8. Reproducing

| Step | Command |
|---|---|
| Install | `pip install -r requirements.lock.txt`, then `pip install -e . --no-deps` (Python 3.12; exact versions in the lock file) |
| Ollama | Install Ollama and `ollama pull qwen2.5:7b`. Check the digest against §2 |
| Collect | `python -m hazard_gap.collect.nsf`; SBIR: `python -m hazard_gap.collect.sbir` |
| Extract | `python -m hazard_gap.extract.run` (resumable; about 9 s per new extraction on a GTX 1660 Super) |
| Validate, geocheck, gap, compare | `python -m hazard_gap.finish` |
| Location agent | Dev: `python -m hazard_gap.agent.locate --preds data/processed/extractions_qwen2.5_7b_v4.jsonl --items data/gold/dev_items.jsonl --tag dev`; gold: `--preds data/processed/extractions_gold_qwen2.5_7b_v4.jsonl --items data/gold/gold_items.jsonl`; full corpus: `--preds data/processed/extractions_qwen2.5_7b_v4.jsonl` (resumable; about 20–30 s per project). Score with `python -m hazard_gap.agent.locate_eval --set dev\|gold --before ... --after ...` |
| Vector index | `python -m hazard_gap.rag.store --extractions data/processed/extractions_<model>_<pv>.jsonl --sbir --sbir-extractions data/processed/extractions_sbir_<model>_<pv>.jsonl --usaspending --usaspending-extractions data/processed/extractions_usaspending_<model>_<pv>.jsonl --rebuild` (about 12 min on CPU; resumes if interrupted when run again without `--rebuild`) |
| Ask | `python -m hazard_gap.rag.answer "<question>" [--states AZ NM] [--hazard wildfire] [--retrieve-only]` |
| Explorer app | `streamlit run src/hazard_gap/app/explore.py` (reads the outputs above; recomputes nothing) |

Data sources and access dates are in [`DATA_SOURCES.md`](DATA_SOURCES.md).
