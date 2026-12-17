# Methods

How the Hazard Research Gap Mapper turns NSF award abstracts into a state-level map of research gaps, and how far the output can be trusted. Results live in [`docs/results/`](results/) and the agreement reports in `data/gold/`. This document describes the procedure, not the findings.

Status (2026-12-17): every stage below is built and has run on prompt v3. The full prompt v4 extraction is still running; v4 results replace the v3 ones when it finishes (`python -m hazard_gap.finish`). Not built yet: the RAG search (milestone 5), the LLM agent loop (milestone 4) and an SBIR data source (milestone 1b).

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
- NSF funds mostly basic and university research. It is not all U.S. hazard research: mission agencies (NOAA, USGS, DoD, DOE, FEMA) and private work are missing. SBIR.gov would add some DoD-funded work, but its API returns HTTP 403 on every endpoint (checked 2026-12-15). A bulk CSV works and has not been ingested yet (see `DATA_SOURCES.md`).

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
- The cache does **not** record the Ollama server version. Ollama updated itself from 0.40.16 (installed 2026-11-23) to 0.40.23 at an unknown date, so a long run may straddle versions.

## 3. Location checking (agentic tools)

The project plan calls for an agent that geocodes named places and searches related abstracts when a hazard or place is ambiguous. The tools are built and logged. The LLM loop that would call them is not. They are used deterministically for now.

**Geocoding tool** (`agent/geocode.py`)
- Uses OpenStreetMap Nominatim, at most 1 request per second, with English names (`accept-language=en`) and up to 5 candidates per query.
- The U.S. state comes from the `ISO3166-2-lvl4` address field.
- Raw responses are cached, and every call goes to an append-only audit log (`data/processed/agent_tool_calls.jsonl`).

**Related-abstract search** (`agent/search.py`)
- BM25 over title and abstract.
- It never returns the award being decided on or that award's sibling awards in the same project.
- It deliberately leaves out the awardee institution, so it cannot leak a location.
- Built and tested; no pipeline stage uses it yet.

**Geocoder cross-check of state tags** (`agent/geocheck.py`)
- Geocodes every place the model listed for a hazard-research project.
- Skips national entries, bare state names and generic phrases such as "urban communities".
- Compares the geocoder's candidates with the model's state codes and classifies the result as agree, agree_ambiguous, agree_with_hint, conflict, model_us_geo_foreign, model_missed, agree_no_state or not_found.

Corrections are applied only to point-like places (city, county, site). A geocoder returns one point for a region, which says nothing about the states it spans. Several safeguards guard against geocoder errors:
- Ignore matches that are businesses, streets, airports or tourist attractions.
- Require the match name to contain the query's distinctive words.
- Strip metro-area suffixes and direction words from the query.
- Re-query "*place*, *model's state*" before calling a conflict.
- Treat foreign or state-less matches as unverifiable rather than as corrections.

These rules were refined by hand-checking corrections on the partial v4 corpus. That is iteration on corpus data, not on gold:
- First rule set: 21 corrections, 12 of them wrong.
- Second: 9 corrections, 2 wrong.
- Third: 7 corrections, all judged correct on review.

The geocoder is not assumed to be right. `geocheck --labels gold` scores the model's states and the corrected states against the reference labels. Corrected states feed only a sensitivity check (§5.4), never the main analysis.

## 4. Validation

### 4.1 Labeling protocol

- **Rules.** `docs/LABELING_GUIDE.md`, version g1. Its five borderline rules (basic geoscience, hazard as background, ecological impacts, general climate change, education) were confirmed by the project owner on 2026-12-09, before any labeling.
- **Blind labeling.** Labels are made from the title and abstract only, never looking at the model's answer. The labeling app (`app/label.py`) never shows model output.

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

Scores against these labels measure **agreement between two LLMs, not accuracy**. Shared blind spots, such as both models misreading the same kind of abstract, are invisible to them. Reports scored against a non-human annotator are titled "Agreement with …" and carry that caveat. One human label exists (`data/gold/gold_labels.jsonl`). A human spot check of the Claude labels is planned but not done.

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
| Sibling-award consistency | Does the model give identical abstracts the same answer? (independent extractions only) |

The report gives, for each check that reruns the gap, the Spearman rank correlation of state gap scores with the main analysis and what happens to the flagged states.

### 5.5 Comparing runs

`analysis/compare.py` puts two extraction runs side by side, for example v3 and v4. It compares extraction totals, agreement with the gold labels, gap results and per-state changes. `python -m hazard_gap.finish` runs the whole post-extraction sequence. It refuses to run on an incomplete extraction unless `--allow-partial` is given.

## 6. Limitations

1. **Count is not effort.** A project counts as 1 regardless of its funding, length or team size. Award amounts are in the data but are not used.
2. **NSF is not all research.** Mission-agency, DoD, state, private and international work is missing. A "gap" means a gap in NSF-funded work that names a place.
3. **Most projects name no place.** Only located projects enter the map. Work aimed at "coastal communities" or "the western U.S." is invisible at state level by design. If some hazards or states are written about in placeless terms more often than others, that biases the map.
4. **Location is what the abstract says.** A field site is not where results are applied. Basic-geoscience field sites (e.g. in Alaska, Wyoming, New Mexico, Hawaii) can make a state look well covered for loss-reduction purposes when the work there is not about reducing loss.
5. **LLM extraction is imperfect and validated only against another LLM** (§4.3). State tags are the weakest field. The geocoder check (§3) and the fractional-counting check (§5.4) bound their influence but don't remove it.
6. **Keyword recall is unmeasured.** Hazard research that uses none of the 16 keywords was never downloaded.
7. **EAL is one view of risk.** It is in dollars, so wealthy states with expensive exposure dominate. The NRI's social-vulnerability and resilience components are not in the v1.20 state table and are not used.
8. **Spatial statistics on 49 units** have little power. LISA p-values are not adjusted for multiple comparisons.

## 7. Reproducing

| Step | Command |
|---|---|
| Install | `pip install -r requirements.lock.txt`, then `pip install -e . --no-deps` (Python 3.12; exact versions in the lock file) |
| Ollama | Install Ollama and `ollama pull qwen2.5:7b`. Check the digest against §2 |
| Collect | `python -m hazard_gap.collect.nsf` |
| Extract | `python -m hazard_gap.extract.run` (resumable; about 9 s per new extraction on a GTX 1660 Super) |
| Validate, geocheck, gap, compare | `python -m hazard_gap.finish` |

Data sources and access dates are in [`DATA_SOURCES.md`](DATA_SOURCES.md).
