# CLAUDE.md — Hazard Research Gap Mapper

Guidance for Claude sessions working in this repo. Read this first, then `README.md` and `docs/PLAN.md`.

## What this project is

An AI tool that reads research award abstracts about natural hazards, maps where the research is aimed, and compares that against where hazard risk is highest. Output: a map and analysis of **research gaps** (high risk, little research).

Portfolio project aimed at a Lincoln Lab–style audience (hazards, critical infrastructure, defense). Rigor and honest validation matter more than flashy features.

## Pipeline (build in this order)

1. **Collect** — Download ~hundreds to a few thousand award abstracts mentioning hurricanes, wildfire, flooding, earthquakes, extreme heat, etc.
   - Primary: NSF Award Search API (free, reliable).
   - Secondary: SBIR.gov awards (adds DoD-funded work). **Verify the API is actually working before building on it**; fall back to NSF-only if not.
2. **Extract** — An LLM returns structured fields per abstract: `hazard_type`, `infrastructure_sector` (power grid, water, transportation, military bases, …), `research_type` (sensing, modeling, hardening, recovery), `geographic_focus` (state, region, specific place, or none). Use structured output / a strict schema (Pydantic). Backends: Claude (default), OpenAI, or local Ollama — keep the backend swappable behind one interface.
3. **Agentic layer** — When an abstract names a place, the agent calls a geocoding tool for coordinates. When hazard or place is ambiguous, it searches related abstracts before deciding. Log every tool call so decisions are auditable.
4. **RAG search** — Store abstracts in a vector DB (Chroma or FAISS). Questions like "What research covers wildfire threats to the power grid in the Southwest?" must return answers that **cite specific award IDs**.
5. **Gap analysis** — Aggregate research coverage by county/state; join with FEMA's National Risk Index (county and tract level). Map high-risk / low-research places. Test whether gaps cluster spatially (Moran's I, cluster analysis, e.g. LISA).
6. **Validation** — Hand-label 100 abstracts; report accuracy for hazard type, sector, and location. This is the most important differentiator — do not skip or shortcut it.
7. **Display** — Streamlit app, or a new layer in "The Nerd Map" (the user's other project).

## Ground rules

- **Never fabricate data, awards, citations, or accuracy numbers.** Every number in docs/results must come from code that was actually run. If something wasn't run, say so.
- **Cite sources.** RAG answers and map popups reference award IDs. Document data sources and access dates in `docs/DATA_SOURCES.md`.
- **Validation is first-class.** The 100-abstract gold set lives in `data/gold/`. Never tune prompts on gold-set items without noting it (keep a separate dev set for prompt iteration; report accuracy only on held-out items).
- **Reproducibility.** Raw downloads are cached and never mutated; derived data is regenerable from scripts. Pin dependencies. Record model name/version and prompt version with every extraction run.
- **Be honest about limits.** Research coverage by award count ≠ funding or effort; NSF/SBIR ≠ all research; geocoding a PI's institution ≠ where research is aimed. Document these caveats in results.
- **Cost awareness.** Cache LLM outputs (keyed by abstract ID + model + prompt version). Prototype on a small sample (~50) before running on thousands. Ask before any large paid-API run.
- **Secrets.** API keys go in `.env` (gitignored). Never commit keys or print them. Maintain `.env.example`.
- **Don't commit large data.** `data/raw/`, `data/processed/`, and vector stores are gitignored; commit only small samples and the gold set.

## Layout

```
src/hazard_gap/
  collect/      NSF + SBIR downloaders
  extract/      LLM schema, prompts, backends
  agent/        geocoding + related-abstract-search tools, agent loop
  rag/          embedding, vector store, query + citation
  analysis/     NRI join, coverage aggregation, Moran's I / clusters
  app/          Streamlit display
data/
  raw/ processed/ gold/        (raw/processed gitignored)
docs/           PLAN.md, DATA_SOURCES.md, METHODS.md
notebooks/      exploration only; logic belongs in src/
tests/
```

## Conventions

- Python 3.11+, type hints, Pydantic for schemas, `pytest` for tests, `ruff` for lint/format.
- Logic in `src/`, not notebooks. Scripts/CLI entry points call into `src/`.
- Small, focused commits. Don't commit unless the user asks.
- Tests for parsing, schema validation, and the NRI/coverage join; mock LLM and network calls.
- Update `docs/PLAN.md` checkboxes as milestones complete, and add a short note to the "Session log" below when you finish meaningful work.

## Environment notes

- Windows 11, PowerShell/Git Bash. Use forward slashes in code paths; use `pathlib`.
- Python 3.12 is installed (use `py`, not `python`, which hits the Store shortcut). Use `.venv/Scripts/python`.

## Decisions made

- **LLM backend: local Ollama only.** The user will not pay beyond their Claude Pro subscription (which does not cover API calls). Never run a paid API backend without asking.
- **Scope: awards with start year 2015 or later** (6,375 of the 14,874 downloaded).
- Hardware: GTX 1660 Super (6 GB VRAM), so 7–8B models at Q4 (default `qwen2.5:7b`).
- **Geographic unit: state** (50 + DC), chosen by the user on 2026-12-14. County-level isn't supported by the extracted locations.
- **Gold labels written by Claude, not a human** (user's choice on 2026-12-15, because hand-labeling took too long). `data/gold/gold_labels_claude-opus-5-5.jsonl` (annotator field `claude-opus-5-5`). Results against them are **agreement between two LLMs**, never "accuracy"; every write-up must say so. Human labels stay in `gold_labels.jsonl` (1 so far) and score with the default `--annotator human`.

## Open questions (ask the user, don't guess)

- Streamlit app vs. Nerd Map layer?

## Session log

- 2026-11-23: Repo initialized; scaffolding, CLAUDE.md, README, and plan created. No code written yet.
- 2026-11-23: NSF downloader built (`hazard_gap.collect.nsf`, tests in `tests/test_nsf.py`). Venv at `.venv` (Python 3.12 via `py`; only requests/pytest/ruff installed so far). API caps `rpp` at 25; `printFields` is ignored so full records are returned and trimmed client-side. Keyword search is relevance-ranked and matches incidental mentions, so some awards are not hazard research (downstream extraction must handle "none"). 
- 2026-11-23: Full NSF download run (16 keywords): 14,874 unique awards with abstracts (1,252 dropped for no abstract), award start years 1984 to 2027, 178 MB raw cache. Earthquake alone is about 7.4k hits, so the corpus skews seismic. API totalCount is consistently 1 higher than the records it actually returns (last page is short by one); this is not a pagination bug.
- 2026-11-23: Extraction code built (`hazard_gap.extract`: schema, prompt v1, Ollama backend, cached runner; tests in `tests/test_extract.py`). Model sees title + abstract only (not the institution), so location reflects study focus. Ollama is NOT installed yet; nothing has been run against a real model.
- 2026-11-23: Ollama 0.40.16 installed (`%LOCALAPPDATA%\Programs\Ollama\ollama.exe`, not on PATH in existing shells) with `qwen2.5:7b`. First `ollama pull` stalled silently; resuming via `POST /api/pull` worked. Prompt iteration on a 50-award **dev sample** (`--sample 50 --seed 42`; these are NOT gold-set items): v1 and v2 marked 38–39/50 as not hazard research, missing obvious wildfire/flood/heat projects with empty hazard lists. v3 adds a `hazard_evidence` sentence as the first field and gets 30/50 true, now leaning loose (some basic geophysics and numerical methods marked as hazard research). No accuracy numbers exist yet; the dev sample is unlabeled. About 9 s per award, so the full 6,375-award run takes about 16 hours.
- 2026-12-09: Full extraction run finished (qwen2.5:7b, prompt v3, awards 2015+): 6,369 of 6,375 have results; 6 awards fail because the model loops on `"buildings"` in the sector list (structural/earthquake-engineering abstracts, e.g. 1826118, 1825249, 1825351, 1463220). Failures are cached and skipped on resume (`--retry-failed` overrides; request errors are always retried). Median 8.6 s/award. Unvalidated model output: 4,222 (66.3%) flagged hazard research; primary hazards earthquake 1,182, hurricane 747, flood 738, wildfire 617, drought 515, extreme heat 114. 1,556 of the 4,222 name a place, and 1,333 get a U.S. state code; geographic levels are almost all `state` (only 5 county), so a state-level map is realistic and a county-level one is not. **Known problem:** `military` is the most common sector (883 awards, 723 of them as the only sector), but spot checks show it is tagged on awards with no military connection (e.g. a Searles Valley earthquake response, pluvial flood work). Do not report or map the sector field until the prompt is fixed and checked against the gold set. Also 124 awards are marked hazard research with no primary hazard, and 52 the reverse. Prompt tuning so far used only the 50-award dev sample; no accuracy has been measured.
- 2026-12-09: Labeling set up. `hazard_gap.validation.sets` writes `data/gold/dev_items.jsonl` (50; same draw as the prompt-tuning sample) and `gold_items.jsonl` (100 held-out awards, seed 2026, disjoint from dev; all 100 have v3 extractions). Items snapshot title + abstract. Blind Streamlit app: `.venv/Scripts/streamlit run src/hazard_gap/app/label.py` (never shows model output); labels go to `data/gold/<set>_labels.jsonl` with guide version. Rules in `docs/LABELING_GUIDE.md` (version g1); its borderline-case rules were confirmed by the user on 2026-12-09 (before any labeling). Scoring: `python -m hazard_gap.validation.score [--set dev]` reports accuracy with 95% Wilson CIs, scoring failed extractions as empty predictions. No labels exist yet.
- 2026-12-14: State-level gap analysis built (`hazard_gap.analysis`: `nri`, `coverage`, `gap`, `run`; tests in `tests/test_analysis.py`). Run: `python -m hazard_gap.analysis.run`, which writes `docs/results/gap_state_<model>_<pv>.md` + `.png` and a per-state CSV in `data/processed/`. FEMA moved NRI downloads to OpenFEMA (`fema.gov/about/reports-and-data/openfema/nri/v120/`); the v1.20 state table has Expected Annual Loss but no composite risk score, so EAL summed over the 11 searched hazards is the baseline (full NRI composite as a sensitivity check, Spearman 0.996). On **unvalidated** v3 extractions: 1,220 located hazard-research awards; strongest gaps are Midwest/Great Lakes states (MI, IL, NJ, MO, PA, OH, TN, NY flagged), and the gap score clusters spatially (Moran's I 0.521, permutation p = 0.001; LISA low-low in IA, IL, IN, KY, MI, MO, OH, WI; high-high across the Mountain West). The model never assigns `winter_storm`. Over-representation in AK/WY/NM/HI may be basic-geoscience field sites, not loss-reduction work. Re-run after validation and any prompt fix.
- 2026-12-15: Claude (claude-opus-5-5) labeled all 100 gold items from title + abstract under guide g1, without seeing qwen's output (it did see the user's one human label, item 1644500, before labeling). 62 hazard research, 23 marked unsure. Labels skip sector, research type and location on non-hazard items. Scorer gained `--annotator` (non-human reports are titled "Agreement with …" and carry a not-human-validation caveat) and location metrics on reference-positive items. qwen v3 vs Claude: is-hazard-research 81% agreement (95% CI 72–87%), primary hazard 74% (62–83%, n=62), hazard types micro F1 79%; sectors weak (military 19 FP, 0 TP, which confirms over-tagging); research types over-tagged (precision 41%); U.S. states on reference-positive items P 35% / R 37%: qwen misses named places (Detroit, Grand Canyon, Y-K Delta) and expands broad regions ("western US") into 8–10 states. In the full corpus, 64 located awards name 5+ states and supply 475 of 1,956 state attributions (about half of WY/NV/UT counts). Gap analysis now has a fractional-counting sensitivity check: same 8 flagged states, Moran's I 0.608, Spearman 0.914 with the main run, so the Midwest gap finding holds; state tags remain the weakest link. Next: prompt v4 for location (no region expansion, catch named places), sector and research-type over-tagging; tune on dev only.
- 2026-12-15: Prompt v4. Claude also labeled the 50 dev items (`data/gold/dev_labels_claude-opus-5-5.jsonl`, written blind to qwen output; unlike the gold labels, a few non-hazard items carry states). v4 spells out guide g1's borderline rules, asks for only the main research types, restricts `military` to named military/DoD, and adds location rules (each named U.S. place gets its state, broad regions get no codes, foreign places get none). Prompt examples use places in no dev/gold item. Schema: `maxItems` caps in the generation grammar only (not enforced on parse), order-preserving list dedupe, non-U.S. codes dropped; the 6 v3 "buildings" loop failures now parse (but 5 have null primary_hazard). Scorer gained sector/research-type rows on reference-positive items. Dev (2 iterations, v3 -> v4): is-hazard 80% -> 94%, U.S. states F1 on hazard items 43% -> 60%, military FP 4 -> 0. **Gold** (agreement with Claude labels, not accuracy; location fixes were informed by v3 gold errors, so v4 location numbers are not fully held-out): is-hazard 81% -> 84% but precision 84% -> 98% and recall 85% -> 76%; primary hazard 74% -> 61% (n=62; mostly because missed positives get null); hazard types F1 79% -> 74%; sectors F1 on hazard items 38% -> 56%; research types 71% -> 67%; U.S. states on hazard items P/R 35%/37% -> 84%/60%. 11 of v4's 15 gold false negatives are items the reference marked unsure; real misses include tornado protective-action behavior (1663315) and two where hazard_evidence says "main research question" but the flag is false. v4 output for 150 awards: `data/processed/extractions_qwen2.5_7b_v4.jsonl` (dev) and `extractions_gold_qwen2.5_7b_v4.jsonl`. Full v4 run (about 17-18 h local) not started; waiting on the user.
- 2026-12-15: Full v4 extraction started 17:38 as a detached process (log `data/processed/extract_v4_full.log`, ~9 s/award, ETA ~09:30 on 2026-12-16). SBIR.gov checked: every `api.www.sbir.gov/public/api` endpoint returns 403; the bulk CSV `data.www.sbir.gov/awarddatapublic/award_data.csv` works (368 MB, Last-Modified 2026-01-01, has abstracts, agency/branch, award year, company state, and PI/contact PII to drop). No SBIR downloader yet. Geocoding tool built: `hazard_gap.agent.geocode` (Nominatim, 1 req/s, raw responses cached in `data/cache/geocode/nominatim/`, cache key = normalized query + limit) with an append-only audit log `hazard_gap.agent.audit` -> `data/processed/agent_tool_calls.jsonl`; exposes an Ollama tool definition (`GEOCODE_TOOL`) and `run_tool`. Tests mock the network (`tests/test_geocode.py`). Live smoke test: Glen Canyon Dam -> AZ (v4 had said CO), H.J. Andrews -> OR, Harris County -> TX, Anegada BVI -> no state, "Washington" -> DC and WA candidates. Agent loop and related-abstract search not built.
- 2026-12-15: Related-abstract search tool built: `hazard_gap.agent.search` (in-memory BM25 over title + abstract, no new dependencies, no GPU; behind a `Searcher` protocol so the RAG vector store can replace it). Returns award ID, title, start year, score, snippet; deliberately omits the awardee institution. Excludes the award being decided on, logs every call to the audit log, exposes `SEARCH_TOOL` + `run_tool`; CLI also has `--like <award_id>` (weak beyond the top hit). Index over the 6,375 2015+ awards builds in 3.4 s; queries take about 0.02 s. Tests in `tests/test_search.py`. **Finding:** collaborative NSF projects get one award ID per institution with an identical abstract. 2,910 of the 6,375 awards (46%) share an abstract with another award (1,156 groups; 4,621 distinct abstracts). Search collapses them into one hit with `same_abstract_ids`. The gap analysis currently counts every award, so multi-institution projects count once per institution, and extraction runs repeat work on the copies (about 1,750 redundant extractions). Not yet fixed in the analysis; decide with the user whether to count per distinct project.
- 2026-12-15: Gap analysis now counts distinct projects (user's decision): awards with an identical abstract (`hazard_gap.corpus.project_key`) count once, represented by the lowest award ID with a successful extraction (`coverage.collapse_to_projects`). Per-award counting stays as a sensitivity check (`--count-awards` restores it as the main count). The report also checks extraction consistency across sibling awards. v3 rerun: 6,370 awards -> 4,619 projects (1,155 multi-award); 859 located hazard-research projects, 1,338 state attributions. The same 8 states are flagged (IL, MI, MO, NJ, NY, OH, PA, TN); Spearman 0.969 vs per-award counting; Moran's I 0.594 (p = 0.001) vs 0.521 per award. v3 sibling awards disagree on is-hazard-research in 24 of 1,155 projects (2.1%) and on the state set in 42 (3.6%). The report banner now says "not human-validated" and points to the Claude-label agreement report.
