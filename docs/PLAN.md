# Plan

## Milestones

- [x] 0. Environment: Python 3.12 venv; exact versions pinned in `requirements.lock.txt` (verified 2026-12-17: installs into a fresh venv, `pip check` clean, tests pass)
- [x] 1. Collect: NSF downloader built and smoke-tested (50/keyword); full download run: 14,874 unique awards
- [ ] 1b. SBIR.gov: API returns 403; bulk CSV downloader built (`hazard_gap.collect.sbir`, 2026-12-17): 402 hazard-keyword awards from 2015+ after dropping 65 already in the NSF corpus; file has almost no awards after 2023. Extracted with v4 on 2026-12-20 (400 awards; 134 hazard research, only 13 name a U.S. state); in the RAG index (`--sbir`, `--source sbir`); not in the gap analysis (too few located awards)
- [x] 2. Extract: prompt v3 run on all 6,375 awards from 2015+ (6,369 ok, 6 known failures). Prompt v4 written and run on dev (50) + gold (100) only; full v4 run finished 2026-12-19 (6,375 ok, 0 failed; awards whose title + abstract match an already-extracted award copy its result, marked `copied_from`)
- [x] 3. Gold set: 100 gold items labeled by Claude (LLM reference labels, user's decision); 1 human label. Dev set (50) also labeled by Claude, for prompt tuning.
- [x] 4. Agent: geocoding tool, related-abstract search tool (BM25, `hazard_gap.agent.search`), audit log, and a deterministic geocoding cross-check of state tags (`hazard_gap.agent.geocheck`) built; LLM location agent built and scored on dev and gold (`hazard_gap.agent.locate`, 2026-12-30); full-corpus run (2,032 projects) and gap rerun as a sensitivity check done 2027-01-01 (post-filter f3; same 6 gap states + MI)
- [x] 5. RAG: Chroma store (one entry per project, chunked), hybrid vector + BM25 retrieval, qwen answers with award-ID citations checked against retrieved sources plus a place-attribution check (`hazard_gap.rag`). Spot-checked on 4 questions; no labeled QA set, so retrieval quality is unmeasured. Index rebuilt with v4 extraction metadata on 2026-12-20
- [ ] 6. Gap analysis: state level built; counts distinct projects (awards sharing an abstract count once) with per-award counting as a sensitivity check. Run on v3 (`docs/results/gap_state_qwen2.5_7b_v3.md`); geocoder-corrected states added as a sensitivity check; run on full v4 (`docs/results/gap_state_qwen2.5_7b_v4.md`, 2026-12-19); dollar-weighted sensitivity check added 2026-12-30
- [x] 7. Validation report: agreement of qwen v3 with Claude labels (`data/gold/gold_report_qwen2.5_7b_v3_vs_claude-opus-5-5.md`) and v4 (`gold_report_qwen2.5_7b_v4_vs_claude-opus-5-5.md`); human check of 30 gold items done 2026-12-30 (`gold_report_qwen2.5_7b_v4.md`, `gold_report_claude-opus-5-5_vs_human.md`; before/after-recheck numbers in RESULTS.md). Open: label the remaining 70, second labeler
- [x] 8. Display: Streamlit explorer app (`src/hazard_gap/app/explore.py`, 2026-12-21): gap/LISA map by hazard with click-to-select states, per-state award lists linked to NSF, Ask tab over the RAG index. Nerd Map layer later (user's decision)
- [ ] 9. Write-up: methods and limitations in `docs/METHODS.md` (2026-12-17); v4 results in `docs/RESULTS.md` (2026-12-20). Human check added 2026-12-30

## Key design decisions (fill in as made)

- LLM backend: local Ollama, `qwen2.5:7b` (no paid APIs)
- Embedding model: all-MiniLM-L6-v2 via chromadb ONNX on CPU (no GPU contention with Ollama; 256-token limit, so 140-word chunks)
- Vector store: Chroma 1.5.9 (persistent, cosine), embeddings computed by our code; hybrid with BM25 by reciprocal rank fusion
- Geographic unit: state (50 + DC). Extracted locations are almost all state-level.
- Gap score definition: expected awards = total awards x state's share of NRI Expected Annual Loss (summed over the 11 searched hazards); gap = ln((observed + 1) / (expected + 1)). Flag = EAL in top third, expected >= 3, observed < 50% of expected. Spatial: queen contiguity on the contiguous 48 + DC, Moran's I and LISA, 999 permutations.
