# Hazard Research Gap Mapper

An AI tool that reads research award abstracts about natural hazards, maps where the research is aimed, and compares that against where hazard risk is highest — surfacing places with high risk and little research.

![Gap score by state and LISA clusters](docs/results/gap_state_qwen2.5_7b_v4.png)

*888 NSF hazard-research projects (2015+) that name a U.S. state, vs FEMA expected annual loss. Left: gap score; red = less research than the state's share of loss. Right: significant local clusters (LL = under-researched state among under-researched neighbours). Model extractions; see [docs/RESULTS.md](docs/RESULTS.md) for validation and caveats.*

## How it works

1. **Collect** award abstracts (NSF Award Search API; optionally SBIR.gov for DoD-funded work).
2. **Extract** structured fields with an LLM: hazard type, infrastructure sector, research type, geographic focus.
3. **Agentic workflow**: geocode named places; search related abstracts when hazard/place is ambiguous.
4. **RAG search** over a vector store, answering questions with citations to specific awards.
5. **Gap analysis** against FEMA's National Risk Index, including spatial clustering (Moran's I).
6. **Validation** on a 100-abstract held-out set (hazard, sector, research type, location; reference labels currently written by Claude, see Status).
7. **Display** in a Streamlit app (or a layer in The Nerd Map).

See [docs/PLAN.md](docs/PLAN.md) for milestones and [CLAUDE.md](CLAUDE.md) for contributor/AI-session guidelines.

## Results

**[docs/RESULTS.md](docs/RESULTS.md)**: high-loss Midwest and Ohio Valley states (IL, MO, PA, NJ, OH, TN) have under half the NSF hazard research their share of expected loss predicts, and the gap clusters spatially (Moran's I 0.43, p = 0.001). Labels are checked against LLM-written references on 100 awards and against a human on 30; the model's hazard and state tags were right whenever given but miss many, so read the caveats there.

## Status

Collection, extraction, validation against reference labels, the geocoding cross-check, the state-level gap analysis, and question answering with cited award IDs (RAG) are built, with a Streamlit explorer app; an LLM location agent re-derived the states of every hazard project, and the gap analysis on its states flags the same six states plus Michigan. Validation labels on 100 awards were written by Claude, so those scores are agreement between two LLMs, not accuracy; a blind human check of 30 of them is done and reported in RESULTS.md. Progress is tracked in [docs/PLAN.md](docs/PLAN.md); results are in [docs/results/](docs/results/).

## Setup

Python 3.12. `requirements.lock.txt` pins the exact versions the results were produced with.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt
pip install -e . --no-deps
copy .env.example .env   # optional: OLLAMA_HOST if Ollama isn't on localhost
```

Extraction needs [Ollama](https://ollama.com) with `ollama pull qwen2.5:7b`.

**Explorer app** (after `python -m hazard_gap.finish` and the RAG index build):

```powershell
.venv\Scripts\streamlit run src/hazard_gap/app/explore.py
```

A map of the gap score or LISA clusters by hazard; click a state for its numbers and the awards counted there, with links to NSF award pages and the model's place readings; an Ask tab for cited question answering (needs Ollama running; without it, retrieval only). Methods, caveats, and how to reproduce each step: [docs/METHODS.md](docs/METHODS.md).
