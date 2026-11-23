# Hazard Research Gap Mapper

An AI tool that reads research award abstracts about natural hazards, maps where the research is aimed, and compares that against where hazard risk is highest — surfacing places with high risk and little research.

## How it works

1. **Collect** award abstracts (NSF Award Search API; optionally SBIR.gov for DoD-funded work).
2. **Extract** structured fields with an LLM: hazard type, infrastructure sector, research type, geographic focus.
3. **Agentic workflow**: geocode named places; search related abstracts when hazard/place is ambiguous.
4. **RAG search** over a vector store, answering questions with citations to specific awards.
5. **Gap analysis** against FEMA's National Risk Index, including spatial clustering (Moran's I).
6. **Validation** on 100 hand-labeled abstracts (accuracy for hazard, sector, location).
7. **Display** in a Streamlit app (or a layer in The Nerd Map).

See [docs/PLAN.md](docs/PLAN.md) for milestones and [CLAUDE.md](CLAUDE.md) for contributor/AI-session guidelines.

## Status

Scaffolding only. No results yet.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env   # then add your keys
```
