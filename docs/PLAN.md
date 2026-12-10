# Plan

## Milestones

- [ ] 0. Environment: Python 3.11+ installed, venv, dependencies install cleanly
- [x] 1. Collect: NSF downloader built and smoke-tested (50/keyword); full download run: 14,874 unique awards
- [ ] 1b. Check SBIR.gov API health; add if working
- [x] 2. Extract: prompt v3 run on all 6,375 awards from 2015+ (6,369 ok, 6 known failures)
- [ ] 3. Gold set: sets drawn and blind labeling app built; labeling not started (100 gold + 50 dev)
- [ ] 4. Agent: geocoding tool, related-abstract search tool, audit log
- [ ] 5. RAG: embeddings + Chroma/FAISS, cited answers
- [ ] 6. Gap analysis: NRI download, county/state coverage, gap score, Moran's I / LISA
- [ ] 7. Validation report: accuracy per field on held-out gold items
- [ ] 8. Display: Streamlit app (or Nerd Map layer)
- [ ] 9. Write-up: methods, limitations, results

## Key design decisions (fill in as made)

- LLM backend:
- Embedding model:
- Vector store:
- Geographic unit:
- Gap score definition:
