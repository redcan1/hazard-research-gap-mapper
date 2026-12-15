# Agreement with claude-opus-5-5 labels: dev set, qwen2.5:7b, prompt v3

> **Not human validation.** The reference labels were written by claude-opus-5-5, an LLM, from the title and abstract under the same labeling guide, without seeing qwen2.5:7b's output. These numbers measure agreement between two models. Errors the two models share are invisible here, so treat agreement as an upper bound on accuracy until a human-labeled sample checks the reference labels.

50 labeled awards (20 hazard research per reference label; 13 marked unsure). 0 failed extractions, scored as empty predictions.

| Field | Metric | Value | 95% CI |
|---|---|---|---|
| Is hazard research | accuracy | 80% | 67%–89% |
| Is hazard research | precision / recall | 67% / 100% | |
| Primary hazard | accuracy (reference-positive items, n=20) | 100% | 84%–100% |
| Hazard types | micro P / R / F1 | 61% / 83% / 70% | |
| Hazard types | exact set match | 70% | 56%–81% |
| Sectors | micro P / R / F1 | 42% / 62% / 50% | |
| Sectors | exact set match | 84% | 71%–92% |
| Research types | micro P / R / F1 | 37% / 83% / 51% | |
| Research types | exact set match | 24% | 14%–37% |
| U.S. states | micro P / R / F1 | 47% / 41% / 44% | |
| U.S. states | exact set match | 68% | 54%–79% |
| Has a U.S. location | accuracy | 76% | 63%–86% |
| U.S. states, reference-positive items (n=20) | micro P / R / F1 | 62% / 33% / 43% | |
| U.S. states, reference-positive items | exact set match | 55% | 34%–74% |
| Has a U.S. location, reference-positive items | accuracy | 70% | 48%–85% |

## Per-class: Sector

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| buildings | n/a | 0% | 0 | 0 | 2 |
| communications | 0% | n/a | 0 | 1 | 0 |
| military | 0% | n/a | 0 | 4 | 0 |
| power_grid | 100% | 100% | 2 | 0 | 0 |
| transportation | 33% | 100% | 1 | 2 | 0 |
| water | 100% | 67% | 2 | 0 | 1 |

## Per-class: Hazard type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| drought | 20% | 100% | 1 | 4 | 0 |
| earthquake | 62% | 100% | 5 | 3 | 0 |
| extreme_heat | 50% | 100% | 1 | 1 | 0 |
| flood | 75% | 86% | 6 | 2 | 1 |
| hurricane | 75% | 75% | 3 | 1 | 1 |
| tsunami | 0% | 0% | 0 | 1 | 2 |
| wildfire | 80% | 100% | 4 | 1 | 0 |

## Per-class: Research type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| basic_science | 21% | 71% | 5 | 19 | 2 |
| education | 14% | 100% | 1 | 6 | 0 |
| hardening | 60% | 100% | 3 | 2 | 0 |
| modeling | 55% | 100% | 12 | 10 | 0 |
| recovery | n/a | 0% | 0 | 0 | 1 |
| sensing | 100% | 25% | 1 | 0 | 3 |
| social_behavioral | 35% | 100% | 7 | 13 | 0 |
