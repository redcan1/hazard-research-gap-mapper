# Agreement with claude-opus-5-5 labels: dev set, qwen2.5:7b, prompt v4

> **Not human validation.** The reference labels were written by claude-opus-5-5, an LLM, from the title and abstract under the same labeling guide, without seeing qwen2.5:7b's output. These numbers measure agreement between two models. Errors the two models share are invisible here, so treat agreement as an upper bound on accuracy until a human-labeled sample checks the reference labels.

50 labeled awards (20 hazard research per reference label; 13 marked unsure). 0 failed extractions, scored as empty predictions.

| Field | Metric | Value | 95% CI |
|---|---|---|---|
| Is hazard research | accuracy | 94% | 84%–98% |
| Is hazard research | precision / recall | 90% / 95% | |
| Primary hazard | accuracy (reference-positive items, n=20) | 95% | 76%–99% |
| Hazard types | micro P / R / F1 | 91% / 83% / 87% | |
| Hazard types | exact set match | 88% | 76%–94% |
| Sectors | micro P / R / F1 | 71% / 62% / 67% | |
| Sectors | exact set match | 92% | 81%–97% |
| Research types | micro P / R / F1 | 39% / 69% / 49% | |
| Research types | exact set match | 22% | 13%–35% |
| U.S. states | micro P / R / F1 | 48% / 68% / 57% | |
| U.S. states | exact set match | 72% | 58%–83% |
| Has a U.S. location | accuracy | 76% | 63%–86% |
| Sectors, reference-positive items (n=20) | micro P / R / F1 | 100% / 62% / 77% | |
| Research types, reference-positive items (n=20) | micro P / R / F1 | 80% / 69% / 74% | |
| U.S. states, reference-positive items (n=20) | micro P / R / F1 | 60% / 60% / 60% | |
| U.S. states, reference-positive items | exact set match | 70% | 48%–85% |
| Has a U.S. location, reference-positive items | accuracy | 80% | 58%–92% |

## Per-class: Sector

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| buildings | 0% | 0% | 0 | 1 | 2 |
| power_grid | 67% | 100% | 2 | 1 | 0 |
| transportation | 100% | 100% | 1 | 0 | 0 |
| water | 100% | 67% | 2 | 0 | 1 |

## Per-class: Hazard type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| drought | 33% | 100% | 1 | 2 | 0 |
| earthquake | 100% | 100% | 5 | 0 | 0 |
| extreme_heat | 100% | 100% | 1 | 0 | 0 |
| flood | 100% | 71% | 5 | 0 | 2 |
| hurricane | 100% | 100% | 4 | 0 | 0 |
| tsunami | n/a | 0% | 0 | 0 | 2 |
| wildfire | 100% | 100% | 4 | 0 | 0 |

## Per-class: Research type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| basic_science | 22% | 86% | 6 | 21 | 1 |
| education | 33% | 100% | 1 | 2 | 0 |
| hardening | 50% | 33% | 1 | 1 | 2 |
| modeling | 62% | 67% | 8 | 5 | 4 |
| recovery | n/a | 0% | 0 | 0 | 1 |
| sensing | 67% | 50% | 2 | 1 | 2 |
| social_behavioral | 43% | 86% | 6 | 8 | 1 |
