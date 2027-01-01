# Agreement with claude-opus-5-5 labels: gold set, qwen2.5:7b, prompt v4a1

> **Not human validation.** The reference labels were written by claude-opus-5-5, an LLM, from the title and abstract under the same labeling guide, without seeing qwen2.5:7b's output. These numbers measure agreement between two models. Errors the two models share are invisible here, so treat agreement as an upper bound on accuracy until a human-labeled sample checks the reference labels.
>
> The reference leaves sectors, research types and location empty on items it marks as not hazard research, so any model tags on those items count as false positives. The rows limited to reference-positive items avoid this.

100 labeled awards (62 hazard research per reference label; 23 marked unsure). 0 failed extractions, scored as empty predictions.

| Field | Metric | Value | 95% CI |
|---|---|---|---|
| Is hazard research | accuracy | 84% | 76%–90% |
| Is hazard research | precision / recall | 98% / 76% | |
| Primary hazard | accuracy (reference-positive items, n=62) | 61% | 49%–72% |
| Hazard types | micro P / R / F1 | 94% / 60% / 74% | |
| Hazard types | exact set match | 73% | 64%–81% |
| Sectors | micro P / R / F1 | 53% / 50% / 51% | |
| Sectors | exact set match | 86% | 78%–91% |
| Research types | micro P / R / F1 | 48% / 62% / 54% | |
| Research types | exact set match | 27% | 19%–36% |
| U.S. states | micro P / R / F1 | 50% / 74% / 60% | |
| U.S. states | exact set match | 84% | 76%–90% |
| Has a U.S. location | accuracy | 86% | 78%–91% |
| Sectors, reference-positive items (n=62) | micro P / R / F1 | 64% / 50% / 56% | |
| Research types, reference-positive items (n=62) | micro P / R / F1 | 72% / 62% / 67% | |
| U.S. states, reference-positive items (n=62) | micro P / R / F1 | 93% / 74% / 83% | |
| U.S. states, reference-positive items | exact set match | 92% | 82%–97% |
| Has a U.S. location, reference-positive items | accuracy | 95% | 87%–98% |

## Per-class: Sector

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| agriculture | n/a | 0% | 0 | 0 | 1 |
| buildings | 80% | 44% | 4 | 1 | 5 |
| communications | 0% | n/a | 0 | 1 | 0 |
| power_grid | 0% | n/a | 0 | 2 | 0 |
| transportation | 67% | 100% | 2 | 1 | 0 |
| water | 50% | 50% | 3 | 3 | 3 |

## Per-class: Hazard type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| drought | 83% | 71% | 5 | 1 | 2 |
| earthquake | 100% | 81% | 17 | 0 | 4 |
| extreme_heat | 100% | 100% | 2 | 0 | 0 |
| flood | 83% | 59% | 10 | 2 | 7 |
| hurricane | 100% | 40% | 4 | 0 | 6 |
| landslide | 100% | 25% | 1 | 0 | 3 |
| other | n/a | 0% | 0 | 0 | 2 |
| tornado | 100% | 75% | 3 | 0 | 1 |
| tsunami | 100% | 75% | 3 | 0 | 1 |
| volcanic | 100% | 25% | 1 | 0 | 3 |
| wildfire | 100% | 57% | 4 | 0 | 3 |
| winter_storm | n/a | 0% | 0 | 0 | 1 |

## Per-class: Research type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| basic_science | 42% | 70% | 21 | 29 | 9 |
| education | 0% | 0% | 0 | 4 | 1 |
| hardening | 37% | 70% | 7 | 12 | 3 |
| modeling | 63% | 77% | 24 | 14 | 7 |
| recovery | 0% | 0% | 0 | 1 | 5 |
| sensing | 44% | 25% | 4 | 5 | 12 |
| social_behavioral | 70% | 78% | 7 | 3 | 2 |
