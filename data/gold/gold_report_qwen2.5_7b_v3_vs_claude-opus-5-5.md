# Agreement with claude-opus-5-5 labels: gold set, qwen2.5:7b, prompt v3

> **Not human validation.** The reference labels were written by claude-opus-5-5, an LLM, from the title and abstract under the same labeling guide, without seeing qwen2.5:7b's output. These numbers measure agreement between two models. Errors the two models share are invisible here, so treat agreement as an upper bound on accuracy until a human-labeled sample checks the reference labels.
>
> The reference leaves sectors, research types and location empty on items it marks as not hazard research, so any model tags on those items count as false positives. The rows limited to reference-positive items avoid this.

100 labeled awards (62 hazard research per reference label; 23 marked unsure). 0 failed extractions, scored as empty predictions.

| Field | Metric | Value | 95% CI |
|---|---|---|---|
| Is hazard research | accuracy | 81% | 72%–87% |
| Is hazard research | precision / recall | 84% / 85% | |
| Primary hazard | accuracy (reference-positive items, n=62) | 74% | 62%–83% |
| Hazard types | micro P / R / F1 | 82% / 76% / 79% | |
| Hazard types | exact set match | 71% | 61%–79% |
| Sectors | micro P / R / F1 | 24% / 44% / 31% | |
| Sectors | exact set match | 74% | 65%–82% |
| Research types | micro P / R / F1 | 41% / 81% / 54% | |
| Research types | exact set match | 26% | 18%–35% |
| U.S. states | micro P / R / F1 | 22% / 37% / 27% | |
| U.S. states | exact set match | 72% | 63%–80% |
| Has a U.S. location | accuracy | 75% | 66%–82% |
| Sectors, reference-positive items (n=62) | micro P / R / F1 | 33% / 44% / 38% | |
| Research types, reference-positive items (n=62) | micro P / R / F1 | 63% / 81% / 71% | |
| U.S. states, reference-positive items (n=62) | micro P / R / F1 | 35% / 37% / 36% | |
| U.S. states, reference-positive items | exact set match | 73% | 60%–82% |
| Has a U.S. location, reference-positive items | accuracy | 77% | 66%–86% |

## Per-class: Sector

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| agriculture | n/a | 0% | 0 | 0 | 1 |
| buildings | 100% | 56% | 5 | 0 | 4 |
| communications | 0% | n/a | 0 | 2 | 0 |
| military | 0% | n/a | 0 | 19 | 0 |
| transportation | 40% | 100% | 2 | 3 | 0 |
| water | 33% | 17% | 1 | 2 | 5 |

## Per-class: Hazard type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| drought | 86% | 86% | 6 | 1 | 1 |
| earthquake | 83% | 95% | 20 | 4 | 1 |
| extreme_heat | 100% | 50% | 1 | 0 | 1 |
| flood | 83% | 88% | 15 | 3 | 2 |
| hurricane | 67% | 60% | 6 | 3 | 4 |
| landslide | 100% | 50% | 2 | 0 | 2 |
| other | n/a | 0% | 0 | 0 | 2 |
| tornado | 100% | 75% | 3 | 0 | 1 |
| tsunami | 100% | 50% | 2 | 0 | 2 |
| volcanic | 100% | 50% | 2 | 0 | 2 |
| wildfire | 67% | 86% | 6 | 3 | 1 |
| winter_storm | n/a | 0% | 0 | 0 | 1 |

## Per-class: Research type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| basic_science | 45% | 93% | 28 | 34 | 2 |
| education | 0% | 0% | 0 | 12 | 1 |
| hardening | 38% | 100% | 10 | 16 | 0 |
| modeling | 51% | 87% | 27 | 26 | 4 |
| recovery | 0% | 0% | 0 | 2 | 5 |
| sensing | 45% | 56% | 9 | 11 | 7 |
| social_behavioral | 31% | 100% | 9 | 20 | 0 |
