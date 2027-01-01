# Extraction accuracy: gold set, qwen2.5:7b, prompt v4a1

> **Rechecked labels.** 7 label(s) were revisited after the labeler was told the hazard-research answer differed from the model labels: 1654781, 2001949, 2049636, 2203248, 2209835, 2519163, 2608307. Each label's notes give the earlier answer. Revisions made with that knowledge can only move labels toward the models, so these figures lean optimistic.

31 labeled awards (17 hazard research per human label; 1 marked unsure). 0 failed extractions, scored as empty predictions.

30 of the labels cover only the key fields (hazard research, hazards, states), so sectors and research types are scored on the rest only.

| Field | Metric | Value | 95% CI |
|---|---|---|---|
| Is hazard research | accuracy | 84% | 67%–93% |
| Is hazard research | precision / recall | 100% / 71% | |
| Primary hazard | accuracy (reference-positive items, n=17) | 65% | 41%–83% |
| Hazard types | micro P / R / F1 | 100% / 46% / 63% | |
| Hazard types | exact set match | 74% | 57%–86% |
| Sectors | micro P / R / F1 | n/a / 0% / 0% | |
| Sectors | exact set match | 0% | 0%–79% |
| Research types | micro P / R / F1 | 0% / 0% / 0% | |
| Research types | exact set match | 0% | 0%–79% |
| U.S. states | micro P / R / F1 | 48% / 65% / 55% | |
| U.S. states | exact set match | 77% | 60%–89% |
| Has a U.S. location | accuracy | 81% | 64%–91% |
| Sectors, reference-positive items (n=1) | micro P / R / F1 | n/a / 0% / 0% | |
| Research types, reference-positive items (n=1) | micro P / R / F1 | 0% / 0% / 0% | |
| U.S. states, reference-positive items (n=17) | micro P / R / F1 | 83% / 83% / 83% | |
| U.S. states, reference-positive items | exact set match | 88% | 66%–97% |
| Has a U.S. location, reference-positive items | accuracy | 94% | 73%–99% |

## Per-class: Sector

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| agriculture | n/a | 0% | 0 | 0 | 1 |
| healthcare | n/a | 0% | 0 | 0 | 1 |
| other | n/a | 0% | 0 | 0 | 1 |
| water | n/a | 0% | 0 | 0 | 1 |

## Per-class: Hazard type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| drought | 100% | 67% | 2 | 0 | 1 |
| earthquake | 100% | 75% | 3 | 0 | 1 |
| extreme_heat | 100% | 50% | 1 | 0 | 1 |
| flood | 100% | 29% | 2 | 0 | 5 |
| hurricane | 100% | 67% | 2 | 0 | 1 |
| landslide | n/a | 0% | 0 | 0 | 1 |
| other | n/a | 0% | 0 | 0 | 1 |
| volcanic | n/a | 0% | 0 | 0 | 1 |
| wildfire | 100% | 50% | 2 | 0 | 2 |

## Per-class: Research type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| basic_science | 0% | n/a | 0 | 1 | 0 |
| sensing | n/a | 0% | 0 | 0 | 1 |
