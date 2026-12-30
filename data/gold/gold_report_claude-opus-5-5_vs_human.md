# claude-opus-5-5 reference labels vs human labels: gold set

> **How far the claude-opus-5-5 reference labels match a human.** The human labeled blind (no model output, no claude-opus-5-5 labels shown). Here claude-opus-5-5's labels are scored as predictions against the human labels, so these figures say how much to trust the agreement reports that use claude-opus-5-5's labels on the items no human labeled.
>
> Left out: 1644500, because claude-opus-5-5 saw the human label for it before labeling.

> **Rechecked labels.** 7 label(s) were revisited after the labeler was told the hazard-research answer differed from the model labels: 1654781, 2001949, 2049636, 2203248, 2209835, 2519163, 2608307. Each label's notes give the earlier answer. Revisions made with that knowledge can only move labels toward the models, so these figures lean optimistic.

30 labeled awards (16 hazard research per human label; 1 marked unsure). 0 failed extractions, scored as empty predictions.

30 of the labels cover only the key fields (hazard research, hazards, states), so sectors and research types are scored on the rest only.

| Field | Metric | Value | 95% CI |
|---|---|---|---|
| Is hazard research | accuracy | 87% | 70%–95% |
| Is hazard research | precision / recall | 93% / 81% | |
| Primary hazard | accuracy (reference-positive items, n=16) | 69% | 44%–86% |
| Hazard types | micro P / R / F1 | 89% / 64% / 74% | |
| Hazard types | exact set match | 73% | 56%–86% |
| U.S. states | micro P / R / F1 | 78% / 37% / 50% | |
| U.S. states | exact set match | 70% | 52%–83% |
| Has a U.S. location | accuracy | 73% | 56%–86% |
| U.S. states, reference-positive items (n=16) | micro P / R / F1 | 78% / 64% / 70% | |
| U.S. states, reference-positive items | exact set match | 75% | 51%–90% |
| Has a U.S. location, reference-positive items | accuracy | 81% | 57%–93% |

## Per-class: Hazard type

| Class | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| drought | 100% | 67% | 2 | 0 | 1 |
| earthquake | 100% | 75% | 3 | 0 | 1 |
| extreme_heat | 100% | 50% | 1 | 0 | 1 |
| flood | 100% | 71% | 5 | 0 | 2 |
| hurricane | 100% | 100% | 3 | 0 | 0 |
| landslide | 0% | 0% | 0 | 1 | 1 |
| other | n/a | 0% | 0 | 0 | 1 |
| volcanic | 0% | 0% | 0 | 1 | 1 |
| wildfire | 100% | 67% | 2 | 0 | 1 |
