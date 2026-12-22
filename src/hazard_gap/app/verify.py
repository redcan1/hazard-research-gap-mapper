"""Blind human verification of the gold set: key fields only.

Run:  .venv/Scripts/streamlit run src/hazard_gap/app/verify.py

Shows one gold item at a time, title and abstract only, in a fixed random order
(``validation.sets.verify_order``). Neither the model's output nor the Claude reference labels
are ever shown, so the human label is independent of both. Only the fields the gap map uses are
asked: is it hazard research, which hazards, which U.S. states. Labels go to
data/gold/gold_labels.jsonl with ``fields="key"`` on every save.

Score afterwards:
  python -m hazard_gap.validation.score --preds data/processed/extractions_gold_qwen2.5_7b_v4.jsonl
  python -m hazard_gap.validation.score --compare-annotator claude-opus-5-5
"""

from __future__ import annotations

import streamlit as st

from hazard_gap.validation.sets import (
    GUIDE_VERSION,
    HAZARDS,
    STATE_CODES,
    VERIFY_TARGET,
    HumanLabel,
    items_path,
    labels_path,
    load_labels,
    read_jsonl,
    save_label,
    verify_order,
)

st.set_page_config(page_title="Gold set: human verification", layout="wide")

items = {it["id"]: it for it in read_jsonl(items_path("gold"))}
if not items:
    st.error("No gold items. Run `python -m hazard_gap.validation.sets` first.")
    st.stop()
order = verify_order(list(items))
lpath = labels_path("gold")
labels = load_labels(lpath)
queue = order[:VERIFY_TARGET]
done = [i for i in queue if i in labels]

if "pos" not in st.session_state:
    st.session_state.pos = next((n for n, i in enumerate(queue) if i not in labels), 0)

with st.sidebar:
    st.progress(len(done) / len(queue), text=f"{len(done)} / {len(queue)} labeled")
    st.caption(
        "Items come in a fixed random order, so stopping early still leaves a random sample. "
        "Please label them in order and don't skip ones that are hard; tick Unsure instead."
    )
    st.markdown(
        f"""**Rules (guide {GUIDE_VERSION}, `docs/LABELING_GUIDE.md`)**

- Use only the title and abstract. Don't look the award up.
- **Hazard research = yes** if studying, predicting, mitigating or responding to a natural
  hazard is a *main* topic. Social science, planning and engineering about hazards count.
- **No** if the hazard is only background or motivation, if it's climate change in general,
  or basic geoscience that only cites hazards as context.
- **Yes** for a hazard's ecological impacts when that's the main question.
- **Hazards**: every hazard the work substantially addresses. Hurricane includes storm surge;
  tsunami is separate from earthquake; `other` for e.g. hail.
- **States**: where the work is aimed or done, not the university. A named region gets the
  states it clearly covers (Pacific Northwest → WA, OR). National or unspecified → none.
  Foreign places go in place names only.
"""
    )
    if st.button("Next unlabeled"):
        st.session_state.pos = next(
            (n for n, i in enumerate(queue) if i not in labels), st.session_state.pos
        )
        st.rerun()

pos = st.session_state.pos
aid = queue[pos]
item = items[aid]
existing = labels.get(aid)
st.markdown(
    f"**Item {pos + 1} of {len(queue)}** · award {aid} · "
    + ("✅ labeled" if existing else "⬜ not labeled")
)
st.subheader(item["title"])
left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown(item["abstractText"].replace("\r\n", "\n").replace("\n", "  \n"))

with right:
    d = existing or HumanLabel(id=aid, is_hazard_research=False)
    with st.form(f"verify_{aid}"):
        is_hz = st.radio(
            "Is this hazard research?",
            ["Yes", "No"],
            index=(0 if d.is_hazard_research else 1) if existing else None,
            horizontal=True,
        )
        primary = st.selectbox(
            "Primary hazard (if yes)",
            ["(none)", *HAZARDS],
            index=HAZARDS.index(d.primary_hazard) + 1 if d.primary_hazard else 0,
        )
        hazards = st.multiselect("Other hazards it substantially addresses", HAZARDS,
                                 default=[h for h in d.hazard_types if h != d.primary_hazard])  # fmt: skip
        states = st.multiselect("U.S. states the work is aimed at", STATE_CODES,
                                default=d.us_state_codes)  # fmt: skip
        places = st.text_input("Place names as written (optional)", ", ".join(d.place_names))
        unsure = st.checkbox("Unsure", value=d.unsure)
        notes = st.text_input("Notes (optional)", d.notes)
        submitted = st.form_submit_button("Save and next", type="primary")

    if submitted:
        problems = []
        if is_hz is None:
            problems.append("Answer whether this is hazard research.")
        elif is_hz == "Yes" and primary == "(none)":
            problems.append("Hazard research needs a primary hazard.")
        elif is_hz == "No" and (primary != "(none)" or hazards):
            problems.append("Not hazard research, so leave the hazards empty.")
        for p in problems:
            st.warning(p)
        if not problems:
            prim = None if primary == "(none)" else primary
            save_label(
                lpath,
                HumanLabel(
                    id=aid,
                    is_hazard_research=is_hz == "Yes",
                    primary_hazard=prim,
                    hazard_types=([prim] if prim else []) + [h for h in hazards if h != prim],
                    us_state_codes=states,
                    place_names=[x.strip() for x in places.split(",") if x.strip()],
                    unsure=unsure,
                    notes=notes.strip(),
                    fields="key",
                ),
            )
            labels = load_labels(lpath)
            st.session_state.pos = next(
                (n for n, i in enumerate(queue) if i not in labels), min(pos + 1, len(queue) - 1)
            )
            st.rerun()

    c1, c2 = st.columns(2)
    if c1.button("← Previous", disabled=pos == 0):
        st.session_state.pos = pos - 1
        st.rerun()
    if c2.button("Next →", disabled=pos == len(queue) - 1):
        st.session_state.pos = pos + 1
        st.rerun()

if len(done) == len(queue):
    st.success(
        f"All {len(queue)} items labeled. Tell Claude you're done, or score them with "
        "`python -m hazard_gap.validation.score --preds "
        "data/processed/extractions_gold_qwen2.5_7b_v4.jsonl`."
    )
