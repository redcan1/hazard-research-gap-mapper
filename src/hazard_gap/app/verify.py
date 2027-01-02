"""Blind human verification of the gold or test set: key fields only.

Run:  .venv/Scripts/streamlit run src/hazard_gap/app/verify.py
      gold set (default): http://localhost:8501/            first VERIFY_TARGET (30) items
      test set:           http://localhost:8501/?set=test   all 100 locked test items

Shows one item at a time, title and abstract only, in a fixed random order
(``validation.sets.verify_order``). Neither the model's output nor the Claude reference labels
are ever shown, so the human label is independent of both. Only the fields the gap map uses are
asked: is it hazard research, which hazards, which U.S. states. Labels go to
data/gold/<set>_labels.jsonl with ``fields="key"`` on every save.

The test set (``data/gold/test_items.jsonl``) is the held-out check of the frozen pipeline: only
a human labels it, and nobody looks at its items, model output or labels while prompts, filters
or rules are still changing (see CLAUDE.md).

Recheck mode: open http://localhost:8502/?recheck=ID1,ID2,... to revisit only those items
(prefilled with the earlier label). Saving appends a "[Rechecked ...]" note with the earlier
answer, so changes made after learning of a disagreement stay auditable.

Score afterwards:
  python -m hazard_gap.validation.score --preds data/processed/extractions_gold_qwen2.5_7b_v4.jsonl
  python -m hazard_gap.validation.score --compare-annotator claude-opus-5-5
  python -m hazard_gap.validation.score --set test --preds data/processed/extractions_qwen2.5_7b_v4.jsonl
"""

from __future__ import annotations

from datetime import date

import streamlit as st

from hazard_gap.extract.schema import US_STATES
from hazard_gap.validation.score import RECHECK_TAG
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

SETS = {"gold": "Gold set", "test": "Test set"}
SET = st.query_params.get("set", "gold")
if SET not in SETS:
    st.error(f"Unknown set {SET!r}; use ?set=gold or ?set=test.")
    st.stop()
st.set_page_config(page_title=f"{SETS[SET]}: human verification", layout="wide")

items = {it["id"]: it for it in read_jsonl(items_path(SET))}
if not items:
    flag = " --test" if SET == "test" else ""
    st.error(f"No {SET} items. Run `python -m hazard_gap.validation.sets{flag}` first.")
    st.stop()
order = verify_order(list(items))
target = VERIFY_TARGET if SET == "gold" else len(order)
lpath = labels_path(SET)
labels = load_labels(lpath)
recheck = [i for i in st.query_params.get("recheck", "").split(",") if i in labels]
if recheck:
    queue = [i for i in order if i in set(recheck)]
    done = [i for i in queue if RECHECK_TAG in labels[i].notes]
else:
    queue = order[:target]
    done = [i for i in queue if i in labels]

_NAMES = {
    code: name.title().replace(" Of ", " of ").replace("Us ", "U.S. ")
    for name, code in US_STATES.items()
}


def state_label(code: str) -> str:
    """Show the name next to the code; bare codes led to slips (AR for AZ, MI for MS)."""
    return f"{code} — {_NAMES[code]}" if code in _NAMES else code


def is_done(i: str) -> bool:
    return i in done if not recheck else RECHECK_TAG in labels[i].notes


def first_open(default: int) -> int:
    return next((n for n, i in enumerate(queue) if not is_done(i)), default)


def old_answer(lab: HumanLabel) -> str:
    if not lab.is_hazard_research:
        return "no"
    return f"yes, {', '.join(lab.hazard_types)}"


if st.session_state.get("mode") != (SET, bool(recheck)):
    st.session_state.mode = (SET, bool(recheck))
    st.session_state.pos = first_open(0)

with st.sidebar:
    noun = "rechecked" if recheck else "labeled"
    st.markdown(f"**{SETS[SET]}**")
    st.progress(len(done) / len(queue), text=f"{len(done)} / {len(queue)} {noun}")
    if recheck:
        st.info(
            "**Recheck mode.** On these items your hazard-research answer differed from the "
            "model labels. Reread each abstract against the rules below and keep or change "
            "your answer; both are fine. Your earlier answer is recorded in the notes."
        )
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
    if st.button("Next unrechecked" if recheck else "Next unlabeled"):
        st.session_state.pos = first_open(st.session_state.pos)
        st.rerun()


def recheck_note(notes: str, prev: HumanLabel | None) -> str:
    if not recheck or prev is None or RECHECK_TAG in notes:
        return notes
    tag = (f"{RECHECK_TAG} {date.today().isoformat()} after being told the hazard-research "
           f"answer differed from the model labels; before: {old_answer(prev)}]")  # fmt: skip
    return f"{notes} {tag}".strip()


pos = min(st.session_state.pos, len(queue) - 1)
aid = queue[pos]
item = items[aid]
existing = labels.get(aid)
st.markdown(
    f"**Item {pos + 1} of {len(queue)}** · award {aid} · "
    + (("✅ " + noun) if is_done(aid) else ("⬜ not " + noun))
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
                                default=d.us_state_codes, format_func=state_label)  # fmt: skip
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
                    notes=recheck_note(notes.strip(), existing),
                    fields="key",
                ),
            )
            labels = load_labels(lpath)
            if recheck:
                done = [i for i in queue if RECHECK_TAG in labels[i].notes]
            else:
                done = [i for i in queue if i in labels]
            st.session_state.pos = first_open(min(pos + 1, len(queue) - 1))
            st.rerun()

    c1, c2 = st.columns(2)
    if c1.button("← Previous", disabled=pos == 0):
        st.session_state.pos = pos - 1
        st.rerun()
    if c2.button("Next →", disabled=pos == len(queue) - 1):
        st.session_state.pos = pos + 1
        st.rerun()

if recheck and len(done) == len(queue):
    st.success(f"All {len(queue)} items rechecked. Tell Claude you're done.")
elif not recheck and len(done) == len(queue):
    preds = ("extractions_gold_qwen2.5_7b_v4.jsonl" if SET == "gold"
             else "extractions_qwen2.5_7b_v4.jsonl")  # fmt: skip
    st.success(
        f"All {len(queue)} items labeled. Tell Claude you're done, or score them with "
        f"`python -m hazard_gap.validation.score --set {SET} --preds data/processed/{preds}`."
    )
