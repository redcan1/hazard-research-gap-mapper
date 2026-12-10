"""Blind labeling app for the dev and gold sets.

Run:  .venv/Scripts/streamlit run src/hazard_gap/app/label.py

Shows only the title and abstract (what the model sees). The model's answers are never shown,
so labels aren't anchored on them. Labels save to data/gold/<set>_labels.jsonl on each click.
"""

from __future__ import annotations

import streamlit as st

from hazard_gap.validation.sets import (
    GUIDE_VERSION,
    HAZARDS,
    RESEARCH_TYPES,
    SECTORS,
    STATE_CODES,
    HumanLabel,
    items_path,
    labels_path,
    load_labels,
    read_jsonl,
    save_label,
)

st.set_page_config(page_title="Hazard Gap Labeling", layout="wide")

set_name = st.sidebar.radio("Set", ["gold", "dev"], help="Gold = held-out accuracy set. Dev = prompt tuning.")
items = read_jsonl(items_path(set_name))
if not items:
    st.error("No items found. Run `python -m hazard_gap.validation.sets` first.")
    st.stop()

lpath = labels_path(set_name)
labels = load_labels(lpath)
ids = [it["id"] for it in items]

key = f"idx_{set_name}"
if key not in st.session_state:
    st.session_state[key] = next((i for i, x in enumerate(ids) if x not in labels), 0)

st.sidebar.progress(len(labels) / len(items), text=f"{len(labels)} / {len(items)} labeled")
st.sidebar.caption(f"Guide version {GUIDE_VERSION} — see docs/LABELING_GUIDE.md")
if st.sidebar.button("Next unlabeled"):
    st.session_state[key] = next((i for i, x in enumerate(ids) if x not in labels), st.session_state[key])
jump = st.sidebar.number_input("Go to item #", 1, len(items), st.session_state[key] + 1)
if jump - 1 != st.session_state[key] and st.sidebar.button("Go"):
    st.session_state[key] = int(jump) - 1

idx = st.session_state[key]
item = items[idx]
existing = labels.get(item["id"])
done_marker = "✅ labeled" if existing else "⬜ not labeled"

st.markdown(f"**Item {idx + 1} of {len(items)}** · award {item['id']} · {done_marker}")
st.subheader(item["title"])
left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown(item["abstractText"].replace("\r\n", "\n").replace("\n", "  \n"))

with right:
    d = existing or HumanLabel(id=item["id"], is_hazard_research=False)
    k = item["id"]  # widget keys are per item so fields reset when moving on
    with st.form(f"form_{set_name}_{k}"):
        is_hz = st.radio(
            "Is this hazard research?",
            ["Yes", "No"],
            index=0 if (existing and d.is_hazard_research) else (1 if existing else None),
            horizontal=True,
            key=f"hz_{k}",
        )
        primary = st.selectbox(
            "Primary hazard",
            ["(none)"] + HAZARDS,
            index=(HAZARDS.index(d.primary_hazard) + 1) if d.primary_hazard else 0,
            key=f"pri_{k}",
        )
        hazards = st.multiselect("All hazard types", HAZARDS, default=d.hazard_types, key=f"ht_{k}")
        sectors = st.multiselect(
            "Infrastructure sectors (explicit targets only)",
            SECTORS,
            default=d.infrastructure_sectors,
            key=f"sec_{k}",
        )
        rtypes = st.multiselect("Research types", RESEARCH_TYPES, default=d.research_types, key=f"rt_{k}")
        states = st.multiselect(
            "U.S. states the research is aimed at", STATE_CODES, default=d.us_state_codes, key=f"st_{k}"
        )
        places = st.text_input(
            "Place names (comma-separated, as written)", ", ".join(d.place_names), key=f"pl_{k}"
        )
        unsure = st.checkbox("Unsure", value=d.unsure, key=f"un_{k}")
        notes = st.text_area("Notes", d.notes, height=80, key=f"no_{k}")
        submitted = st.form_submit_button("Save and next", type="primary")

    if submitted:
        problems = []
        if is_hz is None:
            problems.append("Answer whether this is hazard research.")
        if is_hz == "Yes" and primary == "(none)":
            problems.append("Hazard research needs a primary hazard.")
        if is_hz == "No" and primary != "(none)":
            problems.append("Not hazard research, so primary hazard should be (none).")
        if primary != "(none)" and primary not in hazards:
            hazards = [primary] + hazards  # primary is always one of the hazard types
        if problems:
            for p in problems:
                st.warning(p)
        else:
            save_label(
                lpath,
                HumanLabel(
                    id=item["id"],
                    is_hazard_research=is_hz == "Yes",
                    primary_hazard=None if primary == "(none)" else primary,
                    hazard_types=hazards,
                    infrastructure_sectors=sectors,
                    research_types=rtypes,
                    us_state_codes=states,
                    place_names=[p.strip() for p in places.split(",") if p.strip()],
                    unsure=unsure,
                    notes=notes.strip(),
                ),
            )
            labels = load_labels(lpath)
            st.session_state[key] = next(
                (i for i, x in enumerate(ids) if x not in labels), min(idx + 1, len(items) - 1)
            )
            st.rerun()

    nav1, nav2 = st.columns(2)
    if nav1.button("← Previous", disabled=idx == 0):
        st.session_state[key] = idx - 1
        st.rerun()
    if nav2.button("Skip →", disabled=idx == len(items) - 1):
        st.session_state[key] = idx + 1
        st.rerun()
