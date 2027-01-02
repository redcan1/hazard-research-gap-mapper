"""Explorer app: the research-gap map, the awards behind it, and cited question answering.

Run:  .venv/Scripts/streamlit run src/hazard_gap/app/explore.py

Reads the outputs of `python -m hazard_gap.finish` (gap CSV, award IDs, extractions, report)
and the RAG index from `python -m hazard_gap.rag.store`. Nothing is recomputed here. The Ask
tab needs Ollama running locally; without it, it can still list retrieved sources.
"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import requests
import streamlit as st

from hazard_gap.app import data as D

st.set_page_config(page_title="Hazard Research Gap Mapper", layout="wide")

HAZARD_LABELS = {
    "all": "All hazards",
    "extreme_heat": "Extreme heat",
    "winter_storm": "Winter storm",
}


SOURCE_NAMES = {"nsf": "NSF", "sbir": "SBIR", "usaspending": "NOAA/USGS"}


def hazard_label(h: str) -> str:
    return HAZARD_LABELS.get(h, h.replace("_", " ").capitalize())


# --- data (cached) --------------------------------------------------------------------------
RUN_TAGS = D.available_runs() or [D.DEFAULT_TAG]
_q = st.query_params.get("run")
RUN = _q if _q in RUN_TAGS else RUN_TAGS[0]
if len(RUN_TAGS) > 1:
    RUN = st.sidebar.radio(
        "State assignments",
        RUN_TAGS,
        index=RUN_TAGS.index(RUN),
        format_func=lambda t: D.RUNS[t][0],
        help="Which reading of each abstract's location the map and lists use.",
    )
    st.sidebar.caption(D.RUNS[RUN][1])
    st.query_params["run"] = RUN
ART = D.Artifacts(RUN)


@st.cache_data(show_spinner=False)
def gap_table(tag: str = RUN) -> pd.DataFrame:
    return D.load_gap_table(D.Artifacts(tag).gap_csv)


@st.cache_data(show_spinner=False)
def moran(tag: str = RUN) -> dict:
    rep = D.Artifacts(tag).report
    return D.moran_by_hazard(rep.read_text(encoding="utf-8")) if rep.exists() else {}


@st.cache_resource(show_spinner="Loading awards ...")
def award_index() -> dict:
    return D.load_award_index(ART.awards)


@st.cache_resource(show_spinner="Loading extractions ...")
def corpus(tag: str = RUN) -> tuple[dict, dict, dict]:
    art = D.Artifacts(tag)
    ids = json.loads(art.award_ids.read_text(encoding="utf-8"))
    return ids, D.load_extractions(art.extractions), award_index()


@st.cache_data(show_spinner=False)
def geojson(hazard: str, tag: str = RUN) -> dict:
    from hazard_gap.analysis.run import load_states_gdf

    return D.states_geojson(load_states_gdf(), gap_table(tag), hazard)


@st.cache_resource(show_spinner="Loading the search index (first question only) ...")
def searcher():
    from hazard_gap.agent.search import BM25Index
    from hazard_gap.rag.store import (
        HybridSearch,
        MiniLMEmbedder,
        collection_sources,
        corpus_awards,
        open_collection,
    )

    col = open_collection()
    bm25 = BM25Index(corpus_awards(collection_sources(col), min_year=2015))
    return HybridSearch(col, MiniLMEmbedder(), bm25), collection_sources(col)


def ollama_up() -> bool:
    from hazard_gap.rag.answer import OllamaChat

    try:
        return requests.get(f"{OllamaChat().host}/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


def ask(question, search, use_llm, k, hazard, states, hazard_only, source):
    from hazard_gap.agent.audit import ToolCallLog
    from hazard_gap.rag.answer import OllamaChat, answer_question

    return answer_question(
        question,
        search,
        OllamaChat() if use_llm else None,
        k=k,
        hazard=None if hazard == "(none)" else hazard,
        states=states,
        hazard_research_only=hazard_only,
        source=source,
        audit=ToolCallLog(),
    )


def show_answer(ans) -> None:
    if ans.answer:
        st.markdown(ans.answer)
    for w in ans.warnings:
        st.warning(w)
    st.markdown("**Retrieved sources** (✓ = cited in the answer)")
    rows = [
        {
            "cited": "✓" if s.cited else "",
            "award": s.award_id,
            "link": s.url or D.award_url(s.award_id),
            "source": SOURCE_NAMES.get(s.source, s.source),
            "agency": s.agency,
            "start": s.start_year,
            "title": s.title,
            "found by": ", ".join(f"{r} #{n}" for r, n in s.ranks.items()),
        }
        for s in ans.sources
    ]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            "link": st.column_config.LinkColumn("NSF page", display_text="open"),
            "start": st.column_config.NumberColumn(format="%d"),
        },
    )
    model = f"{ans.model}, prompt {ans.prompt_version}" if ans.model else "retrieval only"
    st.caption(f"{model}; {ans.retriever}; {ans.embedder}; {ans.seconds:.1f} s. "
               "Logged to data/processed/agent_tool_calls.jsonl.")  # fmt: skip


# --- page -----------------------------------------------------------------------------------
missing = ART.missing()
if missing:
    st.error(
        "Pipeline outputs not found: "
        + ", ".join(p.name for p in missing)
        + ". Run `python -m hazard_gap.finish` first (see docs/METHODS.md §8)."
    )
    st.stop()

st.title("Hazard Research Gap Mapper")
st.caption(
    "Where NSF-funded natural-hazard research (awards starting 2015+) is aimed, compared with "
    "FEMA National Risk Index expected annual loss, by state."
)
st.warning(
    "**Not human-validated.** Hazard and location tags come from a local LLM (qwen2.5:7b, "
    "prompt v4) and were checked only against reference labels written by another LLM. "
    "Treat the map as a lead to investigate, not a measurement. See the About tab.",
    icon="⚠️",
)

tab_map, tab_ask, tab_about = st.tabs(["Map", "Ask the awards", "About and caveats"])

# --- Map tab --------------------------------------------------------------------------------
with tab_map:
    table = gap_table(RUN)
    hazards = D.hazards_in(table)
    if len(RUN_TAGS) > 1:
        others = [t for t in RUN_TAGS if t != RUN]
        st.caption(
            f"Showing **{D.RUNS[RUN][0].lower()}** state assignments. Flagged for all "
            f"hazards: {', '.join(D.flagged_states(table)) or 'none'}"
            + "".join(
                f" ({D.RUNS[t][0].lower()}: {', '.join(D.flagged_states(gap_table(t))) or 'none'})"
                for t in others
            )
            + ". Switch in the sidebar."
        )
    c1, c2 = st.columns([1, 1])
    hazard = c1.selectbox("Hazard", hazards, format_func=hazard_label)
    color_by = c2.radio("Color by", ["Gap score", "Spatial cluster (LISA)"], horizontal=True)
    sub = table[table["hazard"] == hazard].copy()
    mi = moran(RUN).get(hazard)

    gj = geojson(hazard, RUN)
    data = alt.InlineData(values=gj, format=alt.DataFormat(property="features", type="json"))
    pick = alt.selection_point(name="state", fields=["properties.code"], on="click")
    if color_by == "Gap score":
        lim = max(1.0, float(sub["gap"].abs().max()))
        color = alt.Color(
            "properties.gap:Q",
            title="Gap score",
            scale=alt.Scale(scheme="redblue", domain=[-lim, lim]),
            legend=alt.Legend(orient="bottom", gradientLength=320),
        )
    else:
        color = alt.Color(
            "properties.lisa:N",
            title="LISA cluster",
            scale=alt.Scale(
                domain=["LL", "HH", "LH", "HL", "ns", "n/a (AK, HI)"],
                range=["#b2182b", "#2166ac", "#f4a582", "#92c5de", "#e6e6e6", "#f7f7f7"],
            ),
            legend=alt.Legend(orient="bottom"),
        )
    chart = (
        alt.Chart(data)
        .mark_geoshape(stroke="white", strokeWidth=0.6)
        .encode(
            color=color,
            opacity=alt.condition(pick, alt.value(1.0), alt.value(0.55)),
            tooltip=[
                alt.Tooltip("properties.NAME:N", title="State"),
                alt.Tooltip("properties.observed:Q", title="Projects"),
                alt.Tooltip("properties.expected:Q", title="Expected from loss share"),
                alt.Tooltip("properties.gap:Q", title="Gap score"),
                alt.Tooltip("properties.eal_pct:Q", title="Share of U.S. loss (%)"),
                alt.Tooltip("properties.lisa:N", title="LISA cluster"),
                alt.Tooltip("properties.flag:N", title="Flag"),
            ],
        )
        .add_params(pick)
        .project("albersUsa")
        .properties(height=460)
    )
    left, right = st.columns([3, 2])
    with left:
        event = st.altair_chart(chart, width="stretch", on_select="rerun", key="map")
        caption = (
            "Gap score = ln((projects + 1) / (expected + 1)); red = fewer projects than the "
            "state's share of expected annual loss implies. Click a state for its awards."
        )
        if mi:
            caption += (
                f" Moran's I = {mi['moran_i']:.3f} (permutation p = {mi['p']:.3f}, "
                f"contiguous 48 + DC)."
            )
        elif hazard != "all":
            caption += " Too few located projects for spatial statistics."
        st.caption(caption)

    clicked = None
    sel = (event or {}).get("selection", {}).get("state") if isinstance(event, dict) else None
    if sel is None and event is not None and hasattr(event, "selection"):
        sel = event.selection.get("state")
    if sel:
        # Vega escapes the dot in a nested field name: the key arrives as "properties\\.code".
        first = {k.replace("\\", ""): v for k, v in sel[0].items()}
        clicked = first.get("properties.code")

    with right:
        st.markdown("**States ranked by gap score**")
        ranked = sub.sort_values("gap")[
            ["state", "observed", "expected", "gap", "eal_share", "flag_gap", "lisa_cluster"]
        ].rename(columns={"state": "State", "observed": "Projects", "expected": "Expected",
                          "gap": "Gap", "eal_share": "Loss share", "flag_gap": "Flagged",
                          "lisa_cluster": "LISA"})  # fmt: skip
        st.dataframe(
            ranked,
            hide_index=True,
            height=460,
            column_config={
                "Expected": st.column_config.NumberColumn(format="%.1f"),
                "Gap": st.column_config.NumberColumn(format="%.2f"),
                "Loss share": st.column_config.NumberColumn(format="percent"),
            },
        )

    st.divider()
    codes = sub.sort_values("state")["code"].tolist()
    names = dict(zip(sub["code"], sub["state"], strict=True))
    # A new map click moves the picker; otherwise the picker keeps its own value (so a stale
    # map selection doesn't override a later choice in the picker).
    if clicked in codes and clicked != st.session_state.get("last_click"):
        st.session_state["state_box"] = clicked
    st.session_state["last_click"] = clicked
    st.session_state.setdefault("state_box", "IL")
    state = st.selectbox("State", codes, format_func=lambda c: names[c], key="state_box")
    row = sub[sub["code"] == state].iloc[0]

    st.subheader(f"{names[state]}: {hazard_label(hazard).lower()}")
    m = st.columns(5)
    m[0].metric("Projects counted", int(row["observed"]))
    m[1].metric("Expected from loss share", f"{row['expected']:.1f}")
    m[2].metric("Gap score", f"{row['gap']:+.2f}")
    m[3].metric("Share of U.S. loss", f"{row['eal_share']:.1%}")
    m[4].metric("Flagged gap", "yes" if row["flag_gap"] else "no")
    if row["lisa_cluster"]:
        st.caption(f"LISA: {D.LISA_LABELS.get(row['lisa_cluster'], row['lisa_cluster'])}.")

    ids, extractions, awards = corpus(RUN)
    projects = D.state_projects(state, hazard, ids, extractions, awards)
    if projects.empty:
        st.info("No located projects for this state and hazard.")
    else:
        st.caption(
            "Projects the model located in this state (one row per project; collaborative "
            "awards with the same abstract are grouped). 'Places' is what the model read as "
            "the study location. Check the abstract before relying on a tag."
        )
        show = projects.assign(
            other_ids=projects["award_ids"].map(lambda ids_: ", ".join(ids_[1:]))
        )[["url", "title", "start_year", "primary_hazard", "hazards", "places", "other_ids"]]
        st.dataframe(
            show,
            hide_index=True,
            column_config={
                "url": st.column_config.LinkColumn(
                    "Award", display_text=r"AWD_ID=(\d+)", width="small"
                ),
                "title": st.column_config.TextColumn("Title", width="large"),
                "start_year": st.column_config.NumberColumn("Start", format="%d"),
                "primary_hazard": "Primary hazard",
                "hazards": "Hazards",
                "places": "Places (model)",
                "other_ids": "Collaborative award IDs",
            },
        )
        pick_id = st.selectbox(
            "Read an abstract",
            projects["award_id"].tolist(),
            format_func=lambda a: f"{a}: {awards.get(a, {}).get('title', '')[:90]}",
        )
        a = awards.get(pick_id, {})
        ex = extractions.get(pick_id, {})
        st.markdown(f"**{a.get('title', '')}** ([{pick_id}]({D.award_url(pick_id)}))")
        st.write(D.abstract_of(a))
        if ex.get("hazard_evidence"):
            st.caption(f"Model's hazard evidence: {ex['hazard_evidence']}")

# --- Ask tab --------------------------------------------------------------------------------
with tab_ask:
    st.markdown(
        "Ask a question about the awards. The answer comes from a local LLM that may cite "
        "only the retrieved awards, and every cited ID is checked against them. Read the "
        "cited abstracts before relying on an answer: whether they support each sentence is "
        "not checked, apart from places named in the question."
    )
    up = ollama_up()
    if not up:
        st.info("Ollama is not reachable, so only retrieval is available (sources, no answer).")
    q = st.text_input(
        "Question",
        placeholder="What research covers wildfire threats to the power grid in the Southwest?",
    )
    f1, f2, f3, f4 = st.columns(4)
    hz = f1.selectbox("Hazard filter", ["(none)", *D.hazards_in(gap_table(RUN))[1:]],
                      format_func=lambda h: h if h == "(none)" else hazard_label(h))  # fmt: skip
    st_codes = f2.multiselect("State filter", sorted(gap_table(RUN)["code"].unique()))
    src = f3.selectbox("Source", ["(all)", "nsf", "sbir", "usaspending"],
                       format_func=lambda x: SOURCE_NAMES.get(x, x))  # fmt: skip
    k = f4.slider("Sources", 3, 10, 6)
    hz_only = st.checkbox("Only projects the model flagged as hazard research")
    st.caption(
        "Filters use the model's unvalidated tags, so they can drop relevant awards it "
        "mis-tagged. No filter is the safer default."
    )
    if st.button("Ask", type="primary", disabled=not q.strip()):
        search, sources = searcher()
        source = None if src == "(all)" else src
        if source and source not in sources:
            st.error(f"The index holds no {SOURCE_NAMES[source]} awards.")
        else:
            with st.spinner("Retrieving" + (" and answering (about 20 s) ..." if up else " ...")):
                ans = ask(q.strip(), search, up, k, hz, st_codes, hz_only, source)
            show_answer(ans)

# --- About tab ------------------------------------------------------------------------------
with tab_about:
    st.markdown(
        """
**What the map shows.** For each state, the number of distinct NSF hazard-research projects
(awards starting 2015 or later; collaborative awards with the same abstract count once) that
the model located there, compared with the number expected from the state's share of FEMA
National Risk Index expected annual loss (EAL) over the 11 searched hazards. A state is
*flagged* when its EAL is in the top third of states, it is expected to have at least 3
projects, and it has fewer than half of them. LISA clusters show where under- or
over-researched states sit next to each other (contiguous 48 + DC; 999 permutations).

**How far to trust it.**
- Labels are from `qwen2.5:7b` (prompt v4), checked only against reference labels written by
  another LLM on 100 held-out awards. Agreement (not accuracy): is hazard research 84%,
  U.S. states on hazard items precision 84% / recall 60%.
- 55% of hazard-research projects name no place and are not counted in any state.
- Project counts are not funding or effort, and NSF (plus a slice of SBIR in the Ask tab) is
  not all hazard research: NOAA, USGS, FEMA, DOE, DoD research programs and private work are
  missing.
- Location is where the abstract says the work is aimed, as read by the model, not the
  PI's institution.
- The flagged states (IL, MO, NJ, OH, PA, TN for all hazards) hold under every robustness
  check that was run; see the write-up. The location-agent view (sidebar) is one of those
  checks: it re-derives each project's states with tools and evidence checks, and adds MI.

**Read more** (in the repository): `docs/RESULTS.md` for findings and robustness,
`docs/METHODS.md` for the method, `docs/results/` for the generated reports, and
`docs/DATA_SOURCES.md` for sources and access dates.
"""
    )
    st.caption(f"Data: {ART.gap_csv.name}, {ART.extractions.name}.")
