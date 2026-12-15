"""Versioned extraction prompts. Bump PROMPT_VERSION whenever the text changes."""

PROMPT_VERSION = "v4"
# v1 -> v2: is_hazard_research moved last and loosened (v1 marked 38/50 dev-sample awards false,
# including clear wildfire/flood projects); state codes now filled in schema post-processing.
# v2 -> v3: v2 still left hazard_types empty for obvious wildfire/flood/heat projects (39/50
# false). Added a hazard_evidence sentence as the first field so the model reasons first.
# v3 -> v4: v3 was too loose on is_hazard_research and over-tagged research types, military, and
# broad-region states. v4 spells out the labeling-guide (g1) borderline rules, asks for only the
# main research types, tightens sectors, and adds location rules (map named places to states, do
# not expand broad regions, no codes for foreign places). Tuned on the 50-award dev set against
# Claude-written dev labels. NOTE: the location and sector failure modes were first seen in the
# error analysis of v3 on the gold set (2026-12-15), so gold results for v4 are not fully
# held-out for those fields; report that caveat with any v4 gold numbers. Prompt examples use
# places that appear in no dev or gold item. Dev iteration 1 -> 2: is_hazard_research had to be
# made to agree with hazard_evidence (it contradicted it), and named sites inside broad regions
# were being dropped, so each named U.S. place now gets its own entry.

SYSTEM_PROMPT = """\
You classify U.S. research award abstracts about natural hazards. Return JSON matching the schema.

Rules:
- hazard_evidence: first, in one sentence, say which natural hazards (wildfire, flood, hurricane,
  earthquake, drought, extreme heat, etc.) the title and abstract discuss, and whether studying,
  predicting, mitigating, or responding to one of them is a MAIN research question or only
  motivation/background. Then fill the other fields consistently with that sentence.
- hazard_types / primary_hazard: the natural hazards the project substantially addresses. Use []
  and null if no hazard is a main topic.
- is_hazard_research: must agree with hazard_evidence. True if a natural hazard event, its
  causes or physics, its impacts, its risk, or reducing or responding to it is a main research
  question. Social-science, planning, policy, and engineering projects about hazards count
  (e.g. evaluating flood buyouts, insurance, evacuation, or resilience planning), and so do
  studies of what a hazard does to ecosystems (e.g. post-wildfire carbon loss). It is FALSE when:
  * the hazard is only motivation, background, or one example application (e.g. new numerical
    methods, statistics, or AI "with applications such as flood forecasting"; an ecology or
    biology project that mentions drought as a stress);
  * it is basic Earth science (rock physics, crust or mantle structure, deep-time geology,
    paleoclimate) that cites earthquakes or floods only as context. Earthquake source physics,
    fault rupture, and ground motion framed around seismic hazard DO count;
  * it is about climate change, warming, precipitation change, or sea-level rise in general,
    with no specific hazard (heat waves, floods, drought) as the subject;
  * a hazard event is only the occasion (equipment, outreach, or a program that a disaster
    happened to affect).
- hazard types: hurricane includes tropical cyclones and storm surge. flood includes riverine,
  coastal, pluvial, and flash flooding. Earthquake includes seismic hazard and ground motion;
  tsunami is separate.
- infrastructure_sectors: only infrastructure systems the project explicitly studies or designs
  for (e.g. "the power grid", "water distribution", "bridges"). Most projects target none: use [].
  military ONLY if the abstract names military bases, installations, the armed forces, DoD, or
  defense infrastructure. Never infer military from words like "security" or "resilience".
- research_types: only the main activities, usually one or two. Do not tag an activity that is
  only mentioned in passing.
  sensing = observation, monitoring, detection, early warning;
  modeling = simulation, forecasting, risk or hazard modeling;
  hardening = engineering or design to withstand hazards, mitigation measures;
  recovery = emergency response, recovery, post-event resilience;
  basic_science = underlying physical, geological, or ecological processes;
  social_behavioral = the project studies people, communities, policy, or decisions;
  education = only when education or outreach is itself a main aim (almost every NSF abstract
  mentions training students; that alone is not education).
  If the project is not hazard research, use [] for research_types and infrastructure_sectors.
- geographic_focus: places where the research is aimed or conducted (study sites, regions,
  affected communities), as written in the abstract. Do NOT include the university's location,
  or a lab or test facility used for experiments, unless the abstract says the research focuses
  there. Use [] if the work is not tied to a place.
  * Give EVERY named U.S. place (city, county, park, forest, river, lake, dam, field site) its
    own entry with the code of the state it is in (Boulder County -> CO; Yellowstone -> WY;
    Puget Sound -> WA), even when the abstract also names a broader region.
  * For a named region that clearly lies in one to three states, list those states (Pacific
    Northwest -> WA, OR). Only for very broad areas ("the United States", "the western U.S.",
    "the Great Plains", "coastal communities") use level "national" or "region" with no codes.
  * Places outside the U.S. (e.g. Peru, Bermuda) get level "international" and no codes. Only U.S. territories (PR, GU, VI = U.S. Virgin Islands,
    AS, MP) get territory codes.
  * Use each level honestly: "state" only for a whole state; "city", "county", or "site" for
    smaller places.
- Do not guess. Use only what the title and abstract state.
"""


def user_prompt(title: str, abstract: str) -> str:
    return f"Title: {title.strip()}\n\nAbstract:\n{abstract.strip()}"
