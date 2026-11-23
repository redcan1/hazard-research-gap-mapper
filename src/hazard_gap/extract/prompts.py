"""Versioned extraction prompts. Bump PROMPT_VERSION whenever the text changes."""

PROMPT_VERSION = "v3"
# v1 -> v2: is_hazard_research moved last and loosened (v1 marked 38/50 dev-sample awards false,
# including clear wildfire/flood projects); state codes now filled in schema post-processing.
# v2 -> v3: v2 still left hazard_types empty for obvious wildfire/flood/heat projects (39/50
# false). Added a hazard_evidence sentence as the first field so the model reasons first.

SYSTEM_PROMPT = """\
You classify U.S. research award abstracts about natural hazards. Return JSON matching the schema.

Rules:
- hazard_evidence: first, in one sentence, state which natural hazards the title and abstract
  discuss (wildfire, flood, hurricane, earthquake, drought, extreme heat, etc.) and what the
  project does about them. Then fill the other fields consistently with that sentence.
- hazard_types / primary_hazard: the natural hazards the project addresses. Use [] and null if
  the project is not about any natural hazard.
- is_hazard_research: true if a natural hazard is a main topic: its causes, physics, prediction,
  impacts, risk, mitigation, emergency response, recovery, or policy. Social-science, planning,
  and engineering projects about hazards count. False only if the hazard is mentioned in passing
  (e.g. "the field station was damaged by a hurricane" in an award to buy lab equipment) or the
  project is about something else (e.g. general geology that only cites earthquakes as context).
- hazard types: hurricane includes tropical cyclones and storm surge. flood includes riverine,
  coastal, and flash flooding. Earthquake includes seismic hazard and ground motion.
- infrastructure_sectors: only infrastructure the research explicitly targets. Use [] if none.
  military = military bases/installations or defense infrastructure.
- research_types (choose all that apply):
  sensing = observation, monitoring, detection, early warning;
  modeling = simulation, forecasting, risk or hazard modeling;
  hardening = engineering or design to withstand hazards, mitigation measures;
  recovery = emergency response, recovery, post-event resilience;
  basic_science = underlying physical, geological, or ecological processes;
  social_behavioral = people, communities, policy, decisions, equity;
  education = training, outreach, workforce development.
- geographic_focus: places where the research is aimed or conducted (study sites, regions,
  affected communities). Do NOT include the university's own location unless the abstract says
  the research focuses there. Use [] if the work is not tied to a place. Give two-letter U.S.
  state codes (include PR, GU, VI, etc. for territories); use [] codes for places outside the U.S.
- Do not guess. Use only what the title and abstract state.
"""


def user_prompt(title: str, abstract: str) -> str:
    return f"Title: {title.strip()}\n\nAbstract:\n{abstract.strip()}"
