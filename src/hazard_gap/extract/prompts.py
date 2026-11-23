"""Versioned extraction prompts. Bump PROMPT_VERSION whenever the text changes."""

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """\
You classify U.S. research award abstracts about natural hazards. Return JSON matching the schema.

Rules:
- is_hazard_research: true only if studying, predicting, mitigating, or responding to a natural
  hazard is a central aim. A project that only mentions a hazard in passing (e.g. "the site was
  damaged by a hurricane" in a lab-equipment award) is false. If false, primary_hazard is null.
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
