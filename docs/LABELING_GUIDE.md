# Labeling Guide

Guide version: **g1**. Every saved label records this version. If a rule changes, bump the version and re-check affected labels.

Label from the **title and abstract only**, the same information the model sees. Don't look up the award, the institution, or the model's answer.

## Borderline-case rules

Confirmed by the project owner on 2026-12-09, before any labeling, for guide version g1. They decide what "correct" means; changing one requires bumping the guide version.

1. **Basic geoscience.** Counts as hazard research only if the abstract frames the work around a hazard (fault slip and earthquake rupture, ground motion, eruption forecasting, landslide triggering). Pure Earth structure or rock physics that only cites earthquakes as context is **No**.
2. **Hazard as background.** **No** if the hazard is only motivation or context (e.g. an ecology project that mentions drought once). **Yes** if the hazard event or its impacts is a main research question.
3. **Ecological and environmental impacts.** **Yes** when the main question is what a hazard does (post-wildfire carbon loss, hurricane runoff effects on reefs). The project's lens is hazards, not only infrastructure.
4. **Climate change in general.** Warming, precipitation change, or sea-level rise alone is **No**, unless the project studies a specific hazard (heat waves, floods, drought).
5. **Education and broader impacts.** Nearly every NSF abstract mentions training students. Tag `education` only when education or outreach is a main aim of the project.

## Fields

**is_hazard_research** — Yes if studying, predicting, mitigating, or responding to a natural hazard is a main topic (see the decisions above). Social science, planning, policy, and engineering projects about hazards count.

**primary_hazard** — the one hazard the project is mainly about. Leave as none if not hazard research. If two hazards are equal, pick the one in the title.

**hazard_types** — every hazard the project substantially addresses, including the primary one.
- `hurricane` includes tropical cyclones and storm surge.
- `flood` includes riverine, coastal, pluvial, and flash floods.
- `earthquake` includes seismic hazard and ground motion. Tsunamis are separate.
- `other` for hazards not on the list (e.g. hail, dust storms).

**infrastructure_sectors** — only infrastructure the project explicitly targets. Leave empty if none, which is the common case.
- `military` only if the abstract names military bases, installations, defense infrastructure, or DoD. A generic mention of "national security" is not enough.
- `buildings` for structures and housing. `water` includes water supply, wastewater, and dams.

**research_types** — every main activity, not every passing mention.
- `sensing`: observation, monitoring, detection, early warning.
- `modeling`: simulation, forecasting, risk or hazard modeling.
- `hardening`: engineering or design to withstand hazards, mitigation measures.
- `recovery`: emergency response, recovery, post-event resilience.
- `basic_science`: underlying physical, geological, or ecological processes.
- `social_behavioral`: people, communities, policy, decisions, equity.
- `education`: only as a main aim (decision 5).

**Location** — where the research is aimed or conducted, not where the university is.
- `us_state_codes`: every U.S. state or territory the work focuses on. For a named region, include the states it clearly covers (Pacific Northwest → WA, OR). If the location is national or unspecified, leave empty.
- `place_names`: places as written (e.g. "Houston", "Gulf Coast", "Nepal"). Include non-U.S. places here.
- Leave both empty if the work isn't tied to a place.

**unsure** — tick it if you had to guess. Unsure items are still scored, but the report counts them so you can review them.
