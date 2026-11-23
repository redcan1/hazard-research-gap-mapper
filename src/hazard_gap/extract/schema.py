"""Structured fields the LLM must return for each award abstract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Hazard = Literal[
    "hurricane",  # incl. tropical cyclone, storm surge
    "flood",
    "wildfire",
    "earthquake",
    "tsunami",
    "landslide",
    "drought",
    "extreme_heat",
    "tornado",
    "winter_storm",
    "volcanic",
    "other",
]

Sector = Literal[
    "power_grid",
    "water",
    "transportation",
    "communications",
    "buildings",
    "military",
    "healthcare",
    "agriculture",
    "other",
]

ResearchType = Literal[
    "sensing",  # observation, monitoring, detection, early warning
    "modeling",  # simulation, forecasting, risk/hazard modeling
    "hardening",  # engineering, mitigation, design to withstand
    "recovery",  # response, recovery, resilience after an event
    "basic_science",  # underlying physical/earth/ecological processes
    "social_behavioral",  # people, policy, decision-making, equity
    "education",  # training, outreach, workforce
    "other",
]

GeoLevel = Literal["state", "region", "county", "city", "site", "national", "international"]


class GeoFocus(BaseModel):
    name: str = Field(description="Place as written, e.g. 'Puerto Rico', 'Gulf Coast', 'Napa County, CA'")
    level: GeoLevel
    us_state_codes: list[str] = Field(
        default_factory=list,
        description="Two-letter codes of U.S. states/territories this place falls in; empty if outside U.S.",
    )


class Extraction(BaseModel):
    is_hazard_research: bool = Field(
        description="True only if studying, predicting, mitigating, or responding to a natural hazard "
        "is a central aim (not a passing mention)."
    )
    primary_hazard: Hazard | None = Field(description="The main hazard, or null if not hazard research")
    hazard_types: list[Hazard] = Field(default_factory=list)
    infrastructure_sectors: list[Sector] = Field(
        default_factory=list, description="Infrastructure the research targets; empty if none"
    )
    research_types: list[ResearchType] = Field(default_factory=list)
    geographic_focus: list[GeoFocus] = Field(
        default_factory=list,
        description="Where the research is aimed (study sites/regions). NOT the institution's location. "
        "Empty if no specific place.",
    )
