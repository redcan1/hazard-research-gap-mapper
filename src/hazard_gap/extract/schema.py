"""Structured fields the LLM must return for each award abstract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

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


    @model_validator(mode="after")
    def fill_state_codes(self) -> GeoFocus:
        """Small models often name a state but leave the codes empty; fill them deterministically."""
        codes = {c.strip().upper() for c in self.us_state_codes if c.strip()}
        key = self.name.strip().lower().removesuffix(", usa").removesuffix(", us")
        if key.upper() in US_STATES.values():
            codes.add(key.upper())
        elif key in US_STATES:
            codes.add(US_STATES[key])
        # Drop codes that are not U.S. states/territories (models emit "CR" for Costa Rica, etc.).
        self.us_state_codes = sorted(codes & set(US_STATES.values()))
        return self


# Field order matters: Ollama generates JSON in schema order, so hazards and context come
# before the is_hazard_research judgment (deciding it first made the model too strict in v1).
class Extraction(BaseModel):
    hazard_evidence: str = Field(
        description="One sentence: which natural hazards (if any) the project studies and how, "
        "quoting key words from the abstract. Write this before the other fields."
    )
    # maxItems only shapes the generation grammar sent to Ollama (it stops repetition loops such
    # as "buildings", "buildings", ...); it is not enforced when parsing, so older caches still load.
    hazard_types: list[Hazard] = Field(
        default_factory=list,
        description="Natural hazards the project addresses; empty if none",
        json_schema_extra={"maxItems": 5},
    )
    primary_hazard: Hazard | None = Field(description="The main hazard, or null if none")
    infrastructure_sectors: list[Sector] = Field(
        default_factory=list,
        description="Infrastructure the research targets; empty if none",
        json_schema_extra={"maxItems": 4},
    )
    research_types: list[ResearchType] = Field(
        default_factory=list, json_schema_extra={"maxItems": 3}
    )
    geographic_focus: list[GeoFocus] = Field(
        default_factory=list,
        description="Where the research is aimed (study sites/regions). NOT the institution's location. "
        "Empty if no specific place.",
        json_schema_extra={"maxItems": 8},
    )
    is_hazard_research: bool = Field(
        description="True if a natural hazard (its causes, prediction, impacts, risk, mitigation, "
        "response, or recovery) is a main topic of the project; false if only mentioned in passing."
    )

    @field_validator("hazard_types", "infrastructure_sectors", "research_types")
    @classmethod
    def dedupe(cls, v: list[str]) -> list[str]:
        """Drop repeats, keeping order (the model can loop: "buildings", "buildings", ...)."""
        return list(dict.fromkeys(v))


US_STATES: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "district of columbia": "DC",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID", "illinois": "IL",
    "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY", "louisiana": "LA",
    "maine": "ME", "maryland": "MD", "massachusetts": "MA", "michigan": "MI", "minnesota": "MN",
    "mississippi": "MS", "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK", "oregon": "OR",
    "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC", "south dakota": "SD",
    "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA",
    "washington": "WA", "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
    "puerto rico": "PR", "guam": "GU", "u.s. virgin islands": "VI", "us virgin islands": "VI",
    "american samoa": "AS", "northern mariana islands": "MP",
}  # fmt: skip
