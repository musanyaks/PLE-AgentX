"""Engineering discipline classifier for PLE-AgentX."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Classification:
    primary_domain: str
    domains: tuple[str, ...]
    confidence: float
    matched_keywords: dict[str, tuple[str, ...]]
    reasoning: str


DOMAIN_KEYWORDS = {
    "structural": {
        "structural", "beam", "column", "shear", "moment",
        "seismic", "diaphragm", "wind load", "roof deck",
        "reinforcement", "rebar", "steel frame", "foundation load",
        "lateral load", "connection design", "truss",
    },
    "civil": {
        "civil", "site model", "earthwork", "grading",
        "drainage", "stormwater", "spillway", "compaction",
        "settlement", "shoring", "excavation", "road",
        "pavement", "survey", "landscape", "footing",
        "geotechnical", "soil compaction", "soil bearing capacity",
        "soil mechanics", "soil stabilization", "soil permeability",
    },
    "electrical": {
        "electrical", "voltage", "current", "transformer",
        "cable sizing", "circuit", "switchgear", "electrical power",
        "three phase",
        "solar", "photovoltaic", "backfeed", "energization",
        "protection relay", "load flow", "single line",
        "medium voltage", "low voltage",
    },
    "mechanical": {
        "mechanical", "hvac", "cooling", "chiller",
        "heat rejection", "heat exchanger", "ventilation",
        "piping", "pump",
        "refrigeration", "ductwork", "mep routing",
        "pressure drop", "combustion",
    },
    "fluid": {
        "fluid mechanics", "fluid properties",
        "hydrostatic", "hydrostatics",
        "hydraulics", "hydraulic", "pipe network",
        "pressure losses", "pressure loss",
        "bernoulli", "continuity equation",
        "reynolds number", "pipe flow",
        "head loss", "pressure head",
        "volumetric flow", "mass flow",
        "specific gravity", "specific weight",
        "flow regime", "flow classification",
        "laminar flow", "transitional flow", "turbulent flow",
    },
    "thermodynamics": {
        "thermodynamics", "thermodynamic",
        "sensible heat", "latent heat",
        "thermal conduction", "heat conduction",
        "convection", "thermal efficiency", "steam turbine",
        "thermal resistance", "first law",
        "energy balance", "heat transfer",
        "specific heat", "heat capacity",
        "enthalpy", "phase change",
    },
}


def _normalize(text: str) -> str:
    """Normalize task text for keyword matching."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def classify_task(instruction: str) -> Classification:
    """Classify an engineering task using transparent keyword matching."""

    if not isinstance(instruction, str) or not instruction.strip():
        return Classification(
            primary_domain="unknown",
            domains=(),
            confidence=0.0,
            matched_keywords={},
            reasoning="No task instruction was provided.",
        )

    text = _normalize(instruction)

    matches = {}

    for domain, keywords in DOMAIN_KEYWORDS.items():
        detected = tuple(
            sorted(
                keyword for keyword in keywords
                if f" {keyword} " in f" {text} "
            )
        )

        if detected:
            matches[domain] = detected

    if not matches:
        return Classification(
            primary_domain="unknown",
            domains=(),
            confidence=0.0,
            matched_keywords={},
            reasoning="No recognized engineering keywords were detected.",
        )

    ranked = sorted(
        matches,
        key=lambda domain: (
            len(matches[domain]),
            sum(len(keyword.split()) for keyword in matches[domain]),
        ),
        reverse=True,
    )

    domains = tuple(ranked)

    if len(domains) > 1:
        primary = "multi-disciplinary"
    else:
        primary = domains[0]

    total_matches = sum(len(words) for words in matches.values())

    confidence = min(0.95, 0.45 + 0.10 * total_matches)

    reasoning = (
        f"Detected {total_matches} engineering keyword(s) "
        f"across {len(domains)} discipline(s)."
    )

    return Classification(
        primary_domain=primary,
        domains=domains,
        confidence=round(confidence, 2),
        matched_keywords=matches,
        reasoning=reasoning,
    )
