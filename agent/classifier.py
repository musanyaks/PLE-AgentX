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
        "structural", "shear", "steel beam", "concrete beam",
        "beam analysis", "beam design", "structural column",
        "steel column", "column design", "bending moment",
        "seismic", "diaphragm", "wind load", "roof deck",
        "reinforcement", "rebar", "steel frame", "foundation load",
        "lateral load", "connection design", "truss",
        "bolted steel connection", "steel connection",
        "axial buckling", "buckling", "compression member",
        "reinforced concrete foundation", "girder",
        "midspan deflection", "simply supported",
        "welded gusset plate", "steel support frame",
        "retaining structure", "euler instability",
        "reinforcing bar", "reinforced concrete retaining wall",
        "steel support structure",
    },
    "civil": {
        "civil", "site model", "earthwork", "grading",
        "stormwater", "road drainage", "stormwater drainage",
        "drainage system", "drainage design",
        "spillway", "compaction",
        "settlement", "shoring", "excavation", "road",
        "pavement", "land survey", "land surveying",
        "topographic survey", "topographical survey", "site survey",
        "footing settlement",
        "geotechnical", "soil compaction", "soil bearing capacity",
        "soil mechanics", "soil stabilization", "soil permeability",
        "cut and fill", "highway alignment", "embankment",
        "compacted earth", "contour based terrain model",
    },
    "electrical": {
        "electrical", "low voltage", "high voltage", "voltage drop",
        "voltage divider", "voltage regulation",
        "electrical current", "current in a circuit",
        "circuit current", "transformer",
        "cable sizing", "electrical circuit", "supply circuit",
        "power circuit", "switchgear", "electrical power",
        "three phase",
        "solar array", "solar panel", "solar inverter",
        "photovoltaic", "backfeed", "energization",
        "protection relay", "load flow", "single line",
        "medium voltage", "low voltage",
        "conductor cross sectional area", "power cable",
    },
    "mechanical": {
        "mechanical", "hvac", "cooling capacity",
        "cooling load", "chiller",
        "heat rejection", "ventilation",
        "piping", "centrifugal pump", "industrial pump",
        "pump sizing", "pump selection", "pump system",
        "design a pump",
        "ductwork", "mep routing",
        "pressure drop", "combustion", "compressor",
        "rotating shaft", "rolling element bearing",
        "compressed air", "industrial gearbox", "gear ratio",
        "rolling element bearings",
        "drive shaft", "transmission shaft",
        "shaft coupling", "flexible shaft coupling",
        "splined shaft", "parallel key", "shaft keyway",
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
        "darcy weisbach", "orifice discharge", "venturi meter",
        "frictional resistance", "pipe bends", "valve losses",
        "water velocity", "discharge pipeline",
        "oil pipeline", "water pipeline", "transmission pipeline",
        "pressurized pipeline", "bends and valves",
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
        "refrigeration cycle", "vapor compression cycle",
        "vapour compression cycle",
        "entropy", "isothermal expansion", "reversible heat engine",
        "insulated composite partition", "internal energy",
        "constant volume process", "thermodynamic work",
        "gas compression",
    },
}

DOMAIN_KEYWORDS["structural"].update({
    "rooftop support frame",
})

DOMAIN_KEYWORDS["civil"].update({
    "infiltration capacity",
    "signalized intersection",
    "traffic capacity",
})

DOMAIN_KEYWORDS["electrical"].update({
    "electric motor",
})

DOMAIN_KEYWORDS["mechanical"].update({
    "flywheel",
    "journal bearing",
    "lubricant film",
})

DOMAIN_KEYWORDS["fluid"].update({
    "outlet channel",
})

DOMAIN_KEYWORDS["thermodynamics"].update({
    "compressing a gas",
    "energy rejected by a condenser",
})


# Targeted vocabulary expansion from the robustness-cycle development set.
# Keep phrases specific enough to limit accidental matches in non-engineering text.
DOMAIN_KEYWORDS["structural"].update({
    "post tensioned", "post tensioned floor plate",
    "prestressed concrete member", "prestressed member",
    "anchorage zone", "section modulus", "braced frame",
    "machine frame", "overpass pier", "retaining facing",
    "lattice tower", "flood barrier", "cantilever support",
    "concrete pier", "pin connected roof lattice",
    "welded support detail", "steel mast",
})

DOMAIN_KEYWORDS["civil"].update({
    "borrow material", "road formation", "road formation levels",
    "surveyed spot heights", "spot heights", "terrain surface",
    "rural access route", "detention basin", "detention facility",
    "construction platform", "aggregate blend", "pavement base",
    "road subgrade", "site formation", "earthwork quantities",
    "cut and fill quantities", "roadside drainage",
})

DOMAIN_KEYWORDS["electrical"].update({
    "protective device coordination", "protective devices",
    "radial distribution circuit", "capacitor bank",
    "displacement factor", "short circuit level",
    "distribution board", "power quality", "harmonic distortion",
    "nonlinear loads", "touch potential", "earth fault",
    "road lighting", "variable speed motor drive",
    "feeder conductor", "conductor cross section",
})

DOMAIN_KEYWORDS["mechanical"].update({
    "rotating spindle", "machine impeller",
    "belt driven transmission", "rolling bearing",
    "dynamic balancing", "balancing correction",
    "rotating rotor", "driven machine", "reciprocating unit",
    "pump impeller", "machine duty", "gear tooth forces",
    "machine casing", "screw conveyor", "drive train",
    "refrigeration plant", "motor driven refrigeration plant",
})

DOMAIN_KEYWORDS["fluid"].update({
    "buoyant force", "jet reaction", "converging nozzle",
    "sharp edged opening", "submerged curved gate",
    "critical depth", "open channel", "broad crested weir",
    "water surface profile", "liquid circuit",
    "liquid flowing", "outlet channel discharge",
    "measuring flume", "curved vane", "floating pontoon",
    "submerged body", "water jet",
})

DOMAIN_KEYWORDS["thermodynamics"].update({
    "refrigeration", "coefficient of performance",
    "exergy", "exergy destruction", "throttling process",
    "brayton cycle", "wet steam", "entropy generation",
    "heat exchanger", "transformer cooling",
    "temperature rise caused by compression",
    "heat pump", "condenser heat rejection",
    "cooling system must remove",
    "change in availability", "constant pressure heating",
    "pure substance", "steam expansion",
})





# Ambiguous indicators require supporting engineering context.
# This prevents ordinary-language uses from independently triggering a domain.
AMBIGUOUS_KEYWORD_CONTEXTS = {
    "road": {
        "pavement", "highway", "traffic", "subgrade",
        "road drainage", "road formation",
        "carriageway", "intersection", "roadside",
    },
    "shear": {
        "beam", "concrete", "structural",
        "bending moment", "girder", "truss", "member",
    },
    "reinforcement": {
        "concrete", "rebar", "reinforcing bar",
        "beam", "column", "slab", "footing",
    },
    "settlement": {
        "foundation", "soil", "geotechnical", "footing",
        "ground", "consolidation", "bearing capacity",
    },
    "grading": {
        "soil", "aggregate", "earthwork", "compaction",
        "pavement", "slope", "terrain", "subgrade",
        "construction", "particle size",
    },
    "convection": {
        "thermal", "temperature", "heat transfer",
        "heat exchanger", "cooling", "fluid", "conduction",
        "natural convection", "forced convection",
    },
    "entropy": {
        "thermodynamic", "gas", "steam", "heat",
        "internal energy", "refrigeration", "cycle",
        "compression", "expansion", "heat engine",
        "pure substance",
    },
    "transformer": {
        "electrical", "voltage", "winding", "power",
        "three phase", "current", "circuit",
        "distribution", "impedance", "substation",
    },
    "piping": {
        "industrial", "process", "pump", "pipe", "fluid",
        "pressure", "plant", "mechanical", "pipeline",
        "valve", "flow", "hydraulic",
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
                if (
                    f" {keyword} " in f" {text} "
                    and (
                        keyword not in AMBIGUOUS_KEYWORD_CONTEXTS
                        or any(
                            f" {context} " in f" {text} "
                            for context in AMBIGUOUS_KEYWORD_CONTEXTS[keyword]
                        )
                    )
                )
            )
        )

        if detected:
            matches[domain] = detected

    # A culvert is normally a civil indicator. Classify it as fluid
    # mechanics only when the task also asks about hydraulic behaviour.
    hydraulic_culvert_terms = {
        "velocity", "pressure", "discharge", "flow",
        "flowing", "hydraulic",
    }
    if (
        "culvert" in text.split()
        and any(term in text.split() for term in hydraulic_culvert_terms)
    ):
        fluid_matches = set(matches.get("fluid", ()))
        fluid_matches.add("culvert hydraulics")
        matches["fluid"] = tuple(sorted(fluid_matches))

    # An orifice is a fluid-mechanics indicator when its discharge
    # behaviour is explicitly being calculated.
    if (
        "orifice" in text.split()
        and "discharge" in text.split()
    ):
        fluid_matches = set(matches.get("fluid", ()))
        fluid_matches.add("orifice discharge")
        matches["fluid"] = tuple(sorted(fluid_matches))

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
