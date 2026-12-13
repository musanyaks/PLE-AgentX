"""Engineering material-property derivations using SI units."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.validation import is_finite_number


@dataclass(frozen=True)
class MaterialPropertiesResult:
    """Structured result from material-property derivations."""

    method: str
    quantities: dict[str, float]
    units: dict[str, str]
    assumptions: tuple[str, ...]


ASSUMPTIONS = (
    "The material is homogeneous and isotropic.",
    "Elastic properties follow linear-elastic constitutive behavior.",
    "Young's modulus and Poisson's ratio describe isotropic elasticity.",
    "Poisson's ratio is restricted to the stable isotropic range -1 < nu < 0.5.",
    "Thermal conductivity, density and specific heat capacity are constant.",
    "Thermal diffusivity is calculated for a homogeneous material.",
    "Specific weight uses the caller-supplied gravitational acceleration.",
    "Input properties are supplied by the caller and are not certified or looked up.",
)


def _positive(name: str, value: Any) -> float:
    """Require a finite, strictly positive numeric input."""

    if not is_finite_number(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and greater than zero."
        )
    return float(value)


def _build_result(
    quantities: dict[str, float],
    units: dict[str, str],
) -> MaterialPropertiesResult:
    """Reject non-finite outputs and inconsistent unit metadata."""

    if set(quantities) != set(units):
        raise ValueError("Every reported quantity must have a unit.")

    for name, value in quantities.items():
        if not is_finite_number(value):
            raise ArithmeticError(
                f"Calculated quantity '{name}' is not finite."
            )

    return MaterialPropertiesResult(
        method="derive_material_properties",
        quantities={
            name: float(value)
            for name, value in quantities.items()
        },
        units=dict(units),
        assumptions=ASSUMPTIONS,
    )


def derive_material_properties(
    density_kg_m3: float,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    thermal_conductivity_w_m_k: float,
    specific_heat_capacity_j_kg_k: float,
    gravity_m_s2: float,
) -> MaterialPropertiesResult:
    """Derive elastic and thermal properties from caller-supplied inputs.

    Derived quantities:
      G = E / (2 * (1 + nu))       shear modulus
      K = E / (3 * (1 - 2 * nu))  bulk modulus
      alpha = k / (rho * cp)       thermal diffusivity
      gamma = rho * g              specific weight
    """

    density = _positive("density_kg_m3", density_kg_m3)
    youngs_modulus = _positive(
        "youngs_modulus_pa",
        youngs_modulus_pa,
    )
    conductivity = _positive(
        "thermal_conductivity_w_m_k",
        thermal_conductivity_w_m_k,
    )
    specific_heat = _positive(
        "specific_heat_capacity_j_kg_k",
        specific_heat_capacity_j_kg_k,
    )
    gravity = _positive("gravity_m_s2", gravity_m_s2)

    if not is_finite_number(poissons_ratio):
        raise ValueError("poissons_ratio must be finite and numeric.")

    poisson = float(poissons_ratio)
    if not -1.0 < poisson < 0.5:
        raise ValueError(
            "poissons_ratio must satisfy -1 < nu < 0.5 "
            "for stable isotropic linear elasticity."
        )

    shear_modulus = youngs_modulus / (2.0 * (1.0 + poisson))
    bulk_modulus = youngs_modulus / (3.0 * (1.0 - 2.0 * poisson))
    volumetric_heat_capacity = density * specific_heat

    if (
        not math.isfinite(volumetric_heat_capacity)
        or volumetric_heat_capacity <= 0
    ):
        raise ArithmeticError(
            "Volumetric heat capacity is outside the representable range."
        )

    thermal_diffusivity = conductivity / volumetric_heat_capacity
    specific_weight = density * gravity

    return _build_result(
        quantities={
            "density_kg_m3": density,
            "youngs_modulus_pa": youngs_modulus,
            "poissons_ratio": poisson,
            "thermal_conductivity_w_m_k": conductivity,
            "specific_heat_capacity_j_kg_k": specific_heat,
            "gravity_m_s2": gravity,
            "shear_modulus_pa": shear_modulus,
            "bulk_modulus_pa": bulk_modulus,
            "thermal_diffusivity_m2_s": thermal_diffusivity,
            "specific_weight_n_m3": specific_weight,
        },
        units={
            "density_kg_m3": "kg/m^3",
            "youngs_modulus_pa": "Pa",
            "poissons_ratio": "dimensionless",
            "thermal_conductivity_w_m_k": "W/(m*K)",
            "specific_heat_capacity_j_kg_k": "J/(kg*K)",
            "gravity_m_s2": "m/s^2",
            "shear_modulus_pa": "Pa",
            "bulk_modulus_pa": "Pa",
            "thermal_diffusivity_m2_s": "m^2/s",
            "specific_weight_n_m3": "N/m^3",
        },
    )
