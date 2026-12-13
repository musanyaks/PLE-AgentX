"""Independent verification of engineering material-property derivations."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.materials import MaterialPropertiesResult
from agent.engineering.validation import (
    INDEPENDENT_VERIFICATION_REL_TOLERANCE,
    is_finite_number,
)


@dataclass(frozen=True)
class MaterialsVerificationCheck:
    name: str
    passed: bool
    actual: float | str | None
    expected: float | str | None
    residual: float | None


@dataclass(frozen=True)
class MaterialsVerificationReport:
    passed: bool
    checks: tuple[MaterialsVerificationCheck, ...]

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(
            check.name for check in self.checks if not check.passed
        )


EXPECTED_UNITS = {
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
}

EXPECTED_ASSUMPTIONS = (
    "The material is homogeneous and isotropic.",
    "Elastic properties follow linear-elastic constitutive behavior.",
    "Young's modulus and Poisson's ratio describe isotropic elasticity.",
    "Poisson's ratio is restricted to the stable isotropic range -1 < nu < 0.5.",
    "Thermal conductivity, density and specific heat capacity are constant.",
    "Thermal diffusivity is calculated for a homogeneous material.",
    "Specific weight uses the caller-supplied gravitational acceleration.",
    "Input properties are supplied by the caller and are not certified or looked up.",
)


EXPECTED_PARAMETERS = {
    "density_kg_m3",
    "youngs_modulus_pa",
    "poissons_ratio",
    "thermal_conductivity_w_m_k",
    "specific_heat_capacity_j_kg_k",
    "gravity_m_s2",
}


def _numeric_check(
    name: str,
    actual: Any,
    expected: float,
) -> MaterialsVerificationCheck:
    if not is_finite_number(actual):
        return MaterialsVerificationCheck(
            name, False, None, expected, None
        )

    try:
        raw_residual = abs(actual - expected)
        residual = (
            raw_residual if math.isfinite(raw_residual) else None
        )
        passed = math.isclose(
            actual,
            expected,
            rel_tol=INDEPENDENT_VERIFICATION_REL_TOLERANCE,
            abs_tol=0.0,
        )
    except (ArithmeticError, TypeError, ValueError):
        return MaterialsVerificationCheck(
            name, False, None, expected, None
        )

    return MaterialsVerificationCheck(
        name, passed, float(actual), expected, residual
    )


def _text_check(
    name: str,
    actual: Any,
    expected: str,
) -> MaterialsVerificationCheck:
    passed = actual == expected
    return MaterialsVerificationCheck(
        name,
        passed,
        actual if isinstance(actual, str) else None,
        expected,
        None,
    )


def _mapping_keys_check(
    name: str,
    actual: Any,
    expected_keys: set[str],
) -> MaterialsVerificationCheck:
    if not isinstance(actual, dict):
        return MaterialsVerificationCheck(
            name, False, None, ",".join(sorted(expected_keys)), None
        )

    keys = tuple(actual.keys())
    all_strings = all(isinstance(key, str) for key in keys)
    actual_text = ",".join(sorted(keys)) if all_strings else None

    return MaterialsVerificationCheck(
        name,
        all_strings and set(keys) == expected_keys,
        actual_text,
        ",".join(sorted(expected_keys)),
        None,
    )


def verify_material_properties(
    parameters: dict[str, Any],
    result: MaterialPropertiesResult,
) -> MaterialsVerificationReport:
    """Recalculate and verify all reported material properties."""

    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dictionary.")

    if not isinstance(result, MaterialPropertiesResult):
        raise TypeError(
            "result must be a MaterialPropertiesResult."
        )

    if set(parameters) != EXPECTED_PARAMETERS:
        raise ValueError(
            "Unexpected or missing material-property parameters."
        )

    for name, value in parameters.items():
        if not is_finite_number(value):
            raise ValueError(
                f"Parameter '{name}' must be finite and numeric."
            )

    density = parameters["density_kg_m3"]
    youngs_modulus = parameters["youngs_modulus_pa"]
    poisson = parameters["poissons_ratio"]
    conductivity = parameters["thermal_conductivity_w_m_k"]
    specific_heat = parameters["specific_heat_capacity_j_kg_k"]
    gravity = parameters["gravity_m_s2"]

    if any(
        value <= 0
        for value in (
            density,
            youngs_modulus,
            conductivity,
            specific_heat,
            gravity,
        )
    ):
        raise ValueError("Positive material properties must exceed zero.")

    if not -1.0 < poisson < 0.5:
        raise ValueError(
            "Poisson's ratio must satisfy -1 < nu < 0.5."
        )

    volumetric_heat_capacity = density * specific_heat
    if (
        not math.isfinite(volumetric_heat_capacity)
        or volumetric_heat_capacity <= 0
    ):
        raise ArithmeticError(
            "Volumetric heat capacity is outside the representable range."
        )

    expected = {
        "density_kg_m3": float(density),
        "youngs_modulus_pa": float(youngs_modulus),
        "poissons_ratio": float(poisson),
        "thermal_conductivity_w_m_k": float(conductivity),
        "specific_heat_capacity_j_kg_k": float(specific_heat),
        "gravity_m_s2": float(gravity),
        "shear_modulus_pa": youngs_modulus / (2.0 * (1.0 + poisson)),
        "bulk_modulus_pa": youngs_modulus / (3.0 * (1.0 - 2.0 * poisson)),
        "thermal_diffusivity_m2_s": conductivity / volumetric_heat_capacity,
        "specific_weight_n_m3": density * gravity,
    }

    checks = [
        _text_check(
            "method",
            result.method,
            "derive_material_properties",
        ),
        _mapping_keys_check(
            "quantity_keys",
            result.quantities,
            set(expected),
        ),
        _mapping_keys_check(
            "unit_keys",
            result.units,
            set(EXPECTED_UNITS),
        ),
    ]

    for name, expected_value in expected.items():
        actual_value = (
            result.quantities.get(name)
            if isinstance(result.quantities, dict)
            else None
        )
        checks.append(
            _numeric_check(name, actual_value, expected_value)
        )

    if isinstance(result.units, dict):
        for name, expected_unit in EXPECTED_UNITS.items():
            checks.append(
                _text_check(
                    f"unit:{name}",
                    result.units.get(name),
                    expected_unit,
                )
            )

    assumptions_match = (
        isinstance(result.assumptions, tuple)
        and result.assumptions == EXPECTED_ASSUMPTIONS
    )
    checks.append(
        MaterialsVerificationCheck(
            "assumptions",
            assumptions_match,
            "valid" if assumptions_match else "invalid",
            "expected material-property assumptions",
            None,
        )
    )

    frozen_checks = tuple(checks)
    return MaterialsVerificationReport(
        passed=all(check.passed for check in frozen_checks),
        checks=frozen_checks,
    )
