"""Basic structural analysis for simply supported beams."""

from dataclasses import dataclass
from agent.engineering.validation import is_finite_number


@dataclass(frozen=True)
class BeamResult:
    span_m: float
    total_load_n: float
    left_reaction_n: float
    right_reaction_n: float
    maximum_shear_n: float
    maximum_moment_nm: float
    maximum_deflection_m: float


def _validate_positive(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, not boolean.")

    if not is_finite_number(value):
        raise ValueError(f"{name} must be finite.")

    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")


def _ensure_finite_results(values: dict[str, float]) -> None:
    for name, value in values.items():
        if not is_finite_number(value):
            raise ValueError(
                f"Calculated {name} is not finite. Check input magnitudes."
            )


def simply_supported_udl(
    span_m: float,
    udl_n_per_m: float,
    elastic_modulus_pa: float,
    second_moment_area_m4: float,
) -> BeamResult:
    """
    Analyse a simply supported beam under a full-span UDL.

    SI units:
      span_m: metres
      udl_n_per_m: N/m
      elastic_modulus_pa: Pa
      second_moment_area_m4: m^4

    Assumes a prismatic, linearly elastic beam and small deflections.
    """

    _validate_positive("span_m", span_m)
    _validate_positive("elastic_modulus_pa", elastic_modulus_pa)
    _validate_positive("second_moment_area_m4", second_moment_area_m4)

    if isinstance(udl_n_per_m, bool) or not isinstance(
        udl_n_per_m, (int, float)
    ):
        raise TypeError("udl_n_per_m must be numeric, not boolean.")

    if not is_finite_number(udl_n_per_m):
        raise ValueError("udl_n_per_m must be finite.")

    if udl_n_per_m < 0:
        raise ValueError("udl_n_per_m cannot be negative.")

    try:
        total_load = udl_n_per_m * span_m
        reaction = total_load / 2
        maximum_moment = udl_n_per_m * span_m**2 / 8
        maximum_deflection = (
            5 * udl_n_per_m * span_m**4
            / (384 * elastic_modulus_pa * second_moment_area_m4)
        )
    except OverflowError as exc:
        raise ValueError("Input magnitudes caused arithmetic overflow.") from exc

    _ensure_finite_results({
        "total_load_n": total_load,
        "reaction_n": reaction,
        "maximum_moment_nm": maximum_moment,
        "maximum_deflection_m": maximum_deflection,
    })

    return BeamResult(
        span_m=float(span_m),
        total_load_n=total_load,
        left_reaction_n=reaction,
        right_reaction_n=reaction,
        maximum_shear_n=reaction,
        maximum_moment_nm=maximum_moment,
        maximum_deflection_m=maximum_deflection,
    )
