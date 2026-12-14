"""Validated fluid mechanics calculations with independent verification."""

from dataclasses import dataclass
from typing import Any, Callable

from agent.engineering.fluid_mechanics import (
    FluidResult,
    STANDARD_GRAVITY_M_S2,
    REFERENCE_WATER_DENSITY_KG_M3,
    calculate_bernoulli,
    calculate_continuity,
    calculate_fluid_properties,
    calculate_hydrostatic_pressure,
    calculate_reynolds_number,
    classify_flow_regime,
    calculate_darcy_friction_factor,
    calculate_darcy_weisbach_head_loss,
    calculate_minor_head_loss,
    calculate_combined_pipe_head_loss,
    calculate_equivalent_pipe_resistance_series,
    calculate_equivalent_pipe_resistance_parallel,
    calculate_pipe_network,
)
from agent.engineering.validation import (
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    is_finite_number,
    validate_parameters,
)
from agent.verification.fluid_checks import (
    FluidVerificationReport,
    verify_fluid_result,
)


@dataclass(frozen=True)
class FluidQualityReport:
    """Auditable fluid mechanics calculation and verification outcome."""

    status: str
    method: str
    validation: ValidationReport
    result: FluidResult | None = None
    verification: FluidVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


FLUID_SPECIFICATIONS = {
    "fluid_properties": (
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "reference_density_kg_m3",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "equivalent_pipe_resistance_series": (
        ParameterSpec("pipe_count", numeric=True, minimum=2.0, maximum=5.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "equivalent_pipe_resistance_parallel": (
        ParameterSpec("pipe_count", numeric=True, minimum=2.0, maximum=5.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "darcy_weisbach_head_loss": (
        ParameterSpec(
            "darcy_friction_factor",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec("pipe_length_m", numeric=True, minimum=0.0),
        ParameterSpec("pipe_diameter_m", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "minor_head_loss": (
        ParameterSpec("loss_coefficient", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "combined_pipe_head_loss": (
        ParameterSpec("darcy_friction_factor", numeric=True, minimum=0.0),
        ParameterSpec("pipe_length_m", numeric=True, minimum=0.0),
        ParameterSpec("pipe_diameter_m", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec("loss_coefficients"),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "darcy_friction_factor": (
        ParameterSpec("reynolds_number", numeric=True, minimum=0.0),
        ParameterSpec("absolute_roughness_m", numeric=True, minimum=0.0),
        ParameterSpec("pipe_diameter_m", numeric=True, minimum=0.0),
    ),
    "hydrostatic_pressure": (
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec("depth_m", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "surface_gauge_pressure_pa",
            numeric=True,
            required=False,
        ),
    ),
    "continuity": (
        ParameterSpec("area_m2", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
    ),
    "bernoulli": (
        ParameterSpec("pressure1_pa", numeric=True),
        ParameterSpec("velocity1_m_s", numeric=True, minimum=0.0),
        ParameterSpec("elevation1_m", numeric=True),
        ParameterSpec("velocity2_m_s", numeric=True, minimum=0.0),
        ParameterSpec("elevation2_m", numeric=True),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "pump_head_m",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "turbine_head_m",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "head_loss_m",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "reynolds_number": (
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec(
            "characteristic_diameter_m",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec(
            "dynamic_viscosity_pa_s",
            numeric=True,
            minimum=0.0,
        ),
    ),
    "pipe_network": (
        ParameterSpec("nodes"),
        ParameterSpec("pipes"),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "head_tolerance_m",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "flow_tolerance_m3_s",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "max_iterations",
            numeric=True,
            minimum=1.0,
            required=False,
        ),
    ),
    "flow_regime": (
        ParameterSpec("reynolds_number", numeric=True, minimum=0.0),
    ),
}


FLUID_CALCULATORS: dict[str, Callable[..., FluidResult]] = {
    "fluid_properties": calculate_fluid_properties,
    "equivalent_pipe_resistance_series": calculate_equivalent_pipe_resistance_series,
    "equivalent_pipe_resistance_parallel": calculate_equivalent_pipe_resistance_parallel,
    "hydrostatic_pressure": calculate_hydrostatic_pressure,
    "continuity": calculate_continuity,
    "bernoulli": calculate_bernoulli,
    "reynolds_number": calculate_reynolds_number,
    "flow_regime": classify_flow_regime,
    "darcy_friction_factor": calculate_darcy_friction_factor,
    "darcy_weisbach_head_loss": calculate_darcy_weisbach_head_loss,
    "minor_head_loss": calculate_minor_head_loss,
    "combined_pipe_head_loss": calculate_combined_pipe_head_loss,
    "pipe_network": calculate_pipe_network,
}


FLUID_DEFAULTS = {
    "fluid_properties": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        "reference_density_kg_m3": REFERENCE_WATER_DENSITY_KG_M3,
    },
    "equivalent_pipe_resistance_series": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "equivalent_pipe_resistance_parallel": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "minor_head_loss": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "combined_pipe_head_loss": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "hydrostatic_pressure": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        "surface_gauge_pressure_pa": 0.0,
    },
    "darcy_weisbach_head_loss": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "darcy_friction_factor": {},
    "reynolds_number": {},
    "flow_regime": {},
    "continuity": {},
    "bernoulli": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        "pump_head_m": 0.0,
        "turbine_head_m": 0.0,
        "head_loss_m": 0.0,
    },
    "pipe_network": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        "head_tolerance_m": 1e-8,
        "flow_tolerance_m3_s": 1e-9,
        "max_iterations": 10000,
    },
}


FLUID_STRICTLY_POSITIVE = {
    "reynolds_number": {
        "density_kg_m3",
        "characteristic_diameter_m",
        "dynamic_viscosity_pa_s",
    },
    "minor_head_loss": {
        "density_kg_m3",
        "gravity_m_s2",
    },
    "combined_pipe_head_loss": {
        "darcy_friction_factor",
        "pipe_length_m",
        "pipe_diameter_m",
        "density_kg_m3",
        "gravity_m_s2",
    },
    "darcy_weisbach_head_loss": {
        "darcy_friction_factor",
        "pipe_length_m",
        "pipe_diameter_m",
        "density_kg_m3",
        "gravity_m_s2",
    },
    "darcy_friction_factor": {
        "reynolds_number",
        "pipe_diameter_m",
    },
    "equivalent_pipe_resistance_series": {"gravity_m_s2"},
    "equivalent_pipe_resistance_parallel": {"gravity_m_s2"},
    "flow_regime": set(),
    "fluid_properties": {
        "density_kg_m3",
        "gravity_m_s2",
        "reference_density_kg_m3",
    },
    "hydrostatic_pressure": {
        "density_kg_m3",
        "gravity_m_s2",
    },
    "continuity": {
        "area_m2",
        "density_kg_m3",
    },
    "bernoulli": {
        "density_kg_m3",
        "gravity_m_s2",
    },
    "pipe_network": {
        "gravity_m_s2",
        "head_tolerance_m",
        "flow_tolerance_m3_s",
        "max_iterations",
    },
}


def _get_fluid_specifications(
    method: str,
    parameters: dict[str, Any],
) -> tuple[ParameterSpec, ...]:
    """Build strict parameter specifications for variable pipe counts."""

    specifications = FLUID_SPECIFICATIONS[method]

    if method not in {
        "equivalent_pipe_resistance_series",
        "equivalent_pipe_resistance_parallel",
    }:
        return specifications

    pipe_count = parameters.get("pipe_count")

    if (
        isinstance(pipe_count, bool)
        or not is_finite_number(pipe_count)
        or int(pipe_count) != pipe_count
        or not 2 <= pipe_count <= 5
    ):
        return specifications

    dynamic_specifications = tuple(
        ParameterSpec(
            f"pipe_{index}_{field}",
            numeric=True,
            minimum=0.0,
        )
        for index in range(1, int(pipe_count) + 1)
        for field in ("friction_factor", "length_m", "diameter_m")
    )

    return specifications + dynamic_specifications


def _rejected(
    method: str,
    parameter: str,
    code: str,
    message: str,
) -> FluidQualityReport:
    return FluidQualityReport(
        status="REJECTED",
        method=method,
        validation=ValidationReport(
            valid=False,
            issues=(ValidationIssue(parameter, code, message),),
        ),
    )


def _validate_pipe_network_inputs(
    parameters: dict[str, Any],
) -> list[ValidationIssue]:
    """Validate the structure and physical inputs of a pipe network."""

    issues: list[ValidationIssue] = []

    def add_issue(name: str, code: str, message: str) -> None:
        issues.append(ValidationIssue(name, code, message))

    nodes = parameters.get("nodes")
    pipes = parameters.get("pipes")

    if not isinstance(nodes, list):
        add_issue("nodes", "invalid_type", "Nodes must be supplied as a list.")
        nodes = []
    elif not 2 <= len(nodes) <= 50:
        add_issue("nodes", "invalid_count", "A network must contain between 2 and 50 nodes.")

    if not isinstance(pipes, list):
        add_issue("pipes", "invalid_type", "Pipes must be supplied as a list.")
        pipes = []
    elif not 1 <= len(pipes) <= 100:
        add_issue("pipes", "invalid_count", "A network must contain between 1 and 100 pipes.")

    node_ids: set[str] = set()
    boundary_ids: set[str] = set()

    allowed_node_keys = {"id", "fixed_head_m", "demand_m3_s"}

    for index, node in enumerate(nodes):
        label = f"nodes[{index}]"

        if not isinstance(node, dict):
            add_issue(label, "invalid_type", "Each node must be a dictionary.")
            continue

        unknown = set(node) - allowed_node_keys
        if unknown:
            add_issue(label, "unknown_field", f"Unsupported node fields: {unknown!r}.")

        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            add_issue(f"{label}.id", "invalid_id", "Node ID must be a non-empty string.")
        elif node_id in node_ids:
            add_issue(f"{label}.id", "duplicate_id", f"Duplicate node ID: {node_id!r}.")
        else:
            node_ids.add(node_id)

        has_head = "fixed_head_m" in node
        has_demand = "demand_m3_s" in node

        if has_head == has_demand:
            add_issue(
                label,
                "invalid_node_type",
                "Each node must specify exactly one of fixed_head_m or demand_m3_s.",
            )

        for field in ("fixed_head_m", "demand_m3_s"):
            if field in node:
                if not is_finite_number(node[field]):
                    add_issue(
                        f"{label}.{field}",
                        "not_finite",
                        f"{field} must be a finite numeric value.",
                    )

        if has_head and is_finite_number(node.get("fixed_head_m")):
            if isinstance(node_id, str) and node_id.strip():
                boundary_ids.add(node_id)

    allowed_pipe_keys = {
        "id",
        "start_node",
        "end_node",
        "friction_factor",
        "length_m",
        "diameter_m",
        "loss_coefficient",
        "pump_shutoff_head_m",
        "pump_curve_coefficient_s2_per_m5",
    }

    pipe_ids: set[str] = set()
    adjacency: dict[str, set[str]] = {
        node_id: set() for node_id in node_ids
    }

    for index, pipe in enumerate(pipes):
        label = f"pipes[{index}]"

        if not isinstance(pipe, dict):
            add_issue(label, "invalid_type", "Each pipe must be a dictionary.")
            continue

        unknown = set(pipe) - allowed_pipe_keys
        if unknown:
            add_issue(label, "unknown_field", f"Unsupported pipe fields: {unknown!r}.")

        pipe_id = pipe.get("id")
        if not isinstance(pipe_id, str) or not pipe_id.strip():
            add_issue(f"{label}.id", "invalid_id", "Pipe ID must be a non-empty string.")
        elif pipe_id in pipe_ids:
            add_issue(f"{label}.id", "duplicate_id", f"Duplicate pipe ID: {pipe_id!r}.")
        else:
            pipe_ids.add(pipe_id)

        start = pipe.get("start_node")
        end = pipe.get("end_node")

        for field, endpoint in (("start_node", start), ("end_node", end)):
            if not isinstance(endpoint, str) or not endpoint.strip():
                add_issue(
                    f"{label}.{field}",
                    "invalid_endpoint",
                    f"{field} must be a non-empty node ID.",
                )
            elif endpoint not in node_ids:
                add_issue(
                    f"{label}.{field}",
                    "unknown_node",
                    f"Unknown node ID: {endpoint!r}.",
                )

        if (
            isinstance(start, str)
            and isinstance(end, str)
            and start in node_ids
            and end in node_ids
        ):
            if start == end:
                add_issue(label, "self_loop", "A pipe cannot connect a node to itself.")
            else:
                adjacency[start].add(end)
                adjacency[end].add(start)

        for field in ("friction_factor", "length_m", "diameter_m"):
            value = pipe.get(field)

            if not is_finite_number(value):
                add_issue(
                    f"{label}.{field}",
                    "not_numeric",
                    f"{field} must be a finite numeric value.",
                )
            elif value <= 0:
                add_issue(
                    f"{label}.{field}",
                    "not_positive",
                    f"{field} must be greater than zero.",
                )

        if "loss_coefficient" in pipe:
            value = pipe["loss_coefficient"]
            if not is_finite_number(value):
                add_issue(
                    f"{label}.loss_coefficient",
                    "not_numeric",
                    "loss_coefficient must be a finite numeric value.",
                )
            elif value < 0:
                add_issue(
                    f"{label}.loss_coefficient",
                    "below_minimum",
                    "loss_coefficient must be non-negative.",
                )

        pump_head_present = "pump_shutoff_head_m" in pipe
        pump_coefficient_present = (
            "pump_curve_coefficient_s2_per_m5" in pipe
        )

        if pump_head_present != pump_coefficient_present:
            add_issue(
                label,
                "incomplete_pump_curve",
                "Pump shut-off head and pump curve coefficient "
                "must be supplied together.",
            )

        if pump_head_present:
            value = pipe["pump_shutoff_head_m"]
            if not is_finite_number(value):
                add_issue(
                    f"{label}.pump_shutoff_head_m",
                    "not_numeric",
                    "pump_shutoff_head_m must be a finite numeric value.",
                )
            elif value <= 0:
                add_issue(
                    f"{label}.pump_shutoff_head_m",
                    "not_positive",
                    "pump_shutoff_head_m must be greater than zero.",
                )

        if pump_coefficient_present:
            value = pipe["pump_curve_coefficient_s2_per_m5"]
            if not is_finite_number(value):
                add_issue(
                    f"{label}.pump_curve_coefficient_s2_per_m5",
                    "not_numeric",
                    "pump_curve_coefficient_s2_per_m5 "
                    "must be a finite numeric value.",
                )
            elif value < 0:
                add_issue(
                    f"{label}.pump_curve_coefficient_s2_per_m5",
                    "below_minimum",
                    "pump_curve_coefficient_s2_per_m5 must be non-negative.",
                )

    # Every connected component must contain a fixed-head boundary.
    visited: set[str] = set()

    for node_id in node_ids:
        if node_id in visited:
            continue

        component: set[str] = set()
        stack = [node_id]

        while stack:
            current = stack.pop()
            if current in visited:
                continue

            visited.add(current)
            component.add(current)
            stack.extend(adjacency[current] - visited)

        if not component.intersection(boundary_ids):
            add_issue(
                "nodes",
                "missing_boundary",
                f"Connected component {sorted(component)!r} "
                "must contain at least one fixed-head boundary node.",
            )

    if not pipes or not nodes:
        # The count and type errors above already explain the missing inputs.
        pass

    return issues


def calculate_fluid_quantity(
    method: str,
    parameters: dict[str, Any],
) -> FluidQualityReport:
    """Validate, calculate and independently verify a fluid result."""

    if (
        not isinstance(method, str)
        or method not in FLUID_SPECIFICATIONS
    ):
        return _rejected(
            str(method),
            "method",
            "unsupported_method",
            f"Unsupported fluid mechanics method: {method}",
        )

    if not isinstance(parameters, dict):
        return _rejected(
            method,
            "parameters",
            "invalid_type",
            "Parameters must be supplied as a dictionary.",
        )

    specifications = _get_fluid_specifications(method, parameters)

    validation = validate_parameters(
        parameters,
        specifications,
        reject_unknown=True,
    )

    optional_names = {
        specification.name
        for specification in specifications
        if not specification.required
    }

    issues = list(validation.issues)
    for name in optional_names:
        if name in parameters and parameters[name] is None:
            issues.append(
                ValidationIssue(
                    name,
                    "invalid_type",
                    f"Optional parameter '{name}' cannot be null when supplied.",
                )
            )

    if method == "combined_pipe_head_loss" and "loss_coefficients" in parameters:
        coefficients = parameters["loss_coefficients"]

        if not isinstance(coefficients, list):
            issues.append(
                ValidationIssue(
                    "loss_coefficients",
                    "invalid_type",
                    "Loss coefficients must be supplied as a list of numbers.",
                )
            )
        else:
            for index, coefficient in enumerate(coefficients):
                parameter_name = f"loss_coefficients[{index}]"

                if isinstance(coefficient, bool) or not isinstance(
                    coefficient, (int, float)
                ):
                    issues.append(
                        ValidationIssue(
                            parameter_name,
                            "not_numeric",
                            f"'{parameter_name}' must be a numeric value.",
                        )
                    )
                elif not is_finite_number(coefficient):
                    issues.append(
                        ValidationIssue(
                            parameter_name,
                            "not_finite",
                            f"'{parameter_name}' must be finite.",
                        )
                    )
                elif coefficient < 0:
                    issues.append(
                        ValidationIssue(
                            parameter_name,
                            "below_minimum",
                            f"'{parameter_name}' must be non-negative.",
                        )
                    )

    if method == "pipe_network":
        issues.extend(_validate_pipe_network_inputs(parameters))

        max_iterations = parameters.get("max_iterations")

        if (
            isinstance(max_iterations, float)
            and is_finite_number(max_iterations)
        ):
            issues.append(
                ValidationIssue(
                    "max_iterations",
                    "invalid_integer",
                    "max_iterations must be a positive integer.",
                )
            )

    for name in FLUID_STRICTLY_POSITIVE[method]:
        value = parameters.get(name)

        if is_finite_number(value) and value <= 0:
            issues.append(
                ValidationIssue(
                    name,
                    "not_positive",
                    f"Parameter '{name}' must be greater than zero.",
                )
            )


    if method in {
        "equivalent_pipe_resistance_series",
        "equivalent_pipe_resistance_parallel",
    }:
        for name, value in parameters.items():
            if name.startswith("pipe_") and (
                name.endswith("_friction_factor")
                or name.endswith("_length_m")
                or name.endswith("_diameter_m")
            ):
                if is_finite_number(value) and value <= 0:
                    issues.append(
                        ValidationIssue(
                            name,
                            "not_positive",
                            f"Parameter '{name}' must be greater than zero.",
                        )
                    )


    validation = ValidationReport(
        valid=not issues,
        issues=tuple(issues),
    )

    if not validation.valid:
        return FluidQualityReport(
            status="REJECTED",
            method=method,
            validation=validation,
        )

    # Expand optional defaults so the calculator and verifier receive
    # precisely the same explicit inputs.
    effective_parameters = dict(FLUID_DEFAULTS[method])
    effective_parameters.update(parameters)

    try:
        result = FLUID_CALCULATORS[method](**effective_parameters)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return FluidQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            error=f"Calculation error: {exc}",
        )

    try:
        verification = verify_fluid_result(
            method=method,
            parameters=effective_parameters,
            result=result,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return FluidQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            result=result,
            error=f"Verification error: {exc}",
        )

    if not verification.passed:
        failed_checks = [
            check.name
            for check in verification.checks
            if not check.passed
        ]

        return FluidQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            result=result,
            verification=verification,
            error=(
                verification.error
                or "Independent verification failed: "
                + ", ".join(failed_checks)
            ),
        )

    return FluidQualityReport(
        status="PASS",
        method=method,
        validation=validation,
        result=result,
        verification=verification,
    )
