"""Independent verification of linear-elastic 2D truss analysis."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.truss import ASSUMPTIONS, TrussResult
from agent.engineering.validation import (
    INDEPENDENT_VERIFICATION_REL_TOLERANCE,
    is_finite_number,
)


@dataclass(frozen=True)
class TrussVerificationCheck:
    name: str
    passed: bool
    actual: float | str | None
    expected: float | str | None
    residual: float | None


@dataclass(frozen=True)
class TrussVerificationReport:
    passed: bool
    checks: tuple[TrussVerificationCheck, ...]

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(
            check.name for check in self.checks if not check.passed
        )


def _numeric_check(
    name: str,
    actual: Any,
    expected: float,
) -> TrussVerificationCheck:
    if not is_finite_number(actual) or not math.isfinite(expected):
        return TrussVerificationCheck(name, False, None, expected, None)

    residual = abs(float(actual) - expected)
    passed = math.isclose(
        float(actual),
        expected,
        rel_tol=INDEPENDENT_VERIFICATION_REL_TOLERANCE,
        abs_tol=1e-9,
    )
    return TrussVerificationCheck(
        name, passed, float(actual), expected, residual
    )


def _equilibrium_check(
    name: str,
    residual: float,
    force_scale: float,
) -> TrussVerificationCheck:
    if not math.isfinite(residual) or not math.isfinite(force_scale):
        return TrussVerificationCheck(name, False, None, 0.0, None)

    tolerance = max(
        1e-9,
        INDEPENDENT_VERIFICATION_REL_TOLERANCE * max(1.0, force_scale),
    )
    return TrussVerificationCheck(
        name,
        abs(residual) <= tolerance,
        residual,
        0.0,
        abs(residual),
    )


def _moment_equilibrium_check(
    residual: float,
    moment_scale: float,
) -> TrussVerificationCheck:
    name = "global_moment_equilibrium"
    if not math.isfinite(residual) or not math.isfinite(moment_scale):
        return TrussVerificationCheck(name, False, None, 0.0, None)

    tolerance = max(
        1e-9,
        INDEPENDENT_VERIFICATION_REL_TOLERANCE * max(1.0, moment_scale),
    )
    return TrussVerificationCheck(
        name,
        abs(residual) <= tolerance,
        residual,
        0.0,
        abs(residual),
    )


def _text_check(
    name: str,
    actual: Any,
    expected: str,
) -> TrussVerificationCheck:
    return TrussVerificationCheck(
        name,
        actual == expected,
        actual if isinstance(actual, str) else None,
        expected,
        None,
    )


def _keys_check(
    name: str,
    actual: Any,
    expected: set[str],
) -> TrussVerificationCheck:
    valid = isinstance(actual, dict) and set(actual) == expected
    actual_text = (
        ",".join(sorted(actual))
        if isinstance(actual, dict)
        and all(isinstance(key, str) for key in actual)
        else None
    )
    return TrussVerificationCheck(
        name,
        valid,
        actual_text,
        ",".join(sorted(expected)),
        None,
    )


def verify_2d_truss(
    parameters: dict[str, Any],
    result: TrussResult,
) -> TrussVerificationReport:
    """Verify member constitutive response and global nodal equilibrium.

    This verifier does not call the analysis solver or use its assembled
    stiffness matrix. It independently reconstructs member forces from
    reported displacements and checks equilibrium at every node.
    """

    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dictionary.")
    if not isinstance(result, TrussResult):
        raise TypeError("result must be a TrussResult.")

    expected_top_level = {"nodes", "members", "supports", "loads"}
    if set(parameters) != expected_top_level:
        raise ValueError("Unexpected or missing truss input collections.")

    def records(value: Any, name: str, id_field: str = "id") -> dict[str, dict]:
        if not isinstance(value, list):
            raise ValueError(f"{name} must be a list.")
        indexed = {}
        for index, item in enumerate(value):
            if not isinstance(item, dict):
                raise ValueError(f"{name}[{index}] must be an object.")
            identifier = item.get(id_field)
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError(f"{name}[{index}] has an invalid identifier.")
            if identifier in indexed:
                raise ValueError(f"Duplicate {name} identifier: {identifier}.")
            indexed[identifier] = item
        return indexed

    nodes = records(parameters["nodes"], "nodes")
    members = records(parameters["members"], "members")

    if not nodes or not members:
        raise ValueError("Truss verification requires nodes and members.")

    for node_id, node in nodes.items():
        if set(node) != {"id", "x_m", "y_m"}:
            raise ValueError(f"Invalid fields for node {node_id}.")
        if not is_finite_number(node["x_m"]) or not is_finite_number(node["y_m"]):
            raise ValueError(f"Node {node_id} coordinates must be finite.")

    for member_id, member in members.items():
        if set(member) != {
            "id", "start_node", "end_node",
            "elastic_modulus_pa", "area_m2",
        }:
            raise ValueError(f"Invalid fields for member {member_id}.")
        if member["start_node"] not in nodes or member["end_node"] not in nodes:
            raise ValueError(f"Member {member_id} references an unknown node.")
        if member["start_node"] == member["end_node"]:
            raise ValueError(f"Member {member_id} has identical end nodes.")
        for field in ("elastic_modulus_pa", "area_m2"):
            if not is_finite_number(member[field]) or member[field] <= 0:
                raise ValueError(f"Member {member_id} has invalid {field}.")

    support_records = parameters["supports"]
    if not isinstance(support_records, list):
        raise ValueError("supports must be a list.")

    restrained = set()
    support_nodes = set()
    for support in support_records:
        if not isinstance(support, dict) or set(support) != {
            "node_id", "restrain_ux", "restrain_uy",
        }:
            raise ValueError("Invalid support record.")
        node_id = support["node_id"]
        if node_id not in nodes or node_id in support_nodes:
            raise ValueError("Invalid or duplicate support node.")
        if type(support["restrain_ux"]) is not bool or type(support["restrain_uy"]) is not bool:
            raise ValueError("Support restraint flags must be Booleans.")
        if not support["restrain_ux"] and not support["restrain_uy"]:
            raise ValueError("Support must restrain at least one DOF.")
        support_nodes.add(node_id)
        if support["restrain_ux"]:
            restrained.add((node_id, 0))
        if support["restrain_uy"]:
            restrained.add((node_id, 1))

    applied = {node_id: [0.0, 0.0] for node_id in nodes}
    if not isinstance(parameters["loads"], list):
        raise ValueError("loads must be a list.")
    for load in parameters["loads"]:
        if not isinstance(load, dict) or set(load) != {
            "node_id", "fx_n", "fy_n",
        }:
            raise ValueError("Invalid load record.")
        node_id = load["node_id"]
        if node_id not in nodes:
            raise ValueError("Load references an unknown node.")
        for index, field in enumerate(("fx_n", "fy_n")):
            if not is_finite_number(load[field]):
                raise ValueError(f"Load {field} must be finite.")
            applied[node_id][index] += float(load[field])
            if not math.isfinite(applied[node_id][index]):
                raise ArithmeticError("Accumulated load exceeds numeric range.")

    checks = [
        _text_check(
            "method",
            result.method,
            "linear_elastic_2d_truss_matrix_stiffness",
        ),
        _keys_check("nodal_displacement_nodes", result.nodal_displacements, set(nodes)),
        _keys_check("support_reaction_nodes", result.support_reactions, {
            node_id for node_id in support_nodes
            if (node_id, 0) in restrained or (node_id, 1) in restrained
        }),
        _keys_check("member_force_ids", result.member_forces, set(members)),
        _keys_check("applied_load_nodes", result.applied_loads, set(nodes)),
    ]

    expected_units = {
        "ux_m": "m", "uy_m": "m",
        "rx_n": "N", "ry_n": "N",
        "fx_n": "N", "fy_n": "N",
        "axial_force_n": "N", "length_m": "m",
    }
    checks.append(
        _keys_check("unit_keys", result.units, set(expected_units))
    )
    if isinstance(result.units, dict):
        for name, unit in expected_units.items():
            checks.append(_text_check(f"unit_{name}", result.units.get(name), unit))
    else:
        for name in expected_units:
            checks.append(_text_check(f"unit_{name}", None, expected_units[name]))

    checks.append(
        TrussVerificationCheck(
            "assumptions",
            result.assumptions == ASSUMPTIONS,
            None,
            None,
            None,
        )
    )

    displacements = result.nodal_displacements
    reactions = result.support_reactions
    reported_loads = result.applied_loads
    reported_members = result.member_forces

    if not isinstance(displacements, dict) or set(displacements) != set(nodes):
        raise ValueError("Result has invalid nodal displacement coverage.")
    if not isinstance(reactions, dict):
        raise ValueError("Result support reactions must be a dictionary.")
    if not isinstance(reported_loads, dict) or set(reported_loads) != set(nodes):
        raise ValueError("Result has invalid applied-load coverage.")
    if not isinstance(reported_members, dict) or set(reported_members) != set(members):
        raise ValueError("Result has invalid member-force coverage.")

    nodal_internal = {node_id: [0.0, 0.0] for node_id in nodes}
    nodal_force_scale = {node_id: [0.0, 0.0] for node_id in nodes}

    for node_id, values in displacements.items():
        if not isinstance(values, dict) or set(values) != {"ux_m", "uy_m"}:
            raise ValueError(f"Invalid displacement result for node {node_id}.")
        for field in ("ux_m", "uy_m"):
            if not is_finite_number(values[field]):
                raise ValueError(f"Non-finite displacement at node {node_id}.")

        for dof, field in enumerate(("ux_m", "uy_m")):
            if (node_id, dof) in restrained:
                checks.append(
                    _numeric_check(
                        f"restrained_{node_id}_{field}",
                        values[field],
                        0.0,
                    )
                )

        reported_node_load = reported_loads[node_id]
        if not isinstance(reported_node_load, dict) or set(reported_node_load) != {
            "fx_n", "fy_n",
        }:
            raise ValueError(f"Invalid reported load at node {node_id}.")

        for index, field in enumerate(("fx_n", "fy_n")):
            if not is_finite_number(reported_node_load[field]):
                raise ValueError(f"Invalid reported load at node {node_id}.")
            checks.append(
                _numeric_check(
                    f"applied_load_{node_id}_{field}",
                    reported_loads[node_id][field],
                    applied[node_id][index],
                )
            )

    for member_id, member in members.items():
        start = member["start_node"]
        end = member["end_node"]
        x1, y1 = float(nodes[start]["x_m"]), float(nodes[start]["y_m"])
        x2, y2 = float(nodes[end]["x_m"]), float(nodes[end]["y_m"])
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if not math.isfinite(length) or length <= 0:
            raise ValueError(f"Member {member_id} has invalid length.")

        cosine, sine = dx / length, dy / length
        extension = (
            cosine * (displacements[end]["ux_m"] - displacements[start]["ux_m"])
            + sine * (displacements[end]["uy_m"] - displacements[start]["uy_m"])
        )
        expected_force = (
            float(member["elastic_modulus_pa"])
            * (float(member["area_m2"]) / length)
            * extension
        )
        if not math.isfinite(expected_force):
            raise ArithmeticError(f"Member {member_id} verification overflow.")

        reported = reported_members[member_id]
        if not isinstance(reported, dict) or set(reported) != {
            "axial_force_n", "length_m",
        }:
            raise ValueError(f"Invalid force result for member {member_id}.")

        checks.append(
            _numeric_check(
                f"member_{member_id}_axial_force",
                reported["axial_force_n"],
                expected_force,
            )
        )
        checks.append(
            _numeric_check(
                f"member_{member_id}_length",
                reported["length_m"],
                length,
            )
        )

        force_x = expected_force * cosine
        force_y = expected_force * sine
        nodal_internal[start][0] -= force_x
        nodal_internal[start][1] -= force_y
        nodal_internal[end][0] += force_x
        nodal_internal[end][1] += force_y

        nodal_force_scale[start][0] += abs(force_x)
        nodal_force_scale[start][1] += abs(force_y)
        nodal_force_scale[end][0] += abs(force_x)
        nodal_force_scale[end][1] += abs(force_y)
        if not all(
            math.isfinite(value)
            for node_scale in (nodal_internal[start], nodal_internal[end],
                               nodal_force_scale[start], nodal_force_scale[end])
            for value in node_scale
        ):
            raise ArithmeticError("Nodal force accumulation exceeds numeric range.")

    expected_reaction_nodes = {
        node_id for node_id in support_nodes
        if (node_id, 0) in restrained or (node_id, 1) in restrained
    }
    if set(reactions) != expected_reaction_nodes:
        raise ValueError("Result has invalid support reaction coverage.")

    for node_id in nodes:
        reaction = reactions.get(node_id, {"rx_n": 0.0, "ry_n": 0.0})
        if not isinstance(reaction, dict) or set(reaction) != {"rx_n", "ry_n"}:
            raise ValueError(f"Invalid support reaction at node {node_id}.")

        for index, field in enumerate(("rx_n", "ry_n")):
            value = reaction[field]
            if not is_finite_number(value):
                raise ValueError(f"Non-finite reaction at node {node_id}.")
            if (node_id, index) not in restrained:
                checks.append(
                    _numeric_check(f"unrestrained_reaction_{node_id}_{field}", value, 0.0)
                )
            residual = (
                nodal_internal[node_id][index]
                - applied[node_id][index]
                - value
            )
            force_scale = (
                nodal_force_scale[node_id][index]
                + abs(applied[node_id][index])
                + abs(float(value))
            )
            checks.append(
                _equilibrium_check(
                    f"nodal_equilibrium_{node_id}_{field}",
                    residual,
                    force_scale,
                )
            )

    global_moment = 0.0
    global_moment_scale = 0.0
    for node_id, node in nodes.items():
        x = float(node["x_m"])
        y = float(node["y_m"])
        reaction = reactions.get(node_id, {"rx_n": 0.0, "ry_n": 0.0})
        fx = applied[node_id][0] + float(reaction["rx_n"])
        fy = applied[node_id][1] + float(reaction["ry_n"])

        x_fy = x * fy
        y_fx = y * fx
        if not math.isfinite(x_fy) or not math.isfinite(y_fx):
            raise ArithmeticError("Global moment calculation exceeds numeric range.")

        global_moment += x_fy - y_fx
        global_moment_scale += abs(x_fy) + abs(y_fx)
        if not math.isfinite(global_moment) or not math.isfinite(global_moment_scale):
            raise ArithmeticError("Global moment accumulation exceeds numeric range.")

    checks.append(
        _moment_equilibrium_check(global_moment, global_moment_scale)
    )

    return TrussVerificationReport(
        passed=all(check.passed for check in checks),
        checks=tuple(checks),
    )
