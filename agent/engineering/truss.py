"""Linear-elastic 2D pin-jointed truss analysis using SI units."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.validation import is_finite_number


MAX_NODES = 30
MAX_MEMBERS = 60
MAX_SUPPORTS = 30
MAX_LOADS = 60
PIVOT_TOLERANCE = 1e-12

ASSUMPTIONS = (
    "The structure is a planar, pin-jointed truss.",
    "Members carry axial force only; bending and shear stiffness are ignored.",
    "Material behavior is linear-elastic and member properties are constant.",
    "Displacements and rotations are small; geometric nonlinearity is ignored.",
    "Loads are static and applied only at nodes.",
    "Member self-weight is excluded unless supplied as equivalent nodal loads.",
    "Tension is positive and compression is negative.",
    "The analysis does not check member capacity, buckling, connections, "
    "design-code compliance, or second-order effects.",
)


@dataclass(frozen=True)
class TrussResult:
    """Structured result from a linear-elastic 2D truss analysis."""

    method: str
    nodal_displacements: dict[str, dict[str, float]]
    support_reactions: dict[str, dict[str, float]]
    member_forces: dict[str, dict[str, float]]
    applied_loads: dict[str, dict[str, float]]
    units: dict[str, str]
    assumptions: tuple[str, ...]


def _number(value: Any, name: str) -> float:
    if not is_finite_number(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _check_fields(
    record: dict,
    required: set[str],
    name: str,
) -> None:
    missing = required - set(record)
    unknown = set(record) - required
    if missing:
        raise ValueError(f"{name} is missing required fields: {sorted(missing)}.")
    if unknown:
        raise ValueError(f"{name} has unexpected fields: {sorted(unknown)}.")


def _unique_records(records: Any, name: str, maximum: int) -> dict[str, dict]:
    if not isinstance(records, list):
        raise ValueError(f"{name} must be a list.")
    if len(records) > maximum:
        raise ValueError(f"{name} exceeds the maximum of {maximum} records.")

    indexed = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{name}[{index}] must be an object.")
        fields = {
            "nodes": {"id", "x_m", "y_m"},
            "members": {
                "id", "start_node", "end_node",
                "elastic_modulus_pa", "area_m2",
            },
        }[name]
        _check_fields(record, fields, f"{name}[{index}]")
        identifier = _identifier(record.get("id"), f"{name}[{index}].id")
        if identifier in indexed:
            raise ValueError(f"Duplicate {name} ID: {identifier}.")
        indexed[identifier] = record
    return indexed


def _solve_linear_system(
    matrix: list[list[float]],
    rhs: list[float],
) -> list[float]:
    """Solve a dense system using scaled partial-pivot Gaussian elimination."""

    size = len(rhs)
    if size == 0:
        return []

    scale = max(
        (abs(value) for row in matrix for value in row),
        default=0.0,
    )
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("The restrained truss stiffness matrix is singular.")

    augmented = [
        [value / scale for value in row] + [rhs[index] / scale]
        for index, row in enumerate(matrix)
    ]
    if not all(
        math.isfinite(value)
        for row in augmented
        for value in row
    ):
        raise ArithmeticError(
            "The normalized truss system contains non-finite values."
        )

    for column in range(size):
        pivot_row = max(
            range(column, size),
            key=lambda row: abs(augmented[row][column]),
        )
        pivot = augmented[pivot_row][column]

        if not math.isfinite(pivot) or abs(pivot) <= PIVOT_TOLERANCE:
            raise ValueError(
                "The truss is unstable or numerically singular; "
                "check supports, connectivity, and member geometry."
            )

        if pivot_row != column:
            augmented[column], augmented[pivot_row] = (
                augmented[pivot_row],
                augmented[column],
            )

        pivot = augmented[column][column]
        for entry in range(column, size + 1):
            augmented[column][entry] /= pivot
            if not math.isfinite(augmented[column][entry]):
                raise ArithmeticError(
                    "Gaussian elimination produced a non-finite value."
                )

        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            for entry in range(column, size + 1):
                augmented[row][entry] -= (
                    factor * augmented[column][entry]
                )
                if not math.isfinite(augmented[row][entry]):
                    raise ArithmeticError(
                        "Gaussian elimination produced a non-finite value."
                    )

    solution = [augmented[row][size] for row in range(size)]
    if not all(math.isfinite(value) for value in solution):
        raise ArithmeticError("The truss solution contains non-finite values.")
    return solution


def analyze_2d_truss(parameters: dict[str, Any]) -> TrussResult:
    """Analyse a stable, linear-elastic 2D pin-jointed truss.

    Input collections:
      nodes: id, x_m, y_m
      members: id, start_node, end_node, elastic_modulus_pa, area_m2
      supports: node_id, restrain_ux, restrain_uy
      loads: node_id, fx_n, fy_n

    Multiple load records may act at the same node. Support records must
    identify at least one restrained degree of freedom.
    """

    if not isinstance(parameters, dict):
        raise ValueError("parameters must be an object.")

    allowed = {"nodes", "members", "supports", "loads"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ValueError(f"Unexpected parameters: {sorted(unknown)}.")

    missing = allowed - set(parameters)
    if missing:
        raise ValueError(f"Missing required collections: {sorted(missing)}.")

    nodes = _unique_records(parameters["nodes"], "nodes", MAX_NODES)
    members = _unique_records(parameters["members"], "members", MAX_MEMBERS)

    if len(nodes) < 2:
        raise ValueError("At least two nodes are required.")
    if not members:
        raise ValueError("At least one member is required.")

    coordinates = {}
    for node_id, node in nodes.items():
        x = _number(node.get("x_m"), f"node {node_id} x_m")
        y = _number(node.get("y_m"), f"node {node_id} y_m")
        coordinates[node_id] = (x, y)

    supports = parameters["supports"]
    if not isinstance(supports, list) or len(supports) > MAX_SUPPORTS:
        raise ValueError(
            f"supports must be a list of at most {MAX_SUPPORTS} records."
        )

    restrained = set()
    support_nodes = set()
    for index, support in enumerate(supports):
        if not isinstance(support, dict):
            raise ValueError(f"supports[{index}] must be an object.")
        _check_fields(
            support,
            {"node_id", "restrain_ux", "restrain_uy"},
            f"supports[{index}]",
        )
        node_id = _identifier(
            support.get("node_id"),
            f"supports[{index}].node_id",
        )
        if node_id not in nodes:
            raise ValueError(f"Support references unknown node {node_id}.")
        if node_id in support_nodes:
            raise ValueError(f"Duplicate support record for node {node_id}.")
        support_nodes.add(node_id)

        ux = support.get("restrain_ux")
        uy = support.get("restrain_uy")
        if type(ux) is not bool or type(uy) is not bool:
            raise ValueError("Support restraint flags must be Booleans.")
        if not ux and not uy:
            raise ValueError(
                f"Support at node {node_id} must restrain at least one DOF."
            )
        if ux:
            restrained.add((node_id, 0))
        if uy:
            restrained.add((node_id, 1))

    if not restrained:
        raise ValueError("At least one restrained degree of freedom is required.")

    loads = parameters["loads"]
    if not isinstance(loads, list) or len(loads) > MAX_LOADS:
        raise ValueError(
            f"loads must be a list of at most {MAX_LOADS} records."
        )

    applied = {
        node_id: [0.0, 0.0]
        for node_id in nodes
    }
    for index, load in enumerate(loads):
        if not isinstance(load, dict):
            raise ValueError(f"loads[{index}] must be an object.")
        _check_fields(
            load,
            {"node_id", "fx_n", "fy_n"},
            f"loads[{index}]",
        )
        node_id = _identifier(
            load.get("node_id"),
            f"loads[{index}].node_id",
        )
        if node_id not in nodes:
            raise ValueError(f"Load references unknown node {node_id}.")
        fx = _number(load.get("fx_n"), f"loads[{index}].fx_n")
        fy = _number(load.get("fy_n"), f"loads[{index}].fy_n")
        applied[node_id][0] += fx
        applied[node_id][1] += fy
        if not all(math.isfinite(value) for value in applied[node_id]):
            raise ArithmeticError(
                f"Accumulated loads at node {node_id} exceed the numeric range."
            )

    node_ids = list(nodes)
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    dof_count = 2 * len(node_ids)

    global_stiffness = [
        [0.0 for _ in range(dof_count)]
        for _ in range(dof_count)
    ]

    member_geometry = {}
    for member_id, member in members.items():
        start = _identifier(
            member.get("start_node"),
            f"member {member_id} start_node",
        )
        end = _identifier(
            member.get("end_node"),
            f"member {member_id} end_node",
        )
        if start not in nodes or end not in nodes:
            raise ValueError(
                f"Member {member_id} references an unknown node."
            )
        if start == end:
            raise ValueError(f"Member {member_id} cannot connect a node to itself.")

        youngs_modulus = _number(
            member.get("elastic_modulus_pa"),
            f"member {member_id} elastic_modulus_pa",
        )
        area = _number(member.get("area_m2"), f"member {member_id} area_m2")
        if youngs_modulus <= 0 or area <= 0:
            raise ValueError(
                f"Member {member_id} requires positive modulus and area."
            )

        x1, y1 = coordinates[start]
        x2, y2 = coordinates[end]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if not math.isfinite(length) or length <= 0:
            raise ValueError(f"Member {member_id} has zero or invalid length.")

        cosine, sine = dx / length, dy / length
        axial_rigidity = youngs_modulus * (area / length)
        if not math.isfinite(axial_rigidity) or axial_rigidity <= 0:
            raise ArithmeticError(
                f"Member {member_id} stiffness is outside the numeric range."
            )

        direction = (cosine, sine, -cosine, -sine)
        local = [
            [axial_rigidity * a * b for b in direction]
            for a in direction
        ]
        dofs = (
            2 * node_index[start],
            2 * node_index[start] + 1,
            2 * node_index[end],
            2 * node_index[end] + 1,
        )

        for row in range(4):
            for column in range(4):
                global_row = dofs[row]
                global_column = dofs[column]
                accumulated = (
                    global_stiffness[global_row][global_column]
                    + local[row][column]
                )
                if not math.isfinite(accumulated):
                    raise ArithmeticError(
                        "Global truss stiffness exceeds the numeric range "
                        f"at member {member_id}."
                    )
                global_stiffness[global_row][global_column] = accumulated

        member_geometry[member_id] = {
            "start": start,
            "end": end,
            "length_m": length,
            "cosine": cosine,
            "sine": sine,
            "axial_rigidity_n": youngs_modulus * (area / length),
            "dofs": dofs,
        }

    force_vector = [0.0] * dof_count
    for node_id, (fx, fy) in applied.items():
        index = 2 * node_index[node_id]
        force_vector[index] = fx
        force_vector[index + 1] = fy

    free_dofs = [
        dof
        for node_id in node_ids
        for dof in (2 * node_index[node_id], 2 * node_index[node_id] + 1)
        if (node_id, dof % 2) not in restrained
    ]

    reduced_matrix = [
        [global_stiffness[row][column] for column in free_dofs]
        for row in free_dofs
    ]
    reduced_rhs = [force_vector[dof] for dof in free_dofs]
    free_displacements = _solve_linear_system(reduced_matrix, reduced_rhs)

    displacement = [0.0] * dof_count
    for dof, value in zip(free_dofs, free_displacements):
        displacement[dof] = value

    internal_force = [
        sum(
            global_stiffness[row][column] * displacement[column]
            for column in range(dof_count)
        )
        for row in range(dof_count)
    ]
    reactions = [
        internal_force[dof] - force_vector[dof]
        for dof in range(dof_count)
    ]

    if not all(math.isfinite(value) for value in internal_force + reactions):
        raise ArithmeticError("The truss solution contains non-finite forces.")

    nodal_displacements = {}
    support_reactions = {}
    applied_loads = {}

    for node_id in node_ids:
        index = 2 * node_index[node_id]
        nodal_displacements[node_id] = {
            "ux_m": displacement[index],
            "uy_m": displacement[index + 1],
        }
        applied_loads[node_id] = {
            "fx_n": applied[node_id][0],
            "fy_n": applied[node_id][1],
        }
        rx = reactions[index] if (node_id, 0) in restrained else 0.0
        ry = reactions[index + 1] if (node_id, 1) in restrained else 0.0
        if (node_id, 0) in restrained or (node_id, 1) in restrained:
            support_reactions[node_id] = {"rx_n": rx, "ry_n": ry}

    member_forces = {}
    for member_id, geometry in member_geometry.items():
        dofs = geometry["dofs"]
        c, s = geometry["cosine"], geometry["sine"]
        extension = (
            -c * displacement[dofs[0]]
            -s * displacement[dofs[1]]
            +c * displacement[dofs[2]]
            +s * displacement[dofs[3]]
        )
        axial_force = geometry["axial_rigidity_n"] * extension
        if not math.isfinite(axial_force):
            raise ArithmeticError(
                f"Member {member_id} force is outside the numeric range."
            )
        member_forces[member_id] = {
            "axial_force_n": axial_force,
            "length_m": geometry["length_m"],
        }

    return TrussResult(
        method="linear_elastic_2d_truss_matrix_stiffness",
        nodal_displacements=nodal_displacements,
        support_reactions=support_reactions,
        member_forces=member_forces,
        applied_loads=applied_loads,
        units={
            "ux_m": "m",
            "uy_m": "m",
            "rx_n": "N",
            "ry_n": "N",
            "fx_n": "N",
            "fy_n": "N",
            "axial_force_n": "N",
            "length_m": "m",
        },
        assumptions=ASSUMPTIONS,
    )
