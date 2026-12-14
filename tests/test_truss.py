"""Tests for linear-elastic 2D truss analysis."""

import unittest

from agent.engineering.truss import analyze_2d_truss


def triangle_parameters():
    return {
        "nodes": [
            {"id": "A", "x_m": 0.0, "y_m": 0.0},
            {"id": "B", "x_m": 4.0, "y_m": 0.0},
            {"id": "C", "x_m": 4.0, "y_m": 3.0},
        ],
        "members": [
            {
                "id": "AB",
                "start_node": "A",
                "end_node": "B",
                "elastic_modulus_pa": 200e9,
                "area_m2": 0.01,
            },
            {
                "id": "BC",
                "start_node": "B",
                "end_node": "C",
                "elastic_modulus_pa": 200e9,
                "area_m2": 0.01,
            },
            {
                "id": "AC",
                "start_node": "A",
                "end_node": "C",
                "elastic_modulus_pa": 200e9,
                "area_m2": 0.01,
            },
        ],
        "supports": [
            {"node_id": "A", "restrain_ux": True, "restrain_uy": True},
            {"node_id": "B", "restrain_ux": False, "restrain_uy": True},
        ],
        "loads": [
            {"node_id": "C", "fx_n": 500.0, "fy_n": -1000.0},
        ],
    }


class TestTrussAnalysis(unittest.TestCase):
    def test_stable_triangle_returns_complete_results(self):
        result = analyze_2d_truss(triangle_parameters())

        self.assertEqual(
            result.method,
            "linear_elastic_2d_truss_matrix_stiffness",
        )
        self.assertEqual(set(result.nodal_displacements), {"A", "B", "C"})
        self.assertEqual(set(result.member_forces), {"AB", "BC", "AC"})
        self.assertEqual(set(result.support_reactions), {"A", "B"})
        self.assertEqual(result.units["ux_m"], "m")
        self.assertEqual(result.units["axial_force_n"], "N")

    def test_stable_redundantly_supported_truss_is_solved(self):
        parameters = triangle_parameters()
        parameters["supports"] = [
            {"node_id": "A", "restrain_ux": True, "restrain_uy": True},
            {"node_id": "B", "restrain_ux": True, "restrain_uy": True},
        ]

        result = analyze_2d_truss(parameters)

        self.assertEqual(set(result.support_reactions), {"A", "B"})
        self.assertEqual(result.nodal_displacements["A"]["ux_m"], 0.0)
        self.assertEqual(result.nodal_displacements["B"]["uy_m"], 0.0)

    def test_unloaded_stable_truss_returns_zero_response(self):
        parameters = triangle_parameters()
        parameters["loads"] = []

        result = analyze_2d_truss(parameters)

        for displacement in result.nodal_displacements.values():
            self.assertEqual(displacement["ux_m"], 0.0)
            self.assertEqual(displacement["uy_m"], 0.0)
        for member in result.member_forces.values():
            self.assertEqual(member["axial_force_n"], 0.0)
        for reaction in result.support_reactions.values():
            self.assertEqual(reaction["rx_n"], 0.0)
            self.assertEqual(reaction["ry_n"], 0.0)

    def test_support_displacements_are_zero(self):
        result = analyze_2d_truss(triangle_parameters())

        self.assertEqual(result.nodal_displacements["A"]["ux_m"], 0.0)
        self.assertEqual(result.nodal_displacements["A"]["uy_m"], 0.0)
        self.assertEqual(result.nodal_displacements["B"]["uy_m"], 0.0)

    def test_global_force_equilibrium(self):
        result = analyze_2d_truss(triangle_parameters())

        sum_fx = sum(load["fx_n"] for load in result.applied_loads.values())
        sum_fy = sum(load["fy_n"] for load in result.applied_loads.values())
        sum_fx += sum(r["rx_n"] for r in result.support_reactions.values())
        sum_fy += sum(r["ry_n"] for r in result.support_reactions.values())

        self.assertAlmostEqual(sum_fx, 0.0, places=6)
        self.assertAlmostEqual(sum_fy, 0.0, places=6)

    def test_multiple_load_records_are_summed(self):
        parameters = triangle_parameters()
        parameters["loads"].append(
            {"node_id": "C", "fx_n": 250.0, "fy_n": -500.0}
        )

        result = analyze_2d_truss(parameters)

        self.assertEqual(result.applied_loads["C"]["fx_n"], 750.0)
        self.assertEqual(result.applied_loads["C"]["fy_n"], -1500.0)

    def test_duplicate_node_id_is_rejected(self):
        parameters = triangle_parameters()
        parameters["nodes"].append(parameters["nodes"][0].copy())

        with self.assertRaisesRegex(ValueError, "Duplicate nodes ID"):
            analyze_2d_truss(parameters)

    def test_unknown_member_node_is_rejected(self):
        parameters = triangle_parameters()
        parameters["members"][0]["end_node"] = "MISSING"

        with self.assertRaisesRegex(ValueError, "unknown node"):
            analyze_2d_truss(parameters)

    def test_zero_length_member_is_rejected(self):
        parameters = triangle_parameters()
        parameters["nodes"][1]["x_m"] = 0.0
        parameters["nodes"][1]["y_m"] = 0.0

        with self.assertRaisesRegex(ValueError, "zero or invalid length"):
            analyze_2d_truss(parameters)

    def test_nonpositive_member_properties_are_rejected(self):
        parameters = triangle_parameters()
        parameters["members"][0]["area_m2"] = 0.0

        with self.assertRaisesRegex(ValueError, "positive modulus and area"):
            analyze_2d_truss(parameters)

    def test_non_boolean_support_flags_are_rejected(self):
        parameters = triangle_parameters()
        parameters["supports"][0]["restrain_ux"] = 1

        with self.assertRaisesRegex(ValueError, "must be Booleans"):
            analyze_2d_truss(parameters)

    def test_disconnected_free_node_is_rejected(self):
        parameters = triangle_parameters()
        parameters["nodes"].append(
            {"id": "D", "x_m": 10.0, "y_m": 10.0}
        )

        with self.assertRaisesRegex(ValueError, "unstable or numerically singular"):
            analyze_2d_truss(parameters)

    def test_unrestrained_mechanism_is_rejected(self):
        parameters = triangle_parameters()
        parameters["supports"] = [
            {"node_id": "A", "restrain_ux": True, "restrain_uy": False},
        ]

        with self.assertRaisesRegex(ValueError, "unstable or numerically singular"):
            analyze_2d_truss(parameters)

    def test_extreme_finite_coordinates_that_overflow_length_are_rejected(self):
        parameters = triangle_parameters()
        parameters["nodes"][1]["x_m"] = 1e308
        parameters["nodes"][0]["x_m"] = -1e308

        with self.assertRaisesRegex(ValueError, "zero or invalid length"):
            analyze_2d_truss(parameters)

    def test_member_stiffness_overflow_is_rejected(self):
        parameters = triangle_parameters()
        for member in parameters["members"]:
            member["elastic_modulus_pa"] = 1e308
            member["area_m2"] = 1e100

        with self.assertRaisesRegex(ArithmeticError, "stiffness"):
            analyze_2d_truss(parameters)

    def test_global_stiffness_assembly_overflow_is_rejected(self):
        parameters = triangle_parameters()
        parameters["members"] = [
            {
                "id": f"parallel_{index}",
                "start_node": "A",
                "end_node": "B",
                "elastic_modulus_pa": 1e308,
                "area_m2": 1.0,
            }
            for index in range(8)
        ]

        with self.assertRaisesRegex(ArithmeticError, "Global truss stiffness"):
            analyze_2d_truss(parameters)

    def test_finite_stiffness_survives_overflowing_intermediate_product(self):
        parameters = triangle_parameters()

        scale = 1e199
        for node in parameters["nodes"]:
            node["x_m"] *= scale
            node["y_m"] *= scale

        for member in parameters["members"]:
            member["elastic_modulus_pa"] = 1e200
            member["area_m2"] = 1e200

        parameters["loads"] = [
            {"node_id": "C", "fx_n": 5e99, "fy_n": -1e100},
        ]

        result = analyze_2d_truss(parameters)

        self.assertTrue(
            all(
                abs(values["axial_force_n"]) < float("inf")
                for values in result.member_forces.values()
            )
        )
        self.assertTrue(
            all(
                abs(values["ux_m"]) < float("inf")
                and abs(values["uy_m"]) < float("inf")
                for values in result.nodal_displacements.values()
            )
        )

    def test_normalized_load_overflow_is_rejected(self):
        parameters = triangle_parameters()
        for member in parameters["members"]:
            member["elastic_modulus_pa"] = 1e-200
            member["area_m2"] = 1.0
        parameters["loads"] = [
            {"node_id": "C", "fx_n": 1e200, "fy_n": -1e200},
        ]

        with self.assertRaisesRegex(ArithmeticError, "normalized"):
            analyze_2d_truss(parameters)

    def test_arbitrarily_large_integer_coordinate_is_rejected(self):
        parameters = triangle_parameters()
        parameters["nodes"][1]["x_m"] = 10**10000

        with self.assertRaisesRegex(ValueError, "finite number"):
            analyze_2d_truss(parameters)

    def test_unknown_top_level_parameter_is_rejected(self):
        parameters = triangle_parameters()
        parameters["unexpected"] = 1

        with self.assertRaisesRegex(ValueError, "Unexpected parameters"):
            analyze_2d_truss(parameters)


if __name__ == "__main__":
    unittest.main()
