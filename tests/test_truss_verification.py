"""Tests for independent verification of 2D truss results."""

import unittest
from dataclasses import replace

from agent.engineering.truss import analyze_2d_truss
from agent.verification.truss_checks import verify_2d_truss


def triangle_parameters():
    return {
        "nodes": [
            {"id": "A", "x_m": 0.0, "y_m": 0.0},
            {"id": "B", "x_m": 4.0, "y_m": 0.0},
            {"id": "C", "x_m": 4.0, "y_m": 3.0},
        ],
        "members": [
            {
                "id": "AB", "start_node": "A", "end_node": "B",
                "elastic_modulus_pa": 200e9, "area_m2": 0.01,
            },
            {
                "id": "BC", "start_node": "B", "end_node": "C",
                "elastic_modulus_pa": 200e9, "area_m2": 0.01,
            },
            {
                "id": "AC", "start_node": "A", "end_node": "C",
                "elastic_modulus_pa": 200e9, "area_m2": 0.01,
            },
        ],
        "supports": [
            {"node_id": "A", "restrain_ux": True, "restrain_uy": True},
            {"node_id": "B", "restrain_ux": False, "restrain_uy": True},
        ],
        "loads": [{"node_id": "C", "fx_n": 500.0, "fy_n": -1000.0}],
    }


class TestTrussVerification(unittest.TestCase):
    def setUp(self):
        self.parameters = triangle_parameters()
        self.result = analyze_2d_truss(self.parameters)

    def test_valid_analysis_passes_independent_verification(self):
        report = verify_2d_truss(self.parameters, self.result)

        self.assertTrue(report.passed, report.failed_checks)
        self.assertEqual(report.failed_checks, ())
        self.assertIn(
            "global_moment_equilibrium",
            {check.name for check in report.checks},
        )

    def test_redundantly_supported_truss_passes_independent_verification(self):
        parameters = triangle_parameters()
        parameters["supports"] = [
            {"node_id": "A", "restrain_ux": True, "restrain_uy": True},
            {"node_id": "B", "restrain_ux": True, "restrain_uy": True},
        ]

        result = analyze_2d_truss(parameters)
        report = verify_2d_truss(parameters, result)

        self.assertTrue(report.passed, report.failed_checks)
        self.assertEqual(report.failed_checks, ())
        self.assertAlmostEqual(result.support_reactions["A"]["rx_n"], -500.0)
        self.assertAlmostEqual(result.support_reactions["A"]["ry_n"], -375.0)
        self.assertAlmostEqual(result.support_reactions["B"]["ry_n"], 1375.0)

    def test_report_contains_member_and_nodal_equilibrium_checks(self):
        report = verify_2d_truss(self.parameters, self.result)
        names = {check.name for check in report.checks}

        self.assertIn("member_AB_axial_force", names)
        self.assertIn("member_BC_axial_force", names)
        self.assertIn("member_AC_axial_force", names)
        self.assertIn("nodal_equilibrium_A_rx_n", names)
        self.assertIn("nodal_equilibrium_C_ry_n", names)

    def test_tampered_member_force_fails(self):
        forces = {
            key: value.copy()
            for key, value in self.result.member_forces.items()
        }
        forces["AB"]["axial_force_n"] += 100.0
        altered = replace(self.result, member_forces=forces)

        report = verify_2d_truss(self.parameters, altered)

        self.assertFalse(report.passed)
        self.assertIn("member_AB_axial_force", report.failed_checks)

    def test_finite_stiffness_with_overflowing_intermediate_product_verifies(self):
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
        report = verify_2d_truss(parameters, result)

        self.assertTrue(report.passed, report.failed_checks)
        self.assertEqual(report.failed_checks, ())

    def test_high_magnitude_loads_pass_independent_verification(self):
        parameters = {
            key: value.copy() if isinstance(value, list) else value
            for key, value in self.parameters.items()
        }
        parameters["loads"] = [
            {
                **load,
                "fx_n": load["fx_n"] * 1e12,
                "fy_n": load["fy_n"] * 1e12,
            }
            for load in self.parameters["loads"]
        ]

        result = analyze_2d_truss(parameters)
        report = verify_2d_truss(parameters, result)

        self.assertTrue(report.passed, report.failed_checks)

    def test_high_magnitude_tampered_reaction_fails(self):
        parameters = {
            key: value.copy() if isinstance(value, list) else value
            for key, value in self.parameters.items()
        }
        parameters["loads"] = [
            {
                **load,
                "fx_n": load["fx_n"] * 1e12,
                "fy_n": load["fy_n"] * 1e12,
            }
            for load in self.parameters["loads"]
        ]
        result = analyze_2d_truss(parameters)
        reactions = {
            key: value.copy()
            for key, value in result.support_reactions.items()
        }
        reactions["A"]["rx_n"] += 1e9
        altered = replace(result, support_reactions=reactions)

        report = verify_2d_truss(parameters, altered)

        self.assertFalse(report.passed)
        self.assertIn("nodal_equilibrium_A_rx_n", report.failed_checks)

    def test_tampered_support_reaction_fails(self):
        reactions = {
            key: value.copy()
            for key, value in self.result.support_reactions.items()
        }
        reactions["A"]["rx_n"] += 100.0
        altered = replace(self.result, support_reactions=reactions)

        report = verify_2d_truss(self.parameters, altered)

        self.assertFalse(report.passed)
        self.assertIn("nodal_equilibrium_A_rx_n", report.failed_checks)

    def test_tampered_reaction_fails_global_moment_equilibrium(self):
        reactions = {
            key: value.copy()
            for key, value in self.result.support_reactions.items()
        }
        reactions["B"]["ry_n"] += 100.0
        altered = replace(self.result, support_reactions=reactions)

        report = verify_2d_truss(self.parameters, altered)

        self.assertFalse(report.passed)
        self.assertIn("global_moment_equilibrium", report.failed_checks)

    def test_tampered_displacement_fails(self):
        displacements = {
            key: value.copy()
            for key, value in self.result.nodal_displacements.items()
        }
        displacements["C"]["ux_m"] += 0.001
        altered = replace(self.result, nodal_displacements=displacements)

        report = verify_2d_truss(self.parameters, altered)

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                name.startswith("member_") and name.endswith("_axial_force")
                for name in report.failed_checks
            ),
            report.failed_checks,
        )

    def test_tampered_applied_load_fails(self):
        loads = {
            key: value.copy()
            for key, value in self.result.applied_loads.items()
        }
        loads["C"]["fx_n"] += 100.0
        altered = replace(self.result, applied_loads=loads)

        report = verify_2d_truss(self.parameters, altered)

        self.assertFalse(report.passed)
        self.assertIn("applied_load_C_fx_n", report.failed_checks)

    def test_malformed_nested_applied_load_result_is_rejected(self):
        loads = self.result.applied_loads.copy()
        loads["C"] = None
        altered = replace(self.result, applied_loads=loads)

        with self.assertRaisesRegex(ValueError, "Invalid reported load"):
            verify_2d_truss(self.parameters, altered)

    def test_tampered_unit_fails(self):
        units = self.result.units.copy()
        units["ux_m"] = "mm"
        altered = replace(self.result, units=units)

        report = verify_2d_truss(self.parameters, altered)

        self.assertFalse(report.passed)
        self.assertIn("unit_ux_m", report.failed_checks)

    def test_missing_member_result_is_rejected(self):
        forces = self.result.member_forces.copy()
        del forces["AC"]
        altered = replace(self.result, member_forces=forces)

        with self.assertRaisesRegex(ValueError, "member-force coverage"):
            verify_2d_truss(self.parameters, altered)

    def test_wrong_result_type_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "TrussResult"):
            verify_2d_truss(self.parameters, {})


if __name__ == "__main__":
    unittest.main()
