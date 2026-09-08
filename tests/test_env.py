# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Structural and policy-contract tests for the G1 MuJoCo task."""

from __future__ import annotations

import unittest

import numpy as np

from g1_cup_hold_mujoco import CUP_MASSES, G1CupHoldMujocoEnv


class G1CupHoldMujocoTests(unittest.TestCase):
    def test_both_measured_masses_and_policy_contract(self) -> None:
        for case, expected_mass in CUP_MASSES.items():
            env = G1CupHoldMujocoEnv(mass_case=case)
            try:
                obs, info = env.reset(seed=5)
                self.assertEqual(obs.shape, (73,))
                self.assertEqual(obs.dtype, np.float32)
                self.assertEqual(env.action_space.shape, (17,))
                self.assertAlmostEqual(info["cup_mass_kg"], expected_mass, places=4)
                self.assertAlmostEqual(env.model.body("cup").mass[0], expected_mass, places=6)
                next_obs, _, _, _, _ = env.step(np.zeros(17, dtype=np.float32))
                self.assertTrue(np.isfinite(next_obs).all())
            finally:
                env.close()

    def test_collision_geometries_are_present(self) -> None:
        env = G1CupHoldMujocoEnv(mass_case="empty")
        try:
            names = {env.model.geom(index).name for index in range(env.model.ngeom)}
            self.assertTrue(
                {
                    "left_hand_collision",
                    "right_hand_collision",
                    "table_collision",
                    "cup_lower",
                    "cup_holding_band",
                    "cup_lid",
                }.issubset(names)
            )
        finally:
            env.close()

    def test_filled_water_mass_moves_center_of_mass_downward(self) -> None:
        env = G1CupHoldMujocoEnv(mass_case="filled", object_jitter=0.0)
        try:
            cup = env.model.body("cup")
            self.assertAlmostEqual(cup.mass[0], 0.4491, places=6)
            # 294.4 g of water occupies 76.50 mm of the 70 mm-diameter
            # lower section. With the unmeasured empty-shell COM provisionally
            # at the geometry center, the combined COM is 48.67 mm lower.
            self.assertAlmostEqual(cup.ipos[2], -0.0486739004, places=8)
            self.assertAlmostEqual(cup.inertia[0], 0.00153272785, places=10)
            self.assertAlmostEqual(cup.inertia[2], 0.00035484094, places=10)
        finally:
            env.close()

    def test_observation_blocks_match_documented_contract(self) -> None:
        env = G1CupHoldMujocoEnv(mass_case="empty", object_jitter=0.0)
        try:
            obs, _ = env.reset(seed=7)
            np.testing.assert_allclose(obs[:17], env.data.qpos[env._controlled_qpos])
            np.testing.assert_allclose(obs[17:34], env.data.qvel[env._controlled_dofs] * 0.1)
            np.testing.assert_allclose(obs[34:37], env.CUP_START)
            np.testing.assert_allclose(obs[37:41], [0.0, 0.0, 0.0, 1.0])
            self.assertEqual(obs[55], 0.0)
            np.testing.assert_allclose(obs[56:], 0.0)
        finally:
            env.close()

    def test_zero_residual_prior_physically_holds_both_masses(self) -> None:
        for case in CUP_MASSES:
            env = G1CupHoldMujocoEnv(mass_case=case, object_jitter=0.003)
            try:
                obs, _ = env.reset(seed=123)
                terminated = truncated = False
                info = {}
                while not (terminated or truncated):
                    obs, _, terminated, truncated, info = env.step(
                        np.zeros(17, dtype=np.float32)
                    )
                self.assertTrue(info["is_success"], msg=f"{case} prior failed")
                self.assertGreaterEqual(info["max_lift_m"], env.SUCCESS_LIFT)
                self.assertGreater(info["upright"], 0.90)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
