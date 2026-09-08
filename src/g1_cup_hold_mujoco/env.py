# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gymnasium environment matching the Isaac G1 cup-hold policy contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENERATED = PROJECT_ROOT / "assets/generated"
CUP_MASSES = {"empty": 0.1547, "filled": 0.4491}


class G1CupHoldMujocoEnv(gym.Env[np.ndarray, np.ndarray]):
    """Fixed-pelvis bilateral G1 cup hold with Isaac-compatible policy I/O."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    TABLE_TOP_Z = 0.745
    CUP_START = np.array([0.500, -0.095, 0.8575], dtype=np.float64)
    SUCCESS_LIFT = 0.022
    REQUIRED_SUCCESS_STEPS = 12
    PRECONTACT_END = 60
    SQUEEZE_END = 120
    LIFT_START = 150
    LIFT_END = 225
    MAX_EPISODE_STEPS = 300
    PHYSICS_STEPS_PER_CONTROL = 2

    RESIDUAL_SCALE = np.array(
        [
            0.012,
            0.012,
            0.018,
            0.035,
            0.035,
            0.040,
            0.040,
            0.050,
            0.050,
            0.050,
            0.035,
            0.035,
            0.040,
            0.040,
            0.050,
            0.050,
            0.050,
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        mass_case: str = "empty",
        render_mode: str | None = None,
        *,
        object_jitter: float = 0.003,
        hard_reset_fraction: float = 0.0,
        terminate_on_success: bool = True,
        training_shaping: bool = False,
    ) -> None:
        super().__init__()
        if mass_case not in CUP_MASSES:
            raise ValueError(f"Unknown mass case {mass_case!r}; choose from {tuple(CUP_MASSES)}")
        if render_mode not in {None, "human", "rgb_array"}:
            raise ValueError(f"Unsupported render mode: {render_mode}")
        self.mass_case = mass_case
        self.cup_mass = CUP_MASSES[mass_case]
        self.render_mode = render_mode
        self.object_jitter = float(object_jitter)
        self.hard_reset_fraction = float(hard_reset_fraction)
        if self.object_jitter < 0.0:
            raise ValueError("object_jitter must be non-negative")
        if not 0.0 <= self.hard_reset_fraction <= 1.0:
            raise ValueError("hard_reset_fraction must be in [0, 1]")
        self.terminate_on_success = bool(terminate_on_success)
        self.training_shaping = bool(training_shaping)

        scene = GENERATED / f"g1_cup_hold_{mass_case}.xml"
        prior_path = GENERATED / "hold_prior.json"
        if not scene.is_file() or not prior_path.is_file():
            raise FileNotFoundError(
                "Generated MuJoCo assets are missing; run assets/build_scenes.py first"
            )
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.model.vis.global_.offwidth = 1280
        self.model.vis.global_.offheight = 720
        self.data = mujoco.MjData(self.model)
        self._viewer: Any | None = None
        self._renderer: mujoco.Renderer | None = None

        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        self.controlled_joint_names = tuple(prior["controlled_joint_order"])
        self._keyframes = {
            name: np.asarray(
                [values[joint] for joint in self.controlled_joint_names], dtype=np.float64
            )
            for name, values in prior["keyframes"].items()
        }
        self._joint_names = tuple(
            self.model.joint(index).name
            for index in range(self.model.njnt)
            if self.model.jnt_type[index] == mujoco.mjtJoint.mjJNT_HINGE
        )
        self._joint_ids = np.asarray(
            [self.model.joint(name).id for name in self._joint_names], dtype=np.int32
        )
        self._joint_qpos = self.model.jnt_qposadr[self._joint_ids].astype(np.int32)
        self._joint_dofs = self.model.jnt_dofadr[self._joint_ids].astype(np.int32)
        self._actuators = np.asarray(
            [self.model.actuator(name).id for name in self._joint_names], dtype=np.int32
        )
        self._controlled_joint_ids = np.asarray(
            [self.model.joint(name).id for name in self.controlled_joint_names], dtype=np.int32
        )
        self._controlled_qpos = self.model.jnt_qposadr[self._controlled_joint_ids].astype(np.int32)
        self._controlled_dofs = self.model.jnt_dofadr[self._controlled_joint_ids].astype(np.int32)
        self._controlled_target_indices = np.asarray(
            [self._joint_names.index(name) for name in self.controlled_joint_names], dtype=np.int32
        )

        self._kp, self._kd, self._effort = self._controller_parameters()
        self._default_joint_pos = np.zeros(len(self._joint_names), dtype=np.float64)
        for side in ("left", "right"):
            self._set_default(f"{side}_hip_pitch_joint", -0.10)
            self._set_default(f"{side}_knee_joint", 0.30)
            self._set_default(f"{side}_ankle_pitch_joint", -0.20)
        self._default_joint_pos[self._controlled_target_indices] = self._keyframes["approach"]
        self._joint_targets = self._default_joint_pos.copy()

        cup_joint = self.model.joint("cup_freejoint").id
        self._cup_qpos = int(self.model.jnt_qposadr[cup_joint])
        self._cup_body = self.model.body("cup").id
        self._cup_geoms = {
            self.model.geom(f"cup_{name}").id for name in ("lower", "holding_band", "lid")
        }
        self._left_hand_geom = self.model.geom("left_hand_collision").id
        self._right_hand_geom = self.model.geom("right_hand_collision").id
        self._left_hand_site = self.model.site("left_hand_center").id
        self._right_hand_site = self.model.site("right_hand_center").id

        # Match the broad Isaac SB3 action specification. The environment,
        # like the Isaac implementation, clamps the executed residual to [-1, 1].
        self.action_space = spaces.Box(-100.0, 100.0, shape=(17,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(73,), dtype=np.float32
        )
        self._last_action = np.zeros(17, dtype=np.float64)
        self._previous_action = np.zeros(17, dtype=np.float64)
        self._elapsed_steps = 0
        self._success_steps = 0
        self._episode_success = False
        self._max_lift = 0.0
        self._max_bilateral_load = 0.0
        self._cup_reset_offset = np.zeros(2, dtype=np.float64)
        self.reset(seed=0)

    def _set_default(self, name: str, value: float) -> None:
        self._default_joint_pos[self._joint_names.index(name)] = value

    def _controller_parameters(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kp = np.empty(len(self._joint_names), dtype=np.float64)
        kd = np.empty_like(kp)
        effort = np.empty_like(kp)
        for index, name in enumerate(self._joint_names):
            if any(token in name for token in ("hip", "knee", "ankle")):
                kp[index], kd[index], effort[index] = 200.0, 10.0, 140.0
            elif "waist" in name:
                kp[index], kd[index], effort[index] = 800.0, 20.0, 88.0
            elif "shoulder" in name or "elbow" in name:
                kp[index], kd[index], effort[index] = 400.0, 8.0, 25.0
            elif "wrist" in name:
                kp[index], kd[index], effort[index] = 80.0, 2.5, 5.0
            else:
                raise ValueError(f"No controller parameters for {name}")
        return kp, kd, effort

    @staticmethod
    def _lerp(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
        fraction = float(np.clip(fraction, 0.0, 1.0))
        return start + fraction * (end - start)

    def _motion_prior(self) -> np.ndarray:
        step = self._elapsed_steps
        target = self._lerp(
            self._keyframes["approach"],
            self._keyframes["precontact"],
            step / self.PRECONTACT_END,
        )
        if step >= self.PRECONTACT_END:
            target = self._lerp(
                self._keyframes["precontact"],
                self._keyframes["squeeze"],
                (step - self.PRECONTACT_END) / (self.SQUEEZE_END - self.PRECONTACT_END),
            )
        if step >= self.LIFT_START:
            target = self._lerp(
                self._keyframes["squeeze"],
                self._keyframes["lift"],
                (step - self.LIFT_START) / (self.LIFT_END - self.LIFT_START),
            )
        return target

    def _apply_pd_control(self) -> None:
        # Position-actuator stiffness and joint damping are integrated by
        # MuJoCo's implicit solver; actuator force ranges enforce the same
        # effort limits as the Isaac task.
        self.data.ctrl[self._actuators] = self._joint_targets

    def _cup_pos(self) -> np.ndarray:
        return self.data.qpos[self._cup_qpos : self._cup_qpos + 3].copy()

    def _cup_quat_xyzw(self) -> np.ndarray:
        wxyz = self.data.qpos[self._cup_qpos + 3 : self._cup_qpos + 7]
        return wxyz[[1, 2, 3, 0]].copy()

    def _cup_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        spatial = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self._cup_body,
            spatial,
            0,
        )
        return spatial[3:].copy(), spatial[:3].copy()

    def _hand_centers(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.site_xpos[self._left_hand_site].copy(),
            self.data.site_xpos[self._right_hand_site].copy(),
        )

    def _contact_forces(self) -> tuple[float, float]:
        loads = {self._left_hand_geom: 0.0, self._right_hand_geom: 0.0}
        result = np.zeros(6, dtype=np.float64)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            hand = None
            if geom1 in loads and geom2 in self._cup_geoms:
                hand = geom1
            elif geom2 in loads and geom1 in self._cup_geoms:
                hand = geom2
            if hand is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, result)
            loads[hand] += float(np.linalg.norm(result[:3]))
        return loads[self._left_hand_geom], loads[self._right_hand_geom]

    def _upright_score(self) -> float:
        rotation = self.data.xmat[self._cup_body].reshape(3, 3)
        return float(np.clip(rotation[2, 2], -1.0, 1.0))

    def _intermediates(self) -> dict[str, Any]:
        cup = self._cup_pos()
        left, right = self._hand_centers()
        left_force, right_force = self._contact_forces()
        linear_velocity, angular_velocity = self._cup_velocity()
        return {
            "cup": cup,
            "left": left,
            "right": right,
            "left_relative": left - cup,
            "right_relative": right - cup,
            "left_force": left_force,
            "right_force": right_force,
            "lift": float(cup[2] - self.CUP_START[2]),
            "upright": self._upright_score(),
            "linear_velocity": linear_velocity,
            "angular_velocity": angular_velocity,
        }

    def _get_obs(self) -> np.ndarray:
        values = self._intermediates()
        force_scale = np.clip(
            np.array([values["left_force"], values["right_force"]]) / 25.0,
            0.0,
            4.0,
        )
        obs = np.concatenate(
            [
                self.data.qpos[self._controlled_qpos],
                self.data.qvel[self._controlled_dofs] * 0.1,
                values["cup"],
                self._cup_quat_xyzw(),
                values["linear_velocity"] * 0.2,
                values["angular_velocity"] * 0.2,
                values["left_relative"],
                values["right_relative"],
                force_scale,
                np.array([self._elapsed_steps / self.MAX_EPISODE_STEPS]),
                self._last_action,
            ]
        ).astype(np.float32)
        if obs.shape != (73,):
            raise RuntimeError(f"Observation contract changed unexpectedly: {obs.shape}")
        return obs

    @staticmethod
    def _dropped(values: dict[str, Any]) -> bool:
        cup = values["cup"]
        return bool(
            cup[2] < 0.78
            or cup[0] < 0.20
            or cup[0] > 0.90
            or abs(cup[1]) > 0.36
            or values["upright"] < 0.20
        )

    def _reward_and_success(self, values: dict[str, Any]) -> tuple[float, bool, bool]:
        target_left = np.array([0.0, 0.069, 0.0225])
        target_right = np.array([0.0, -0.069, 0.0225])
        hand_error = np.linalg.norm(values["left_relative"] - target_left)
        hand_error += np.linalg.norm(values["right_relative"] - target_right)
        proximity = float(np.exp(-18.0 * hand_error))
        left_contact = values["left_force"] > 1.0
        right_contact = values["right_force"] > 1.0
        bilateral = left_contact and right_contact
        contact_score = 0.5 * float(left_contact) + 0.5 * float(right_contact)
        lift_score = float(np.clip(values["lift"] / 0.030, 0.0, 1.0))
        upright_score = float(np.clip((values["upright"] + 1.0) * 0.5, 0.0, 1.0))
        cup_speed = float(np.linalg.norm(values["linear_velocity"]))
        action_rate = float(np.mean(np.square(self._last_action - self._previous_action)))
        residual_cost = float(np.mean(np.square(self._last_action)))
        below_table = values["left"][2] < self.TABLE_TOP_Z + 0.015 or values["right"][2] < self.TABLE_TOP_Z + 0.015
        instant_success = (
            values["lift"] >= self.SUCCESS_LIFT
            and bilateral
            and values["upright"] > 0.90
            and cup_speed < 0.25
        )
        if instant_success:
            self._success_steps += 1
        else:
            self._success_steps = max(0, self._success_steps - 1)
        success = self._success_steps >= self.REQUIRED_SUCCESS_STEPS
        self._episode_success = self._episode_success or success
        dropped = self._dropped(values)
        reward = (
            0.50 * proximity
            + 0.60 * contact_score
            + 1.50 * float(bilateral)
            + 2.50 * lift_score
            + 0.30 * upright_score
            + 8.00 * float(success)
            - 0.08 * residual_cost
            - 0.04 * action_rate
            - 0.20 * cup_speed
            - 1.50 * float(below_table)
            - 4.00 * float(dropped)
        )
        if self.training_shaping and self._elapsed_steps >= self.LIFT_START:
            # Dense guidance for the same terminal criterion. This is active
            # only during PPO fine-tuning; transfer evaluation retains the
            # original Isaac reward and termination behavior.
            reward += 4.0 * float(instant_success)
            reward += 2.0 * upright_score
            reward -= 6.0 * max(0.0, 0.90 - values["upright"])
        return float(reward), success, dropped

    def _get_info(self, values: dict[str, Any] | None = None) -> dict[str, Any]:
        values = self._intermediates() if values is None else values
        return {
            "is_success": self._episode_success,
            "dropped": self._dropped(values),
            "mass_case": self.mass_case,
            "cup_mass_kg": self.cup_mass,
            "cup_position": values["cup"].copy(),
            "cup_lift_m": values["lift"],
            "max_lift_m": self._max_lift,
            "left_hand_load_n": values["left_force"],
            "right_hand_load_n": values["right_force"],
            "max_bilateral_load_n": self._max_bilateral_load,
            "upright": values["upright"],
            "success_steps": self._success_steps,
            "elapsed_steps": self._elapsed_steps,
            "cup_reset_offset_xy": self._cup_reset_offset.copy(),
        }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (17,):
            raise ValueError(f"Expected action shape (17,), got {action.shape}")
        self._previous_action[:] = self._last_action
        self._last_action[:] = np.clip(action, -1.0, 1.0)
        baseline = self._motion_prior()
        desired = baseline + self.RESIDUAL_SCALE * self._last_action
        limits = self.model.jnt_range[self._controlled_joint_ids]
        desired = np.clip(desired, limits[:, 0], limits[:, 1])
        self._joint_targets[self._controlled_target_indices] = desired
        for _ in range(self.PHYSICS_STEPS_PER_CONTROL):
            self._apply_pd_control()
            mujoco.mj_step(self.model, self.data)
        self._elapsed_steps += 1

        values = self._intermediates()
        self._max_lift = max(self._max_lift, values["lift"])
        self._max_bilateral_load = max(
            self._max_bilateral_load,
            min(values["left_force"], values["right_force"]),
        )
        # Isaac Lab's DirectRLEnv checks termination before its reward hook
        # updates the consecutive-success counter. Preserve that one-step
        # ordering here for frozen-policy transfer evaluation.
        success_before_reward = self._success_steps >= self.REQUIRED_SUCCESS_STEPS
        reward, _, dropped = self._reward_and_success(values)
        terminated = (success_before_reward and self.terminate_on_success) or dropped
        truncated = self._elapsed_steps >= self.MAX_EPISODE_STEPS - 1
        info = self._get_info(values)
        if self.render_mode is not None:
            self.render()
        return self._get_obs(), reward, terminated, truncated, info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._joint_qpos] = self._default_joint_pos
        self.data.qvel[self._joint_dofs] = 0.0
        self._joint_targets[:] = self._default_joint_pos
        cup_position = self.CUP_START.copy()
        offset = self.np_random.uniform(-self.object_jitter, self.object_jitter, size=2)
        if (
            self.object_jitter > 0.0
            and self.hard_reset_fraction > 0.0
            and self.np_random.random() < self.hard_reset_fraction
        ):
            # The filled-cup transfer failures concentrate in the rear-left
            # corner of the otherwise unchanged uniform reset range. PPO sees
            # the cup position in the observation, so oversampling this corner
            # teaches a placement-conditioned correction without changing the
            # evaluation distribution or success definition.
            offset[0] = self.np_random.uniform(-self.object_jitter, -self.object_jitter / 3.0)
            offset[1] = self.np_random.uniform(self.object_jitter / 3.0, self.object_jitter)
        self._cup_reset_offset[:] = offset
        cup_position[:2] += offset
        self.data.qpos[self._cup_qpos : self._cup_qpos + 3] = cup_position
        self.data.qpos[self._cup_qpos + 3 : self._cup_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.model.jnt_dofadr[self.model.joint("cup_freejoint").id] :][:6] = 0.0
        self._last_action.fill(0.0)
        self._previous_action.fill(0.0)
        self._elapsed_steps = 0
        self._success_steps = 0
        self._episode_success = False
        self._max_lift = 0.0
        self._max_bilateral_load = 0.0
        mujoco.mj_forward(self.model, self.data)
        if self.render_mode is not None:
            self.render()
        return self._get_obs(), self._get_info()

    def render(self) -> np.ndarray | None:
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer

                self._viewer = viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=720, width=1280)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        return None

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
