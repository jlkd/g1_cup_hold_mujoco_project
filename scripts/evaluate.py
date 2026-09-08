#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a frozen Isaac or fine-tuned MuJoCo G1 cup-hold policy."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from g1_cup_hold_mujoco import CUP_MASSES, G1CupHoldMujocoEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAAC_CHECKPOINT = (
    Path.home()
    / "g1_cup_hold_isaaclab_project/logs/g1_cup_hold_ppo_300k/model.zip"
)


def evaluate_case(
    mass_case: str,
    checkpoint: Path | None,
    *,
    episodes: int,
    seed: int,
    render: bool,
    object_jitter: float = 0.003,
) -> dict[str, float | int | str]:
    env = G1CupHoldMujocoEnv(
        mass_case=mass_case,
        render_mode="human" if render else None,
        object_jitter=object_jitter,
    )
    model = None if checkpoint is None else PPO.load(checkpoint, device="cpu")
    successes = 0
    rewards: list[float] = []
    lifts: list[float] = []
    loads: list[float] = []
    uprights: list[float] = []
    lengths: list[int] = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            terminated = truncated = False
            episode_reward = 0.0
            info: dict = {}
            while not (terminated or truncated):
                if model is None:
                    action = np.zeros(17, dtype=np.float32)
                else:
                    action, _ = model.predict(obs, deterministic=True)
                start = time.perf_counter()
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                if render:
                    time.sleep(max(0.0, 1.0 / 60.0 - (time.perf_counter() - start)))
            successes += int(info["is_success"])
            rewards.append(episode_reward)
            lifts.append(float(info["max_lift_m"]))
            loads.append(float(info["max_bilateral_load_n"]))
            uprights.append(float(info["upright"]))
            lengths.append(int(info["elapsed_steps"]))
            print(
                f"case={mass_case} episode={episode + 1}/{episodes} "
                f"success={int(info['is_success'])} lift={info['max_lift_m']:.4f}m "
                f"load={info['max_bilateral_load_n']:.2f}N upright={info['upright']:.3f} "
                f"steps={info['elapsed_steps']}"
            )
    finally:
        env.close()
    return {
        "mass_case": mass_case,
        "cup_mass_kg": CUP_MASSES[mass_case],
        "checkpoint": "zero_residual" if checkpoint is None else str(checkpoint),
        "episodes": episodes,
        "object_jitter_m": object_jitter,
        "successes": successes,
        "success_rate": successes / episodes,
        "mean_reward": float(np.mean(rewards)),
        "mean_max_lift_m": float(np.mean(lifts)),
        "min_max_lift_m": float(np.min(lifts)),
        "mean_max_bilateral_load_n": float(np.mean(loads)),
        "mean_terminal_upright": float(np.mean(uprights)),
        "mean_episode_steps": float(np.mean(lengths)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_ISAAC_CHECKPOINT)
    parser.add_argument("--zero_residual", action="store_true")
    parser.add_argument("--mass_case", choices=("empty", "filled", "both"), default="both")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--object_jitter",
        type=float,
        default=0.003,
        help="uniform initial cup X/Y jitter in metres; use 0 for the nominal measured pose",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.object_jitter < 0.0:
        parser.error("--object_jitter must be non-negative")
    checkpoint = None if args.zero_residual else args.checkpoint.resolve()
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    cases = tuple(CUP_MASSES) if args.mass_case == "both" else (args.mass_case,)
    results = [
        evaluate_case(
            case,
            checkpoint,
            episodes=args.episodes,
            seed=args.seed,
            render=args.render,
            object_jitter=args.object_jitter,
        )
        for case in cases
    ]
    payload = {"results": results}
    print("RESULTS=" + json.dumps(payload, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
