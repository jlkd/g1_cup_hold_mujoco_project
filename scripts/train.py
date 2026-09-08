#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fine-tune the Isaac PPO policy for one measured cup mass in MuJoCo."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from evaluate import evaluate_case
from g1_cup_hold_mujoco import G1CupHoldMujocoEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAAC_CHECKPOINT = (
    Path.home()
    / "g1_cup_hold_isaaclab_project/logs/g1_cup_hold_ppo_300k/model.zip"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ProgressCallback(BaseCallback):
    def __init__(self, interval: int = 25_000) -> None:
        super().__init__()
        self.interval = interval
        self._next = interval

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        mean_return = 0.0
        if self.model.ep_info_buffer:
            mean_return = sum(item["r"] for item in self.model.ep_info_buffer) / len(
                self.model.ep_info_buffer
            )
        print(
            f"TRAIN timesteps={self.num_timesteps} recent_mean_return={mean_return:.3f}",
            flush=True,
        )
        self._next += self.interval
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass_case", choices=("empty", "filled"), required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_ISAAC_CHECKPOINT)
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=3.0e-5)
    parser.add_argument("--initial_log_std", type=float, default=-6.0)
    parser.add_argument("--torch_threads", type=int, default=2)
    parser.add_argument(
        "--bootstrap_zero_actor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "calibrate the residual output head to the validated zero-residual prior; "
            "defaults on for the Isaac checkpoint and off for a continuation checkpoint"
        ),
    )
    parser.add_argument("--vec_env", choices=("subproc", "dummy"), default="subproc")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_episodes", type=int, default=32)
    parser.add_argument(
        "--object_jitter",
        type=float,
        default=0.003,
        help="uniform initial cup X/Y jitter in metres",
    )
    parser.add_argument(
        "--hard_reset_fraction",
        type=float,
        default=0.0,
        help="fraction of training resets oversampled from the rear-left hard corner",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        args.timesteps <= 0
        or args.num_envs <= 0
        or args.eval_episodes <= 0
        or args.torch_threads <= 0
    ):
        parser.error("timesteps, num_envs, eval_episodes, and torch_threads must be positive")
    if args.object_jitter < 0.0:
        parser.error("--object_jitter must be non-negative")
    if not 0.0 <= args.hard_reset_fraction <= 1.0:
        parser.error("--hard_reset_fraction must be in [0, 1]")
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    run_dir = (
        args.output
        or PROJECT_ROOT / "logs" / f"mujoco_{args.mass_case}_{args.timesteps}"
    ).resolve()
    if run_dir.is_dir() and any(run_dir.iterdir()):
        parser.error(f"Output directory is not empty; choose a new --output: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.torch_threads)

    vec_env_class = SubprocVecEnv if args.vec_env == "subproc" else DummyVecEnv
    env = make_vec_env(
        lambda: G1CupHoldMujocoEnv(
            mass_case=args.mass_case,
            terminate_on_success=False,
            training_shaping=True,
            object_jitter=args.object_jitter,
            hard_reset_fraction=args.hard_reset_fraction,
        ),
        n_envs=args.num_envs,
        seed=args.seed,
        vec_env_cls=vec_env_class,
        vec_env_kwargs={"start_method": "fork"} if args.vec_env == "subproc" else None,
    )
    model = PPO.load(checkpoint, env=env, device="cpu")
    model.verbose = 0
    model.learning_rate = args.learning_rate
    model.lr_schedule = lambda _: args.learning_rate
    model.ent_coef = 0.0
    model.target_kl = 0.02
    # ``initial_log_std`` is an explicit exploration setting for this training
    # run.  Assign it rather than only clamping it: a continued checkpoint may
    # already have a much smaller standard deviation, which would otherwise
    # make placement-conditioned residual learning effectively impossible.
    model.policy.log_std.data.fill_(args.initial_log_std)
    bootstrap_zero_actor = args.bootstrap_zero_actor
    if bootstrap_zero_actor is None:
        bootstrap_zero_actor = checkpoint == DEFAULT_ISAAC_CHECKPOINT.resolve()
    if bootstrap_zero_actor:
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
    model.tensorboard_log = str(run_dir / "tensorboard")
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50_000 // args.num_envs, 1),
        save_path=str(run_dir),
        name_prefix="model",
    )
    print(
        f"Fine-tuning Isaac PPO in MuJoCo: case={args.mass_case} "
        f"timesteps={args.timesteps} envs={args.num_envs}"
    )
    model.learn(
        total_timesteps=args.timesteps,
        reset_num_timesteps=True,
        callback=[checkpoint_callback, ProgressCallback()],
        progress_bar=True,
    )
    final_path = run_dir / "model"
    model.save(final_path)
    env.close()

    evaluation = evaluate_case(
        args.mass_case,
        final_path.with_suffix(".zip"),
        episodes=args.eval_episodes,
        seed=args.seed + 10_000,
        render=False,
        object_jitter=args.object_jitter,
    )
    metadata = {
        "mass_case": args.mass_case,
        "source_checkpoint": str(checkpoint),
        "model": str(final_path.with_suffix(".zip")),
        "requested_timesteps": args.timesteps,
        "num_envs": args.num_envs,
        "learning_rate": args.learning_rate,
        "target_kl": model.target_kl,
        "initial_log_std": args.initial_log_std,
        "bootstrap_zero_actor": bootstrap_zero_actor,
        "vec_env": args.vec_env,
        "object_jitter_m": args.object_jitter,
        "hard_reset_fraction": args.hard_reset_fraction,
        "training_termination": "full_horizon_with_success_hold_reward",
        "training_shaping": "upright_bilateral_lift_dense_guidance",
        "seed": args.seed,
        "sha256": {
            "source_checkpoint": _sha256(checkpoint),
            "scene": _sha256(PROJECT_ROOT / f"assets/generated/g1_cup_hold_{args.mass_case}.xml"),
            "motion_prior": _sha256(PROJECT_ROOT / "assets/generated/hold_prior.json"),
            "final_model": _sha256(final_path.with_suffix(".zip")),
        },
        "runtime": {
            "python": platform.python_version(),
            "mujoco": importlib.metadata.version("mujoco"),
            "gymnasium": importlib.metadata.version("gymnasium"),
            "stable_baselines3": importlib.metadata.version("stable-baselines3"),
            "numpy": importlib.metadata.version("numpy"),
            "torch": importlib.metadata.version("torch"),
        },
        "evaluation": evaluation,
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"FINAL_MODEL={final_path}.zip")
    print("EVALUATION=" + json.dumps(evaluation, sort_keys=True))


if __name__ == "__main__":
    main()
