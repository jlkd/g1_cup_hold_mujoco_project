# G1 cup holding: Isaac Lab to MuJoCo Sim2Sim

> **来源与范围**：Sim2Sim 任务、PPO 训练与评测脚本由本人完成；依赖 MuJoCo、Stable-Baselines3 与 Unitree G1 模型资产（各自遵循上游许可）。结果为仿真结果，不含实机验证。


This project transfers the fixed-pelvis G1 bilateral cup-holding task from
Isaac Lab to MuJoCo and provides separate PPO checkpoints for the two measured
total cup masses:

- empty: `0.1547 kg`;
- approximately 300 ml of water: `0.4491 kg` (`0.2944 kg` added water).

This is a simulation-only upper-body hold/lift task. It does not publish robot
commands and is not a hardware-ready controller.

## Final result

Both final policies were evaluated deterministically for 128 episodes with
independent uniform cup-placement jitter of `±0.003 m` in X and Y.

| Policy | MuJoCo mass | Success | Mean maximum lift | Mean terminal upright |
|---|---:|---:|---:|---:|
| `logs/final_empty_100k/model.zip` | 0.1547 kg | 128/128 | 0.02661 m | 0.99557 |
| `logs/final_filled_100k/model.zip` | 0.4491 kg | 128/128 | 0.02438 m | 0.99696 |

The empty policy also passed 64/64 on the filled scene, and the filled policy
passed 64/64 on the empty scene. Use the matching mass-specific checkpoint in
normal experiments; the cross-mass tests only show margin in this narrow,
fixed-pose simulation.

The source Isaac checkpoint is
`~/g1_cup_hold_isaaclab_project/logs/g1_cup_hold_ppo_300k/model.zip`. It was
trained for 300,000 steps with a provisional 0.400 kg cup. Frozen Sim2Sim
evaluation on the measured MuJoCo scenes gave 64/64 for the empty cup and 0/64
for the filled cup. The filled policy lifted the cup but did not sustain the
full success condition; mass-specific MuJoCo adaptation fixed that result.

## Physical model

- G1: revisioned Unitree 29-DOF MJCF, fixed pelvis at `z = 0.740 m`.
- Policy control: 17 waist/arm joints at 60 Hz; legs remain at the standing
  defaults.
- Table: `0.55 x 0.65 x 0.028 m`, top at `z = 0.745 m`.
- Cup center: `(0.500, -0.095, 0.8575) m`.
- Cup collision shape: 0.225 m tall, with 0.070 m lower diameter, 0.080 m
  holding-band diameter, and 0.095 m lid diameter.
- Collisions: both rubber hands, all three cup sections, and the table are
  physical. Robot self-collision is disabled to match the Isaac task.

The filled scene does more than replace one mass number. It treats the added
294.4 g as rigid water at 1000 kg/m³ in the 70 mm-diameter lower section. This
produces an assumed water height of `0.07650 m` and moves the combined center of
mass `0.04867 m` below the cup geometry center. The calculation and hashes are
recorded in `assets/generated/provenance.json`.

The empty shell's actual balance point has not been measured. Its COM remains
provisionally at the geometry center. Measure the empty cup balance/COM before
claiming high-fidelity hardware dynamics.

## Policy contract

The MuJoCo environment preserves the Isaac policy dimensions and ordering:

- observation: 73 values;
- action: 17 normalized residual joint targets, clamped to `[-1, 1]` inside
  the environment;
- trajectory prior: approach, precontact, squeeze, then lift;
- success: at least 0.022 m lift, bilateral contact, upright score above 0.90,
  and cup speed below 0.25 m/s for 12 consecutive control steps.

MuJoCo adaptation loads the Isaac SB3 PPO checkpoint and retains its network
structure, feature layers, critic, and motion-prior contract. By default, when
the source is the Isaac checkpoint, it calibrates the final actor layer to zero
residual before fine-tuning. This starts from the validated physical motion
prior; it is not a frozen behavioral continuation of the original actor.

## Setup

```bash
cd ~/g1_cup_hold_mujoco_project
source ~/env_isaaclab/bin/activate
python -m pip install -e . --no-build-isolation
```

Regenerate scenes only after changing the source robot, motion prior, geometry,
mass, or inertia assumptions:

```bash
python assets/build_scenes.py
```

The generated XML embeds the local Unitree mesh directory. Regenerate it after
moving the project or robot assets to another computer.

## View the final policies

Empty cup:

```bash
cd ~/g1_cup_hold_mujoco_project
source ~/env_isaaclab/bin/activate
python scripts/evaluate.py \
  --checkpoint logs/final_empty_100k/model.zip \
  --mass_case empty \
  --episodes 10 \
  --object_jitter 0.003 \
  --render
```

Filled cup:

```bash
cd ~/g1_cup_hold_mujoco_project
source ~/env_isaaclab/bin/activate
python scripts/evaluate.py \
  --checkpoint logs/final_filled_100k/model.zip \
  --mass_case filled \
  --episodes 10 \
  --object_jitter 0.003 \
  --render
```

Set `--object_jitter 0` to replay the exact nominal measured pose. Omit
`--render` for fast headless evaluation. `--zero_residual` evaluates the motion
prior without a PPO residual.

## Reproduce training

Use new output directories; the trainer rejects non-empty output directories
to avoid mixing checkpoints from separate runs.

```bash
python scripts/train.py \
  --mass_case empty \
  --timesteps 100000 \
  --num_envs 8 \
  --learning_rate 3e-5 \
  --initial_log_std -6 \
  --eval_episodes 128 \
  --seed 61 \
  --output logs/retrain_empty_100k_seed61

python scripts/train.py \
  --mass_case filled \
  --timesteps 100000 \
  --num_envs 8 \
  --learning_rate 3e-5 \
  --initial_log_std -6 \
  --eval_episodes 128 \
  --seed 62 \
  --output logs/retrain_filled_100k_seed62
```

When continuing a MuJoCo checkpoint, the trainer now preserves its actor head
by default. `--bootstrap_zero_actor` explicitly resets it; use that only when
you intentionally want to return to the zero-residual prior.

## Files

- `assets/build_scenes.py`: builds both fixed-pelvis MuJoCo scenes and computes
  the measured mass/COM/inertia models.
- `assets/generated/g1_cup_hold_empty.xml`: 154.7 g scene.
- `assets/generated/g1_cup_hold_filled.xml`: 449.1 g rigid-water scene.
- `assets/generated/hold_prior.json`: copied Isaac 17-joint trajectory prior.
- `assets/generated/provenance.json`: source hashes and inertia assumptions.
- `src/g1_cup_hold_mujoco/env.py`: Gymnasium environment, policy contract,
  physics stepping, rewards, success logic, telemetry, and rendering.
- `scripts/train.py`: mass-specific PPO adaptation from Isaac or a prior
  MuJoCo checkpoint; writes checkpoint, hashes, versions, and evaluation.
- `scripts/evaluate.py`: deterministic headless or real-time visual replay.
- `tests/test_env.py`: mass, COM/inertia, collision, observation-contract, and
  physical zero-residual hold regression tests.
- `logs/final_{empty,filled}_100k/metadata.json`: reproducible training and
  128-episode result records.

## Important limitations

- The pelvis is fixed. This policy does not walk, reach to an arbitrary cup, or
  coordinate balance with the lower body.
- Water is rigid. Slosh, a moving liquid free surface, leakage, and changing
  inertia are not modeled.
- The shell COM and detailed shell inertia are estimated, not measured.
- MuJoCo uses summed 3-D hand/cup contact-force magnitudes where the Isaac task
  used lateral fixed-hand joint wrench. These are useful contact proxies but
  their Newton values are not directly equivalent across simulators.
- Friction/contact parameters are a Sim2Sim approximation. The source PhysX
  multiplication friction was represented with an effective MuJoCo value.
- Isaac actuator velocity limits are not explicitly enforced in the MuJoCo
  actuator model. The tested prior stayed far below them (under 0.44 rad/s
  overall and 0.18 rad/s at the wrists).
- Simulation success does not authorize commanding the real G1. Hardware work
  still needs joint-limit, collision, torque/current, fall-protection, e-stop,
  and low-speed staged validation.
