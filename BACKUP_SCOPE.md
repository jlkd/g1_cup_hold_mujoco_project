# Curated source backup scope

Prepared 2026-09-08 from `/home/jykd/g1_cup_hold_mujoco_project` for a private project-source backup.
Original files were not changed. No commits, uploads, services, training or robot
commands were performed by this staging step.

## Included

Environment source, asset builder, train/evaluate scripts, tests, project README and packaging are preserved. This is not a backup of trained policies or private taught trajectories.

## Deliberately excluded or external assets

- `/home/jykd/g1_cup_hold_mujoco_project/assets/generated/`: generated XML scenes and `hold_prior.json`/`provenance.json` omitted. Included `assets/build_scenes.py` builds scenes, but requires the external robot model and local prior below.
- `/home/jykd/g1_cup_hold_mujoco_project/logs/`: all trained `.zip` models, learning logs and evaluation artifacts omitted.
- `/home/jykd/g1_cup_hold_isaaclab_project/assets/generated/hold_prior.json`: required local derived prior is not included. It derives from private teaching data, has no public download URL, and must be restored/regenerated locally. Do not fabricate it or claim this source snapshot reproduces trained results.

## Upstream / restoration references

External G1 model: `/home/jykd/unitree_rl_gym/resources/robots/g1_description/g1_29dof_rev_1_0.xml` and adjacent referenced meshes. Repository https://github.com/jlkd/unitree_rl_gym.git; observed base `8d4a1a5be13807577ce9876e0cc8cb8261f43d99` (separate curated backup may include local changes).

The companion source project `/home/jykd/g1_cup_hold_isaaclab_project` is backed up separately. The generated prior and private `/home/jykd/g1_expert_data/reach_hold_lift` sessions remain excluded.

Base commits above are reference pins, not proof that every external working-tree
change has already been backed up. Keep this repository private until the final
staged-content secret review is complete. Original project source is preserved;
only this scope note and backup-ignore rules are newly added.

