#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generate fixed-pelvis G1 MuJoCo scenes for both measured cup masses."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_G1_SOURCE = (
    Path.home()
    / "unitree_rl_gym/resources/robots/g1_description/g1_29dof_rev_1_0.xml"
)
DEFAULT_PRIOR_SOURCE = (
    Path.home() / "g1_cup_hold_isaaclab_project/assets/generated/hold_prior.json"
)
MASS_CASES = {"empty": 0.1547, "filled": 0.4491}
EMPTY_CUP_MASS = MASS_CASES["empty"]
WATER_MASS = MASS_CASES["filled"] - EMPTY_CUP_MASS
WATER_DENSITY = 1000.0
SHELL_INERTIA_RADIUS = 0.0475
SHELL_INERTIA_HEIGHT = 0.225
WATER_RADIUS = 0.035
LOWER_SECTION_BOTTOM_Z = -0.1125
LOWER_SECTION_HEIGHT = 0.080

JOINT_GROUPS = {
    "legs": {
        "patterns": ("hip", "knee", "ankle"),
        "effort": 140.0,
        "armature": 0.03,
        "kp": 200.0,
        "kd": 10.0,
    },
    "waist": {
        "patterns": ("waist",),
        "effort": 88.0,
        "armature": 0.01,
        "kp": 800.0,
        "kd": 20.0,
    },
    "shoulders_elbows": {
        "patterns": ("shoulder", "elbow"),
        "effort": 25.0,
        "armature": 0.01,
        "kp": 400.0,
        "kd": 8.0,
    },
    "wrists": {
        "patterns": ("wrist",),
        "effort": 5.0,
        "armature": 0.005,
        "kp": 80.0,
        "kd": 2.5,
    },
}

CUP_SECTIONS = (
    ("lower", 0.035, 0.080, -0.0725, "0.18 0.22 0.25 1"),
    ("holding_band", 0.040, 0.125, 0.0300, "0.30 0.36 0.40 1"),
    ("lid", 0.0475, 0.020, 0.1025, "0.08 0.45 0.70 1"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _indent(tree: ET.ElementTree) -> None:
    ET.indent(tree, space="  ")


def _joint_parameters(name: str) -> tuple[float, float, float, float]:
    for group in JOINT_GROUPS.values():
        if any(pattern in name for pattern in group["patterns"]):
            return (
                float(group["effort"]),
                float(group["armature"]),
                float(group["kp"]),
                float(group["kd"]),
            )
    raise ValueError(f"No controller group for joint: {name}")


def _configure_robot(root: ET.Element, source: Path) -> None:
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.attrib.update(
        {
            "angle": "radian",
            "meshdir": str((source.parent / "meshes").resolve()),
            "autolimits": "true",
        }
    )

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(
        {
            "timestep": f"{1.0 / 120.0:.12f}",
            "integrator": "implicitfast",
            "solver": "Newton",
            "cone": "elliptic",
            "iterations": "50",
            "ls_iterations": "10",
            "gravity": "0 0 -9.81",
        }
    )

    pelvis = root.find("worldbody/body[@name='pelvis']")
    if pelvis is None:
        raise ValueError("Source model has no pelvis body")
    pelvis.set("pos", "0 0 0.740")
    free_joint = pelvis.find("joint[@name='floating_base_joint']")
    if free_joint is None:
        raise ValueError("Source model has no floating_base_joint")
    pelvis.remove(free_joint)

    for joint in pelvis.findall(".//joint"):
        name = joint.attrib["name"]
        effort, armature, _, kd = _joint_parameters(name)
        joint.set("armature", f"{armature:.6f}")
        joint.set("damping", f"{kd:.6f}")
        joint.set("actuatorfrclimited", "true")
        joint.set("actuatorfrcrange", f"{-effort:g} {effort:g}")

    # Robot collision geoms use bit 1 and accept cup/table bits 2/4. This
    # reproduces Isaac's disabled robot self-collision while retaining all
    # robot-object and robot-table contacts.
    for geom in pelvis.findall(".//geom"):
        if geom.get("contype") == "0":
            continue
        geom.set("contype", "1")
        geom.set("conaffinity", "6")
        geom.set("friction", "1.0 0.005 0.0001")

    for side in ("left", "right"):
        wrist = pelvis.find(f".//body[@name='{side}_wrist_yaw_link']")
        if wrist is None:
            raise ValueError(f"Source model has no {side}_wrist_yaw_link")
        visual = wrist.find(f"geom[@mesh='{side}_rubber_hand']")
        if visual is None:
            raise ValueError(f"Source model has no {side} rubber-hand mesh")
        ET.SubElement(
            wrist,
            "geom",
            {
                "name": f"{side}_hand_collision",
                "type": "mesh",
                "mesh": f"{side}_rubber_hand",
                "pos": visual.get("pos", "0 0 0"),
                "quat": visual.get("quat", "1 0 0 0"),
                "contype": "1",
                "conaffinity": "6",
                "group": "3",
                # PhysX multiplies the robot/cup friction coefficients in the
                # source task (1.2 * 1.6 = 1.92). MuJoCo otherwise selects one
                # geom's coefficient, so put the effective value on the pair.
                "friction": "1.92 0.01 0.001",
                "condim": "6",
                "rgba": "0.2 0.8 0.2 0.12",
            },
        )
        # The sites reproduce the STL centroids used by the Isaac task. The
        # rubber-hand fixed-frame offset is already included in these values.
        y = -0.003609 if side == "left" else 0.003609
        ET.SubElement(
            wrist,
            "site",
            {
                "name": f"{side}_hand_center",
                "pos": f"0.108105 {y:.6f} 0.003178",
                "size": "0.007",
                "rgba": "0.1 1 0.1 1",
            },
        )

    actuator = root.find("actuator")
    if actuator is None:
        raise ValueError("Source model has no actuator section")
    joints = {joint.attrib["name"]: joint for joint in pelvis.findall(".//joint")}
    for motor in actuator.findall("motor"):
        joint_name = motor.attrib["joint"]
        effort, _, kp, _ = _joint_parameters(joint_name)
        motor.tag = "position"
        motor.set("kp", f"{kp:.6f}")
        motor.set("ctrllimited", "true")
        motor.set("ctrlrange", joints[joint_name].attrib["range"])
        motor.set("forcelimited", "true")
        motor.set("forcerange", f"{-effort:g} {effort:g}")
        motor.attrib.pop("gear", None)


def cup_inertial_properties(case: str) -> tuple[float, float, float, float, float]:
    """Return mass, COM-z, Ixx/Iyy, Izz, and assumed water height.

    The empty shell's balance point has not yet been measured, so its COM is
    provisionally placed at the geometric cup center and its inertia uses the
    same conservative max-radius cylinder as the Isaac task.  In the filled
    case, the measured additional mass is represented as 1000 kg/m^3 water in
    the 70 mm-diameter lower section and combined with the shell using the
    parallel-axis theorem.
    """
    if case not in MASS_CASES:
        raise ValueError(f"Unknown mass case: {case}")
    shell_i_xy = EMPTY_CUP_MASS * (
        3.0 * SHELL_INERTIA_RADIUS**2 + SHELL_INERTIA_HEIGHT**2
    ) / 12.0
    shell_i_z = 0.5 * EMPTY_CUP_MASS * SHELL_INERTIA_RADIUS**2
    if case == "empty":
        return EMPTY_CUP_MASS, 0.0, shell_i_xy, shell_i_z, 0.0

    water_height = WATER_MASS / (WATER_DENSITY * math.pi * WATER_RADIUS**2)
    if water_height > LOWER_SECTION_HEIGHT:
        raise ValueError(
            f"Measured water mass needs {water_height:.4f} m of fill height, "
            f"more than the {LOWER_SECTION_HEIGHT:.4f} m lower section"
        )
    water_com_z = LOWER_SECTION_BOTTOM_Z + 0.5 * water_height
    total_mass = EMPTY_CUP_MASS + WATER_MASS
    combined_com_z = WATER_MASS * water_com_z / total_mass
    water_i_xy = WATER_MASS * (3.0 * WATER_RADIUS**2 + water_height**2) / 12.0
    water_i_z = 0.5 * WATER_MASS * WATER_RADIUS**2
    combined_i_xy = (
        shell_i_xy
        + EMPTY_CUP_MASS * combined_com_z**2
        + water_i_xy
        + WATER_MASS * (water_com_z - combined_com_z) ** 2
    )
    combined_i_z = shell_i_z + water_i_z
    return total_mass, combined_com_z, combined_i_xy, combined_i_z, water_height


def _add_task_scene(root: ET.Element, case: str) -> None:
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Source model has no worldbody")

    # Unitree's revisioned source includes a small demonstration floor in a
    # second worldbody section. Replace it with this task's collision masks.
    for section in root.findall("worldbody"):
        for geom in tuple(section.findall("geom")):
            if geom.get("name") == "floor":
                section.remove(geom)

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "size": "2 2 0.05",
            "contype": "4",
            "conaffinity": "1",
            "friction": "1.0 0.005 0.0001",
            "rgba": "0.12 0.14 0.16 1",
        },
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "table_collision",
            "type": "box",
            "pos": "0.55 0 0.731",
            "size": "0.275 0.325 0.014",
            "contype": "4",
            "conaffinity": "3",
            "friction": "1.0 0.005 0.0001",
            "rgba": "0.42 0.28 0.16 1",
        },
    )

    cup = ET.SubElement(worldbody, "body", {"name": "cup", "pos": "0.500 -0.095 0.8575"})
    mass, com_z, i_xy, i_z, water_height = cup_inertial_properties(case)
    ET.SubElement(
        cup,
        "inertial",
        {
            "pos": f"0 0 {com_z:.12f}",
            "mass": f"{mass:.12f}",
            "diaginertia": f"{i_xy:.12f} {i_xy:.12f} {i_z:.12f}",
        },
    )
    ET.SubElement(cup, "freejoint", {"name": "cup_freejoint"})
    for name, radius, height, z, color in CUP_SECTIONS:
        ET.SubElement(
            cup,
            "geom",
            {
                "name": f"cup_{name}",
                "type": "cylinder",
                "pos": f"0 0 {z:.7f}",
                "size": f"{radius:.7f} {height / 2.0:.7f}",
                "density": "0",
                "contype": "2",
                "conaffinity": "5",
                "friction": "1.92 0.01 0.001",
                "condim": "6",
                "priority": "1",
                "rgba": color,
                "solref": "0.006 1",
                "solimp": "0.95 0.99 0.001",
            },
        )
    ET.SubElement(cup, "site", {"name": "cup_center", "size": "0.008", "rgba": "1 0.8 0 1"})
    ET.SubElement(
        cup,
        "site",
        {
            "name": "cup_mass_center",
            "pos": f"0 0 {com_z:.12f}",
            "size": "0.006",
            "rgba": "1 0 1 1",
        },
    )
    if water_height > 0.0:
        ET.SubElement(
            cup,
            "site",
            {
                "name": "assumed_water_center",
                "pos": f"0 0 {LOWER_SECTION_BOTTOM_Z + 0.5 * water_height:.12f}",
                "size": "0.005",
                "rgba": "0.1 0.5 1 1",
            },
        )

    ET.SubElement(worldbody, "light", {"pos": "1 -1 2.5", "dir": "-0.3 0.3 -1", "directional": "true"})
    statistic = root.find("statistic")
    if statistic is None:
        statistic = ET.SubElement(root, "statistic")
    statistic.attrib.update({"center": "0.45 0 0.85", "extent": "1.25"})


def build_scene(source: Path, destination: Path, case: str) -> None:
    """Generate one fixed-pelvis, physical cup-holding scene."""
    tree = ET.parse(source)
    root = tree.getroot()
    root.set("model", f"g1_cup_hold_{case}_{MASS_CASES[case]:.4f}kg")
    _configure_robot(root, source)
    _add_task_scene(root, case)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _indent(tree)
    tree.write(destination, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1_source", type=Path, default=DEFAULT_G1_SOURCE)
    parser.add_argument("--prior_source", type=Path, default=DEFAULT_PRIOR_SOURCE)
    args = parser.parse_args()
    if not args.g1_source.is_file():
        parser.error(f"G1 source does not exist: {args.g1_source}")
    if not args.prior_source.is_file():
        parser.error(f"Isaac motion prior does not exist: {args.prior_source}")

    generated = PROJECT_ROOT / "assets/generated"
    scene_records: dict[str, dict[str, object]] = {}
    for case, mass in MASS_CASES.items():
        destination = generated / f"g1_cup_hold_{case}.xml"
        build_scene(args.g1_source.resolve(), destination, case)
        print(f"Wrote {destination} ({mass:.4f} kg)")
        _, com_z, i_xy, i_z, water_height = cup_inertial_properties(case)
        scene_records[case] = {
            "scene": str(destination),
            "scene_sha256": _sha256(destination),
            "total_mass_kg": mass,
            "cup_body_com_z_m": com_z,
            "diagonal_inertia_kg_m2": [i_xy, i_xy, i_z],
            "assumed_water_height_m": water_height,
        }
    shutil.copyfile(args.prior_source, generated / "hold_prior.json")
    print(f"Copied {generated / 'hold_prior.json'}")
    provenance = {
        "schema_version": 1,
        "g1_source": {
            "path": str(args.g1_source.resolve()),
            "sha256": _sha256(args.g1_source),
        },
        "isaac_motion_prior_source": {
            "path": str(args.prior_source.resolve()),
            "sha256": _sha256(args.prior_source),
        },
        "mass_cases": scene_records,
        "inertia_assumptions": {
            "empty_shell_com": "unmeasured; provisional geometric center",
            "empty_shell_shape": "uniform 0.225 m x 0.095 m max-diameter cylinder",
            "water_density_kg_m3": WATER_DENSITY,
            "water_mass_kg": WATER_MASS,
            "water_shape": "rigid cylinder in 0.070 m-diameter lower section; no slosh",
        },
    }
    provenance_path = generated / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {provenance_path}")


if __name__ == "__main__":
    main()
