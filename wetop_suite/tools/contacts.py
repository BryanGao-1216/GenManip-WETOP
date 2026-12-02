"""Intersect rigid robot links, instruments and labware in the composed USD replay."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import fcl
import numpy as np
from check_task14_contacts import ARMS, CONNECTED, LAB, Part, intersections
from pxr import Usd, UsdGeom, UsdPhysics
from robot import ROOT


def assembly_parts(stage, metadata, collider):
    parts = []
    for name in ("base_link", "body4", "wheel1", "wheel2", "wheel3"):
        parts.append((Part(stage, name, f"{ROOT}/{name}"), "robot", False))
    for code in ARMS.values():
        for index in range(9):
            name = f"link{index}" if index else "base_link"
            path = f"{ROOT}/{code}/{name}"
            parts.append(
                (
                    Part(stage, f"{code}/{name}", path, arm=code, link=index),
                    "robot",
                    True,
                )
            )
    if collider:
        for name in ("Table", "Furniture"):
            parts.append(
                (Part(stage, name, "/World/" + name, collider=True), "bench", False)
            )
    for prim in stage.GetPrimAtPath("/World/Backdrop").GetChildren():
        parts.append(
            (
                Part(stage, prim.GetName(), str(prim.GetPath())),
                "bench" if prim.GetName() in ("bench", "OvenCart") else "dressing",
                False,
            )
        )
    for name, kind in metadata["assets"].items():
        root = stage.GetPrimAtPath(LAB + name)
        joints = [
            p.GetName() for p in root.GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        contents = ["Liquid", "Powder", "Digits", "MirrorFilm", "Exterior/BathWater"]
        contents.extend(
            p.GetName() for p in root.GetChildren() if p.GetName().startswith("Solid")
        )
        parts.append(
            (Part(stage, name, LAB + name, contents + joints, collider), name, True)
        )
        for joint in joints:
            parts.append(
                (
                    Part(
                        stage,
                        name + "/" + joint,
                        LAB + name + "/" + joint,
                        collider=collider,
                    ),
                    name,
                    True,
                )
            )
    return parts


def relevant(a, b):
    p, owner, moves = a
    q, other, moves_other = b
    if p.arm and p.arm == q.arm:
        return tuple(sorted((p.link, q.link))) not in CONNECTED
    if owner == other == "robot":
        if p.arm and q.arm:
            return True
        fixed, link = (q, p) if p.arm else (p, q)
        return bool(link.arm and not (fixed.name == "body4" and link.link <= 1))
    # Components of the same instrument contain designed joint interfaces.
    if owner == other and owner != "dressing":
        return False
    if {owner, other} == {"bench", "dressing"}:
        return False
    return True


def audit(folder, substeps=4, frame_zero=False):
    metadata = json.loads((folder / "task.json").read_text())
    stage = Usd.Stage.Open(str(folder / "reference.usda"))
    count = metadata["frames"]
    if stage.GetStartTimeCode() != 0 or stage.GetEndTimeCode() != count - 1:
        raise ValueError(f"USD time range disagrees with {folder}/task.json")
    if substeps < 1:
        raise ValueError("substeps must be positive")
    groups = {}
    moving = []
    for mode in ("visible", "labware_colliders"):
        assemblies = assembly_parts(stage, metadata, mode == "labware_colliders")
        pairs = [
            (i, j)
            for i, j in itertools.combinations(range(len(assemblies)), 2)
            if relevant(assemblies[i], assemblies[j])
        ]
        if metadata["task"] == "14":
            # The fixed glass rod is mounted through the acrylic shelf in the
            # original Task 14 backdrop. All moving objects still test both.
            pairs = [
                (i, j)
                for i, j in pairs
                if {assemblies[i][0].name, assemblies[j][0].name}
                != {"acrylic_rack", "rod"}
            ]
        all_pairs = np.array(pairs, dtype=int).T
        moving_pairs = np.array(
            [(i, j) for i, j in pairs if assemblies[i][2] or assemblies[j][2]],
            dtype=int,
        ).T
        groups[mode] = ([p for p, _, _ in assemblies], all_pairs, moving_pairs)
        moving.extend(p for p, _, mobile in assemblies if mobile)
    hits = {mode: {} for mode in groups}
    samples = 1 if frame_zero else (count - 1) * substeps + 1
    request = fcl.CollisionRequest(num_max_contacts=1, enable_contact=True)
    for tick in range(samples):
        t = tick / substeps
        if tick:
            cache = UsdGeom.XformCache(t)
            for part in moving:
                part.update(cache)
        for mode, (parts, all_pairs, moving_pairs) in groups.items():
            intersections(
                parts, moving_pairs if tick else all_pairs, request, hits[mode], t
            )
    return {
        "task": metadata["task"],
        "frames": count,
        "samples": samples,
        "substeps": substeps,
        "input_sha256": {
            n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
            for n in ("scene.usdc", "reference.usda", "frames.jsonl")
        },
        "intersections": hits,
        "passed": not any(hits.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--reset-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit(args.folder, args.substeps, args.reset_only)
    output = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.write_text(output)
    else:
        print(output, end="")
    raise SystemExit(0 if report["passed"] else 1)
