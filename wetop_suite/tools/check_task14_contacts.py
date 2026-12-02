#!/usr/bin/env python3
"""Check the baked weighing replay against the composed USD geometry, without Isaac Kit."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import fcl
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from robot import ROOT
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from task14_labware import POWDER_SURFACE_Z, SPOON_BOWL_CENTER
from tasks import WEIGHING_SPOON_REST

LAB = "/World/Objects/"
ARMS = {"left": "fl", "right": "fr"}
# These links share an authored joint or the fixed shoulder mounting hardware.
CONNECTED = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (6, 8)}
# At this precision the horizontal patches of the pan and dish can touch.
SURFACE_EPSILON = 1e-8


def triangulate(prim, collider):
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        if collider and prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            approximation = (
                UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            )
            if approximation == "convexHull":
                return points, ConvexHull(points).simplices
            if approximation != "none":
                raise ValueError(
                    f"Unsupported collision approximation on {prim.GetPath()}"
                )
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        if np.all(counts == 3):
            return points, indices.reshape(-1, 3)
        starts = np.cumsum(counts) - counts
        faces = []
        for j in range(1, int(counts.max()) - 1):
            valid = starts[counts > j + 1]
            faces.append(
                np.column_stack(
                    (indices[valid], indices[valid + j], indices[valid + j + 1])
                )
            )
        return points, np.vstack(faces)
    if prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        points = np.array(list(itertools.product((-0.5, 0.5), repeat=3))) * size
        return points, ConvexHull(points).simplices
    if prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        angles = np.arange(96) * 2 * np.pi / 96
        circle = (
            np.column_stack((np.cos(angles), np.sin(angles)))
            * cyl.GetRadiusAttr().Get()
        )
        height = cyl.GetHeightAttr().Get() / 2
        points = np.column_stack(
            (np.tile(circle, (2, 1)), np.repeat([-height, height], len(circle)))
        )
        axis = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[cyl.GetAxisAttr().Get()]
        points = points[:, axis]
        return points, ConvexHull(points).simplices
    raise ValueError(f"Unsupported geometry {prim.GetTypeName()} at {prim.GetPath()}")


class Part:
    """Rigid subassembly. Bake static child transforms, including scale, into its triangles."""

    def __init__(
        self, stage, name, path, excluded=(), collider=False, arm=None, link=None
    ):
        self.name, self.arm, self.link = name, arm, link
        self.root = stage.GetPrimAtPath(path)
        cache = UsdGeom.XformCache(0.0)
        initial = np.asarray(cache.GetLocalToWorldTransform(self.root))
        self.inverse_initial = np.linalg.inv(initial)
        self.origin = initial[3, :3].copy()
        vertices, triangles, self.paths, self.face_ends = [], [], [], []
        count = 0
        skip = [self.root.GetPath().AppendPath(p) for p in excluded]
        for p in Usd.PrimRange(self.root, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Gprim) or any(p.GetPath().HasPrefix(s) for s in skip):
                continue
            if collider:
                if (
                    not p.HasAPI(UsdPhysics.CollisionAPI)
                    or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                ):
                    continue
            else:
                image = UsdGeom.Imageable(p)
                if (
                    image.ComputePurpose() == "guide"
                    or image.ComputeVisibility(0.0) == "invisible"
                ):
                    continue
            points, faces = triangulate(p, collider)
            xf = np.asarray(cache.GetLocalToWorldTransform(p))
            vertices.append(points @ xf[:3, :3] + xf[3, :3] - self.origin)
            triangles.append(faces + count)
            count += len(points)
            self.face_ends.append(
                (self.face_ends[-1] if self.face_ends else 0) + len(faces)
            )
            self.paths.append(str(p.GetPath()))
        if not triangles:
            raise ValueError(f"No geometry for {name} at {path}")
        vertices, triangles = np.vstack(vertices), np.vstack(triangles)
        self.model = fcl.BVHModel()
        self.model.beginModel(len(triangles), len(vertices))
        self.model.addSubModel(vertices, triangles)
        self.model.endModel()
        self.object = fcl.CollisionObject(self.model)
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        self.center, self.extent = (hi + lo) / 2, (hi - lo) / 2
        self.update(cache)

    def update(self, cache):
        delta = self.inverse_initial @ np.asarray(
            cache.GetLocalToWorldTransform(self.root)
        )
        axes = delta[:3, :3]
        if not np.allclose(axes @ axes.T, np.eye(3), rtol=0, atol=2e-6):
            raise ValueError(
                f"Nonrigid interpolation on {self.root.GetPath()} at {cache.GetTime()}"
            )
        rotation = Rotation.from_matrix(axes.T).as_matrix()
        translation = self.origin @ axes + delta[3, :3]
        self.object.setTransform(fcl.Transform(rotation, translation))
        center = self.center @ rotation.T + translation
        extent = self.extent @ np.abs(rotation.T)
        self.low, self.high = center - extent, center + extent

    def face_path(self, face):
        return self.paths[np.searchsorted(self.face_ends, face, side="right")]


def distance_mm(a, b):
    value = fcl.distance(
        a.object, b.object, fcl.DistanceRequest(), fcl.DistanceResult()
    )
    return max(0.0, value) * 1000


def check_pair(a, b):
    if a.arm and a.arm == b.arm:
        return tuple(sorted((a.link, b.link))) not in CONNECTED
    if a.name == "body4" and b.arm and b.link <= 1:
        return False
    return (
        a.arm is not None
        or b.arm is not None
        or a.name in ("boat", "spoon")
        or b.name in ("boat", "spoon")
    )


def pairs_for(parts):
    return np.array(
        [
            (i, j)
            for i, j in itertools.combinations(range(len(parts)), 2)
            if check_pair(parts[i], parts[j])
        ],
        dtype=int,
    ).T


def scene_parts(stage):
    common = [
        Part(stage, p.GetName(), str(p.GetPath()))
        for p in stage.GetPrimAtPath("/World/Backdrop").GetChildren()
    ]
    for name in ("base_link", "body4", "wheel1", "wheel2", "wheel3"):
        common.append(Part(stage, name, f"{ROOT}/{name}"))
    for arm in ARMS.values():
        for i in range(9):
            link = f"link{i}" if i else "base_link"
            common.append(
                Part(stage, f"{arm}/{link}", f"{ROOT}/{arm}/{link}", arm=arm, link=i)
            )

    groups = {}
    for mode in ("visible", "labware_colliders"):
        collider = mode == "labware_colliders"
        parts = common.copy()
        if collider:
            parts.append(Part(stage, "table_collider", "/World/Table", collider=True))
            parts.append(Part(stage, "table_legs", "/World/Furniture", collider=True))
        for name in ("boat", "spoon", "spoon_holder", "powder", "balance"):
            excluded = (
                ("Powder", "Liquid")
                if name != "balance"
                else ("Tare", "Pan", "Exterior/Pan", "Digits")
            )
            parts.append(Part(stage, name, LAB + name, excluded, collider))
        pan = "balance/Pan" if collider else "balance/Exterior/Pan"
        parts.append(Part(stage, "pan", LAB + pan, collider=collider))
        parts.append(Part(stage, "tare", LAB + "balance/Tare", collider=collider))
        groups[mode] = parts, pairs_for(parts)
    return groups


def intersections(parts, pairs, request, hits, time):
    low, high = np.stack([p.low for p in parts]), np.stack([p.high for p in parts])
    i, j = pairs
    overlap = np.minimum(high[i], high[j]) - np.maximum(low[i], low[j])
    for ai, bi in pairs[:, np.all(overlap > SURFACE_EPSILON, axis=1)].T:
        a, b = parts[ai], parts[bi]
        result = fcl.CollisionResult()
        if fcl.collide(a.object, b.object, request, result):
            contact = result.contacts[0]
            label = f"{a.name} | {b.name}"
            if label not in hits:
                hits[label] = {
                    "first_timecode": time,
                    "count": 0,
                    "meshes": [a.face_path(contact.b1), b.face_path(contact.b2)],
                }
            hits[label].update(last_timecode=time, count=hits[label]["count"] + 1)


def audit(folder, substeps):
    stage = Usd.Stage.Open(str(folder / "reference.usda"))
    states = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    metadata = json.loads((folder / "task.json").read_text())
    if (
        metadata["task"] != "14"
        or len(states) != metadata["frames"]
        or stage.GetStartTimeCode() != 0
        or stage.GetEndTimeCode() != len(states) - 1
    ):
        raise ValueError("Task, frame count or USD time range mismatch")
    groups = scene_parts(stage)
    by_name = {p.name: p for p in groups["visible"][0]}
    moving = {
        p
        for parts, _ in groups.values()
        for p in parts
        if p.arm or p.name in ("spoon", "boat", "tare")
    }
    request = fcl.CollisionRequest(num_max_contacts=1, enable_contact=True)
    hits = {name: {} for name in groups}
    count = (len(states) - 1) * substeps + 1
    grip_gaps = {"boat": [], "spoon": []}
    press_gaps, scoops = [], []
    unattended_motion = set()
    for tick in range(count):
        time = tick / substeps
        cache = UsdGeom.XformCache(time)
        for p in moving:
            p.update(cache)
        for mode, (parts, pairs) in groups.items():
            intersections(parts, pairs, request, hits[mode], time)
        i = tick // substeps
        state = states[i]
        held = state.get("grasped_by", {})
        for name, arm in held.items():
            if tick % substeps and states[i + 1].get("grasped_by", {}).get(name) != arm:
                continue
            gap = max(
                distance_mm(by_name[name], by_name[f"{ARMS[arm]}/link{n}"])
                for n in (7, 8)
            )
            grip_gaps[name].append(gap)
        if tick % substeps:
            continue
        if i:
            for name in grip_gaps:
                if (
                    state["poses"][name] != states[i - 1]["poses"][name]
                    and name not in held
                ):
                    unattended_motion.add(name)
        if state["joints"].get("balance/Tare", 0) > 1e-6:
            press_gaps.append(
                min(
                    distance_mm(by_name["tare"], by_name[f"fr/link{n}"]) for n in (7, 8)
                )
            )
        if i + 1 < len(states) and states[i + 1]["powder"].get("spoon", 0) > state[
            "powder"
        ].get("spoon", 0):
            spoon = np.asarray(cache.GetLocalToWorldTransform(by_name["spoon"].root))
            jar = np.asarray(cache.GetLocalToWorldTransform(by_name["powder"].root))
            center = np.array([*SPOON_BOWL_CENTER, 1]) @ spoon @ np.linalg.inv(jar)
            scoops.append(
                {
                    "frame": i,
                    "jar_wall_gap_mm": round(
                        distance_mm(by_name["spoon"], by_name["powder"]), 3
                    ),
                    "bowl_to_powder_center_mm": round(
                        1000 * np.linalg.norm(center[:3] - [0, 0, POWDER_SURFACE_Z]), 3
                    ),
                }
            )
    max_gaps = {
        name: round(max(values), 3) if values else None
        for name, values in grip_gaps.items()
    }
    final_mass = states[-1]["mass_g"]["balance"]
    spoon = np.asarray(cache.GetLocalToWorldTransform(by_name["spoon"].root))
    holder = np.asarray(cache.GetLocalToWorldTransform(by_name["spoon_holder"].root))
    parked_error = float(
        np.linalg.norm((spoon @ np.linalg.inv(holder))[3, :3] - WEIGHING_SPOON_REST)
    )
    checks = {
        "no_mesh_intersections": not any(hits.values()),
        "object_motion_while_grasped": not unattended_motion,
        "both_pads_within_0.5_mm_while_carrying": all(
            values and max(values) <= 0.5 for values in grip_gaps.values()
        ),
        "finger_within_0.5_mm_during_key_travel": bool(press_gaps)
        and max(press_gaps) <= 0.5,
        "three_scoops_at_powder_surface": len(scoops) == 3
        and all(s["bowl_to_powder_center_mm"] <= 1 for s in scoops),
        "boat_supported_on_pan": distance_mm(by_name["boat"], by_name["pan"]) <= 0.1,
        "spoon_parked_in_holder": parked_error < 0.0001
        and distance_mm(by_name["spoon"], by_name["spoon_holder"]) <= 0.1,
        "target_mass_reached": abs(final_mass - 0.2) < 1e-6,
    }
    return {
        "task": "14",
        "frames": len(states),
        "fps": stage.GetTimeCodesPerSecond(),
        "substeps": substeps,
        "sample_times": count,
        "pairs_per_sample": {
            mode: pairs.shape[1] for mode, (_, pairs) in groups.items()
        },
        "scope": "Sampled triangle-surface intersections for visible robot links, bench, set dressing and labware. The second pass uses authored labware colliders and includes the physical tabletop and legs. Joint mounting interfaces, powder grains and LCD segments are excluded.",
        "input_sha256": {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ("reference.usda", "scene.usdc", "frames.jsonl")
        },
        "intersections": hits,
        "max_grip_gap_mm": max_gaps,
        "max_key_gap_mm": round(max(press_gaps), 3) if press_gaps else None,
        "scoops": scoops,
        "final_mass_g": round(final_mass, 4),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="Task directory containing reference.usda and frames.jsonl",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=4,
        help="Samples per recorded frame interval (default 4)",
    )
    parser.add_argument(
        "--report", type=Path, help="Write the same JSON printed to stdout"
    )
    args = parser.parse_args()
    if args.substeps < 1:
        parser.error("--substeps must be positive")
    result = audit(args.folder, args.substeps)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(report)
    print(report, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
