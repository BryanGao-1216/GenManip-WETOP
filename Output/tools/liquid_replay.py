"""Run the GPU liquid solver on reference poses or a measured PhysX trajectory."""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as src:
        return [json.loads(line) for line in src]


def reference_trajectory(folder):
    return read_rows(folder / "frames.jsonl")


def first_reference(folder):
    with (folder / "frames.jsonl").open() as source:
        return json.loads(next(source))


def reference_key(folder):
    key = hashlib.sha256()
    for path in (
        folder / "frames.jsonl",
        folder / "task.json",
        folder / "scene.usdc",
        Path(__file__).with_name("liquid_physics.py"),
        Path(__file__).with_name("liquid_water.usda"),
    ):
        key.update(hashlib.sha256(path.read_bytes()).digest())
    if "bath" in json.loads((folder / "task.json").read_text())["assets"].values():
        key.update(
            hashlib.sha256(
                Path(__file__).with_name("liquid_bath.npz").read_bytes()
            ).digest()
        )
    return key.hexdigest()


def compose_reference(folder, surface, target, fps, end):
    from pxr import Sdf

    layer = Sdf.Layer.CreateNew(str(target.resolve()))
    layer.subLayerPaths = [
        os.path.relpath(path.resolve(), target.parent.resolve())
        for path in (surface, folder / "reference.usda")
    ]
    layer.defaultPrim = "World"
    layer.startTimeCode, layer.endTimeCode = 0, end
    layer.framesPerSecond = layer.timeCodesPerSecond = fps
    layer.Save()


def install_reference(folder, recording):
    from pxr import Sdf

    cache = folder / "liquid"
    cache.mkdir(exist_ok=True)
    summary = json.loads((recording / "liquid.json").read_text())
    if summary["trajectory"] != "reference_rigid_poses" or summary[
        "reference_key"
    ] != reference_key(folder):
        raise ValueError(f"Liquid cache does not match {folder}")
    with TemporaryDirectory(dir=cache) as temp:
        pending = Path(temp)
        for name in ("liquid_surface.usdc", "liquid.json"):
            shutil.copyfile(recording / name, pending / name)
        (pending / "liquid.jsonl.gz").write_bytes(
            gzip.compress((recording / "liquid.jsonl").read_bytes(), mtime=0)
        )
        for name in ("liquid_surface.usdc", "liquid.jsonl.gz", "liquid.json"):
            (pending / name).replace(cache / name)
    layer = Sdf.Layer.FindOrOpen(str((folder / "reference.usda").resolve()))
    surface = "liquid/liquid_surface.usdc"
    if surface not in layer.subLayerPaths:
        layer.subLayerPaths.insert(0, surface)
        data = dict(layer.customLayerData)
        data["wetop:representation"] = (
            "kinematic reference with PhysX PBD liquid and scripted reaction colours"
        )
        layer.customLayerData = data
        layer.Save()


def path_poses(row):
    if "object_poses" in row:
        return {
            k: (p["p_m"], np.roll(p["q_wxyz"], -1))
            for k, p in row["object_poses"].items()
        }
    return row["poses"]


@contextmanager
def attached(stage):
    import carb
    import omni.physx.bindings._physx as bindings
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdUtils

    settings = carb.settings.get_settings()
    keys = [bindings.SETTING_UPDATE_TO_USD, bindings.SETTING_UPDATE_PARTICLES_TO_USD]
    old = [settings.get(k) for k in keys]
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    native = get_physx_simulation_interface()
    try:
        for k in keys:
            settings.set(k, True)
        native.attach_stage(stage_id.ToLongInt())
        try:
            yield native
        finally:
            native.detach_stage()
    finally:
        cache.Erase(stage_id)
        for k, v in zip(keys, old):
            settings.set(k, v)


def dye_shader(stage, material):
    from pxr import Sdf, UsdShade

    reader = UsdShade.Shader.Define(stage, material + "/Dye")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader = UsdShade.Shader(stage.GetPrimAtPath(material + "/PreviewSurface"))
    shader.GetInput("diffuseColor").ConnectToSource(reader.ConnectableAPI(), "result")


def live_color(fluid):
    from liquid_physics import MATERIAL, SYSTEM
    from pxr import UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh(fluid.stage.GetPrimAtPath(SYSTEM + "/Isosurface"))
    if not mesh:
        raise RuntimeError("PhysX did not generate the live liquid surface")
    if not fluid.stage.GetPrimAtPath(MATERIAL + "/Dye"):
        dye_shader(fluid.stage, MATERIAL)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
            UsdShade.Material.Get(fluid.stage, MATERIAL)
        )
    if len(fluid.sets) == 1:
        name = next(iter(fluid.sets))
        mesh.CreateDisplayColorPrimvar("constant").Set([fluid.colors[name]])
        return
    points = np.asarray(mesh.GetPointsAttr().Get()).reshape(-1, 3)
    xf = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    verts = points @ xf[:3, :3] + xf[3, :3]
    particles = fluid.points()
    dyes = np.empty((len(particles), 3), dtype="f")
    for name, subset in fluid.pieces.items():
        dyes[subset] = fluid.colors[name]
    colors = dyes[cKDTree(particles).query(verts)[1]]
    mesh.CreateDisplayColorPrimvar("vertex").Set(Vt.Vec3fArray.FromNumpy(colors))


class SurfaceRecording:
    def __init__(self, path, folder, initial, fps, measured, fluid):
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        self.stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(self.stage, "Z")
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetTimeCodesPerSecond(fps)
        self.stage.SetFramesPerSecond(fps)
        self.stage.GetRootLayer().customLayerData = {
            "wetop:referenceKey": reference_key(folder),
            "wetop:trajectory": "observed" if measured else "reference",
            "wetop:engine": "PhysX PBD",
        }
        for path in fluid.hidden:
            self.stage.OverridePrim(path).SetActive(False)
        self.mesh = UsdGeom.Mesh.Define(self.stage, "/World/LiquidSurface")
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(True)
        mat = "/World/FluidLooks/Water"
        UsdGeom.Scope.Define(self.stage, "/World/FluidLooks")
        src = Sdf.Layer.FindOrOpen(
            str(Path(__file__).with_name("liquid_water.usda").resolve())
        )
        Sdf.CopySpec(src, "/Water", self.stage.GetRootLayer(), mat)
        dye_shader(self.stage, mat)
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(
            UsdShade.Material(self.stage.GetPrimAtPath(mat))
        )
        self.color = self.mesh.CreateDisplayColorPrimvar("vertex")
        self.initial_colors = initial["colors"]

    def write(self, index, fluid, row):
        from liquid_physics import SYSTEM
        from pxr import Usd, UsdGeom, Vt

        mesh = UsdGeom.Mesh(fluid.stage.GetPrimAtPath(SYSTEM + "/Isosurface"))
        if not mesh:
            raise RuntimeError("PhysX did not create the liquid isosurface")
        points = mesh.GetPointsAttr().Get()
        faces = mesh.GetFaceVertexIndicesAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        if points is None or faces is None:
            raise RuntimeError("Native liquid surface is missing")
        verts = np.asarray(points, dtype="f").reshape(-1, 3)
        xf = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
        verts = (verts @ xf[:3, :3] + xf[3, :3]).astype("f")
        t = Usd.TimeCode(index)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(verts), t)
        self.mesh.GetFaceVertexIndicesAttr().Set(faces, t)
        self.mesh.GetFaceVertexCountsAttr().Set(counts, t)
        self.mesh.GetExtentAttr().Set(
            Vt.Vec3fArray.FromNumpy(
                np.array([verts.min(axis=0), verts.max(axis=0)], dtype="f")
            )
            if len(verts)
            else Vt.Vec3fArray([(0, 0, 0), (0, 0, 0)]),
            t,
        )
        # Dye follows the originating particles. A recipe colour change in a vessel
        # affects only its current contents (e.g. the blue-bottle demonstration).
        particles = fluid.points()
        dyes = np.empty((len(particles), 3), dtype="f")
        for name, subset in fluid.pieces.items():
            dyes[subset] = fluid.colors[name]
        for name, profile in fluid.profiles.items():
            color = row.get("colors", {}).get(name)
            if color is None or np.array_equal(color, self.initial_colors[name]):
                continue
            p, q = path_poses(row)[name]
            v = Rotation.from_quat(q).inv().apply(particles - p)
            z = v[:, 2]
            inside = (
                (z >= profile[0, 1])
                & (z <= profile[-1, 1])
                & (
                    np.hypot(v[:, 0], v[:, 1])
                    < np.interp(z, profile[:, 1], profile[:, 0])
                )
            )
            dyes[inside] = color
        vertex_colors = (
            dyes[cKDTree(particles).query(verts)[1]]
            if len(verts)
            else np.empty((0, 3), dtype="f")
        )
        self.color.Set(Vt.Vec3fArray.FromNumpy(vertex_colors), t)
        self.stage.SetEndTimeCode(index)

    def save(self):
        self.stage.GetRootLayer().Save()


def solve(folder, rows, *, surface_path=None, output=None, measured=False):
    from liquid_physics import ParticleLiquid, table_bounds, wet
    from pxr import Usd, UsdGeom

    metadata = json.loads((folder / "task.json").read_text())
    initial = first_reference(folder)
    fps = metadata["fps"]
    if not wet(initial):
        return None
    if not rows:
        raise ValueError("Empty liquid trajectory")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    initial["poses"] = path_poses(rows[0])
    rigid = Usd.Stage.Open(str((folder / "scene.usdc").resolve()), Usd.Stage.LoadNone)
    fluid = ParticleLiquid(
        stage,
        metadata,
        initial,
        surface=surface_path is not None,
        bench=table_bounds(rigid),
    )
    hz = fluid.hz
    recording = (
        SurfaceRecording(surface_path, folder, initial, fps, measured, fluid)
        if surface_path
        else None
    )
    times = np.array(
        [row["timestamp"] if measured else i / fps for i, row in enumerate(rows)]
    )
    names = list(fluid.ops)
    poses = [path_poses(row) for row in rows]
    joints = [
        row.get("instrument_joints" if measured else "joints", {}) for row in rows
    ]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Liquid inputs require strictly increasing simulation times")
    pos = np.array([[frame[name][0] for name in names] for frame in poses])
    quat = np.array([[frame[name][1] for name in names] for frame in poses])
    history = []
    elapsed = 0.0
    with attached(stage) as native:

        def step(dt):
            nonlocal elapsed
            native.simulate(dt, elapsed)
            native.fetch_results()
            elapsed += dt

        for _ in range(hz // 2):
            step(1 / hz)
        for i, row in enumerate(rows):
            if i:
                span = times[i] - times[i - 1]
                n = max(1, math.ceil(span * hz - 1e-8))
                p0, p1 = pos[i - 1 : i + 1]
                q0, q1 = quat[i - 1 : i + 1]
                q1 = q1 * np.where(np.sum(q0 * q1, axis=1) < 0, -1, 1)[:, None]
                j0, j1 = joints[i - 1 : i + 1]
                moving = (
                    np.max(abs(p1 - p0)) > 1e-10
                    or np.max(abs(q1 - q0)) > 1e-10
                    or j1 != j0
                )
                for j in range(1, n + 1):
                    if moving:
                        a = j / n
                        p = p0 + a * (p1 - p0)
                        q = q0 + a * (q1 - q0)
                        q /= np.linalg.norm(q, axis=1)[:, None]
                        angle = {
                            k: (1 - a) * j0.get(k, 0) + a * j1.get(k, 0)
                            for k in j0.keys() | j1.keys()
                        }
                        fluid.set_pose(dict(zip(names, zip(p, q))), angle)
                    step(span / n)
            entry = fluid.measure(poses[i])
            history.append(
                {"frame": row.get("frame", i), "time_s": float(times[i]), **entry}
            )
            if recording:
                recording.write(
                    float((times[i] - times[0]) * fps) if measured else i, fluid, row
                )
        final_points = fluid.points().copy()
    if recording:
        recording.save()
    final = history[-1]
    by_source = final["particles_by_source"]
    total_ml = sum(fluid.volumes.values())
    total_out = sum(final["ml"].values())
    error = abs(total_out - total_ml)
    if error > 1e-6 or not all(
        sum(sum(x.values()) for x in r["particles_by_source"].values()) == fluid.count
        for r in history
    ):
        raise RuntimeError(
            "PhysX liquid accounting did not conserve the initialized particles"
        )
    result = {
        "engine": "PhysX GPU PBD",
        "trajectory": "observed_rigid_poses" if measured else "reference_rigid_poses",
        "task": metadata["task"],
        "minimum_physics_hz": hz,
        "warmup_seconds": 0.5,
        "frames": len(rows),
        "initial_ml": {k: v for k, v in fluid.volumes.items() if v > 0},
        "initial_particles": {k: s.stop - s.start for k, s in fluid.pieces.items()},
        "ml_per_particle": fluid.weights,
        "particle_spacing_m": fluid.pitch,
        "final_particles_by_source": by_source,
        "final_ml": final["ml"],
        "initial_settled_ml": history[0]["ml"],
        "mass_balance_error_ml": error,
        "reference_key": reference_key(folder),
    }
    if output:
        output.mkdir(parents=True, exist_ok=True)
        (output / "liquid.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in history)
        )
        np.savez_compressed(
            output / "liquid_final.npz",
            **{k: final_points[subset] for k, subset in fluid.pieces.items()},
        )
        (output / "liquid.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--task", action="append", type=int, choices=range(1, 21))
    parser.add_argument(
        "--observed",
        type=Path,
        help="One episode observed.jsonl[.gz], requires one --task",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--surface", action="store_true")
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install complete reference surfaces in the suite and attach them to reference.usda",
    )
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.observed and len(args.task or []) != 1:
        parser.error("--observed requires exactly one task")
    if args.install and (not args.surface or args.observed):
        parser.error("--install requires --surface on reference trajectories")
    from capture import preload_aws_sdk

    preload_aws_sdk()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "active_gpu": args.gpu,
            "physics_gpu": args.gpu,
            "multi_gpu": False,
            "extra_args": ["--/plugins/carb.tasking.plugin/threadCount=4"],
        }
    )
    status = 1
    try:
        from liquid_physics import wet

        args.output.mkdir(parents=True, exist_ok=False)
        for n in args.task or range(1, 21):
            folder = args.suite.resolve() / "tasks" / f"task_{n:02}"
            rows = (
                read_rows(args.observed)
                if args.observed
                else reference_trajectory(folder)
            )
            if not wet(first_reference(folder)):
                continue
            dst = args.output / folder.name
            dst.mkdir()
            res = solve(
                folder,
                rows,
                output=dst,
                surface_path=(dst / "liquid_surface.usdc") if args.surface else None,
                measured=args.observed is not None,
            )
            if args.surface and not args.observed:
                if args.install:
                    install_reference(folder, dst)
                compose_reference(
                    folder,
                    dst / "liquid_surface.usdc",
                    dst / "liquid_reference.usda",
                    json.loads((folder / "task.json").read_text())["fps"],
                    len(rows) - 1,
                )
            print(folder.name, res["final_ml"], flush=True)
        status = 0
    except Exception:
        import traceback

        traceback.print_exc()
    finally:
        from physics_probe import close_simulation

        close_simulation(app, status)


if __name__ == "__main__":
    main()
