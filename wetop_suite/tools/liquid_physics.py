"""PhysX PBD liquid with open vessels driven by the recorded or measured rigid poses."""

import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from lab_assets import ROD_LENGTH, ROD_RADIUS, VESSELS

ROOT = "/World/WetOpFluid"
SCENE = ROOT + "/Physics"
MATERIAL = ROOT + "/Water"
SYSTEM = ROOT + "/Particles"
HZ = 240
# These profiles follow the glass and the nozzle in lab_assets (radius, local Z, metres).
FUNNEL = [(0.0045, 0.0), (0.0045, 0.049), (0.0465, 0.106), (0.0485, 0.114)]
BURETTE = [(0.0026, 0.216), (0.0026, 0.250), (0.006, 0.256), (0.007, 0.520)]
BATH = [(0.0001, 0.062), (0.047, 0.065), (0.059, 0.124), (0.061, 0.128)]
# Water shown in the reconstructed bath asset (instrument_looks.hotplate).
BATH_FILL_ML = math.pi * 0.053**2 * 0.035 * 1e6


def table_bounds(stage):
    prim = stage.GetPrimAtPath("/World/Table")
    if not prim:
        raise ValueError("Missing table collider /World/Table")
    bound = (
        UsdGeom.BBoxCache(0, ["default", "guide", "proxy", "render"])
        .ComputeWorldBound(prim)
        .ComputeAlignedRange()
    )
    return tuple(bound.GetMidpoint()), tuple(bound.GetSize())


def interior(kind):
    if kind == "bath":
        return np.array(BATH)
    if kind == "funnel":
        return np.array(FUNNEL)
    if kind == "burette":
        return np.array(BURETTE)
    outer, wall = VESSELS[kind]
    profile = np.array(outer, dtype=float)
    profile[:, 0] -= wall
    floor = profile[0, 1] + wall
    result = np.vstack(
        (
            [np.interp(floor, profile[:, 1], profile[:, 0]), floor],
            profile[profile[:, 1] > floor],
        )
    )
    return result


def seed_points(profile, ml, pitch, min_z=None):
    # Equal-volume samples, placed from the closed bottom upward with wall clearance.
    count = max(1, round(ml * 1e-6 / pitch**3))
    low = profile[0, 1] if min_z is None else min_z
    rmax = profile[:, 0].max()
    axis = np.arange(-math.ceil(rmax / pitch), math.ceil(rmax / pitch) + 1) * pitch
    x, y = np.meshgrid(axis, axis)
    layers = []
    used = 0
    margin = 1.15 if pitch < 0.003 else 0.85
    for layer, z in enumerate(np.arange(low + pitch * 0.85, profile[-1, 1], pitch)):
        xx = x + (layer % 2) * pitch * 0.5
        yy = y + (layer % 2) * pitch * 0.5
        keep = (
            np.hypot(xx, yy)
            <= np.interp(z, profile[:, 1], profile[:, 0]) - pitch * margin
        )
        order = np.argsort(xx[keep] ** 2 + yy[keep] ** 2, kind="stable")
        layers.append(
            np.column_stack((xx[keep][order], yy[keep][order], np.full(len(order), z)))
        )
        used += len(order)
        if used >= count:
            return np.concatenate(layers)[:count]
    # Narrow glassware can hold its nominal volume while leaving only a few samples
    # across the bore. Conserve the prescribed mL using the actual sample count.
    points = np.concatenate(layers) if layers else np.empty((0, 3))
    if not len(points):
        raise ValueError("Liquid volume cannot be sampled inside this vessel")
    return points


def wet(initial):
    return any(v > 0 for v in initial["ml"].values())


def vessel_counts(points, pieces, geometries, poses, weights):
    """Classify every measured particle once and keep the source identity after mixing."""
    labels = np.full(len(points), -1, dtype=np.int16)
    names = list(geometries)
    for i, (name, prof) in enumerate(geometries.items()):
        p, q = poses[name]
        local = Rotation.from_quat(q).inv().apply(points - p)
        z = local[:, 2]
        inside = (
            (labels < 0)
            & (z >= prof[0, 1] - 0.0005)
            & (z <= prof[-1, 1])
            & (
                np.hypot(local[:, 0], local[:, 1])
                <= np.interp(z, prof[:, 1], prof[:, 0]) + 0.0003
            )
        )
        labels[inside] = i
    by_source = {}
    volume = dict.fromkeys([*names, "outside"], 0.0)
    for origin, subset in pieces.items():
        counts = np.bincount(labels[subset] + 1, minlength=len(names) + 1)
        by_source[origin] = dict(zip(["outside", *names], map(int, counts)))
        for dest, n in by_source[origin].items():
            volume[dest] += n * weights[origin]
    return {"particles_by_source": by_source, "ml": volume}


def _walls(stage, path, profile, closed):
    # Sealed shell thickness is outside the measured inner profile. The two-sided
    # triangle mesh is kinematic, so PhysX preserves the bore and open neck.
    phi = np.arange(48) * (math.tau / 48)
    xy = np.column_stack((np.cos(phi), np.sin(phi)))
    rings = [(r, z) for r, z in profile] + [
        (r + 0.0025, z - (0.002 if i == 0 and closed else 0))
        for i, (r, z) in reversed(list(enumerate(profile)))
    ]
    pts = np.concatenate(
        [np.column_stack((r * xy, np.full(len(xy), z))) for r, z in rings]
    )
    tri = []
    for j in range(len(rings) if not closed else len(rings) - 1):
        lower, upper = j * 48, (j + 1) % len(rings) * 48
        for i in range(48):
            k = (i + 1) % 48
            tri.extend(
                ((lower + i, upper + i, lower + k), (lower + k, upper + i, upper + k))
            )
    if closed:
        top, bottom = 0, (len(rings) - 1) * 48
        for i in range(1, 47):
            tri.extend(
                ((top, top + i, top + i + 1), (bottom, bottom + i + 1, bottom + i))
            )
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype("f")))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tri)))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(np.asarray(tri, dtype="i").ravel())
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    return mesh.GetPrim()


def _kinematic(stage, name):
    x = UsdGeom.Xform.Define(stage, ROOT + "/Boundary/" + name)
    body = UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
    body.CreateKinematicEnabledAttr(True)
    body.CreateSimulationOwnerRel().SetTargets([SCENE])
    x.CreateVisibilityAttr("invisible")
    return x.AddTranslateOp(), x.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)


class ParticleLiquid:
    def __init__(self, stage, metadata, initial, *, surface=True, bench=None):
        from omni.physx.scripts import particleUtils, physicsUtils
        from pxr import PhysxSchema

        self.stage = stage
        self.kinds = metadata["assets"]
        self.profiles = {
            name: interior(kind)
            for name, kind in self.kinds.items()
            if kind in VESSELS or kind in ("burette", "funnel")
        }
        # A tube can sit inside the bath. Classify its interior first.
        self.volumes = dict(initial["ml"])
        self.colors = dict(initial["colors"])
        self.hidden = [
            "/World/TransferStream",
            *[f"/World/Objects/{n}/Liquid" for n in self.profiles],
        ]
        for name, kind in self.kinds.items():
            if kind == "bath":
                self.profiles[name] = interior(kind)
                self.volumes[name] = self.volumes[name] or BATH_FILL_ML
                self.colors[name] = (0.53, 0.65, 0.71)
                self.hidden.append(f"/World/Objects/{name}/Exterior/BathWater")
        self.ops = {}
        self.sets = {}
        self.pieces = {}
        self.weights = {}
        self.last = {}
        self.valve = None
        if not wet(initial):
            raise ValueError("No liquid in this task")
        narrow = any(
            k in ("funnel", "test_tube", "burette") for k in self.kinds.values()
        )
        self.pitch = 0.0024 if narrow else 0.004
        if "burette" in self.kinds.values():
            self.pitch = 0.0019
        self.hz = 2 * HZ if narrow else HZ
        UsdGeom.Xform.Define(stage, ROOT)
        scene = UsdPhysics.Scene.Define(stage, SCENE)
        scene.CreateGravityDirectionAttr((0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        settings = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        settings.CreateEnableGPUDynamicsAttr(True)
        settings.CreateBroadphaseTypeAttr("GPU")
        settings.CreateTimeStepsPerSecondAttr(self.hz)
        # Original Task 01 uses this water shader, isosurface API, 5 mm particle
        # contact offset and 1 mm wall rest offset. Scale the resolution to the bore.
        mat = UsdShade.Material.Define(stage, MATERIAL)
        mat.GetPrim().GetReferences().AddReference(
            str(Path(__file__).with_name("liquid_water.usda").resolve()), "/Water"
        )
        system = particleUtils.add_physx_particle_system(
            stage,
            SYSTEM,
            simulation_owner=scene.GetPath(),
            particle_contact_offset=self.pitch * 1.15,
            fluid_rest_offset=self.pitch * 0.625,
            solid_rest_offset=self.pitch * 0.5,
            contact_offset=self.pitch * 1.4,
            rest_offset=self.pitch * 0.5,
            enable_ccd=True,
            solver_position_iterations=12 if narrow else 10,
            max_depenetration_velocity=0.2,
            max_velocity=1.5 if narrow else 1.8,
        )
        particleUtils.add_pbd_particle_material(
            stage,
            MATERIAL,
            friction=0.06,
            viscosity=0.002,
            cohesion=0.04,
            surface_tension=0.006,
        )
        physicsUtils.add_physics_material_to_prim(stage, system.GetPrim(), MATERIAL)
        UsdShade.MaterialBindingAPI.Apply(system.GetPrim()).Bind(mat)
        if surface:
            particleUtils.add_physx_particle_isosurface(
                stage,
                SYSTEM,
                enabled=True,
                grid_spacing=self.pitch * 1.1,
                surface_distance=self.pitch * 0.91,
                num_mesh_smoothing_passes=2,
                num_mesh_normal_smoothing_passes=2,
            )
        t = UsdGeom.Cube.Define(stage, ROOT + "/Boundary/Bench")
        t.CreateSizeAttr(1)
        xf = UsdGeom.XformCommonAPI(t)
        center, size = bench or table_bounds(stage)
        xf.SetScale(Gf.Vec3f(*size))
        xf.SetTranslate(Gf.Vec3d(*center))
        t.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(
            t.GetPrim()
        ).CreateSimulationOwnerRel().SetTargets([SCENE])
        floor = UsdGeom.Cube.Define(stage, ROOT + "/Boundary/Floor")
        floor.CreateSizeAttr(1)
        xf = UsdGeom.XformCommonAPI(floor)
        xf.SetScale((30, 30, 0.05))
        xf.SetTranslate((0, 0, -0.025))
        floor.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(
            floor.GetPrim()
        ).CreateSimulationOwnerRel().SetTargets([SCENE])
        for name, prof in self.profiles.items():
            self.ops[name] = _kinematic(stage, name)
            kind = self.kinds[name]
            _walls(
                stage,
                ROOT + "/Boundary/" + name + "/Glass",
                prof,
                kind not in ("funnel", "burette"),
            )
            if kind == "burette":
                self.valve = _kinematic(stage, "Stopcock")
                gate = UsdGeom.Cube.Define(stage, ROOT + "/Boundary/Stopcock/Gate")
                gate.CreateSizeAttr(1)
                UsdGeom.XformCommonAPI(gate).SetScale((0.022, 0.022, 0.002))
                UsdPhysics.CollisionAPI.Apply(gate.GetPrim())
        for name, kind in self.kinds.items():
            if kind not in ("rod", "bar"):
                continue
            self.ops[name] = _kinematic(stage, name)
            tool = UsdGeom.Capsule.Define(stage, ROOT + "/Boundary/" + name + "/Shaft")
            tool.CreateAxisAttr("X")
            tool.CreateRadiusAttr(ROD_RADIUS if kind == "rod" else 0.005)
            tool.CreateHeightAttr(
                ROD_LENGTH - 2 * ROD_RADIUS if kind == "rod" else 0.02
            )
            UsdGeom.XformCommonAPI(tool).SetTranslate(
                (0, 0, 0.003615 if kind == "rod" else 0.006)
            )
            UsdPhysics.CollisionAPI.Apply(tool.GetPrim())
        self.set_pose(initial["poses"], initial.get("joints", {}))
        start = 0
        for name, ml in self.volumes.items():
            if ml <= 0:
                continue
            if self.kinds[name] == "bath" and math.isclose(ml, BATH_FILL_ML):
                # Local resting positions of the reconstructed water bath. Velocities
                # start at zero. Every particle remains free throughout the episode.
                with np.load(Path(__file__).with_name("liquid_bath.npz")) as seed:
                    local = seed["points_m"]
            else:
                local = seed_points(
                    self.profiles[name],
                    ml,
                    self.pitch,
                    0.256 if self.kinds[name] == "burette" else None,
                )
            p, q = initial["poses"][name]
            points = np.asarray(Rotation.from_quat(q).apply(local) + p, dtype="f")
            n = len(points)
            ps = particleUtils.add_physx_particleset_points(
                stage,
                ROOT + "/Source_" + name,
                Vt.Vec3fArray.FromNumpy(points),
                Vt.Vec3fArray.FromNumpy(np.zeros_like(points)),
                Vt.FloatArray([self.pitch * 1.485] * n),
                SYSTEM,
                True,
                True,
                0,
                ml * 0.001 / n,
                0.0,
            )
            ps.CreateVisibilityAttr("invisible")
            self.sets[name] = ps
            self.pieces[name] = slice(start, start + n)
            self.weights[name] = ml / n
            start += n
        self.count = start

    def set_pose(self, poses, joints):
        for name, ops in self.ops.items():
            p, q = poses[name]
            v = (*p, *q)
            if self.last.get(name) == v:
                continue
            ops[0].Set(Gf.Vec3d(*p))
            ops[1].Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
            self.last[name] = v
        if self.valve:
            name = next(n for n, k in self.kinds.items() if k == "burette")
            p, q = poses[name]
            angle = abs(joints.get(name + "/Valve", 0.0))
            opening = math.sin(math.radians(min(90.0, angle)))
            local = (0.016 * opening, 0, 0.254)
            v = Rotation.from_quat(q).apply(local) + p
            self.valve[0].Set(Gf.Vec3d(*v))
            self.valve[1].Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))

    def points(self):
        pts = np.concatenate(
            [np.asarray(p.GetPointsAttr().Get()) for p in self.sets.values()]
        )
        if pts.shape != (self.count, 3) or not np.isfinite(pts).all():
            raise RuntimeError("Invalid native PhysX liquid positions")
        return pts

    def measure(self, poses):
        return vessel_counts(
            self.points(), self.pieces, self.profiles, poses, self.weights
        )


class LiveLiquid(ParticleLiquid):
    """A separately owned GPU scene follows the measured rigid bodies on each tick."""

    def __init__(self, stage, metadata, initial, resources, surface):
        import carb
        import omni.physx.bindings._physx as bindings
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, PhysxSchema

        super().__init__(stage, metadata, initial, surface=surface)
        # Bulk rigid-body steps may be subdivided. Advance the GPU scene exactly
        # once on its own clock, including in episodes using such rigid substeps.
        PhysxSchema.PhysxSceneAPI(
            stage.GetPrimAtPath(SCENE)
        ).CreateUpdateTypeAttr().Set(PhysxSchema.Tokens.disabled)
        settings = carb.settings.get_settings()
        for k in (
            bindings.SETTING_UPDATE_TO_USD,
            bindings.SETTING_UPDATE_PARTICLES_TO_USD,
        ):
            resources.callback(settings.set, k, settings.get(k))
            settings.set(k, True)
        for path in self.hidden:
            old = stage.GetPrimAtPath(path)
            if old:
                old.SetActive(False)
        self.native = get_physx_simulation_interface()
        self.scene_id = PhysicsSchemaTools.sdfPathToInt(SCENE)
        self.time = 0.0
        self.poses = dict(initial["poses"])
        self.joints = {}
        self.handles = {}
        self.valve_handle = None

    def start(self):
        from omni.isaac.dynamic_control import _dynamic_control

        self.dc = _dynamic_control.acquire_dynamic_control_interface()
        for name in self.ops:
            prim = self.stage.GetPrimAtPath("/World/Objects/" + name)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                handle = self.dc.get_rigid_body(str(prim.GetPath()))
                if handle == _dynamic_control.INVALID_HANDLE:
                    raise RuntimeError(f"Missing rigid body for liquid boundary {name}")
                self.handles[name] = handle
        if self.valve:
            name = next(n for n in self.profiles if self.kinds[n] == "burette")
            self.valve_key = name + "/Valve"
            self.valve_handle = self.dc.get_rigid_body(
                "/World/Objects/" + self.valve_key
            )
            self.valve_rest = Rotation.from_quat(
                self.dc.get_rigid_body_pose(self.valve_handle).r
            )

    def advance(self, dt):
        for name, handle in self.handles.items():
            raw = self.dc.get_rigid_body_pose(handle)
            self.poses[name] = (tuple(raw.p), tuple(raw.r))
        if self.valve_handle is not None:
            raw = self.dc.get_rigid_body_pose(self.valve_handle)
            self.joints[self.valve_key] = float(
                np.rad2deg(
                    (self.valve_rest.inv() * Rotation.from_quat(raw.r)).as_rotvec()[0]
                )
            )
        self.set_pose(self.poses, self.joints)
        steps = max(1, math.ceil(dt * self.hz - 1e-8))
        for _ in range(steps):
            self.native.simulate_scene(self.scene_id, dt / steps, self.time)
            self.native.fetch_results_scene(self.scene_id)
            self.time += dt / steps
