"""Local scoring recorder for actual arm-to-glass contact in PhysX."""
from contextlib import contextmanager
from functools import lru_cache
import json

import numpy as np

from finger_tactile import subscribe_to_contacts


@contextmanager
def prearm_vessel_reports(names):
    """Set reporting flags on the session layer before PhysX creates the vessel bodies."""
    from genmanip.core.scene.scene import Scene
    from pxr import PhysxSchema, Usd

    initialize = Scene._initialize_before_reset

    def prepare(scene, *args, **kwargs):
        result = initialize(scene, *args, **kwargs)
        stage = scene.world.stage
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for name in names:
                prim = stage.OverridePrim(f"/World/{scene.uuid}/obj_{name}")
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0)
        return result

    Scene._initialize_before_reset = prepare
    try:
        yield
    finally:
        Scene._initialize_before_reset = initialize


def verify_vessel_reports(case, names):
    from pxr import PhysxSchema, Usd, UsdPhysics

    scene = case.env.scene
    if case.sim_steps != 0:
        raise ValueError("Contact reporting must be checked at reset")
    verified = []
    for name in names:
        root = scene.world.stage.GetPrimAtPath(scene.object_list[name].prim_path)
        bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if not bodies or not all(p.HasAPI(PhysxSchema.PhysxContactReportAPI)
                                 and PhysxSchema.PhysxContactReportAPI(p).GetThresholdAttr().Get() == 0
                                 for p in bodies):
            raise RuntimeError(f"Missing native contact reporting on {name}")
        verified.extend(str(p.GetPath()) for p in bodies)
    return verified


@contextmanager
def log_vessel_contacts(case, path, *, object_names=("graduated_cylinder", "conical_flask"), report_objects=False):
    from pxr import PhysicsSchemaTools, UsdPhysics

    scene = case.env.scene
    stage = scene.world.stage
    robot = case.embodiment
    objects = {str(scene.object_list[n].prim_path): n for n in object_names}
    fingers = {}
    for arm, base in (("left", robot.robot_base_left), ("right", robot.robot_base_right)):
        for link in ("link6", "link7", "link8"):
            root = str(base.prim_path).rsplit("/", 1)[0]
            fingers[f"{root}/{link}"] = f"{arm}.{link}"
    bodies = [stage.GetPrimAtPath(k) for k in fingers]
    if not all(p and p.HasAPI(UsdPhysics.RigidBodyAPI) for p in bodies):
        raise ValueError("Could not resolve all six recorder links")
    if report_objects:
        bodies += [p for key in objects if (p := stage.GetPrimAtPath(key)).HasAPI(UsdPhysics.RigidBodyAPI)]

    @lru_cache(None)
    def name(actor):
        prim = str(PhysicsSchemaTools.intToSdfPath(actor))
        if prim in fingers:
            return fingers[prim]
        return next((n for root, n in objects.items() if prim == root or prim.startswith(root + "/")), None)

    with path.open("w", buffering=1) as stream:
        def record(headers, contacts):
            for header in headers:
                pair = [name(header.actor0), name(header.actor1)]
                if None in pair or not any(n in objects.values() for n in pair):
                    continue
                start = header.contact_data_offset
                if not header.num_contact_data:
                    continue
                index = max(range(start, start + header.num_contact_data),
                            key=lambda i: np.linalg.norm(contacts[i].impulse))
                point = contacts[index]
                peak = float(np.linalg.norm(point.impulse))
                if peak > 1e-5:
                    stream.write(json.dumps(dict(step=case.sim_steps + 1, actors=pair,
                                                 peak_impulse_Ns=round(peak, 7),
                                                 peak_point_world_mm=(1000 * np.asarray(point.position)).round(3).tolist())) + "\n")

        subscription = subscribe_to_contacts(stage, bodies, record)
        try:
            yield
        finally:
            subscription = None
