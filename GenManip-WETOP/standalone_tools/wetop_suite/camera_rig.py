"""Shared camera mapping for the Lift2 scene and the GenManip recorder."""

import json
import math
from pathlib import Path

RIG = json.loads(Path(__file__).with_suffix(".json").read_text())
RESOLUTION = tuple(RIG["resolution"])
CAMERAS = tuple(RIG["cameras"])
REFERENCE_LIFT_M = 0.46


def orientation_wxyz(config):
    # USD camera convention is +Y up and -Z forward. Lift2 links face +X.
    angle = math.radians(90.0 - config["down_pitch_deg"]) / 2
    c, s = math.cos(angle) / math.sqrt(2), math.sin(angle) / math.sqrt(2)
    return [c, s, -s, -c]


def local_camera_path(name, config):
    return f"{config['parent_suffix']}/WETOP_{name}"


def genmanip_cameras():
    return {
        name: {
            "name": name,
            "prim_path": "/lift2" + local_camera_path(name, config),
            "exists": True,
            "position": config["translation_m"],
            "orientation": orientation_wxyz(config),
            "resolution": list(RESOLUTION),
            "camera_params": [
                config["focal_px"],
                config["focal_px"],
                RESOLUTION[0] / 2,
                RESOLUTION[1] / 2,
            ],
            "camera_axes": "usd",
            "pixel_size": 3.0,
            "f_number": 2.0,
            "focus_distance": 0.6,
        }
        for name, config in RIG["cameras"].items()
    }


def mount_cameras(stage, overrides=None):
    from pxr import Gf, UsdGeom

    paths = []
    for name, config in RIG["cameras"].items():
        config = {**config, **(overrides or {}).get(name, {})}
        parent = "/World/Lift2" + config["parent_suffix"]
        if not stage.GetPrimAtPath(parent):
            raise ValueError(f"Missing Lift2 camera mount: {parent}")
        path = "/World/Lift2" + local_camera_path(name, config)
        camera = UsdGeom.Camera.Define(stage, path)
        q = orientation_wxyz(config)
        pose = Gf.Matrix4d(1).SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        pose.SetTranslateOnly(Gf.Vec3d(*config["translation_m"]))
        camera.MakeMatrixXform().Set(pose)
        focal = 24.0
        camera.CreateFocalLengthAttr(focal)
        camera.CreateHorizontalApertureAttr(RESOLUTION[0] * focal / config["focal_px"])
        camera.CreateVerticalApertureAttr(RESOLUTION[1] * focal / config["focal_px"])
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        paths.append(path)
    return paths


def apply_reference_lift(stage):
    """Place the Lift2 head and carriage at the arm rig's reference elevation."""
    from pxr import Gf, UsdGeom

    root = "/World/Lift2/lift2/lift2"
    for name in ("body4", "h_link5", "h_link6"):
        prim = stage.GetPrimAtPath(f"{root}/{name}")
        if not prim:
            raise ValueError(f"Missing Lift2 reference link: {name}")
        xform = UsdGeom.Xformable(prim)
        if prim.GetAttribute("xformOp:transform:wetopReferenceLift"):
            continue
        pose = xform.GetLocalTransformation()
        pose.SetTranslateOnly(
            pose.ExtractTranslation() + Gf.Vec3d(0, 0, REFERENCE_LIFT_M)
        )
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix="wetopReferenceLift").Set(pose)
