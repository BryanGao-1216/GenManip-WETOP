"""Register apparatus footprints to landmarks in the public overlook images (400 x 300)."""

import json
import math
from pathlib import Path

import numpy as np
from camera_rig import RIG
from lab_assets import ANCHORS, ASSET_SCALE

REVISION = "76ef1c9237cc954e8548f32ac63a706a4c4a4380"
MEDIA = (
    f"https://github.com/Sage-PhysicalAI/Wet-OP-Bench-doc/blob/{REVISION}/assets/media/"
)
LAYOUTS = json.loads(Path(__file__).with_name("layouts.json").read_text())
TABLE_Z = 0.755
FEATURES = {
    "pan": ANCHORS["balance"]["pan"],
    "plate": ANCHORS["stirrer"]["plate"],
    "lid": (0, 0, 0.129),
    "deck": (0, 0, 0.051),
    "shelf": (0, 0, 0.115),
    "oven_corner": (-0.17, -0.17, 0.025),
    "ring": ANCHORS["ring_stand"]["ring"],
    "tip": ANCHORS["burette"]["nozzle"],
}


def locate(mark, kind, scale_factor=1.0, height=0.0):
    """Intersect the camera ray with the plane of the identified feature."""
    u, v, *feature = mark
    offset = np.array(FEATURES[feature[0]] if feature else (0, 0, 0))
    offset = offset * ASSET_SCALE.get(kind, 1) * scale_factor
    camera = RIG["cameras"]["overlook_camera"]
    tx, ty, tz = camera["translation_m"]
    pitch = math.radians(camera["down_pitch_deg"])
    s, c = math.sin(pitch), math.cos(pitch)
    focal = camera["focal_px"] * 400 / RIG["resolution"][0]
    vertical = (150 - v) / focal
    depth = (tz - TABLE_Z - offset[2] - height) / (s - vertical * c)
    return (
        -ty + (u - 200) * depth / focal - offset[0],
        tx - 0.70 + (c + vertical * s) * depth - offset[1],
    )


def reference(n):
    row = LAYOUTS[f"{n:02d}"]
    url = MEDIA + row["measurement_image"]
    if n == 14:
        training = json.loads(
            Path(__file__).with_name("task14_reference.json").read_text()
        )
        url = training["video_url_template"].format(view="overlook") + "#t=0"
    return {
        **row,
        "poster_url": MEDIA + row["poster"],
        "image_size": [400, 300],
        "measurement_url": url,
    }


def check_layout(stage, n):
    """Reproject composed prim landmarks into the public overlook view."""
    from pxr import Gf, UsdGeom

    row = LAYOUTS[f"{n:02d}"]
    cache = UsdGeom.XformCache(0)
    cam = next(p for p in stage.Traverse() if p.GetName() == "WETOP_overlook_camera")
    frustum = UsdGeom.Camera(cam).GetCamera(0).frustum
    projection = frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
    result = {}
    for group, parent in (
        ("objects", "/World/Objects/"),
        ("backdrop", "/World/Backdrop/"),
    ):
        for name, (u, v, *feature) in row[group].items():
            prim = stage.GetPrimAtPath(parent + name)
            transform = cache.GetLocalToWorldTransform(prim)
            local = FEATURES[feature[0]] if feature else (0, 0, 0)
            point = (transform * projection).Transform(Gf.Vec3d(*local))
            pixel = np.array([(1 + point[0]) * 200, (1 - point[1]) * 150])
            result[group + "/" + name] = {
                "target_px": [u, v],
                "projected_px": pixel.round(2).tolist(),
                "error_px": round(float(np.linalg.norm(pixel - [u, v])), 3),
            }
    return result
