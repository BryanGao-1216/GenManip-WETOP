#!/usr/bin/env python3
"""Build reusable WET-OP labware, scenes, and task-space animation references."""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from camera_rig import RIG, apply_reference_lift, mount_cameras
from instrument_looks import (
    BALANCE_PANEL_AT,
    BALANCE_PANEL_PITCH,
    DISPLAY_INK,
    oven_cart,
)
from lab_assets import (
    ASSET_SCALE,
    DYNAMIC,
    GREY,
    ROD_LENGTH,
    ROD_RADIUS,
    VESSELS,
    LabGeometry,
)
from layout import LAYOUTS, TABLE_Z, check_layout, locate, reference
from public_looks import DATASET, PLACEMENT_FIT, SCENE, SOURCE_PRIMS, PublicLooks
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from robot import ROOT, animate, disable_physics
from scene_physics import configure_physics, fit_structure
from scipy.spatial.transform import Rotation
from surface_shapes import plane, rounded
from task14_labware import apply_task14_labware, weighing_jar
from tasks import NAMES, poster, recipe
from timeline import FPS, Timeline
from weighing import WeighingTimeline

REPO = Path(__file__).resolve().parents[2]
TASK14_REFERENCE = json.loads(
    Path(__file__).with_name("task14_reference.json").read_text()
)
DEFAULT_INPUT = REPO.parent / "WETOP-Bench-Validation"
AXIS = {"Door": "Z", "Knob": "Y", "Lid": "X", "Valve": "X"}
BUTTONS = ("Button", "Tare")
MASS_KG = {
    "boat": 0.0084,
    "weigh_bottle": 0.0142,
    "flask": 0.11,
    "beaker": 0.10,
    "cylinder": 0.12,
    "rod": 0.017,
    "bar": 0.006,
    "test_tube": 0.018,
    "centrifuge_tube": 0.016,
    "stopper": 0.025,
    "spoon": 0.024,
    "funnel": 0.031,
    "lamp": 0.15,
    "dish": 0.064,
    "bottle": 0.12,
}


def dump(path, data):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    path.write_text(
        json.dumps(data, default=convert, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )


def new_stage(path, root="/World"):
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    return stage


def make_library(output, kinds, validation):
    library = output / "assets/labware"
    library.mkdir(parents=True)
    source = PublicLooks(validation, library)
    for kind in sorted(kinds | SOURCE_PRIMS.keys()):
        stage = new_stage(library / f"{kind}.usdc", "/Asset")
        if kind in kinds:
            lab = LabGeometry(stage, "/Asset/Materials")
            lab.asset("/Asset", kind)
            if kind in SOURCE_PRIMS:
                lab.hide_geometry("/Asset")
        if kind in SOURCE_PRIMS:
            source.add(stage, kind)
        stage.GetRootLayer().Save()
    dump(
        library / "sources.json",
        {
            "public_validation": DATASET,
            "source_scene": SCENE,
            "official_meshes": SOURCE_PRIMS,
            "placement_fit": PLACEMENT_FIT,
            "reconstruction_scale": ASSET_SCALE,
            "reconstructed_from_images": sorted(kinds - SOURCE_PRIMS.keys()),
        },
    )


def add_set_dressing(stage, lab, n, assets):
    def place(kind, at, angle=0):
        xform = UsdGeom.Xform.Define(stage, f"/World/Backdrop/{kind}")
        xform.GetPrim().GetReferences().AddReference(
            f"../../assets/labware/{kind}.usdc"
        )
        common = UsdGeom.XformCommonAPI(xform)
        common.SetTranslate(Gf.Vec3d(*at))
        common.SetRotate(Gf.Vec3f(0, 0, angle))
        if kind in ASSET_SCALE:
            common.SetScale(Gf.Vec3f(ASSET_SCALE[kind]))
        if kind == "acrylic_rack" and n != 14:
            # Isaac and FCL fan-triangulate the CAD shelf's large concave faces.
            # Use its measured hole centres and diameter on a triangulated deck.
            from surface_shapes import perforated

            original = stage.GetPrimAtPath(
                str(xform.GetPath()) + "/Official/Second_Perforated_Shelf_Mesh"
            )
            glass, _ = UsdShade.MaterialBindingAPI(original).ComputeBoundMaterial()
            original.SetActive(False)
            shelf = perforated(
                lab,
                str(xform.GetPath()) + "/PerforatedShelf",
                7,
                (0.007,),
                (0.0255, 0.030),
                (0, 0, 0.13205),
                0.00467,
                (0.78, 0.87, 0.92),
            )
            UsdShade.MaterialBindingAPI.Apply(shelf).Bind(glass)
        for prim in Usd.PrimRange(xform.GetPrim()):
            if n != 14 and kind != "bench" and prim.IsA(UsdGeom.Mesh):
                image = UsdGeom.Imageable(prim)
                if (
                    image.ComputePurpose() == "default"
                    and image.ComputeVisibility() != "invisible"
                ):
                    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                    continue
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        return xform.GetPath()

    bench = place("bench", (0, 0, 0))
    if n == 14:
        # Register the visible props to the tabletop in train episode 000000.
        top = UsdGeom.Mesh.Get(stage, bench.AppendPath("Official/mesh"))
        lab.look(top, (0.006, 0.006, 0.006))
        coating = (
            lab.material((0.006, 0.006, 0.006))
            .GetSurfaceOutput()
            .GetConnectedSource()[0]
        )
        coating.GetInput("roughness").Set(0.60)
        coating.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        coating.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.012)
        )
        place("tip_box", (0.800, 0.222, TABLE_Z))
        for kind, xy, cap_color, glass_color in (
            ("amber_bottle", (-0.765, 0.230), (0.88, 0.48, 0.08), (0.12, 0.045, 0.009)),
            ("clear_bottle", (0.294, 0.195), (0.21, 0.58, 0.78), (0.19, 0.21, 0.22)),
        ):
            bottle = place(kind, (*xy, TABLE_Z))
            glass = UsdShade.Shader.Get(
                stage, bottle.AppendPath("Official/Looks/M00/Surface")
            )
            glass.GetInput("diffuseColor").Set(Gf.Vec3f(*glass_color))
            lab.look(
                UsdGeom.Mesh.Get(stage, bottle.AppendPath("Official/Cap")), cap_color
            )
            lab.look(
                UsdGeom.Mesh.Get(stage, bottle.AppendPath("Official/GrainFill")),
                (0.013, 0.015, 0.016),
            )
        place("wash_bottle", (0.494, 0.206, TABLE_Z))
        place("pipette_carousel", (-0.846, -0.170, TABLE_Z))
        place("cylinder", (-0.518, 0.223, TABLE_Z))
        place("acrylic_rack", (-0.225, 0.236, TABLE_Z))
        place("rear_cabinet", (0, 1.70, 0.45), angle=180)
        rod = place("rod", (-0.225, 0.236, TABLE_Z + 0.169))
        UsdGeom.XformCommonAPI(stage.GetPrimAtPath(rod)).SetRotate(Gf.Vec3f(0, -90, 0))
        cup = lab.lathe(
            "/World/Backdrop/SampleCup",
            [
                (0, 0),
                (0.019, 0),
                (0.021, 0.004),
                (0.022, 0.035),
                (0.0205, 0.035),
                (0.019, 0.004),
                (0, 0.004),
            ],
            (0.84, 0.92, 0.94),
            opacity=0.15,
        )
        UsdGeom.XformCommonAPI(cup).SetTranslate(Gf.Vec3d(0.129, 0.239, TABLE_Z))
        cup_glass = UsdShade.Material.Get(
            stage, "/World/Backdrop/clear_bottle/Official/Looks/M00"
        )
        UsdShade.MaterialBindingAPI.Apply(cup).Bind(cup_glass)
        return
    bench_xf = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(bench))
    if "oven" in assets:
        oven_at = assets["oven"].at
        oven_cart(lab, "/World/Backdrop/OvenCart", (*oven_at[:2], TABLE_Z))
        bench_xf.SetScale(Gf.Vec3f(0.54, 0.78, 1))
        bench_xf.SetTranslate(Gf.Vec3d(-0.42, 0.075, 0))
    elif n in (6, 7, 9, 10, 20):
        scales = {
            6: (0.81, 0.82),
            7: (0.81, 0.82),
            9: (1, 0.96),
            10: (0.72, 0.70),
            20: (0.84, 0.85),
        }
        centers = {6: 0.045, 7: 0.045, 9: 0.083, 10: -0.12, 20: -0.014}
        bench_xf.SetScale(Gf.Vec3f(*scales[n], 1))
        bench_xf.SetTranslate(Gf.Vec3d(0, centers[n], 0))
    if n in (9, 15, 16, 17, 18, 19, 20):
        colors = {
            9: (0.21, 0.21, 0.21),
            15: (0.14, 0.14, 0.15),
            19: (0.025, 0.12, 0.071),
        }
        lab.look(
            UsdGeom.Mesh.Get(stage, bench.AppendPath("Official/mesh")),
            colors.get(n, (0.14, 0.26, 0.36)),
        )
    for kind, mark in LAYOUTS[f"{n:02d}"]["backdrop"].items():
        at = (*locate(mark, kind), TABLE_Z)
        if kind in ("sample_cup", "reagent_jar"):
            path = f"/World/Backdrop/{kind}"
            root = UsdGeom.Xform.Define(stage, path)
            UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(*at))
            if kind == "reagent_jar":
                weighing_jar(lab, path)
            else:
                cup = lab.lathe(
                    path + "/Glass",
                    [
                        (0, 0),
                        (0.019, 0),
                        (0.022, 0.035),
                        (0.020, 0.035),
                        (0.018, 0.003),
                        (0, 0.003),
                    ],
                    (0.84, 0.92, 0.94),
                    opacity=0.18,
                )
                UsdPhysics.CollisionAPI.Apply(cup)
            continue
        place(kind, at)
    if n == 19:
        rack = LAYOUTS["19"]["backdrop"]["acrylic_rack"]
        x, y = locate(rack, "acrylic_rack")
        rod = place("rod", (x + ROD_RADIUS, y, TABLE_Z + 0.0175 + ROD_LENGTH / 2))
        UsdGeom.XformCommonAPI(stage.GetPrimAtPath(rod)).SetRotate(Gf.Vec3f(0, -90, 0))
    if n == 5:
        slide_box = "/World/Backdrop/SlideBox"
        slate = (0.105, 0.145, 0.167)
        rounded(
            lab,
            slide_box + "/Base",
            (0.216, 0.112, 0.030),
            (0.225, 0.225, TABLE_Z + 0.015),
            slate,
            radius=0.004,
        )
        rounded(
            lab,
            slide_box + "/Lid",
            (0.218, 0.114, 0.010),
            (0.225, 0.225, TABLE_Z + 0.036),
            slate,
            radius=0.004,
        )
        for i in range(6):
            lab.box(
                slide_box + f"/Recess{i}",
                (0.009, 0.0018, 0.0004),
                (0.177 + 0.019 * i, 0.222, TABLE_Z + 0.041),
                (0.043, 0.058, 0.065),
            )


def pose_ops(xform, position, quat):
    p = xform.AddTranslateOp()
    o = xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionFloat)
    p.Set(Gf.Vec3d(*position))
    o.Set(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3])))
    return p, o


def shade_parameter(stage, shape, path, color, opacity, metallic=0):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shade = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    shade.Set(Gf.Vec3f(*color))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.21)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(shape).Bind(mat)
    return shade.GetAttr()


def liquid_shape(stage, lab, path, kind, color):
    fx = UsdGeom.Xform.Define(stage, path + "/Liquid")
    fx.AddTranslateOp()
    fx.AddScaleOp()
    shape = lab.cylinder(
        path + "/Liquid/Volume", 1.0, 1.0, (0, 0, 0), color, opacity=0.63
    )
    shade_parameter(stage, shape, path + "/Liquid/Material", color, 0.69)
    if kind == "test_tube":
        film = lab.lathe(
            path + "/MirrorFilm",
            [(0.0085, 0.014), (0.009, 0.018), (0.009, 0.052)],
            (0.76, 0.82, 0.86),
        )
        shade_parameter(
            stage, film, path + "/MirrorFilmMaterial", (0.76, 0.82, 0.86), 1, 0.90
        )
        UsdGeom.Imageable(film).CreateVisibilityAttr("invisible")


def liquid_dimensions(kind, volume):
    if kind == "burette":
        bottom, ceiling, radii = 0.256, 0.510, [(0.0065, 0.256), (0.0065, 0.510)]
    else:
        radii, wall = VESSELS[kind]
        bottom, ceiling = radii[0][1] + wall, radii[-1][1] - 0.004
        radii = [(r - wall, z) for r, z in radii]
    # Invert the integrated internal cylinder/frustum volume. Guard against overflow.
    center = 0.022 if kind == "flask" else radii[0][0]
    zs = np.linspace(bottom, ceiling, 60)
    rs = np.interp(zs, [z for _, z in radii], [r for r, _ in radii])
    cumulative = np.r_[
        0.0, np.cumsum(math.pi * ((rs[1:] + rs[:-1]) / 2) ** 2 * np.diff(zs)) * 1e6
    ]
    top = float(np.interp(volume, cumulative, zs))
    # The reference surface uses a conservative radius inside the tapered walls.
    radius = float(min(rs[zs <= max(bottom, top)].min(), rs[0]))
    if kind == "flask":
        radius = min(0.043, max(center, radius))
    return bottom, max(0.0005, top - bottom), max(0.001, radius)


def set_liquid(stage, path, kind, volume, color, time=Usd.TimeCode.Default()):
    prim = stage.GetPrimAtPath(path + "/Liquid")
    image = UsdGeom.Imageable(prim)
    image.GetVisibilityAttr().Set("inherited" if volume > 0.01 else "invisible", time)
    attr = stage.GetAttributeAtPath(
        path + "/Liquid/Material/Preview.inputs:diffuseColor"
    )
    attr.Set(Gf.Vec3f(*color), time)
    if volume > 0.01:
        bottom, depth, rad = liquid_dimensions(kind, volume)
        p, s = UsdGeom.Xformable(prim).GetOrderedXformOps()
        p.Set(Gf.Vec3d(0, 0, bottom + depth / 2), time)
        s.Set(Gf.Vec3f(rad, rad, depth), time)


def set_display(stage, path, value, t):
    glyphs = {
        " ": "",
        "0": "abcdef",
        "1": "bc",
        "2": "abged",
        "3": "abgcd",
        "4": "fgbc",
        "5": "afgcd",
        "6": "afgecd",
        "7": "abc",
        "8": "abcdefg",
        "9": "abfgcd",
    }
    digits = f"{min(99.99, max(0.0, value)):5.2f}".replace(".", "")
    for column, digit in enumerate(digits):
        for bit in "abcdefg":
            attr = UsdGeom.Imageable(
                stage.GetPrimAtPath(f"{path}/Digits/D{column}{bit}")
            ).GetVisibilityAttr()
            attr.Set("inherited" if bit in glyphs[digit] else "invisible", t)


def make_display(lab, path):
    digits = plane(lab, path + "/Digits", BALANCE_PANEL_AT, BALANCE_PANEL_PITCH)
    # The LCD segments stay dark when seen through the glossy panel at an angle.
    shader, _, _ = lab.material(DISPLAY_INK).ComputeSurfaceSource()
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.005))
    shader.GetInput("roughness").Set(0.78)
    positions = {
        "a": (0, 0.0092),
        "g": (0, 0),
        "d": (0, -0.0092),
        "b": (0.0029, 0.0046),
        "c": (0.0029, -0.0046),
        "e": (-0.0029, -0.0046),
        "f": (-0.0029, 0.0046),
    }
    for col in range(4):
        for letter, (x, y) in positions.items():
            x += 0.016 + col * 0.008
            shape = (
                (0.0058, 0.0008, 0.0005) if letter in "agd" else (0.0007, 0.009, 0.0005)
            )
            lab.box(
                f"{digits}/D{col}{letter}",
                shape,
                (x, 0.011 + y, 0.0047),
                DISPLAY_INK,
            )
    lab.box(
        digits + "/Decimal",
        (0.001, 0.001, 0.0005),
        (0.028, 0.0018, 0.0047),
        DISPLAY_INK,
    )


def supports_task_solids(n):
    return ("boat", "bottle") if n == 9 else ("boat", "beaker") if n == 17 else ()


def create_scene(n, folder, assets):
    stage = new_stage(folder / "scene.usdc")
    stage.GetRootLayer().customLayerData = {
        "wetop:representation": "editable rigid scene with authored liquid visuals"
    }
    lab = LabGeometry(stage)
    gfx = UsdPhysics.Scene.Define(stage, "/World/Physics")
    gfx.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    gfx.CreateGravityMagnitudeAttr(9.81)
    add_set_dressing(stage, lab, n, assets)
    bench = stage.GetPrimAtPath("/World/Backdrop/bench/Official/mesh")
    bounds = (
        UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(bench).ComputeAlignedRange()
    )
    center = bounds.GetMidpoint()
    size = bounds.GetSize()
    lab.box(
        "/World/Table",
        (1.45 if n == 14 else size[0], size[1], 0.035),
        (center[0], center[1], TABLE_Z - 0.0175),
        GREY,
        True,
        invisible=True,
    )
    if "oven" in assets:
        UsdPhysics.CollisionAPI.Apply(
            stage.GetPrimAtPath("/World/Backdrop/OvenCart/Deck")
        )
    for x in (-0.63, 0.63):
        for y in (-0.31, 0.29):
            lab.box(
                f"/World/Furniture/Leg_{int((x + 1) * 100)}_{int((y + 1) * 100)}",
                (0.047, 0.047, 0.735),
                (x, y, 0.367),
                GREY,
                True,
                invisible=True,
            )
    lab.box("/World/Floor", (6, 6, 0.035), (0, 0, -0.022), (0.71, 0.74, 0.76), True)
    lab.box(
        "/World/Wall",
        (4, 0.043, 2.7),
        (0, 2.50 if n == 14 else 1.02, 1.2),
        (0.79, 0.82, 0.81),
    )
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(2750)
    UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(28, -35, -18))
    fill = UsdLux.DomeLight.Define(stage, "/World/Ambient")
    fill.CreateIntensityAttr(550)
    robot = UsdGeom.Xform.Define(stage, "/World/Lift2")
    robot.GetPrim().GetReferences().AddReference("../../assets/lift2/robot.usd")
    pose_ops(robot, (0, -0.70, 0), Rotation.from_euler("z", 90, degrees=True).as_quat())
    cameras = mount_cameras(
        stage, TASK14_REFERENCE["camera_overrides"] if n == 14 else None
    )
    rail = stage.GetPrimAtPath(ROOT + "/base_link/joint4")
    if rail and rail.HasAttribute("drive:linear:physics:targetPosition"):
        rail.GetAttribute("drive:linear:physics:targetPosition").Set(0.46)

    for name, spec in assets.items():
        path = f"/World/Objects/{name}"
        body = UsdGeom.Xform.Define(stage, path)
        body.GetPrim().GetReferences().AddReference(
            f"../../assets/labware/{spec.kind}.usdc"
        )
        pos = (spec.at[0], spec.at[1], spec.at[2] + TABLE_Z)
        pose_ops(
            body, pos, Rotation.from_euler("xyz", spec.angle, degrees=True).as_quat()
        )
        scale = ASSET_SCALE.get(spec.kind, 1) * spec.scale_factor
        if scale != 1:
            body.AddScaleOp().Set(Gf.Vec3f(scale))
        if spec.kind in DYNAMIC:
            rigid = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            rigid.CreateRigidBodyEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(MASS_KG[spec.kind])
        for prim in body.GetPrim().GetChildren():
            if prim.GetName() != "Joints":
                continue
            for node in prim.GetChildren():
                joint = UsdPhysics.Joint(node)
                center = joint.GetLocalPos0Attr().Get()
                world = (
                    Rotation.from_euler("xyz", spec.angle, degrees=True).apply(
                        scale * np.asarray(center)
                    )
                    + pos
                )
                joint.GetLocalPos0Attr().Set(Gf.Vec3f(*world))
        if spec.kind == "centrifuge_tube":
            cap = UsdGeom.Cylinder.Get(stage, path + "/Cap")
            UsdShade.MaterialBindingAPI(cap).Bind(
                lab.material(spec.color),
                bindingStrength=UsdShade.Tokens.strongerThanDescendants,
            )
        if spec.kind == "tray":
            UsdGeom.XformCommonAPI(
                stage.GetPrimAtPath(path + "/PressedSteel")
            ).SetScale(
                Gf.Vec3f(1.38, 1, 1) if n in (2, 13, 17) else Gf.Vec3f(1, 1.7, 1)
            )
        if n != 14:
            fit_structure(body.GetPrim(), spec.kind)
        if spec.kind in VESSELS or spec.kind == "burette":
            liquid_shape(stage, lab, path, spec.kind, spec.color)
            set_liquid(stage, path, spec.kind, spec.ml, spec.color)
        if spec.kind == "balance":
            make_display(lab, path)
            set_display(stage, path, 0.0, Usd.TimeCode.Default())
        if name in supports_task_solids(n):
            for i in range(5):
                particle = f"{path}/Solid{i}"
                col = (0.10, 0.28, 0.79) if n == 17 else (0.78, 0.67, 0.39)
                lab.box(
                    particle,
                    (0.008, 0.006, 0.006),
                    (0.001 * (i - 2), 0.005 * (i - 2), 0.009 + i * 0.004),
                    col,
                    angle=(i * 19, i * 30, i * 20),
                )
                if name != "boat":
                    UsdGeom.Imageable(
                        stage.GetPrimAtPath(particle)
                    ).CreateVisibilityAttr("invisible")
        if "powder" in assets and name in ("powder", "boat", "spoon"):
            prim = lab.cylinder(
                path + "/Powder",
                0.014 if name != "spoon" else 0.009,
                0.006,
                (0, 0, 0),
                (0.95, 0.91, 0.74),
            )
            UsdGeom.Imageable(prim).CreateVisibilityAttr(
                "inherited" if name == "powder" else "invisible"
            )
            UsdGeom.XformCommonAPI(prim).SetTranslate(
                Gf.Vec3d(0.065 if name == "spoon" else 0, 0, 0.009)
            )
        if n in (14, 19) or spec.kind == "balance":
            apply_task14_labware(lab, path, name)
    if n != 14:
        configure_physics(stage)
    stage.GetRootLayer().Save()
    return cameras


def animation(n, folder, assets, timeline, urdf, with_robot):
    layer = Sdf.Layer.CreateNew(str(folder / "reference.usda"))
    layer.subLayerPaths = ["scene.usdc"]
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(timeline.frames) - 1)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.GetRootLayer().customLayerData = {
        "wetop:representation": "kinematic reference, scripted fluids and reactions"
    }
    disable_physics(stage)
    apply_reference_lift(stage)
    lab = LabGeometry(stage, "/World/ReferenceMaterials")
    arm_surface = lab.material((0.022, 0.026, 0.030), metallic=0.14)
    for arm in ("fl", "fr"):
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"{ROOT}/{arm}")).Bind(
            arm_surface, bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )
    stream = lab.cylinder(
        "/World/TransferStream", 0.0033, 1.0, (0, 0, 0), (0.2, 0.7, 0.8), opacity=0.80
    )
    stream_shader = shade_parameter(
        stage, stream, "/World/ReferenceMaterials/Stream", (0.2, 0.7, 0.8), 0.8
    )
    stream_ops = UsdGeom.Xformable(stream)
    stream_ops.ClearXformOpOrder()
    stream_op = stream_ops.AddTransformOp(opSuffix="trajectory")
    stream_image = UsdGeom.Imageable(stream)
    stream_image.CreateVisibilityAttr("invisible")
    paths = {name: f"/World/Objects/{name}" for name in assets}
    objects = {
        name: UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[:2]
        for name, path in paths.items()
    }
    joints = {}
    for name, spec in assets.items():
        if spec.kind not in ("oven", "centrifuge", "burette", "balance"):
            continue
        for part in (*AXIS, *BUTTONS):
            child = stage.GetPrimAtPath(paths[name] + "/" + part)
            if not child:
                continue
            xform = UsdGeom.Xformable(child)
            if part not in BUTTONS:
                joints[f"{name}/{part}"] = (
                    getattr(xform, f"AddRotate{AXIS[part]}Op")(),
                    0.0,
                )
            else:
                order = xform.GetOrderedXformOps()
                joints[f"{name}/{part}"] = (order[0], order[0].Get())
    active_stream = False
    for t, frame in enumerate(timeline.frames):
        for name, (xyz, q) in frame["poses"].items():
            p, o = objects[name]
            p.Set(Gf.Vec3d(*xyz), t)
            o.Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])), t)
        for name, spec in assets.items():
            path = paths[name]
            if spec.kind in VESSELS or spec.kind == "burette":
                set_liquid(
                    stage, path, spec.kind, frame["ml"][name], frame["colors"][name], t
                )
            if n == 18 and name == "tube":
                dev = UsdGeom.Imageable(stage.GetPrimAtPath(f"{path}/MirrorFilm"))
                dev.GetVisibilityAttr().Set(
                    (
                        "inherited"
                        if frame["progress"].get(name, 0) >= 0.95
                        else "invisible"
                    ),
                    t,
                )
            if spec.kind == "balance":
                set_display(stage, path, frame["mass_g"][name], t)
            if name in supports_task_solids(n):
                for i in range(5):
                    item = UsdGeom.Imageable(stage.GetPrimAtPath(f"{path}/Solid{i}"))
                    visible = i < frame["solids"].get(name, 0) and not (
                        n == 17 and frame["progress"].get("beaker", 0) > 0.8
                    )
                    item.GetVisibilityAttr().Set(
                        "inherited" if visible else "invisible", t
                    )
            powder = stage.GetPrimAtPath(path + "/Powder")
            if powder:
                amount = frame["powder"].get(name, 0)
                UsdGeom.Imageable(powder).GetVisibilityAttr().Set(
                    "inherited" if amount > 0 else "invisible", t
                )
        for key, (op, base) in joints.items():
            v = frame["joints"].get(key, 0.0)
            name, _ = key.split("/")
            scale = ASSET_SCALE.get(assets[name].kind, 1) * assets[name].scale_factor
            op.Set(
                (
                    float(v)
                    if isinstance(base, float)
                    else base + Gf.Vec3d(0, v / scale, 0)
                ),
                t,
            )
        flow = frame["stream"]
        if flow:
            src, dst, color = flow
            vector = src - dst
            length = np.linalg.norm(vector)
            if length > 0.001:
                orient, _ = Rotation.align_vectors([vector / length], [(0.0, 0.0, 1.0)])
                matrix = np.eye(4)
                matrix[:3, :3] = np.diag([1, 1, length]) @ orient.as_matrix().T
                matrix[3, :3] = (src + dst) / 2
                stream_op.Set(Gf.Matrix4d(matrix.tolist()), t)
                stream_shader.Set(Gf.Vec3f(*color), t)
        if (flow is not None) != active_stream or t == 0:
            active_stream = flow is not None
            stream_image.GetVisibilityAttr().Set(
                "inherited" if active_stream else "invisible", t
            )
    ik_options = (
        {"initial_joints": TASK14_REFERENCE["initial_joints_rad"]}
        if n in (14, 19)
        else {
            "initial_joints": {"left": [0.0] * 6, "right": [0.0] * 6},
            "analytic_jacobian": True,
        }
    )
    errors, samples = (
        animate(stage, urdf, timeline.frames, **ik_options) if with_robot else ({}, {})
    )
    if with_robot and n not in (14, 19):
        from collision_ik import refine

        errors, samples = refine(stage, urdf, assets, timeline.frames, samples)
    layer.Save()
    return errors, samples


def build_task(n, output, with_robot):
    assets, commands, checks = recipe(n)
    timeline = (
        WeighingTimeline(assets, TASK14_REFERENCE["initial_arms"])
        if n in (14, 19)
        else Timeline(assets, TASK14_REFERENCE["initial_arms"])
    )
    for command in commands:
        timeline.do(command)
    timeline.finish()
    folder = output / f"tasks/task_{n:02d}"
    folder.mkdir(parents=True)
    cameras = create_scene(n, folder, assets)
    errors, samples = animation(
        n, folder, assets, timeline, output / "assets/lift2/R5a.urdf", with_robot
    )
    tests = []
    for label, low, high in checks:
        value = timeline.measure(label)
        tests.append(
            {
                "metric": label,
                "value": value,
                "range": [low, high],
                "passed": bool(low - 1e-7 <= value <= high + 1e-7),
            }
        )
    metadata = {
        "task": f"{n:02d}",
        "title": NAMES[n - 1],
        "poster_reference": poster(n),
        "layout_reference": reference(n),
        "layout_landmarks": check_layout(Usd.Stage.Open(str(folder / "scene.usdc")), n),
        "split": "demonstrated" if n <= 14 else "zero-shot",
        "physics": "PhysX rigid bodies and joint drives; local material outcomes are computed from observed poses",
        "reference": "scripted object motion plus reduced-order behavior",
        "fps": FPS,
        "frames": len(timeline.frames),
        "assets": {k: v.kind for k, v in assets.items()},
        "events": timeline.events,
        "checks": tests,
        "reference_pass": all(t["passed"] for t in tests),
        "visual_ik_error": errors,
        "cameras": cameras,
        "camera_rig": RIG["id"],
    }
    if n == 14:
        metadata["appearance_reference"] = TASK14_REFERENCE
        metadata["camera_overrides"] = TASK14_REFERENCE["camera_overrides"]
    dump(folder / "task.json", metadata)
    dump(folder / "actions.json", commands)
    dump(folder / "joint_reference.json", samples)
    with (folder / "frames.jsonl").open("w") as file:
        for frame, state in enumerate(timeline.frames):
            frame_state = {
                key: (
                    [v.tolist() for v in val]
                    if key == "stream" and val is not None
                    else val
                )
                for key, val in state.items()
            }
            entry = {"frame": frame, "timestamp": frame / FPS, **frame_state}
            file.write(
                json.dumps(
                    entry,
                    default=lambda x: x.tolist(),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
    if with_robot:
        from contacts import audit as audit_scene

        if n == 14:
            from check_task14_contacts import audit as audit_weighing

            contact_report = audit_weighing(folder, 4)
            contact_report["scene_checks"] = audit_scene(folder, 4)
            contact_report["passed"] &= contact_report["scene_checks"]["passed"]
        else:
            contact_report = audit_scene(folder, 4)
        dump(folder / "contact_report.json", contact_report)
        metadata["contact_pass"] = contact_report["passed"]
    else:
        metadata["contact_pass"] = None
    dump(folder / "task.json", metadata)
    print(
        f"{n:02d} {NAMES[n - 1]} | {len(timeline.frames)} frames | checks {sum(t['passed'] for t in tests)}/{len(tests)} | IK {errors}",
        flush=True,
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--task",
        type=int,
        choices=range(1, 21),
        action="append",
        help="Repeat for selected tasks. Default builds all 20.",
    )
    parser.add_argument(
        "--static-robot",
        action="store_true",
        help="Skip the CPU inverse kinematics when generating a quick preview",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    validation = args.validation.resolve()
    if output == validation or validation in output.parents:
        parser.error("Build outside the public validation package")
    if output.exists():
        parser.error(f"Output directory already exists: {output}. Choose a new path for the build.")
    robot_source = validation / "saved/assets/robot_usds/lift2_scientific_experiments"
    urdf_source = validation / "saved/assets/miscs/curobo/R5a"
    required = [
        robot_source / "robot.usd",
        urdf_source / "R5a.urdf",
        validation / "LICENSE",
        validation / SCENE,
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        parser.error(f"Missing public assets: {missing}")
    output.mkdir(parents=True, exist_ok=False)
    selected = sorted(set(args.task or range(1, 21)))
    shared = output / "assets/lift2"
    shutil.copytree(
        robot_source, shared, ignore=shutil.ignore_patterns(".cache", ".thumbs")
    )
    shutil.copy2(urdf_source / "R5a.urdf", shared)
    shutil.copy2(validation / "LICENSE", shared / "LICENSE")
    make_library(
        output,
        {spec.kind for n in selected for spec in recipe(n)[0].values()}
        | {"funnel_rack", "tray"},
        validation,
    )
    meta = [build_task(n, output, not args.static_robot) for n in selected]
    dump(output / "index.json", meta)
    source = Path(__file__).resolve().parent
    tools = output / "tools"
    tools.mkdir()
    for pattern in (
        "*.py",
        "*.json",
        "drive_demonstrations.npz",
        "cabinet_paths.npz",
        "liquid_water.usda",
        "liquid_bath.npz",
    ):
        for path in source.glob(pattern):
            if path.name != "reproduce.py":
                shutil.copy2(path, tools)
    from agent_location import agent_root

    agent = agent_root()
    if (output / "Agent").resolve() != agent:
        shutil.copytree(
            agent,
            output / "Agent",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                "env.local.sh", "__pycache__", ".ruff_cache", "*.pyc"
            ),
        )
    for name in ("README.md", "reproduce.py"):
        path = source / name
        shutil.copy2(path if path.is_file() else source.parent / name, output)
    return (
        0
        if all(m["reference_pass"] and m["contact_pass"] is not False for m in meta)
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
