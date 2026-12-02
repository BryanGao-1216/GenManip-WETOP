"""Labware visible in WET-OP task 14, training episode 000000."""

import math
import random

from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from surface_shapes import case, shell


SPOON_BOWL_CENTER = (0.104, 0, 0.005)
POWDER_SURFACE_Z = 0.090
WHITE = (0.84, 0.85, 0.82)
STEEL = (0.17, 0.19, 0.20)
STRAW = (0.81, 0.76, 0.47)


def _replace(lab, path, child_names):
    for name in child_names:
        child = lab.stage.GetPrimAtPath(f"{path}/{name}")
        if child:
            child.SetActive(False)


def _boat(lab, path):
    _replace(lab, path, ("Bottom", "Left", "Right", "Front", "Back", "MoldedDish"))
    # Left wrist at 0 and 15 seconds shows a straight rim on all four sides.
    dish = case(
        lab,
        path + "/WeighingBoat",
        (
            (0.0365, 0.055, 0.0025, 0, 0),
            (0.039, 0.058, 0.0030, 0, 0.0017),
            (0.060, 0.074, 0.0034, 0, 0.0325),
            (0.060, 0.074, 0.0034, 0, 0.0335),
            (0.058, 0.072, 0.0028, 0, 0.0335),
            (0.037, 0.056, 0.0025, 0, 0.0023),
        ),
        WHITE,
    )
    lab.box(
        path + "/BaseCollider",
        (0.037, 0.055, 0.002),
        (0, 0, 0.001),
        WHITE,
        collide=True,
        invisible=True,
    )
    # One convex strip per outline edge preserves the hollow centre and flat lip.
    # Use the same vertices as the dish so the collision lip meets the finger pads.
    vertices = UsdGeom.Mesh(dish).GetPointsAttr().Get()
    levels = 6
    sides = len(vertices) // levels
    for side in range(sides):
        ends = [
            [vertices[level * sides + edge] for level in range(levels)]
            for edge in (side, (side + 1) % sides)
        ]
        wall = shell(lab, f"{path}/WallCollision/Edge{side:02d}", ends, WHITE)
        UsdGeom.Imageable(wall).CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(wall)
        UsdPhysics.MeshCollisionAPI.Apply(wall).CreateApproximationAttr("convexHull")


def weighing_jar(lab, path):
    _replace(lab, path, ("Shell", "Collision", "Floor"))
    # Superellipses join a rounded square body to a circular neck and rolled rim.
    profiles = (
        (0.0285, 0.0290, 5.0, 0),
        (0.0320, 0.0325, 5.0, 0.004),
        (0.0325, 0.0335, 5.0, 0.012),
        (0.0325, 0.0335, 5.0, 0.061),
        (0.0320, 0.0330, 4.5, 0.068),
        (0.0307, 0.0311, 3.4, 0.074),
        (0.0283, 0.0285, 2.7, 0.079),
        (0.0255, 0.0255, 2.1, 0.083),
        (0.0248, 0.0248, 2.0, 0.086),
        (0.0248, 0.0248, 2.0, 0.090),
        (0.0267, 0.0267, 2.0, 0.092),
        (0.0271, 0.0271, 2.0, 0.094),
        (0.0268, 0.0268, 2.0, 0.0954),
        (0.0247, 0.0247, 2.0, 0.0957),
        (0.0235, 0.0235, 2.0, 0.0945),
        (0.0235, 0.0235, 2.0, 0.085),
        (0.0280, 0.0280, 3.0, 0.074),
        (0.0295, 0.0305, 5.0, 0.065),
        (0.0295, 0.0305, 5.0, 0.004),
    )
    rings = []
    for rx, ry, exponent, z in profiles:
        ring = []
        for i in range(64):
            a = math.tau * i / 64
            c, s = math.cos(a), math.sin(a)
            scale = (abs(c) ** exponent + abs(s) ** exponent) ** (-1 / exponent)
            ring.append((rx * c * scale, ry * s * scale, z))
        rings.append(ring)
    plastic = (0.71, 0.72, 0.69)
    jar = UsdGeom.Mesh(shell(lab, path + "/WideMouthJar", rings, plastic))
    shader = lab.material(plastic).GetSurfaceOutput().GetConnectedSource()[0]
    shader.GetInput("roughness").Set(0.67)
    normals = []
    for i, row in enumerate(rings):
        for j in range(len(row)):
            tangent = Gf.Vec3f(*row[(j + 1) % len(row)]) - Gf.Vec3f(*row[j - 1])
            slope = Gf.Vec3f(*rings[min(i + 1, len(rings) - 1)][j]) - Gf.Vec3f(
                *rings[max(i - 1, 0)][j]
            )
            normals.append(Gf.Cross(tangent, slope).GetNormalized())
    jar.CreateNormalsAttr(normals)
    jar.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    lab.box(
        path + "/BodyCollider",
        (0.063, 0.064, 0.066),
        (0, 0, 0.033),
        WHITE,
        collide=True,
        invisible=True,
    )
    lab.tangent_wall_colliders(
        path + "/MouthCollision",
        [(0.032, 0.065), (0.025, 0.085), (0.026, 0.0955)],
        0.002,
    )


def _spoon(lab, path):
    _replace(lab, path, ("Bowl", "Shaft"))
    # The grasp region is the narrow middle of a double-ended stainless tool.
    lab.cylinder(
        path + "/SteelStem",
        0.00225,
        0.173,
        (0, 0, 0.0045),
        STEEL,
        collide=True,
        angle=(0, 90, 0),
        metallic=0.91,
    )
    mat = lab.material(STEEL, metallic=0.91)
    surface = UsdShade.Shader.Get(lab.stage, mat.GetPath().AppendChild("Surface"))
    surface.GetInput("roughness").Set(0.16)
    rings = []
    for x, half_width, half_height in (
        (-0.121, 0.0025, 0.0006),
        (-0.1195, 0.0056, 0.0009),
        (-0.116, 0.0066, 0.0010),
        (-0.089, 0.0063, 0.0010),
        (-0.082, 0.0043, 0.0011),
        (-0.077, 0.0023, 0.0016),
    ):
        rings.append(
            [
                (
                    x,
                    half_width * math.cos(i * math.tau / 16),
                    0.0045 + half_height * math.sin(i * math.tau / 16),
                )
                for i in range(16)
            ]
        )
    shell(lab, path + "/SpatulaEnd", rings, STEEL, metallic=0.91)
    lab.box(
        path + "/PaddleCollider",
        (0.036, 0.011, 0.002),
        (-0.101, 0, 0.0045),
        STEEL,
        collide=True,
        invisible=True,
    )
    rings = []
    for length, width, z in (
        (0.003, 0.002, 0.002),
        (0.014, 0.006, 0.0035),
        (0.019, 0.0085, 0.0087),
        (0.0182, 0.0077, 0.0091),
        (0.012, 0.0048, 0.0045),
        (0.002, 0.001, 0.0038),
    ):
        ring = []
        for i in range(48):
            a = math.tau * i / 48
            c, s = math.cos(a), math.sin(a)
            # A slightly wider toe and narrow heel where the bowl joins the stem.
            ring.append(
                (SPOON_BOWL_CENTER[0] + length * c, width * s * (1 + 0.22 * c), z)
            )
        rings.append(ring)
    shell(lab, path + "/Scoop", rings, STEEL, metallic=0.91)
    lab.box(
        path + "/BowlCollider",
        (0.033, 0.012, 0.003),
        SPOON_BOWL_CENTER,
        STEEL,
        collide=True,
        invisible=True,
    )


def _holder(lab, path):
    _replace(
        lab,
        path,
        ("Shell", "Floor", "Collision", *(f"Graduation{i}" for i in range(5))),
    )
    glass = (0.81, 0.88, 0.89)
    cup = lab.lathe(
        path + "/GlassCup",
        (
            (0, 0),
            (0.030, 0),
            (0.0325, 0.003),
            (0.033, 0.010),
            (0.0360, 0.098),
            (0.0375, 0.103),
            (0.0372, 0.105),
            (0.0354, 0.105),
            (0.0348, 0.102),
            (0.0310, 0.010),
            (0.0295, 0.005),
            (0, 0.005),
        ),
        glass,
        opacity=0.14,
        sections=72,
    )
    # The native clear-bottle glass is present in this task's released set dressing.
    # Add its MDL to the holder, with a transparent, low-diffuse fallback for Storm.
    material = UsdShade.Material.Define(lab.stage, path + "/ClearCupGlass")
    bottle = lab.stage.GetPrimAtPath("/World/Backdrop/clear_bottle/Official/Bottle")
    if bottle:
        source, _ = UsdShade.MaterialBindingAPI(bottle).ComputeBoundMaterial()
        if source:
            material.GetPrim().GetReferences().AddInternalReference(source.GetPath())
    shader = UsdShade.Shader.Define(lab.stage, path + "/ClearCupGlass/CupPreview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        (0.11, 0.13, 0.14)
    )
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.043)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.06)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.47)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cup).Bind(material)
    lab.lathe(
        path + "/PolishedLip",
        [
            (0.0362, 0.1025),
            (0.0377, 0.1040),
            (0.0373, 0.1052),
            (0.0357, 0.1054),
            (0.0351, 0.1044),
        ],
        (0.38, 0.43, 0.45),
        opacity=0.16,
        sections=72,
    )
    lab.tangent_wall_colliders(path + "/CupCollision", [(0.032, 0.002), (0.036, 0.103)], 0.002)
    base = lab.cylinder(
        path + "/CupFloor", 0.032, 0.005, (0, 0, 0.0025), glass, collide=True
    )
    UsdGeom.Imageable(base).CreatePurposeAttr("guide")


def _grains(lab, path, rx, ry, height, pitch):
    """One small mesh for the visible surface of each portion of powder."""
    rng = random.Random(14)
    points, faces = [], []
    for iy in range(-math.ceil(ry / pitch), math.ceil(ry / pitch) + 1):
        for ix in range(-math.ceil(rx / pitch), math.ceil(rx / pitch) + 1):
            x = (ix + (iy % 2) / 2 + rng.uniform(-0.16, 0.16)) * pitch
            y = (iy + rng.uniform(-0.13, 0.13)) * pitch
            distance = (x / rx) ** 2 + (y / ry) ** 2
            if distance >= 1:
                continue
            z = height * (1 - distance) + rng.uniform(-0.00013, 0.00013)
            r = pitch * rng.uniform(0.42, 0.63)
            phase = rng.uniform(0, math.tau)
            i = len(points)
            for j in range(5):
                a = j * math.tau / 5 + phase
                points.append((x + r * math.cos(a), y + r * math.sin(a), z))
            points.append((x + r * 0.11, y - r * 0.13, z + r * rng.uniform(0.45, 0.95)))
            faces.extend((i + j, i + (j + 1) % 5, i + 5) for j in range(5))
    lab.mesh(path + "/Grains", points, faces, STRAW)
    rings = [
        [
            (
                rx * scale * math.cos(a * math.tau / 64),
                ry * scale * math.sin(a * math.tau / 64),
                height * (1 - scale**2) - 0.0002,
            )
            for a in range(64)
        ]
        for scale in (1.0, 0.78, 0.52, 0.26, 0.02)
    ]
    shell(lab, path + "/Bed", rings, STRAW, closed=False)


def apply_task14_labware(lab, path, name):
    if name == "balance":
        # The old cuboid filled the space above the sloped control panel.
        _replace(lab, path, ("Body", "Top", "Tare/Face"))
        for child in (
            "Exterior/Housing",
            "Exterior/DeckRim",
            "Exterior/Deck",
            "Exterior/Panel/Face",
            "Tare/Keypad/YellowKey",
        ):
            mesh = lab.stage.GetPrimAtPath(f"{path}/{child}")
            UsdPhysics.CollisionAPI.Apply(mesh)
            UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(
                "convexHull"
            )
        return
    builders = {"boat": _boat, "powder": weighing_jar, "spoon": _spoon, "spoon_holder": _holder}
    if name not in builders:
        return
    builders[name](lab, path)
    if name == "spoon_holder":
        return
    # Keep the animated visibility at this exact prim path in reference.usda.
    powder = UsdGeom.Xform.Define(lab.stage, path + "/Powder")
    piles = {
        "powder": ((0, 0, POWDER_SURFACE_Z), 0.0232, 0.0232, 0.0013, 0.0011),
        "spoon": (SPOON_BOWL_CENTER, 0.0120, 0.0058, 0.0021, 0.00078),
        "boat": ((0, 0, 0.0025), 0.0125, 0.0145, 0.0024, 0.00078),
    }
    offset, rx, ry, height, pitch = piles[name]
    UsdGeom.XformCommonAPI(powder).SetTranslate(Gf.Vec3d(*offset))
    _grains(lab, path + "/Powder", rx, ry, height, pitch)
