"""Editable OpenUSD labware and instrument components, in SI units."""

import math

import instrument_looks
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from surface_shapes import perforated, rounded, shell

STEEL = (0.52, 0.58, 0.62)
WHITE = (0.88, 0.90, 0.87)
BLACK = (0.055, 0.065, 0.077)
GREY = (0.22, 0.27, 0.29)
BLUE = (0.045, 0.24, 0.62)
CYAN = (0.045, 0.59, 0.61)
YELLOW = (0.80, 0.52, 0.13)
AMBER = (0.45, 0.22, 0.07)
GLASS = (0.66, 0.84, 0.90)
ROD_LENGTH = 0.300
ROD_RADIUS = 0.003615

# Outer radius, height, floor thickness, and inner profiles for the common vessels.
VESSELS = {
    "beaker": ([(0.042, 0), (0.047, 0.012), (0.047, 0.106)], 0.003),
    "flask": (
        [
            (0.034, 0),
            (0.0434, 0.0044),
            (0.045, 0.0094),
            (0.0443, 0.0157),
            (0.0234, 0.1019),
            (0.0198, 0.1216),
            (0.0196, 0.1426),
            (0.021, 0.1481),
            (0.0191, 0.150),
        ],
        0.003,
    ),
    "cylinder": ([(0.021, 0.0099), (0.021, 0.2749), (0.0219, 0.27824)], 0.0018),
    "bottle": (
        [
            (0.035, 0),
            (0.038, 0.010),
            (0.038, 0.089),
            (0.022, 0.113),
            (0.021, 0.136),
            (0.024, 0.141),
        ],
        0.004,
    ),
    "weigh_bottle": (
        [(0.027, 0), (0.029, 0.007), (0.029, 0.053), (0.027, 0.057)],
        0.003,
    ),
    "test_tube": (
        [(0.004, 0), (0.008, 0.004), (0.011, 0.012), (0.011, 0.102), (0.012, 0.105)],
        0.0015,
    ),
    "centrifuge_tube": ([(0.003, 0), (0.013, 0.033), (0.013, 0.119)], 0.002),
    "dish": ([(0.029, 0), (0.042, 0.010), (0.053, 0.024)], 0.004),
}

# Grasp centers and overall heights, relative to the asset origin.
GRASP = {
    "beaker": 0.052,
    "flask": 0.122,
    "cylinder": 0.125,
    "bottle": 0.085,
    "weigh_bottle": 0.034,
    "test_tube": 0.086,
    "centrifuge_tube": 0.107,
    "stopper": 0.016,
    "funnel": 0.078,
    "rod": ROD_RADIUS,
    "bar": 0.005,
    "boat": 0.015,
    "spoon": 0.008,
    "lamp": 0.037,
    "dish": 0.020,
}
HEIGHT = {kind: profile[-1][1] for kind, (profile, _) in VESSELS.items()}
HEIGHT.update(
    rod=0.016,
    bar=0.012,
    funnel=0.114,
    stopper=0.033,
    boat=0.020,
    spoon=0.016,
    lamp=0.078,
)
DYNAMIC = frozenset(GRASP)
ASSET_SCALE = {
    "balance": 1.38,
    "bath": 1.24,
    "centrifuge": 1.53,
    "rack": 1.28,
    "stirrer": 1.20,
    "tray": 1.50,
}
# Semantic anchors used by the task controller. Heights include the support surface.
ANCHORS = {
    "tray": {
        "center": (0, 0, 0.0072),
        "left": (-0.058, 0, 0.0072),
        "right": (0.058, 0, 0.0072),
    },
    "stirrer": {"plate": (0, 0, 0.0563), "knob": (0.058, -0.082, 0.022)},
    "oven": {
        "rack_left": (-0.074, -0.065, 0.0857),
        "rack_right": (0.065, -0.065, 0.0857),
        "handle": (0.124, -0.192, 0.178),
        "knob": (0.158, -0.194, 0.280),
        "door_hinge": (-0.164, -0.178, 0.030),
        "door_pull": (0.286, -0.049, 0.136),
    },
    "centrifuge": {
        "button": (0.112, -0.159, 0.032),
        "lid_hinge": (0, 0.124, 0.108),
        "lid_pull": (0.156, -0.135, -0.008),
        "slot_a": (-0.056, 0, 0.024),
        "slot_b": (0.056, 0, 0.024),
    },
    "rack": {"a": (-0.048, -0.024, 0.0066), "b": (0.048, -0.024, 0.0066)},
    "funnel_rack": {"center": (0, 0, 0.0618)},
    "balance": {"pan": instrument_looks.BALANCE_PAN, "tare": (0.075, -0.106, 0.042)},
    "bath": {"center": (0, 0, 0.0632)},
    "burette": {"valve": (0.024, -0.014, 0.254), "nozzle": (0, 0, 0.216)},
    "ring_stand": {"wick": (0, -0.025, 0.0131), "ring": (0, -0.025, 0.182)},
}


def asset_anchor(kind, name):
    scale = ASSET_SCALE.get(kind, 1)
    return tuple(scale * component for component in ANCHORS[kind][name])


class LabGeometry:
    def __init__(self, stage, material_scope="/World/Materials"):
        self.stage = stage
        self.materials = {}
        self.material_scope = material_scope
        UsdGeom.Scope.Define(stage, material_scope)

    def material(self, color, opacity=1.0, metallic=0.0):
        key = (tuple(color), opacity, metallic)
        if key not in self.materials:
            path = f"{self.material_scope}/M{len(self.materials):03d}"
            material = UsdShade.Material.Define(self.stage, path)
            shader = UsdShade.Shader.Define(self.stage, path + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*color)
            )
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
                0.22 if opacity < 1 else 0.38
            )
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            material.CreateSurfaceOutput().ConnectToSource(
                shader.ConnectableAPI(), "surface"
            )
            self.materials[key] = material
        return self.materials[key]

    def look(self, obj, color, opacity=1.0, metallic=0.0):
        obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(
            self.material(color, opacity, metallic)
        )

    def box(
        self, path, size, at, color, collide=False, angle=(0, 0, 0), invisible=False
    ):
        item = UsdGeom.Cube.Define(self.stage, path)
        item.GetSizeAttr().Set(1)
        api = UsdGeom.XformCommonAPI(item)
        api.SetTranslate(Gf.Vec3d(*at))
        api.SetRotate(Gf.Vec3f(*angle))
        api.SetScale(Gf.Vec3f(*size))
        self.look(item, color)
        if collide:
            UsdPhysics.CollisionAPI.Apply(item.GetPrim())
        if invisible:
            item.CreatePurposeAttr("guide")
        return item.GetPrim()

    def hide_geometry(self, path):
        # Keep collision geometry and joint coordinates while replacing surfaces.
        for prim in list(Usd.PrimRange(self.stage.GetPrimAtPath(path))):
            if prim.IsA(UsdGeom.Gprim) and prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdGeom.Imageable(prim).CreatePurposeAttr("guide")
            elif prim.IsA(UsdGeom.Gprim):
                self.stage.RemovePrim(prim.GetPath())

    def cylinder(
        self,
        path,
        radius,
        depth,
        at,
        color,
        collide=False,
        angle=(0, 0, 0),
        opacity=1.0,
        metallic=0.0,
    ):
        item = UsdGeom.Cylinder.Define(self.stage, path)
        item.CreateAxisAttr("Z")
        item.CreateRadiusAttr(radius)
        item.CreateHeightAttr(depth)
        api = UsdGeom.XformCommonAPI(item)
        api.SetTranslate(Gf.Vec3d(*at))
        api.SetRotate(Gf.Vec3f(*angle))
        self.look(item, color, opacity, metallic)
        if collide:
            UsdPhysics.CollisionAPI.Apply(item.GetPrim())
        return item.GetPrim()

    def mesh(self, path, points, faces, color, opacity=1.0, metallic=0.0):
        item = UsdGeom.Mesh.Define(self.stage, path)
        item.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        item.CreateFaceVertexCountsAttr([len(f) for f in faces])
        item.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        item.CreateSubdivisionSchemeAttr("none")
        item.CreateDoubleSidedAttr(True)
        self.look(item, color, opacity, metallic)
        return item.GetPrim()

    def lathe(self, path, profile, color, opacity=1.0, sections=48, metallic=0.0):
        points = [
            (
                r * math.cos(a * math.tau / sections),
                r * math.sin(a * math.tau / sections),
                z,
            )
            for r, z in profile
            for a in range(sections)
        ]
        faces = [
            (
                ring * sections + a,
                ring * sections + (a + 1) % sections,
                (ring + 1) * sections + (a + 1) % sections,
                (ring + 1) * sections + a,
            )
            for ring in range(len(profile) - 1)
            for a in range(sections)
        ]
        return self.mesh(path, points, faces, color, opacity, metallic)

    def tangent_wall_colliders(self, path, profile, thickness):
        # Individual tangent panels preserve the open mouth in rigid-body physics.
        for panel, ((low_r, low_z), (high_r, high_z)) in enumerate(
            zip(profile, profile[1:])
        ):
            r = (low_r + high_r) / 2
            tilt = math.degrees(math.atan2(high_r - low_r, high_z - low_z))
            for index in range(16):
                a = math.tau * index / 16
                self.box(
                    f"{path}/Wall{panel}_{index}",
                    (
                        thickness * 1.25,
                        2 * max(low_r, high_r) * math.tan(math.pi / 16),
                        math.hypot(high_z - low_z, high_r - low_r) + 0.001,
                    ),
                    (r * math.cos(a), r * math.sin(a), (low_z + high_z) / 2),
                    GLASS,
                    True,
                    (0, tilt, math.degrees(a)),
                    invisible=True,
                )

    def wall_colliders(self, path, profile, thickness):
        # Each convex wedge follows the inner and outer wall over one height interval.
        # The flat ends coincide with the floor and lip, including on tapered vessels.
        for level, (lower, upper) in enumerate(zip(profile, profile[1:])):
            for i in range(24):
                angles = (math.tau * i / 24, math.tau * (i + 1) / 24)
                ends = []
                for angle in angles:
                    ca, sa = math.cos(angle), math.sin(angle)
                    ends.append(
                        [
                            (r * ca, r * sa, z)
                            for r, z in (
                                lower,
                                upper,
                                (upper[0] - thickness, upper[1]),
                                (lower[0] - thickness, lower[1]),
                            )
                        ]
                    )
                part = shell(self, f"{path}/Wall{level}_{i}", ends, GLASS)
                UsdGeom.Imageable(part).CreatePurposeAttr("guide")
                UsdPhysics.CollisionAPI.Apply(part)
                UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr(
                    "convexHull"
                )

    def vessel(self, path, kind):
        profile, thickness = VESSELS[kind]
        inner = [(max(0.001, r - thickness), z) for r, z in reversed(profile)]
        near_floor = profile[0][1] + thickness
        inner[-1] = (inner[-1][0], near_floor)
        color = WHITE if kind == "dish" else (0.78, 0.87, 0.92)
        opacity = 1 if kind == "dish" else 0.13
        visual_profile = [*profile]
        if kind == "beaker":
            visual_profile.extend(((0.0474, 0.108), (0.0460, 0.109)))
        elif kind in {"bottle", "weigh_bottle"}:
            radius, rim = profile[-1]
            visual_profile.extend(
                (
                    (radius + 0.001, rim + 0.001),
                    (radius, rim + 0.003),
                    (radius - 0.002, rim + 0.003),
                )
            )
        visual_profile = [
            (0.0001, profile[0][1]),
            *visual_profile,
            *inner,
            (0.0001, near_floor),
        ]
        if kind == "beaker":
            angles = [i * math.tau / 80 for i in range(80)]
            rings = []
            for r, z in visual_profile:
                ring = []
                for a in angles:
                    spout = 0.008 * max(0.0, math.cos(a + math.pi / 4)) ** 45
                    spout *= max(0.0, (z - 0.090) / 0.019)
                    ring.append(
                        ((r + spout) * math.cos(a), (r + spout) * math.sin(a), z)
                    )
                rings.append(ring)
            shell(self, path + "/Shell", rings, color, closed=False, opacity=opacity)
        else:
            self.lathe(path + "/Shell", visual_profile, color, opacity, sections=80)
        if kind == "centrifuge_tube":
            # A capped tube has no accessible cavity. One convex outer hull
            # avoids internal seams catching on its tilted rotor socket.
            hull = self.lathe(
                path + "/SealedTube",
                [(0, 0), *profile, (0, profile[-1][1])],
                color,
                sections=32,
            )
            UsdGeom.Imageable(hull).CreatePurposeAttr("guide")
            UsdPhysics.CollisionAPI.Apply(hull)
            UsdPhysics.MeshCollisionAPI.Apply(hull).CreateApproximationAttr(
                "convexHull"
            )
        else:
            self.wall_colliders(path + "/Collision", profile, thickness)
            floor = self.cylinder(
                path + "/Floor",
                profile[0][0],
                thickness,
                (0, 0, profile[0][1] + thickness / 2),
                color,
                True,
                opacity=opacity,
            )
            UsdGeom.Imageable(floor).CreatePurposeAttr("guide")
        if kind == "cylinder":
            self.cylinder(
                path + "/Base", 0.036, 0.008, (0, 0, 0.004), (0.16, 0.28, 0.32), True
            )
            for i in range(21):
                self.box(
                    f"{path}/Graduation{i}",
                    (0.017 if i % 5 == 0 else 0.009, 0.001, 0.001),
                    (0, -0.0222, 0.033 + i * 0.009),
                    WHITE,
                )
        if kind == "beaker":
            for i in range(5):
                self.box(
                    f"{path}/Graduation{i}",
                    (0.009 if i % 2 == 0 else 0.005, 0.0005, 0.0008),
                    (0, -0.0474, 0.031 + i * 0.013),
                    (0.64, 0.73, 0.74),
                )
        if kind == "centrifuge_tube":
            cap = path + "/Cap"
            self.cylinder(cap, 0.0144, 0.015, (0, 0, 0.125), BLUE, True)
            for i in range(36):
                a = i * math.tau / 36
                self.box(
                    f"{cap}/Flute{i}",
                    (0.0010, 0.0012, 0.010),
                    (0.0143 * math.cos(a), 0.0143 * math.sin(a), 0),
                    BLUE,
                    angle=(0, 0, math.degrees(a)),
                )
            self.cylinder(cap + "/Crown", 0.0127, 0.0015, (0, 0, 0.0079), BLUE)
            for i in range(5):
                self.box(
                    f"{path}/PrintedTick{i}",
                    (0.007, 0.0004, 0.0007),
                    (0, -0.0131, 0.039 + i * 0.013),
                    WHITE,
                )
        return path

    def joint_part(
        self, path, part, center, axis, limits, joint_type=UsdPhysics.RevoluteJoint
    ):
        part_path = f"{path}/{part}"
        frame = UsdGeom.Xform.Define(self.stage, part_path)
        UsdGeom.XformCommonAPI(frame).SetTranslate(Gf.Vec3d(*center))
        rigid = UsdPhysics.RigidBodyAPI.Apply(frame.GetPrim())
        rigid.CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(frame.GetPrim()).CreateMassAttr(0.12)
        joint = joint_type.Define(self.stage, f"{path}/Joints/{part}")
        joint.CreateBody1Rel().SetTargets([Sdf.Path(part_path)])
        joint.CreateLocalPos0Attr().Set(
            Gf.Vec3f(*center)
        )  # patched to world when placed
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(limits[0])
        joint.CreateUpperLimitAttr(limits[1])
        return part_path

    def asset(self, path, kind, tint=None):
        UsdGeom.Xform.Define(self.stage, path)
        self.stage.GetPrimAtPath(path).CreateAttribute(
            "wetop:assetType", Sdf.ValueTypeNames.Token
        ).Set(kind)
        if kind in VESSELS:
            self.vessel(path, kind)
            if tint and kind == "centrifuge_tube":
                self.look(UsdGeom.Cylinder.Get(self.stage, path + "/Cap"), tint)
            return
        if kind in {"rod", "bar", "spoon"}:
            length, radius, color = {
                "rod": (ROD_LENGTH, ROD_RADIUS, GLASS),
                "bar": (0.043, 0.006, WHITE),
                "spoon": (0.12, 0.004, STEEL),
            }[kind]
            self.cylinder(
                path + "/Shaft",
                radius,
                length,
                (0, 0, radius),
                color,
                True,
                (0, 90, 0),
                0.6 if kind == "rod" else 1,
                0.4 if kind == "spoon" else 0,
            )
            if kind == "spoon":
                self.lathe(
                    path + "/Bowl",
                    [
                        (0, 0.004),
                        (0.011, 0.008),
                        (0.016, 0.015),
                        (0.013, 0.015),
                        (0, 0.008),
                    ],
                    STEEL,
                )
                UsdGeom.XformCommonAPI(
                    self.stage.GetPrimAtPath(path + "/Bowl")
                ).SetTranslate(Gf.Vec3d(0.065, 0, 0))
            return
        if kind in ("tray", "boat"):
            x, y, h = (0.21, 0.115, 0.019) if kind == "tray" else (0.072, 0.052, 0.020)
            self.box(
                path + "/Bottom",
                (x, y, 0.005),
                (0, 0, 0.0025),
                STEEL if kind == "tray" else WHITE,
                True,
            )
            for name, size, loc in (
                ("Left", (0.003, y, h), (-x / 2, 0, h / 2)),
                ("Right", (0.003, y, h), (x / 2, 0, h / 2)),
                ("Front", (x, 0.003, h), (0, -y / 2, h / 2)),
                ("Back", (x, 0.003, h), (0, y / 2, h / 2)),
            ):
                self.box(
                    path + "/" + name,
                    size,
                    loc,
                    WHITE if kind == "boat" else STEEL,
                    True,
                )
            self.hide_geometry(path)
            if kind == "tray":
                angles = [math.tau * i / 80 for i in range(80)]
                levels = (
                    (0.003, 0.002, 0.003),
                    (0.092, 0.045, 0.004),
                    (0.104, 0.057, 0.015),
                    (0.108, 0.059, 0.0185),
                    (0.107, 0.058, 0.020),
                    (0.102, 0.054, 0.018),
                    (0.091, 0.042, 0.007),
                    (0.003, 0.002, 0.007),
                )
                shell(
                    self,
                    path + "/PressedSteel",
                    [
                        [(rx * math.cos(a), ry * math.sin(a), z) for a in angles]
                        for rx, ry, z in levels
                    ],
                    (0.64, 0.69, 0.72),
                    metallic=0.78,
                )
            else:
                # Thin molded weighing dish with tapered walls and a pour corner.
                outline = (
                    (-0.5, -0.47),
                    (0.35, -0.56),
                    (0.53, -0.30),
                    (0.52, 0.46),
                    (-0.49, 0.47),
                )
                shell(
                    self,
                    path + "/MoldedDish",
                    [
                        [(x * a, y * b, z) for a, b in outline]
                        for x, y, z in (
                            (0.044, 0.030, 0.003),
                            (0.072, 0.052, 0.020),
                            (0.069, 0.049, 0.020),
                            (0.042, 0.027, 0.006),
                        )
                    ],
                    WHITE,
                )
            return
        if kind == "stopper":
            self.lathe(
                path + "/Plug",
                [
                    (0, 0),
                    (0.0145, 0),
                    (0.0185, 0.019),
                    (0.025, 0.024),
                    (0.025, 0.033),
                    (0, 0.033),
                ],
                GLASS,
                0.55,
            )
            plug = self.stage.GetPrimAtPath(path + "/Plug")
            UsdPhysics.CollisionAPI.Apply(plug)
            UsdPhysics.MeshCollisionAPI.Apply(plug).CreateApproximationAttr(
                "convexHull"
            )
        elif kind == "funnel":
            prof = [(0.006, 0), (0.006, 0.049), (0.048, 0.106), (0.050, 0.114)]
            self.lathe(
                path + "/Cone",
                [*prof, *[(r - 0.0015, z) for r, z in reversed(prof)]],
                GLASS,
                0.40,
            )
            self.wall_colliders(path + "/Collision", prof, 0.002)
        elif kind == "lamp":
            self.lathe(
                path + "/Reservoir",
                [
                    (0, 0),
                    (0.042, 0),
                    (0.047, 0.012),
                    (0.046, 0.038),
                    (0.021, 0.054),
                    (0.018, 0.061),
                    (0, 0.061),
                ],
                GLASS,
                0.45,
            )
            self.cylinder(
                path + "/Body", 0.038, 0.046, (0, 0, 0.025), GLASS, True, opacity=0.14
            )
            self.cylinder(path + "/Collar", 0.017, 0.014, (0, 0, 0.063), STEEL, True)
            self.cylinder(path + "/Wick", 0.005, 0.011, (0, 0, 0.074), WHITE)
        elif kind == "funnel_rack":
            self.box(path + "/Base", (0.23, 0.11, 0.014), (0, 0, 0.007), YELLOW, True)
            self.box(
                path + "/ShelfLeft",
                (0.078, 0.075, 0.012),
                (-0.069, 0, 0.107),
                YELLOW,
                True,
            )
            self.box(
                path + "/ShelfRight",
                (0.078, 0.075, 0.012),
                (0.069, 0, 0.107),
                YELLOW,
                True,
            )
            for i, y in enumerate((-0.033, 0.033)):
                self.box(
                    f"{path}/Bridge{i}",
                    (0.060, 0.016, 0.012),
                    (0, y, 0.107),
                    YELLOW,
                    True,
                )
            self.cylinder(
                path + "/Column", 0.009, 0.105, (0, 0.036, 0.057), YELLOW, True
            )
            self.hide_geometry(path)
            wood = (0.77, 0.574, 0.28)
            pale_wood = (0.92, 0.754, 0.43)
            rounded(
                self,
                path + "/WoodBase",
                (0.23, 0.113, 0.014),
                (0.042, 0, 0.007),
                pale_wood,
                radius=0.009,
                bevel=0.0035,
            )
            perforated(
                self,
                path + "/TwoHoleShelf",
                2,
                (0.024,),
                (0.110, 0.073),
                (0.055, 0, 0.101),
                0.014,
                pale_wood,
                convex_cells=True,
            )
            # A second guide around the stem keeps a parked funnel upright.
            # The upper opening continues to carry the weight of its cone.
            for index, x in enumerate((0.0, 0.110)):
                guide = self.lathe(
                    path + f"/StemGuide{index}",
                    [
                        (0.005, 0.075),
                        (0.008, 0.075),
                        (0.008, 0.081),
                        (0.005, 0.081),
                        (0.005, 0.075),
                    ],
                    wood,
                )
                UsdGeom.XformCommonAPI(guide).SetTranslate(Gf.Vec3d(x, 0, 0))
                self.box(
                    path + f"/GuideArm{index}",
                    (0.042, 0.005, 0.005),
                    ((x + 0.055) / 2, 0, 0.078),
                    wood,
                )
            self.cylinder(path + "/WoodPost", 0.009, 0.174, (0.055, 0, 0.096), wood)
            self.cylinder(
                path + "/WoodPostCap", 0.011, 0.006, (0.055, 0, 0.185), pale_wood
            )
            rounded(
                self,
                path + "/UnderShelfClamp",
                (0.029, 0.022, 0.018),
                (0.055, 0, 0.093),
                wood,
                radius=0.004,
            )
            self.cylinder(
                path + "/ClampScrew",
                0.007,
                0.009,
                (0.055, -0.019, 0.092),
                BLACK,
                angle=(90, 0, 0),
            )
        elif kind == "rack":
            self.box(path + "/Base", (0.166, 0.098, 0.010), (0, 0, 0.005), BLUE, True)
            # Webs between holes leave a true opening at each slot.
            for i in range(6):
                self.box(
                    f"{path}/Web{i}",
                    (0.005, 0.096, 0.007),
                    (-0.080 + i * 0.032, 0, 0.049),
                    BLUE,
                    True,
                )
            for i, y in enumerate((-0.047, 0, 0.047)):
                self.box(
                    f"{path}/Cross{i}", (0.166, 0.010, 0.007), (0, y, 0.049), BLUE, True
                )
            for i, x in enumerate((-0.080, 0.080)):
                self.box(
                    f"{path}/Side{i}", (0.010, 0.098, 0.045), (x, 0, 0.027), BLUE, True
                )
            self.hide_geometry(path)
            instrument_looks.tube_rack(self, path)
        elif kind == "stirrer":
            self.box(path + "/Body", (0.166, 0.154, 0.040), (0, 0, 0.020), WHITE, True)
            self.box(
                path + "/Panel", (0.150, 0.010, 0.020), (0, -0.079, 0.020), CYAN, True
            )
            self.cylinder(path + "/Plate", 0.067, 0.016, (0, 0, 0.048), GREY, True)
            for i, x in enumerate((-0.051, 0.055)):
                self.cylinder(
                    f"{path}/Dial{i}",
                    0.011,
                    0.015,
                    (x, -0.084, 0.021),
                    BLACK,
                    False,
                    (90, 0, 0),
                )
            self.hide_geometry(path)
            instrument_looks.hotplate(self, path)
        elif kind == "bath":
            self.box(path + "/Heater", (0.17, 0.15, 0.037), (0, 0, 0.0185), WHITE, True)
            self.box(path + "/Panel", (0.15, 0.009, 0.018), (0, -0.077, 0.018), CYAN)
            prof = [(0.065, 0.038), (0.074, 0.048), (0.074, 0.121)]
            self.lathe(
                path + "/Tank",
                [
                    (0, 0.038),
                    *prof,
                    *[(r - 0.003, z) for r, z in reversed(prof)],
                    (0, 0.041),
                ],
                STEEL,
                0.55,
            )
            self.wall_colliders(path + "/Collision", prof, 0.003)
            self.cylinder(
                path + "/Water", 0.069, 0.045, (0, 0, 0.067), CYAN, opacity=0.24
            )
            self.hide_geometry(path)
            instrument_looks.hotplate(self, path, bath=True)
        elif kind == "oven":
            self.box(
                path + "/Bottom", (0.340, 0.344, 0.025), (0, 0, 0.013), WHITE, True
            )
            for i, x in enumerate((-0.16, 0.16)):
                self.box(
                    f"{path}/Side{i}", (0.024, 0.344, 0.315), (x, 0, 0.170), WHITE, True
                )
            self.box(path + "/Top", (0.342, 0.348, 0.029), (0, 0, 0.337), WHITE, True)
            self.box(
                path + "/Back", (0.339, 0.022, 0.31), (0, 0.169, 0.17), STEEL, True
            )
            self.box(
                path + "/Rack", (0.288, 0.286, 0.010), (0, -0.005, 0.080), STEEL, True
            )
            for i in range(13):
                self.box(
                    f"{path}/RackSlat{i}",
                    (0.283, 0.002, 0.002),
                    (0, -0.137 + i * 0.022, 0.087),
                    GREY,
                )
            door = self.joint_part(
                path, "Door", ANCHORS["oven"]["door_hinge"], "Z", (-120, 0)
            )
            for n, s, p in (
                ("Bottom", (0.327, 0.019, 0.032), (0.163, 0, 0.016)),
                ("Top", (0.327, 0.019, 0.035), (0.163, 0, 0.246)),
                ("Left", (0.030, 0.019, 0.230), (0.015, 0, 0.13)),
                ("Right", (0.030, 0.019, 0.230), (0.312, 0, 0.13)),
            ):
                self.box(door + "/" + n, s, p, GREY, True)
            glass = self.box(
                door + "/Window", (0.265, 0.008, 0.196), (0.164, 0, 0.13), GLASS, True
            )
            self.look(UsdGeom.Cube(glass), GLASS, 0.18)
            self.box(
                door + "/Handle",
                (0.013, 0.016, 0.129),
                ANCHORS["oven"]["door_pull"],
                BLACK,
                True,
            )
            self.box(
                path + "/Controls", (0.34, 0.025, 0.055), (0, -0.177, 0.306), GREY, True
            )
            self.box(
                path + "/Display", (0.065, 0.004, 0.025), (-0.070, -0.191, 0.302), CYAN
            )
            knob = self.joint_part(path, "Knob", (0.115, -0.197, 0.306), "Y", (-135, 0))
            self.cylinder(
                knob + "/Dial", 0.021, 0.018, (0, 0, 0), BLACK, True, (90, 0, 0)
            )
            self.box(knob + "/Index", (0.003, 0.004, 0.013), (0, -0.011, 0.009), WHITE)
            self.hide_geometry(path)
            instrument_looks.oven(self, path)
        elif kind == "centrifuge":
            self.box(path + "/Base", (0.303, 0.270, 0.020), (0, 0, 0.010), WHITE, True)
            for i, x in enumerate((-0.140, 0.140)):
                self.box(
                    path + f"/SideWall{i}",
                    (0.023, 0.270, 0.091),
                    (x, 0, 0.055),
                    WHITE,
                    True,
                )
            self.box(
                path + "/Panel", (0.277, 0.015, 0.036), (0, -0.137, 0.034), BLUE, True
            )
            self.box(
                path + "/Display", (0.071, 0.006, 0.018), (-0.037, -0.147, 0.042), CYAN
            )
            button = self.joint_part(
                path,
                "Button",
                (0.112, -0.145, 0.032),
                "Y",
                (0, 0.006),
                UsdPhysics.PrismaticJoint,
            )
            self.box(
                button + "/Face",
                (0.022, 0.010, 0.012),
                (0, -0.009, 0),
                (0.22, 0.75, 0.44),
                True,
            )
            self.lathe(
                path + "/Bowl",
                [
                    (0, 0.086),
                    (0.129, 0.086),
                    (0.129, 0.108),
                    (0.120, 0.108),
                    (0.120, 0.091),
                    (0, 0.091),
                ],
                GREY,
            )
            self.cylinder(path + "/Hub", 0.026, 0.031, (0, 0, 0.106), STEEL, True)
            for i in range(12):
                a = i * math.tau / 12
                x, y = 0.056 * math.cos(a), 0.056 * math.sin(a)
                self.cylinder(
                    f"{path}/Seat{i:02d}",
                    0.017,
                    0.006,
                    (x, y, ANCHORS["centrifuge"]["slot_a"][2] - 0.003),
                    GREY,
                    True,
                )
            lid = self.joint_part(
                path, "Lid", ANCHORS["centrifuge"]["lid_hinge"], "X", (-110, 0)
            )
            self.box(
                lid + "/Shell", (0.315, 0.272, 0.019), (0, -0.124, 0.012), BLUE, True
            )
            self.cylinder(
                lid + "/Window", 0.096, 0.004, (0, -0.124, 0.023), GLASS, opacity=0.45
            )
            self.box(
                lid + "/Handle", (0.100, 0.023, 0.015), (0, -0.258, 0.028), BLACK, True
            )
            self.hide_geometry(path)
            instrument_looks.centrifuge(self, path)
        elif kind == "balance":
            self.box(path + "/Body", (0.206, 0.235, 0.069), (0, 0, 0.035), WHITE, True)
            self.box(
                path + "/Top", (0.196, 0.204, 0.008), (0, 0.008, 0.069), GREY, True
            )
            pan_x, pan_y, pan_z = instrument_looks.BALANCE_PAN
            self.cylinder(
                path + "/Pan",
                instrument_looks.BALANCE_PAN_RADIUS,
                0.007,
                (pan_x, pan_y, pan_z - 0.0035),
                STEEL,
                True,
                metallic=0.6,
            )
            self.box(
                path + "/LCD",
                (0.072, 0.004, 0.025),
                (-0.016, -0.119, 0.034),
                (0.40, 0.55, 0.37),
            )
            self.box(
                path + "/Controls", (0.182, 0.006, 0.020), (0, -0.119, 0.014), GREY
            )
            button = self.joint_part(
                path,
                "Tare",
                (0.051, -0.122, 0.021),
                "Y",
                (0, 0.004),
                UsdPhysics.PrismaticJoint,
            )
            self.box(
                button + "/Face",
                (0.022, 0.013, 0.004),
                (0.024, 0.017, 0.020),
                YELLOW,
                True,
                (instrument_looks.BALANCE_PANEL_PITCH, 0, 0),
            )
            self.hide_geometry(path)
            instrument_looks.balance(self, path)
        elif kind == "burette":
            self.box(
                path + "/Base",
                (0.132, 0.144, 0.013),
                (-0.190, 0.019, 0.0065),
                WHITE,
                True,
            )
            self.cylinder(
                path + "/Stand",
                0.006,
                0.49,
                (-0.190, 0.027, 0.251),
                STEEL,
                True,
                metallic=0.68,
            )
            self.cylinder(
                path + "/CrossBar",
                0.0047,
                0.197,
                (-0.0935, 0.027, 0.401),
                STEEL,
                angle=(0, 90, 0),
                metallic=0.60,
            )
            rounded(
                self,
                path + "/Clamp",
                (0.052, 0.050, 0.013),
                (0, 0.023, 0.400),
                WHITE,
                radius=0.003,
            )
            for i, x in enumerate((-0.016, 0.016)):
                rounded(
                    self,
                    path + f"/Jaw{i}",
                    (0.012, 0.024, 0.007),
                    (x, -0.006, 0.400),
                    WHITE,
                    radius=0.002,
                )
            prof = [(0.007, 0.253), (0.008, 0.520)]
            self.lathe(
                path + "/Glass",
                [*prof, *[(r - 0.001, z) for r, z in reversed(prof)]],
                GLASS,
                0.35,
            )
            self.cylinder(
                path + "/Nozzle", 0.003, 0.038, (0, 0, 0.235), GLASS, opacity=0.6
            )
            for i in range(22):
                self.box(
                    f"{path}/Mark{i}",
                    (0.008 if i % 5 == 0 else 0.004, 0.001, 0.001),
                    (0, -0.0078, 0.278 + i * 0.010),
                    WHITE,
                )
            valve = self.joint_part(path, "Valve", (0.004, 0, 0.254), "X", (0, 105))
            self.cylinder(
                valve + "/Body", 0.010, 0.021, (0.006, 0, 0), WHITE, True, (0, 90, 0)
            )
            self.box(
                valve + "/Lever", (0.012, 0.049, 0.009), (0.018, -0.012, 0), BLUE, True
            )
            UsdGeom.Imageable(
                self.stage.GetPrimAtPath(valve + "/Lever")
            ).CreatePurposeAttr("guide")
            rounded(
                self,
                valve + "/Handle",
                (0.012, 0.049, 0.009),
                (0.018, -0.012, 0),
                BLUE,
                radius=0.0045,
            )
        elif kind == "ring_stand":
            self.box(
                path + "/Base",
                (0.158, 0.204, 0.013),
                (0, -0.010, 0.0065),
                BLUE,
                True,
                invisible=True,
            )
            rounded(
                self,
                path + "/BaseShell",
                (0.158, 0.204, 0.013),
                (0, -0.010, 0.0065),
                (0.075, 0.20, 0.31),
                radius=0.013,
                bevel=0.003,
            )
            self.cylinder(
                path + "/Stand",
                0.007,
                0.315,
                (0, 0.061, 0.171),
                STEEL,
                True,
                metallic=0.68,
            )
            self.cylinder(
                path + "/Arm",
                0.0035,
                0.071,
                (0, 0.043, 0.179),
                STEEL,
                True,
                angle=(90, 0, 0),
                metallic=0.65,
            )
            self.cylinder(
                path + "/Collar", 0.011, 0.015, (0, 0.061, 0.179), STEEL, metallic=0.61
            )
            self.cylinder(
                path + "/ClampScrew",
                0.005,
                0.027,
                (-0.017, 0.061, 0.182),
                (0.03, 0.55, 0.71),
                angle=(0, 90, 0),
            )
            self.lathe(
                path + "/Ring",
                [
                    (0.042, 0.176),
                    (0.049, 0.176),
                    (0.049, 0.182),
                    (0.042, 0.182),
                    (0.042, 0.176),
                ],
                STEEL,
                metallic=0.65,
            )
            UsdGeom.XformCommonAPI(
                self.stage.GetPrimAtPath(path + "/Ring")
            ).SetTranslate(Gf.Vec3d(0, -0.025, 0))
            for i in range(16):
                a = i * math.tau / 16
                self.box(
                    f"{path}/RingCollision/C{i:02d}",
                    (0.007, 0.018, 0.006),
                    (0.045 * math.cos(a), -0.025 + 0.045 * math.sin(a), 0.179),
                    STEEL,
                    True,
                    (0, 0, math.degrees(a)),
                    invisible=True,
                )
        elif kind == "tip_box":
            self.box(path + "/Base", (0.092, 0.066, 0.024), (0, 0, 0.012), WHITE, True)
            self.box(path + "/Lid", (0.096, 0.071, 0.012), (0, 0, 0.029), BLUE, True)
        else:
            raise ValueError(f"Unknown asset type {kind}")
