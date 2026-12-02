"""PhysX settings and structural collision surfaces used by the reconstructed scenes."""

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

PHYSICS_HZ = 240
ARM_JOINT_NUMBERS = {
    f"{side}_joint{index}": index for side in ("fl", "fr") for index in range(1, 9)
}
# These fixed structures have openings that the original box proxies filled.
STRUCTURES = {
    "tray": ("PressedSteel",),
    "rack": (
        "Exterior/Base",
        "Exterior/FrontRow",
        "Exterior/Deck",
        "Exterior/Border",
        "Exterior/Side",
    ),
    "funnel_rack": (
        "WoodBase",
        "TwoHoleShelfCells/",
        "WoodPost",
        "UnderShelfClamp",
        "StemGuide",
        "GuideArm",
    ),
    "bath": ("Exterior/Housing", "Exterior/GlassBath", "Exterior/Hotplate"),
    "stirrer": ("Exterior/Housing", "Exterior/Hotplate", "Exterior/PlateRing"),
    "centrifuge": (
        "Exterior/Foot",
        "Exterior/Shoulder",
        "Exterior/Gasket",
        "Exterior/SteelBowl",
        "Exterior/Rotor",
        "Exterior/Seat",
        "Exterior/Spindle",
        "Exterior/OuterSeat",
    ),
    "oven": (
        "Exterior/BaseTrim",
        "Exterior/Bottom",
        "Exterior/Side",
        "Exterior/Top",
        "Exterior/Back",
        "Exterior/Header/Metal",
        "Exterior/ShelfRail",
        "Exterior/RackWire",
        "Exterior/SupportWire",
    ),
}


def fit_structure(root, kind):
    components = STRUCTURES.get(kind)
    if not components:
        return
    children = Usd.PrimRange(root)
    iterator = iter(children)
    for p in iterator:
        if p != root and p.HasAPI(UsdPhysics.RigidBodyAPI):
            iterator.PruneChildren()
            continue
        relative = str(p.GetPath().MakeRelativePath(root.GetPath()))
        if p.IsA(UsdGeom.Gprim) and relative.startswith(components):
            UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
            if p.IsA(UsdGeom.Mesh):
                approximation = (
                    "convexHull"
                    if relative.startswith("TwoHoleShelfCells/")
                    else "none"
                )
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr(
                    approximation
                )
        elif p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)


def configure_physics(stage):
    # These are registered PhysX schema tokens in Isaac 4.1. Authoring the tokens
    # also works with standalone usd-core, where PhysxSchema is unavailable.
    scene = stage.GetPrimAtPath("/World/Physics")
    scene.AddAppliedSchema("PhysxSceneAPI")
    scene.CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(
        PHYSICS_HZ
    )
    scene.CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    scene.CreateAttribute("physxScene:solverType", Sdf.ValueTypeNames.Token).Set("TGS")
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.AddAppliedSchema("PhysxArticulationAPI")
            p.CreateAttribute(
                "physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int
            ).Set(32)
            p.CreateAttribute(
                "physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int
            ).Set(8)
        index = ARM_JOINT_NUMBERS.get(p.GetName())
        if index is not None:
            # Local calibration for light glassware. The two finger drives use
            # equal stiffness, damping and force limits.
            if index > 6:
                axis, stiffness, damping, force, speed = (
                    "linear",
                    1800.0,
                    27.0,
                    8.0,
                    0.12,
                )
            elif index <= 3:
                axis, stiffness, damping, force, speed = (
                    "angular",
                    15.0,
                    0.8,
                    42.0,
                    144.0,
                )
            else:
                axis, stiffness, damping, force, speed = (
                    "angular",
                    6.0,
                    0.8,
                    12.0,
                    144.0,
                )
            drive = UsdPhysics.DriveAPI.Get(p, axis)
            drive.CreateStiffnessAttr().Set(stiffness)
            drive.CreateDampingAttr().Set(damping)
            drive.CreateMaxForceAttr().Set(force)
            p.CreateAttribute(
                "physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float
            ).Set(speed)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.AddAppliedSchema("PhysxRigidBodyAPI")
            p.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(
                True
            )
            p.CreateAttribute(
                "physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int
            ).Set(16)
            p.CreateAttribute(
                "physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int
            ).Set(4)
        if (
            p.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        ):
            p.AddAppliedSchema("PhysxCollisionAPI")
            p.CreateAttribute(
                "physxCollision:restOffset", Sdf.ValueTypeNames.Float
            ).Set(0.0004)
            contact_offset = (
                0.004
                if str(p.GetPath()).startswith("/World/Lift2/")
                or p.GetName() == "Table"
                else 0.0015
            )
            p.CreateAttribute(
                "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
            ).Set(contact_offset)
