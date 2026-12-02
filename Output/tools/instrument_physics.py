"""Mechanical clearances and button-operated hardware on the live PhysX stage."""

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull


def _pieces(points, lower, upper):
    """Partition a convex housing by the six planes of a rectangular key pocket."""
    points = np.unique(points, axis=0)
    for axis in range(3):
        for sign, limit in ((-1, -lower[axis]), (1, upper[axis])):
            hull = ConvexHull(points)
            d = points[:, axis] * sign - limit
            if np.max(d) < 1.0e-8:
                continue
            if np.min(d) > -1.0e-8:
                yield points
                return
            edges = np.unique(
                np.sort(
                    hull.simplices[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1
                ),
                axis=0,
            )
            a, b = edges[(d[edges[:, 0]] * d[edges[:, 1]]) < 0].T
            cut = points[a] + (points[b] - points[a]) * (d[a] / (d[a] - d[b]))[:, None]
            yield np.unique(np.vstack([points[d >= 0], cut]), axis=0)
            points = np.unique(np.vstack([points[d <= 0], cut]), axis=0)


def make_key_pocket(stage):
    root = "/World/Objects/balance"
    key = stage.GetPrimAtPath(root + "/Tare/Keypad/YellowKey")
    if not key or not key.HasAPI(UsdPhysics.CollisionAPI):
        return
    cache = UsdGeom.XformCache()
    key_frame = np.asarray(cache.GetLocalToWorldTransform(key))
    inv_key = np.linalg.inv(key_frame)
    vertices = np.asarray(UsdGeom.Mesh(key).GetPointsAttr().Get())
    # The slider travels along world +Y. Include the mesh throughout its full stroke.
    stroke = np.array([0.0, 0.007, 0.0, 0.0]) @ inv_key
    extent = np.vstack((vertices, vertices + stroke[:3]))
    lower, upper = extent.min(axis=0) - 0.0012, extent.max(axis=0) + 0.0012
    for suffix in ("Exterior/Housing", "Exterior/Panel/Face"):
        body = stage.GetPrimAtPath(root + "/" + suffix)
        if not body or not body.HasAPI(UsdPhysics.CollisionAPI):
            continue
        local_to_key = np.asarray(cache.GetLocalToWorldTransform(body)) @ inv_key
        verts = np.asarray(UsdGeom.Mesh(body).GetPointsAttr().Get())
        points = (np.c_[verts, np.ones(len(verts))] @ local_to_key)[:, :3]
        # Keep all solid material outside the travel envelope, including the pocket floor.
        pieces = list(_pieces(points, lower, upper))
        if len(pieces) < 2:
            continue
        UsdPhysics.CollisionAPI(body).GetCollisionEnabledAttr().Set(False)
        for i, piece in enumerate(pieces):
            verts = (np.c_[piece, np.ones(len(piece))] @ np.linalg.inv(local_to_key))[
                :, :3
            ]
            hull = ConvexHull(verts)
            mesh = UsdGeom.Mesh.Define(
                stage, body.GetPath().AppendChild(f"KeyClearance{i}")
            )
            mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in verts])
            mesh.CreateFaceVertexCountsAttr([3] * len(hull.simplices))
            mesh.CreateFaceVertexIndicesAttr(hull.simplices.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreatePurposeAttr("guide")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
                "convexHull"
            )


class LidLatch:
    """Release a preloaded lid hinge when the front-panel pushbutton travels 1.5 mm."""

    def __init__(self, stage, instruments, rest_poses):
        self.button = instruments.get("centrifuge/Button")
        self.initial = rest_poses["centrifuge/Button"][0][1] if self.button else 0.0
        self.released = False
        if self.button is not None:
            from omni.isaac.core.prims import RigidPrimView

            self.lid = RigidPrimView(prim_paths_expr="/World/Objects/centrifuge/Lid")
            self.lid.initialize()
            self.start_q = rest_poses["centrifuge/Lid"][1]

    def step(self):
        if self.button is None:
            return
        if not self.released:
            travel = self.button.get_world_pose()[0][1] - self.initial
            self.released = travel >= 0.0015
        if self.released:
            # Counterbalanced spring assist on the hinge, saturated at 0.6 Nm.
            # The front button is the only input to the latch.
            from scipy.spatial.transform import Rotation

            q = self.lid.get_world_poses()[1][0]
            angle = (
                Rotation.from_quat(np.roll(self.start_q, -1)).inv()
                * Rotation.from_quat(np.roll(q, -1))
            ).as_rotvec()[0]
            speed = self.lid.get_angular_velocities()[0, 0]
            torque = np.clip(1.2 * (np.deg2rad(-79) - angle) - 0.26 * speed, -0.6, 0.6)
            self.lid.apply_forces_and_torques_at_pos(
                torques=np.array([[torque, 0, 0]], dtype=np.float32)
            )


def _cut_skin(stage, mesh, low, high):
    """Retain every triangle outside a clearance slot in an open sheet-metal frame."""
    geom = UsdGeom.Mesh(mesh)
    vertices = np.asarray(geom.GetPointsAttr().Get(), dtype=float)
    counts = geom.GetFaceVertexCountsAttr().Get()
    ids = geom.GetFaceVertexIndicesAttr().Get()
    faces = []

    def cut(poly, axis, limit, sign):
        dst = []
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            da, db = sign * (a[axis] - limit), sign * (b[axis] - limit)
            if da >= 0:
                dst.append(a)
            if da * db < 0:
                dst.append(a + da / (da - db) * (b - a))
        return np.asarray(dst)

    j = 0
    for count in counts:
        poly = vertices[np.asarray(ids[j : j + count])]
        j += count
        if np.any(poly.max(axis=0) < low) or np.any(poly.min(axis=0) > high):
            faces.append(poly)
            continue
        for axis in range(3):
            for sign, limit in ((-1, low[axis]), (1, high[axis])):
                outside = cut(poly, axis, limit, sign)
                if len(outside) >= 3:
                    faces.append(outside)
                poly = cut(poly, axis, limit, -sign)
                if len(poly) < 3:
                    break
            if len(poly) < 3:
                break
    surface = UsdGeom.Mesh.Define(stage, mesh.GetPath().AppendChild("TabClearance"))
    points = np.concatenate(faces)
    surface.CreatePointsAttr([Gf.Vec3f(*v) for v in points])
    surface.CreateFaceVertexIndicesAttr(list(range(len(points))))
    surface.CreateFaceVertexCountsAttr([len(face) for face in faces])
    surface.CreateSubdivisionSchemeAttr("none")
    surface.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Set(False)
    UsdPhysics.CollisionAPI.Apply(surface.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(surface.GetPrim()).CreateApproximationAttr("none")


def _box(stage, path, size, center):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.XformCommonAPI(cube)
    xf.SetTranslate(Gf.Vec3d(*center))
    xf.SetScale(Gf.Vec3f(*size))
    cube.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _oven_door(stage):
    door = "/World/Objects/oven/Door"
    if not stage.GetPrimAtPath(door):
        return
    # Model the projecting dial and its narrower backing with clearance to the header.
    knob = stage.GetPrimAtPath("/World/Objects/oven/Knob/Dial")
    UsdPhysics.CollisionAPI(knob).GetCollisionEnabledAttr().Set(False)
    for name, radius, height, y in (
        ("Backing", 0.020, 0.008, 0.0),
        ("Grip", 0.017, 0.014, -0.010),
    ):
        cyl = UsdGeom.Cylinder.Define(stage, "/World/Objects/oven/Knob/Contact/" + name)
        cyl.CreateAxisAttr("Y")
        cyl.CreateRadiusAttr(radius)
        cyl.CreateHeightAttr(height)
        UsdGeom.XformCommonAPI(cyl).SetTranslate(Gf.Vec3d(0, y, 0))
        cyl.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    # The old solid frame extended into the fixed header and cabinet side jambs.
    # The glass overlaps the four stiles within the same moving door.
    for name in ("Bottom", "Top", "Left", "Right", "Window"):
        UsdPhysics.CollisionAPI(
            stage.GetPrimAtPath(door + "/" + name)
        ).GetCollisionEnabledAttr().Set(False)
    for name, size, center in [
        ("Bottom", (0.324, 0.010, 0.024), (0.164, -0.006, 0.019)),
        ("Top", (0.324, 0.010, 0.009), (0.164, -0.006, 0.227)),
        ("Left", (0.026, 0.010, 0.205), (0.015, -0.006, 0.125)),
        ("Right", (0.026, 0.010, 0.205), (0.313, -0.006, 0.125)),
        ("Glass", (0.275, 0.005, 0.197), (0.164, -0.006, 0.128)),
    ]:
        _box(stage, door + "/FrameCollision/" + name, size, center)


def _lid_shell(stage):
    lid = "/World/Objects/centrifuge/Lid"
    if not stage.GetPrimAtPath(lid):
        return
    for name in ("Shell", "GripCollider"):
        UsdPhysics.CollisionAPI(
            stage.GetPrimAtPath(lid + "/" + name)
        ).GetCollisionEnabledAttr().Set(False)
    boxes = [
        ("Top", (0.314, 0.268, 0.003), (0, -0.124, 0.021)),
        ("Left", (0.003, 0.26, 0.014), (-0.155, -0.126, 0.012)),
        ("Right", (0.003, 0.26, 0.014), (0.155, -0.126, 0.012)),
        ("Front", (0.305, 0.003, 0.014), (0, -0.258, 0.012)),
        ("Tab", (0.005, 0.033, 0.012), (0.160, -0.135, -0.008)),
    ]
    for name, size, center in boxes:
        prim = UsdGeom.Cube.Define(stage, lid + "/ShellCollision/" + name)
        prim.CreateSizeAttr(1.0)
        xf = UsdGeom.XformCommonAPI(prim)
        xf.SetTranslate(Gf.Vec3d(*center))
        xf.SetScale(Gf.Vec3f(*size))
        prim.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
    shoulder = stage.GetPrimAtPath("/World/Objects/centrifuge/Exterior/Shoulder")
    _cut_skin(
        stage,
        shoulder,
        np.array([0.149, -0.04, 0.075]),
        np.array([0.170, 0.043, 0.115]),
    )
    # The polypropylene liners are smooth along the shaft; the cap and the
    # rubber fingers keep their own contact materials.
    mat = UsdShade.Material.Define(stage, "/World/ContactMaterials/RotorLiner")
    contact = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    contact.CreateStaticFrictionAttr(0.16)
    contact.CreateDynamicFrictionAttr(0.10)
    from pxr import PhysxSchema

    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(
        "min"
    )
    for i in range(12):
        seat = stage.GetPrimAtPath(f"/World/Objects/centrifuge/Exterior/Seat{i:02}")
        UsdShade.MaterialBindingAPI.Apply(seat).Bind(mat, materialPurpose="physics")
    joint = UsdPhysics.RevoluteJoint(
        stage.GetPrimAtPath("/World/Objects/centrifuge/Joints/Lid")
    )
    local = Gf.Vec3d(0, 0.012, 0.015)
    frame = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(lid))
    joint.GetLocalPos0Attr().Set(Gf.Vec3f(frame.Transform(local)))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(local))


def fit_instruments(stage):
    make_key_pocket(stage)
    _lid_shell(stage)
    _oven_door(stage)
