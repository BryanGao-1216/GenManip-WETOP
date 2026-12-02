"""Local diagnostic scene for bimanual stopper removal on the WET-OP Lift2 bench."""
from math import cos, pi, sin
from pathlib import Path
import pickle


TASK = "task_05_remove_container_lid"
EPISODE = f"scientific_experiments/{TASK}/local_approx_v1"
ROOT = "/World/_scene"
BOTTLE = "reagent_bottle"
PLUG = "bottle_plug"
TRAY = "clean_tray"
POSITIONS = {BOTTLE: (-.025, -.142, .75525), PLUG: (-.025, -.142, .89325),
             TRAY: (.155, -.142, .755)}
MOUTH_Z = .138
BREAK_FORCE = 3.0
INSTRUCTION = ("Steady the clear reagent bottle with your left gripper. Use your right gripper to pull "
               "out its blue stopper, release the stopper on the clean tray, and withdraw the grippers.")


def configure(repo):
    from probe import prepared_case
    cfg = prepared_case(repo)
    cfg["task_name"] = EPISODE
    cfg["domain_randomization"].pop("material_overrides", None)
    cfg["instruction"] = INSTRUCTION
    return cfg


def create_scene(repo, folder, cfg, paths):
    """Author a separate USD and reset record. Only the room, prop geometry and robot reset are shared."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    folder.mkdir(parents=True, exist_ok=True)
    source_assets = Path(paths["ASSETS_DIR"])
    local_assets = folder / "assets"
    local_assets.mkdir()
    for directory in source_assets.iterdir():
        if directory.name != "mesh_data":
            (local_assets / directory.name).symlink_to(directory.resolve(), target_is_directory=directory.is_dir())
    (local_assets / "mesh_data" / EPISODE).mkdir(parents=True)
    source = source_assets / (cfg["usd_name"] + ".usda")
    stage = Usd.Stage.CreateNew(str(folder / "scene.usda"))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, ROOT)
    for key in ("Room", "table"):
        dest = stage.DefinePrim(f"{ROOT}/{key}")
        dest.GetReferences().AddReference(str(source), f"{ROOT}/{key}")

    def reference_visual(parent, cap):
        visual = UsdGeom.Xform.Define(stage, parent + "/Appearance")
        visual.GetPrim().GetReferences().AddReference(str(source), f"{ROOT}/obj_r9_clear_bottle")
        # The mesh exporter reads authored translate/rotate/scale ops, as does the base prop.
        visual.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 0, -.121 if cap else 0))
        visual.SetResetXformStack(False)
        for mesh in list(Usd.PrimRange(visual.GetPrim())):
            if not mesh.IsA(UsdGeom.Mesh):
                continue
            if mesh.GetName() != ("Cap" if cap else "Bottle"):
                mesh.SetActive(False)
            else:
                UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(False)

    def collider(shape, hidden=False):
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateContactOffsetAttr(.0008)
        api.CreateRestOffsetAttr(0)
        if hidden:
            shape.MakeInvisible()
        return prim

    def cylinder(path, z, radius, height, hidden=True):
        shape = UsdGeom.Cylinder.Define(stage, path)
        shape.CreateAxisAttr("Z")
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(height)
        shape.AddTranslateOp().Set((0, 0, z))
        collider(shape, hidden)
        if not hidden:
            shape.CreateDisplayColorAttr([(0.05, 0.18, 0.49)])

    def hull(path, low, high, hidden=True):
        shape = UsdGeom.Mesh.Define(stage, path)
        shape.CreatePointsAttr(low + high)
        n = len(low)
        faces = [list(reversed(range(n))), list(range(n, 2*n))]
        faces += [[i, (i+1)%n, n+(i+1)%n, n+i] for i in range(n)]
        shape.CreateFaceVertexIndicesAttr([j for face in faces for j in face])
        shape.CreateFaceVertexCountsAttr([len(face) for face in faces])
        shape.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.MeshCollisionAPI.Apply(collider(shape, hidden)).CreateApproximationAttr("convexHull")
        if not hidden:
            shape.CreateDisplayColorAttr([(.05, .18, .49)])

    def box(path, xyz, sizes):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1)
        shape.AddTranslateOp().Set(xyz)
        shape.AddScaleOp().Set(sizes)
        shape.CreateDisplayColorAttr([(.82, .86, .89)])
        collider(shape)

    names = {uid: f"{ROOT}/obj_{uid}" for uid in POSITIONS}
    for uid, path in names.items():
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp().Set(POSITIONS[uid])
        if uid != TRAY:
            UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim()).CreateRigidBodyEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(obj.GetPrim()).CreateMassAttr(.165 if uid == BOTTLE else .020)
            rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(obj.GetPrim())
            rigid.CreateSolverPositionIterationCountAttr(16)
            rigid.CreateSolverVelocityIterationCountAttr(4)
    bottle, plug, tray = names[BOTTLE], names[PLUG], names[TRAY]
    surface = UsdShade.Material.Define(stage, tray + "/Ceramic")
    shader = UsdShade.Shader.Define(stage, tray + "/Ceramic/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((.74,.79,.83))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set((.035,.04,.048))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.62)
    surface.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(tray)).Bind(surface)
    reference_visual(bottle, False)
    reference_visual(plug, True)
    cylinder(bottle + "/BodyCollision", .0475, .035, .095)
    def ring(radius, z):
        return [(radius*cos(i*pi/16), radius*sin(i*pi/16), z) for i in range(32)]
    hull(bottle + "/ShoulderCollision", ring(.034, .095), ring(.0208, .113))
    for i in range(16):
        a, b = i*pi/8, (i+1)*pi/8
        xy = [(r*cos(t), r*sin(t)) for r,t in ((.017,a),(.0215,a),(.0215,b),(.017,b))]
        hull(bottle + f"/NeckWall{i}", [(x,y,.113) for x,y in xy], [(x,y,MOUTH_Z) for x,y in xy])
    cylinder(plug + "/HandleCollision", .012, .024, .024)
    hull(plug + "/InsertedStem", ring(.015, -.011), ring(.015, 0), hidden=False)
    box(tray + "/Floor", (0,0,.002), (.148,.112,.004))
    for sign, name in ((-1,"Low"),(1,"High")):
        box(tray + "/X" + name, (sign*.072,0,.006), (.004,.112,.008))
        box(tray + "/Y" + name, (0,sign*.054,.006), (.140,.004,.008))
    joint = UsdPhysics.FixedJoint.Define(stage, ROOT + "/StopperSeat")
    joint.CreateBody0Rel().SetTargets([Sdf.Path(bottle)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(plug)])
    joint.CreateLocalPos0Attr((0,0,MOUTH_Z))
    joint.CreateLocalPos1Attr((0,0,0))
    joint.CreateBreakForceAttr(BREAK_FORCE)
    joint.CreateBreakTorqueAttr(.24)
    joint.CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save()

    source_data = Path(paths["TASKS_DIR"]) / "scientific_experiments/task_01_pour_flask_to_cylinder/validation_mixed_1/000/meta_info.pkl"
    with source_data.open("rb") as stream:
        robot = pickle.load(stream)["task_data"]["initial_layout"]["lift2"]
    layout = {uid: dict(type="object", position=list(pos), orientation=[1.,0.,0.,0.], scale=[1.,1.,1.],
                        path="", prim_path=names[uid]) for uid,pos in POSITIONS.items()}
    layout["lift2"] = robot
    def metric(condition):
        return dict(type="manip/scientific_experiments/task_05_remove_container_lid", bottle_uid=BOTTLE,
                    bottle_plug_uid=PLUG, plate_uid=TRAY, condition_type=condition, skip_steps=10, succ_cnts=30)
    data = dict(instruction=INSTRUCTION, initial_layout=layout, initial_scene_graph=None, camera_data=None,
                frame_status={}, goal=[[[metric("plug_remove_from_bottle")]], [[metric("plug_above_the_plate")]]])
    task_root = folder / "tasks"
    seed_dir = task_root / EPISODE / "000"
    seed_dir.mkdir(parents=True)
    with (seed_dir / "meta_info.pkl").open("wb") as stream:
        pickle.dump(dict(task_data=data, language_instruction=INSTRUCTION, task_name=TASK,
                         episode_name=f"{EPISODE}/000", keys={}, max_size=0, num_steps=0), stream)
    paths.update(TASKS_DIR=str(task_root), ASSETS_DIR=str(local_assets))
    cfg["usd_name"] = str(folder / "scene")


def poses(case):
    result = {}
    for uid in POSITIONS:
        p, q = case.env.scene.object_list[uid].get_world_pose()
        result[uid] = dict(position=p.tolist(), quaternion_wxyz=q.tolist())
    return result
