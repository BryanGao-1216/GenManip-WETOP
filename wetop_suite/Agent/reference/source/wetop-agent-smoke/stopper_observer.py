"""Local-only measurements and fixture qualification. These outputs do not enter model feedback."""
from contextlib import ExitStack, contextmanager
import json

import numpy as np
from PIL import Image

from stopper_fixture import BOTTLE, PLUG, TRAY, MOUTH_Z, poses


@contextmanager
def observe_stopper(case, folder, clearance):
    from vessel_contacts import log_vessel_contacts

    original_check = clearance.check
    original_observer = getattr(case, "physics_observer", None)
    with ExitStack() as stack:
        stack.enter_context(log_vessel_contacts(case, folder / "stopper-contacts.jsonl",
                                                object_names=(BOTTLE, PLUG, TRAY), report_objects=True))
        motion = stack.enter_context((folder / "stopper-motion.jsonl").open("x", buffering=1))
        sweeps = stack.enter_context((folder / "clearance-review.jsonl").open("x", buffering=1))
        vision = stack.enter_context((folder / "clearance-perception.jsonl").open("x", buffering=1))
        cross_view = stack.enter_context((folder / "clearance-cross-view.jsonl").open("x", buffering=1))
        last_seen_step = None

        def record():
            if original_observer:
                original_observer()
            joints = case.joints()
            motion.write(json.dumps(dict(step=case.sim_steps, objects=poses(case),
                                         sliders_m=[joints[6:8].tolist(), joints[14:16].tolist()])) + "\n")

        def hands(items):
            return [dict(tip=p.tolist(), quat_xyzw=r.as_quat().tolist(), sliders=s.tolist()) for p,r,s in items]

        def checked(scene, start, end, **kwargs):
            nonlocal last_seen_step
            evidence = kwargs.get("evidence")
            if evidence is None:
                kwargs["evidence"] = evidence = []
            first = len(evidence)
            result = original_check(scene, start, end, **kwargs)
            if last_seen_step != case.sim_steps:
                tracks = [dict(id=t.serial, owner=("left","right")[t.owner], release_tick=t.release_tick,
                               last_held_tick=t.last_held_tick, last_seen=t.last_seen, views=list(t.witnesses),
                               anchor=t.anchor.tolist()) for t in clearance.placed]
                vision.write(json.dumps(dict(step=case.sim_steps, loaded=list(map(bool,scene[1])),
                                             placed=tracks)) + "\n")
                last_seen_step = case.sim_steps
            for check in evidence[first:]:
                if "cross_view" in check:
                    cross_view.write(json.dumps(dict(step=case.sim_steps, check=check, reference=hands(scene[0]),
                                                     start=hands(start), end=hands(end))) + "\n")
            if result and result.get("collision"):
                sweeps.write(json.dumps(dict(step=case.sim_steps, collision=result["collision"],
                                             loaded=list(map(bool,scene[1])), reference=hands(scene[0]),
                                             start=hands(start), end=hands(end))) + "\n")
            return result

        record()
        case.physics_observer = record
        clearance.check = checked
        try:
            yield
        finally:
            clearance.check = original_check
            case.physics_observer = original_observer


def qualify(case, folder):
    from omni.isaac.dynamic_control import _dynamic_control as dc_module
    from genmanip.extensions.metrics.scientific_experiments.task_05_remove_container_lid import RemoveContainerLid
    from pxr import Gf, UsdGeom

    scene = case.env.scene
    dc = dc_module.acquire_dynamic_control_interface()
    handles = {uid: dc.get_rigid_body(str(scene.object_list[uid].prim_path)) for uid in (BOTTLE, PLUG)}
    if any(h == dc_module.INVALID_HANDLE for h in handles.values()):
        raise ValueError("Stopper and bottle must be independently simulated rigid bodies")
    for key, rgb in case.frames.items():
        Image.fromarray(rgb).save(folder / (key + "-reset.jpg"))
    from wetop_cameras import NATIVE_SIZES
    if set(case.frames) != set(NATIVE_SIZES) or any(
            tuple(rgb.shape[1::-1]) != tuple(NATIVE_SIZES[k]) for k, rgb in case.frames.items()):
        raise ValueError("Unexpected four-view sensor configuration")

    def sample():
        state = poses(case)
        def position(uid):
            return np.asarray(state[uid]["position"])
        return dict(objects=state, plug_above_mouth_m=float(position(PLUG)[2]-position(BOTTLE)[2]-MOUTH_Z))

    def checks():
        scene._frame_pc_cache = {}
        settings = dict(bottle_uid=BOTTLE, bottle_plug_uid=PLUG, plate_uid=TRAY)
        return [bool(RemoveContainerLid(sub_goal_setting=dict(**settings, condition_type=c)).check_status(scene))
                for c in ("plug_remove_from_bottle", "plug_above_the_plate")]

    report = dict(reset=sample(), reset_checks=checks(), views={k:list(v.shape) for k,v in case.frames.items()})
    # Compare rendered native mesh vertices, including resetXformStack, to each real rigid body's location.
    cache = UsdGeom.XformCache()
    visual_bounds = {}
    for uid,suffix in ((BOTTLE,"Main/Bottle"), (PLUG,"Cap/Cap")):
        path = str(scene.object_list[uid].prim_path) + "/Appearance/Links/Body/Visual/" + suffix
        mesh = UsdGeom.Mesh.Get(scene.world.stage,path)
        matrix = cache.GetLocalToWorldTransform(mesh.GetPrim())
        xyz=np.array([matrix.Transform(Gf.Vec3d(*v)) for v in mesh.GetPointsAttr().Get()])
        centre=np.asarray(scene.object_list[uid].get_world_pose()[0])
        low,high=xyz.min(axis=0)-centre,xyz.max(axis=0)-centre
        visual_bounds[uid]=[low.tolist(),high.tolist()]
        if (abs(low[2])>.002 or abs(high[2]-(MOUTH_Z if uid==BOTTLE else .024))>.002
                or np.max(abs((low+high)[:2]/2))>.002):
            raise ValueError(f"Rendered {uid} geometry is displaced from the simulated rigid body")
    report["visual_bounds_relative_to_bodies_m"]=visual_bounds
    def save():
        (folder / "fixture-qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    def force(uid, z):
        handle = handles[uid]
        dc.wake_up_rigid_body(handle)
        p = dc.get_rigid_body_pose(handle).p
        dc.apply_body_force(handle, (0.,0.,z), (p.x,p.y,p.z), True)
    save()
    for _ in range(100):
        force(PLUG, .6)
        scene.world.step(render=False)
    report["gentle_pull"] = sample()
    report["gentle_checks"] = checks()
    save()
    for _ in range(20):
        force(BOTTLE, -9.)
        force(PLUG, 7.)
        scene.world.step(render=False)
        if sample()["plug_above_mouth_m"] > .045:
            break
    report["released"] = sample()
    report["release_checks"] = checks()
    save()
    tray = scene.object_list[TRAY].get_world_pose()[0]
    # Fixture qualification only: place the free stopper above the tray and let it settle under gravity.
    pose = dc_module.Transform()
    pose.p = tuple(map(float, tray + [0.,0.,.045]))
    pose.r = (0.,0.,0.,1.)
    dc.set_rigid_body_pose(handles[PLUG], pose)
    dc.set_rigid_body_linear_velocity(handles[PLUG], (0.,0.,0.))
    dc.set_rigid_body_angular_velocity(handles[PLUG], (0.,0.,0.))
    for _ in range(120):
        scene.world.step(render=False)
    report["settled_on_tray"] = sample()
    report["tray_checks"] = checks()
    report["passed"] = (report["reset_checks"] == [False, False]
                        and report["gentle_checks"] == [False, False]
                        and abs(report["gentle_pull"]["plug_above_mouth_m"]) < .002
                        and report["released"]["plug_above_mouth_m"] > .035
                        and report["release_checks"] == [True,False]
                        and report["tray_checks"] == [True,True])
    save()
    if not report["passed"]:
        raise ValueError("Fixture failed mechanical or score qualification; inspect fixture-qualification.json")
