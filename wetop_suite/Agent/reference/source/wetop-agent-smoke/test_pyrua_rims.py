"""Regressions for RGB circle fitting, stream intersection, and guarded tilt actuation."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pyrua_lift2_rims import Ring, UP, project, unit
from pyrua_lift2_sight import CameraRig, Lift2Sight
from pyrua_lift2_pour import TiltServo, geometry, measure_stream
from scipy.spatial.transform import Rotation
from pyrua_programs import IsolatedArm, methods
from pyrua_wetop import Lift2Backend
from pyrua_responses import image_items, planner_instructions, specialist_tools
from pyrualean.robots import get_adapter


NAMES = ("overlook", "top", "left", "right")


def scene():
    cameras = {}
    for name, pos in zip(
        NAMES, [(0.5, -0.55, 0.80), (-0.45, -0.35, 0.46), (0.45, 0.45, 0.51), (-0.30, 0.50, 0.82)]
    ):
        pos = np.array(pos)
        forward = unit(np.array([0.0, 0.0, 0.27]) - pos)
        right = unit(np.cross(forward, UP))
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        transform[:3, 3] = pos
        cameras[name] = {
            "parent": "shoulder_midpoint",
            "parent_from_optical": transform.tolist(),
            "K": [[500, 0, 240], [0, 500, 180], [0, 0, 1]],
            "size_wh": [480, 360],
        }
    return CameraRig({"frame": "shoulder_midpoint", "table_z_m": 0.0, "cameras": cameras})


def drawing(rig, src, dst, tick=0, hide=()):
    hands = {}
    for arm, ring in zip(("left", "right"), (src, dst)):
        hands[arm] = {
            "tip_midpoint_nominal": ring.center - [0, 0, 0.09],
            "quaternion_wxyz": [1, 0, 0, 0],
            "gripper_opening": 0.41,
        }
    f = SimpleNamespace(
        episode="synthetic",
        tick=tick,
        wrists=hands,
        images={k: np.full((360, 480, 3), 52, np.uint8) for k in NAMES},
    )
    hints = {"source": {}, "receiver": {}}
    for name, view in rig.views(f).items():
        for role, ring in (("source", src), ("receiver", dst)):
            uv, _ = project(view, ring.points())
            if name not in hide:
                cv2.polylines(
                    f.images[name],
                    [np.rint(uv * 16).astype("int32")],
                    True,
                    (235, 235, 235),
                    1,
                    cv2.LINE_AA,
                    4,
                )
            center, _ = project(view, ring.center)
            hints[role][name] = np.rint(center[::-1] + [1.3, -1.7]).astype(int).tolist()
    return f, hints


def test_measured_ring_in_independent_view_and_occlusion():
    rig = scene()
    sight = Lift2Sight(rig, client=object())
    src = Ring(np.array([-0.064, 0.030, 0.34]), unit(np.array([0.13, -0.10, 1.0])), 0.021)
    dst = Ring(np.array([0.062, -0.018, 0.28]), unit(np.array([-0.14, 0.19, 1.0])), 0.025)
    frame, hints = drawing(rig, src, dst)
    read = sight.track_rims(frame, "source vessel", "receiving tube", hints=hints)
    assert read["ready"], read
    for role, truth in (("source", src), ("receiver", dst)):
        obj = read[role]
        assert set(obj["fit_views"]).isdisjoint(obj["check_views"]) and obj["check_views"]
        assert np.linalg.norm(obj["center_xyz"] - truth.center) < 0.005
        assert abs(obj["radius_m"] - truth.radius) < 0.004
    blank, _ = drawing(rig, src, dst, 10, hide=NAMES[1:])
    lost = sight.track_rims(blank, "source vessel", "receiving tube")
    assert not lost["ready"] and not sight.rims.rings
    assert image_items(frame, [], sight) == []
    review = image_items(blank, [], sight)
    assert [item["type"] for item in review] == ["input_text", "input_image"]
    assert image_items(blank, [], sight) == []
    with pytest.raises(ValueError):
        sight.track_rims(blank, "source vessel", "receiving tube", hints={"source": {"top": [-1, 20]}})


def test_archived_manual_hints_work_without_a_sam_service_in_the_other_views():
    rig = scene()
    tool = Lift2Sight(rig, client=object())
    src = Ring(np.array([-.064,.030,.34]), UP, .021)
    dst = Ring(np.array([.062,-.018,.28]), UP, .025)
    frame, hints = drawing(rig, src, dst)
    selected = {role: {cam: rc for cam, rc in points.items() if cam != "right"}
                for role, points in hints.items()}
    result = tool.track_rims(frame, "flask", "cylinder", hints=selected)
    assert result["ready"] and result["receiver"]["check_views"]


def test_flow_measured_on_tilted_plane_and_single_view_rejected():
    rig = scene()
    dst = Ring(np.array([0.0, 0.0, 0.26]), unit(np.array([0.35, 0.0, 1.0])), 0.025)
    src = Ring(np.array([-0.050, 0.0, 0.33]), unit(np.array([0.6, 0.0, 0.8])), 0.019)
    frame, hints = drawing(rig, src, dst)
    lip, pred, _ = geometry(src, dst, np.array([1.0, 0.0, 0.0]))
    hit = dst.center + np.array([-0.004, 0.003, 0.004 * 0.35])
    assert np.linalg.norm(pred - dst.center) > dst.radius
    views = rig.views(frame)
    for name, v in views.items():
        uv, _ = project(v, np.stack((lip, hit)))
        cv2.line(frame.images[name], *np.rint(uv).astype(int), (35, 201, 209), 3, cv2.LINE_AA)
    obs = measure_stream(frame, views, lip, pred, dst)
    assert obs["status"] == "observed", obs
    assert np.linalg.norm(obs["impact_xyz"] - hit) < 0.003
    assert obs["half_width_m"] > 0
    reading = Lift2Sight(rig, client=object()).track_rims(frame, "source", "receiver", hints=hints)
    assert reading["landing"]["status"] == "inside_usable_aperture"
    assert np.linalg.norm(reading["landing"]["observed_impact_xyz_m"] - hit) < 0.003
    for name in NAMES[1:]:
        frame.images[name][:] = 52
    assert measure_stream(frame, views, lip, pred, dst)["status"] == "unresolved"


def test_loaded_hands_predict_independently_and_regrasp_requires_new_vision():
    rig = scene()
    sight = Lift2Sight(rig, client=object())
    rings = [Ring(np.array([-0.064, 0.030, 0.34]), UP, 0.021),
             Ring(np.array([0.062, -0.018, 0.28]), UP, 0.025)]
    frame, hints = drawing(rig, *rings, tick=12)
    targets = {arm: [0.006, 0.006] for arm in ("left", "right")}
    for w in frame.wrists.values():
        w["sliders_m"] = [0.018, 0.018]
    earlier = {arm: {**w, "tip_midpoint_nominal": w["tip_midpoint_nominal"] - [0, 0, 0.01]}
               for arm, w in frame.wrists.items()}
    sight.rims.observe_grippers(frame.episode, 0, earlier, targets)
    before, first_hints = drawing(rig, *(Ring(r.center - [0,0,.01], r.normal, r.radius) for r in rings), tick=0)
    before.wrists = earlier
    first = sight.track_rims(before, "flask", "cylinder", hints=first_hints)
    assert first["ready"] and all(hand.anchor is None for hand in sight.rims.hands.values())
    sight.rims.observe_grippers(frame.episode, 12, frame.wrists, targets)
    read = sight.track_rims(frame, "flask", "cylinder", hints=hints)
    assert read["ready"] and all(read[role]["anchor_tick"] == 12 for role in ("source","receiver"))

    blank, _ = drawing(rig, *rings, tick=18, hide=NAMES)
    blank.wrists = {a: dict(w) for a, w in frame.wrists.items()}
    rot = Rotation.from_euler("x", 6, degrees=True)
    left = blank.wrists["left"]
    left["quaternion_wxyz"] = rot.as_quat(scalar_first=True)
    left["tip_midpoint_nominal"] = left["tip_midpoint_nominal"] + [0.003, 0.002, 0]
    sight.rims.observe_grippers(frame.episode, 18, blank.wrists, targets)
    pred = sight.track_rims(blank, "flask", "cylinder")
    assert pred["alignment_status"] == "wrist_prediction"
    expected = left["tip_midpoint_nominal"] + rot.apply(
        read["source"]["center_xyz"] - frame.wrists["left"]["tip_midpoint_nominal"])
    assert np.allclose(pred["source"]["center_xyz"], expected)
    assert np.allclose(pred["source"]["normal_xyz"], rot.apply(read["source"]["normal_xyz"]))
    stable = blank.wrists["right"]
    spread = {**stable, "sliders_m": [0.022, 0.018]}
    alert = sight.rims.observe_grippers(frame.episode, 20, {**blank.wrists, "right":spread}, targets)
    assert alert == [{"tick":20, "arm":"right", "event":"finger_opening_changed"}]
    sight.rims.observe_grippers(frame.episode, 25, blank.wrists, targets)
    blank.tick = 25
    lost = sight.track_rims(blank, "flask", "cylinder", hints=hints)
    assert not lost["ready"] and lost["receiver"]["grasp_state"] == "relocalize"
    assert lost["source"]["status"] == "wrist_predicted"
    sight.rims.regrasp(blank.tick, "left")
    assert all(hand.anchor is None for hand in sight.rims.hands.values())
    assert not sight.track_rims(blank, "flask", "cylinder", hints=hints)["ready"]
    frame.tick = 52
    moved = {arm: {**w, "tip_midpoint_nominal": w["tip_midpoint_nominal"] - [0,0,0.012]}
             for arm, w in frame.wrists.items()}
    sight.rims.observe_grippers(frame.episode, 30, moved, targets)
    sight.rims.observe_grippers(frame.episode, 41, moved, targets)
    before, first_hints = drawing(rig, *(Ring(r.center - [0,0,.012], r.normal, r.radius) for r in rings), tick=41)
    before.wrists = moved
    assert sight.track_rims(before, "flask", "cylinder", hints=first_hints)["ready"]
    sight.rims.observe_grippers(frame.episode, frame.tick, frame.wrists, targets)
    fresh = sight.track_rims(frame, "flask", "cylinder", hints=hints)
    assert fresh["ready"] and all(fresh[r]["anchor_tick"] == 52 for r in ("source","receiver"))


@pytest.mark.parametrize("loaded", [False, True])
def test_stationary_mouth_stays_in_world_when_wrist_moves(loaded):
    rig = scene()
    tool = Lift2Sight(rig, client=object())
    rings = [Ring(np.array([-.064,.030,.34]), UP, .021), Ring(np.array([.062,-.018,.28]), UP, .025)]
    targets = {arm: [.006 if loaded else .018] * 2 for arm in ("left", "right")}
    for tick in (0, 40):
        f, hints = drawing(rig, *rings, tick=tick)
        for w in f.wrists.values():
            w["sliders_m"] = [.018, .018]
        if tick:
            f.wrists["right"]["tip_midpoint_nominal"] += [0., .015, .045]
            f.wrists["right"]["quaternion_wxyz"] = Rotation.from_euler("x", 12, degrees=True).as_quat(scalar_first=True)
        tool.rims.observe_grippers(f.episode, tick, f.wrists, targets)
        reading = tool.track_rims(f, "flask", "cylinder", hints=hints if tick == 0 else None)
        assert reading["ready"]
        assert np.linalg.norm(reading["receiver"]["center_xyz"] - rings[1].center) < .005
    assert reading["receiver"]["search_reference"] == "last_world_measurement"
    assert tool.rims.hands["right"].loaded_motion is loaded
    assert tool.rims.hands["right"].anchor is None


@pytest.mark.parametrize("visible", [True, False])
def test_trial_lift_without_new_clicks_needs_current_rgb(visible):
    rig = scene()
    tool = Lift2Sight(rig, client=object())
    flask = Ring(np.array([-.064, .030, .34]), UP, .021)
    cylinder = Ring(np.array([.062, -.018, .28]), UP, .025)
    targets = {"left": [.018] * 2, "right": [.006] * 2}
    for tick in (0, 20):
        mouth = Ring(cylinder.center + [0, 0, .025 if tick else 0.], UP, cylinder.radius)
        f, hints = drawing(rig, flask, mouth, tick, hide=NAMES[2:] if tick and not visible else ())
        for w in f.wrists.values():
            w["sliders_m"] = [.018, .018]
        tool.rims.observe_grippers(f.episode, tick, f.wrists, targets)
        reading = tool.track_rims(f, "flask", "cylinder", hints=hints if tick == 0 else None)
        if tick == 0:
            assert reading["ready"] and tool.rims.hands["right"].anchor is None
    if visible:
        assert reading["receiver"]["search_reference"] == "trial_move_rgb" and reading["receiver"]["check_views"]
        assert reading["receiver"]["anchor_tick"] == 20
        assert np.linalg.norm(reading["receiver"]["center_xyz"] - mouth.center) < .004
    else:
        assert not reading["ready"] and tool.rims.hands["right"].anchor is None
    assert tool.rims.hands["left"].anchor is None


def servo_case(*, occlude=False, drift=None):
    src = Ring(np.array([-0.02, 0.0, 0.28]), UP.copy(), 0.02)
    dst = Ring(np.array([0.0, 0.0, 0.26]), UP.copy(), 0.025)
    f, _ = drawing(scene(), src, dst)
    base_tip = f.wrists["left"]["tip_midpoint_nominal"].copy()
    tracker = SimpleNamespace(
        config=("synthetic", "source", "receiver", "left"),
        revision=1,
        rings={"source": src, "receiver": dst},
    )
    backend = SimpleNamespace(frame=f, tick=0, closed=False, sight=SimpleNamespace(rims=tracker))

    def refresh(frame):
        if occlude and backend.tick == 12:
            return {"ready": False, "status": "reobserve", "tick": backend.tick}
        current = tracker.rings["source"]
        lip, hit, clearance = geometry(current, dst, np.array([1.0, 0.0, 0.0]))
        stream = (
            {
                "status": "observed",
                "impact_xyz": drift,
                "offset_m": float(np.linalg.norm(drift - dst.center)),
                "half_width_m": 0.003,
                "uncertainty_m": 0.001,
            }
            if drift is not None
            else {"status": "not_seen"}
        )
        return {
            "ready": True,
            "status": "measured",
            "tick": backend.tick,
            "source_arm": "left",
            "alignment_status": "measured",
            "source": {"uncertainty_m": 0.002},
            "receiver": {"usable_radius_m": 0.022, "uncertainty_m": 0.002},
            "stream": stream,
            "gravity_offset_m": np.linalg.norm(hit - dst.center),
            "rim_clearance_m": clearance,
        }

    tracker.refresh = refresh
    calls = []

    def move(target, arm, gripper, rot, mode):
        assert arm == "left" and gripper == 0
        calls.append((target.copy(), rot, mode))
        backend.tick += 12
        f.tick = backend.tick
        f.wrists["left"].update(
            tip_midpoint_nominal=target, quaternion_wxyz=rot.as_quat(scalar_first=True)
        )
        tracker.rings["source"] = Ring(
            target + rot.apply(src.center - base_tip), rot.apply(src.normal), src.radius
        )
        return {"reached": True, "tick": backend.tick}

    return TiltServo(SimpleNamespace(backend=backend, move_pose=move)), calls, base_tip


def test_tilt_compensates_about_outlet_and_reobserves():
    servo, calls, tip = servo_case()
    result = servo.step(4, [1, 0], 0.02)
    assert result["status"] == "tilt" and result["after"]["tick"] == 12
    assert np.linalg.norm(calls[0][0] - tip) > 0.003
    assert result["after"]["gravity_offset_m"] < 0.001


def test_occluded_anchored_pair_translates_at_most_three_mm_without_rotating():
    servo, calls, tip = servo_case()
    tracker = servo.backend.sight.rims
    visual = tracker.refresh
    def predicted(frame):
        result = visual(frame)
        for role in ("source","receiver"):
            result[role]["anchor_tick"] = 0
        return {**result, "status":"wrist_prediction", "alignment_status":"wrist_prediction"}
    tracker.refresh = predicted
    result = servo.step(5, [-1,0], 0.02)
    assert result["status"] == "wrist_align" and result["delta_deg"] == 0
    target, rot, name = calls[0]
    assert name == "wrist_align" and 0 < np.linalg.norm(target-tip) <= 0.00300001
    assert rot.magnitude() == 0


def test_occlusion_reverses_only_current_acknowledged_tilt():
    servo, calls, tip = servo_case(occlude=True)
    r = servo.step(4, [1, 0], 0.02)
    assert r["status"] == "backed_off" and r["executed"] == 24
    assert [x[2] for x in calls] == ["tilt_step", "tilt_backoff"]
    assert np.allclose(calls[-1][0], tip)
    servo.backend.sight.rims.refresh = lambda _: {"ready": False, "status": "reobserve"}
    assert servo.step(4, [1, 0])["executed"] == 0
    with pytest.raises(ValueError):
        servo.step(25)


@pytest.mark.parametrize("new_episode", [False, True])
def test_other_actions_or_worker_reset_invalidate_rollback(new_episode):
    servo, calls, _ = servo_case()
    assert servo.step(3, [1, 0], 0.02)["status"] == "tilt"
    if new_episode:
        servo.backend.frame.episode = "reset-worker"
    else:
        servo.backend.tick += 1
        servo.backend.frame.tick = servo.backend.tick
    servo.backend.sight.rims.refresh = lambda _: {"ready": False, "status": "reobserve"}
    assert servo.step(3, [1, 0])["executed"] == 0
    assert len(calls) == 1


def test_edge_flow_adjusts_trajectory_and_program_api():
    servo, calls, _ = servo_case(drift=np.array([0.021, 0.0, 0.26]))
    result = servo.step(4, [1, 0], 0.02)
    assert result["delta_deg"] <= 0 and calls[0][0][0] < -0.02
    cls = get_adapter("wetop_lift2").robot_cls
    assert "tilt_step" in cls.STATEFUL_TOOLS and "track_rims" not in cls.STATEFUL_TOOLS
    for mode in ("hybrid", "geometry"):
        assert {"track_rims", "tilt_step"} <= set(methods(mode))
        assert "robo.tilt_step(" not in planner_instructions(mode)
        assert any("robo.tilt_step(" in method for method in specialist_tools(methods(mode), "vessel_transfer")["methods"])
    assert "tilt_step" not in methods("pi05")


def test_generated_program_can_measure_and_hold_on_uncalibrated_worker(tmp_path):
    from pyrua_wetop import Frame

    frame = Frame(
        "unprofiled",
        0,
        "Inspect two vessels",
        np.zeros(12),
        np.zeros(4),
        {},
        {name: np.zeros((12, 16, 3), np.uint8) for name in NAMES},
    )
    backend = Lift2Backend(frame, None, client=object())
    backend.sight = Lift2Sight(None, client=object())
    servo = TiltServo(SimpleNamespace(backend=backend))
    backend.motion = SimpleNamespace(tilt_step=servo.step)
    arm = IsolatedArm(
        get_adapter("wetop_lift2").robot_cls(backend),
        primitives="geometry",
        arm="program",
        workspace=tmp_path,
        images="none",
        feedback="pure",
        program_timeout_s=10,
    )
    try:
        feedback = arm.execute_tool(
            "run_program",
            {
                "code": "def run(robo):\n"
                "    rims = robo.track_rims('flask', 'cylinder')\n"
                "    move = robo.tilt_step(2)\n"
                "    return (rims['status'], move['status'], move['executed'])"
            },
        ).result
        assert feedback.get("value") == "('uncalibrated', 'held', 0)", feedback
    finally:
        arm.close()
