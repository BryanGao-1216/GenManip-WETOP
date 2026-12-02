"""Isolate the mouth retargeting, the acknowledgement clock and the public tool surface."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from probe import ARMS, FINGERS, PARTITION
from pyrualean.wetop_lift2 import WetopRobot
from pyrua_programs import IsolatedArm, methods
from pyrua_relative_pour import ANGLE_TOL, HEIGHT, POS_TOL, RelativePour, between, demo
from pyrua_responses import planner_instructions, specialist_tools


def wrist(position, rotation, sliders):
    return dict(tip_midpoint_nominal=position.tolist(), quaternion_wxyz=rotation.as_quat(scalar_first=True).tolist(),
                sliders_m=sliders.tolist(), gripper_opening=float(sliders.mean()/.044))


class PosePlant:
    """Kinematic readback with independent rigid mounts. Records the physical command routing."""
    def __init__(self, offsets, spins=(18., -24.), source_arm="left"):
        self.backend = self
        self.closed = False
        self.frame = SimpleNamespace(episode="control-fixture", task="Move the two held vessels.",
                                     tick=20, joints=np.zeros(12), wrists={})
        self.finger_targets = np.array([.003, .003, .004, .004])
        self.sliders = np.array([[.016, .016], [.023, .023]])
        self.sent_joint_target = self.limit = None
        self.guarded = []
        self.q = np.zeros((2, 6))
        self.rims = SimpleNamespace(config=(self.frame.episode, "flask", "cylinder", source_arm),
                                    hands={a:SimpleNamespace(confirm_after=-1) for a in ARMS}, report={})
        self.sight = SimpleNamespace(rims=self.rims, vessels={}, rig=None)
        self.pour = RelativePour(self)
        self.robot = WetopRobot(self)
        ref = self.pour.reference_entry.copy()
        ref[:3, 3] = [.38, -.04, .25]
        # Rotate the whole setup about gravity and give each hand a separate grasp and axial twist.
        yaw = Rotation.from_euler("z", 24, degrees=True).as_matrix()
        ref[:3, :3] = yaw @ ref[:3, :3]
        src = ref @ self.pour.tape.relative[0]
        self.actual = {}
        for (role, mouth), off, spin in zip((("source", src), ("receiver", ref)), offsets, spins):
            arm = source_arm if role == "source" else next(a for a in ARMS if a != source_arm)
            i = ARMS.index(arm)
            rot = Rotation.from_euler("zyx", [spin, 12, 21], degrees=True)
            self.actual[role] = (i, np.array(off), rot.inv().apply(mouth[:3, 2]))
            self.q[i] = np.r_[mouth[:3, 3]-rot.apply(off), rot.as_rotvec()]
        self.rims.refresh = self.observe
        self.readback()

    def readback(self):
        self.frame.joints = self.q.ravel().copy()
        for i, arm in enumerate(ARMS):
            self.frame.wrists[arm] = wrist(self.q[i, :3], Rotation.from_rotvec(self.q[i, 3:]), self.sliders[i])

    def observe(self, frame):
        report = {"tick": frame.tick}
        for role, (i, off, axis) in self.actual.items():
            rot = Rotation.from_rotvec(self.q[i, 3:])
            report[role] = dict(status="measured", center_xyz=(self.q[i,:3]+rot.apply(off)).tolist(),
                                normal_xyz=rot.apply(axis).tolist(), uncertainty_m=.001)
        self.rims.report = report
        return report

    def execute_tool(self, name, args):
        assert name == "pour_relative"
        return self.pour.call(**args)

    def env_steps(self):
        return self.frame.tick

    def solved(self):
        return False

    def joint_command(self):
        cmd = np.zeros(16)
        for i, part in enumerate(PARTITION):
            cmd[part] = self.q[i]
            cmd[FINGERS[i]] = self.finger_targets[2*i:2*i+2]
        return cmd

    def inverse(self, xyz, rotation, arm, seed):
        return np.r_[xyz, rotation.as_rotvec()]

    def move_pose(self, tip, arm, gripper, rotation, mode):
        assert mode == "pour_relative" and gripper == 0
        self.q[ARMS.index(arm)] = np.r_[tip, rotation.as_rotvec()]
        self.frame.tick += 1
        self.readback()
        return dict(executed=1, reached=True)

    def guarded_advance(self, commands, mode):
        assert mode == "pour_relative"
        allowed = len(commands) if self.limit is None else min(self.limit, len(commands))
        if self.limit is not None:
            self.limit -= allowed
        for c in commands[:allowed]:
            cmd = np.asarray(c["action"])
            for i, j in enumerate(PARTITION):
                np.testing.assert_array_equal(cmd[FINGERS[i]], self.finger_targets[i*2:i*2+2])
                self.q[i] = cmd[j]
            self.guarded.append(cmd.copy())
            self.frame.tick += 1
            self.sent_joint_target = self.frame.episode, self.frame.tick, cmd
        self.readback()
        ack = dict(executed=allowed, episode_ended=False)
        if allowed != len(commands):
            ack.update(reason="swept_path_conflict", collision={"pair":"fixture"})
        return ack

    def ready(self):
        assert self.robot.pour_relative("register")["phase"] == "aligning"
        for _ in range(12):
            result = self.robot.pour_relative("align")
            if result["phase"] == "ready":
                return
        pytest.fail("Did not reach the measured starting relation")


GRIPS = [([.025, -.007, .037], [.05, .002, .078]), ([-.013, .019, .073], [.11, -.017, .01])]


@pytest.mark.parametrize("outcome,expected_tail", [("settled", 0), ("lagging", 8), ("blocked", 0)])
def test_compact_transit_uses_readback_and_respects_partial_ack(outcome, expected_tail):
    from pyrua_lift2_motion import Lift2Motion
    from probe import hold_action

    plant = PosePlant(GRIPS[0])
    motion = Lift2Motion.__new__(Lift2Motion)
    motion.backend, motion.relative_pour, motion.compact_transit = plant, plant.pour, True
    motion.finger_targets = plant.finger_targets.copy()
    target = plant.joint_command()
    target[PARTITION[0].start] += .08
    packet = [hold_action(target)] * 13
    motion.joint_packet = lambda goal: packet
    lengths = []
    def submit(part, mode):
        assert mode == "move_to"
        lengths.append(len(part))
        if outcome == "settled":
            plant.q[0] = target[PARTITION[0]]
            plant.readback()
        ack = dict(executed=len(part), measured=plant.frame.wrists, episode_ended=False)
        if outcome == "blocked":
            ack.update(executed=2, collision={"pair": "fixture"})
        return ack
    plant.guarded_advance = submit
    result = motion.send(target, "move_to")
    assert lengths == ([5, expected_tail] if expected_tail else [5])
    assert result["executed"] == (2 if outcome == "blocked" else sum(lengths))
    assert motion._transit_tail(target, "set_gripper") == 0
    plant.pour.phase = "pouring"
    assert motion._transit_tail(target, "move_to") == 0


@pytest.mark.parametrize("source_arm", ["left", "right"])
def test_two_different_grasps_follow_the_same_measured_openings(source_arm):
    runs = []
    for offsets in GRIPS:
        plant = PosePlant(offsets, source_arm=source_arm)
        plant.ready()
        # Drop RGB after both registrations. The observer still knows the actual fixture geometry.
        observe = plant.observe
        plant.rims.refresh = lambda frame: {"tick":frame.tick}
        errors = []
        while plant.pour.phase != "complete":
            previous = plant.frame.tick
            result = plant.robot.pour_relative("advance", steps=60)
            assert plant.frame.tick-previous == result["executed"] <= 60
            observed = observe(plant.frame)
            dst = observed["receiver"]
            origin = demo.mouth_frame(dst["center_xyz"], dst["normal_xyz"], plant.pour.entry[:3,0])
            target = origin @ plant.pour.tape.relative_at(result["reference_s"])
            measured = observed["source"]
            errors.append((np.linalg.norm(target[:3,3]-measured["center_xyz"]),
                           between(target[:3,2], measured["normal_xyz"]).magnitude()))
            assert len(errors) < 80
        assert np.max(errors,axis=0)[0] < POS_TOL and np.max(errors,axis=0)[1] < ANGLE_TOL
        assert plant.robot.pour_relative("advance")["executed"] == 0
        runs.append(plant.guarded)
    assert not np.allclose(runs[0][0], runs[1][0])


@pytest.mark.parametrize("source_arm", ARMS)
def test_demo_entry_relocates_both_grasps_before_playback(source_arm):
    plant = PosePlant(GRIPS[1], source_arm=source_arm)
    plant.ready()
    original = plant.pour._receiver()
    entry = plant.pour.reference_entry
    turn = Rotation.from_matrix(entry[:3, :3] @ original[:3, :3].T)
    initial_wrists = [Rotation.from_rotvec(arm[3:]) for arm in plant.q]
    initial_fingers = plant.finger_targets.copy()
    moved = plant.robot.pour_relative("align_demo")
    assert moved["phase"] == "relocating" and moved["relocating_role"] == "source"
    assert plant.robot.pour_relative("advance")["executed"] == 0
    with pytest.raises(ValueError, match="Stale motion tick"):
        plant.robot.pour_relative("align_demo", tick=plant.frame.tick-1)
    for _ in range(60):
        result = plant.robot.pour_relative("align_demo")
        if result["phase"] == "ready":
            break
    assert result["entry_workspace"] == "demonstration" and result["reference_s"] == 0.
    measured = plant.observe(plant.frame)
    for role, target in (("receiver", entry), ("source", entry @ plant.pour.tape.relative[0])):
        assert np.linalg.norm(measured[role]["center_xyz"]-target[:3, 3]) <= POS_TOL
        assert between(measured[role]["normal_xyz"], target[:3, 2]).magnitude() <= ANGLE_TOL
        i = plant.actual[role][0]
        actual_wrist = Rotation.from_rotvec(plant.q[i, 3:])
        assert ((turn * initial_wrists[i]).inv() * actual_wrist).magnitude() <= ANGLE_TOL
    np.testing.assert_array_equal(plant.finger_targets, initial_fingers)
    assert plant.robot.pour_relative("align_demo")["executed"] == 0
    assert plant.robot.pour_relative("advance", steps=3)["executed"] == 3
    assert plant.robot.pour_relative("align_demo")["reason"] == "entry_can_only_change_before_playback"


@pytest.mark.parametrize("blocked_arm", ARMS)
def test_unreachable_demo_path_preserves_the_aligned_entry_without_motion(monkeypatch, blocked_arm):
    plant = PosePlant(GRIPS[1])
    plant.ready()
    original_entry = plant.pour.entry.copy()
    original_pose = plant.q.copy()
    original_tick = plant.frame.tick
    inverse = plant.inverse
    checked = []

    def interrupted_path(tip, wrist, arm, seed):
        if arm == blocked_arm:
            checked.append(tip)
            if len(checked) == 2:
                return None
        return inverse(tip, wrist, arm, seed)

    monkeypatch.setattr(plant, "inverse", interrupted_path)
    result = plant.robot.pour_relative("align_demo")
    assert result["reason"] == "demo_relocation_unreachable" and result["blocked_arm"] == blocked_arm
    assert result["phase"] == "ready" and result["entry_workspace"] == "current"
    assert result["tick"] == original_tick and result["executed"] == 0
    np.testing.assert_array_equal(plant.q, original_pose)
    np.testing.assert_array_equal(plant.pour.entry, original_entry)
    assert set(result["grips"]) == {"source", "receiver"}
    assert plant.robot.pour_relative("advance", steps=3)["executed"] == 3


def test_fast_alignment_checks_the_entire_stroke_once_per_grasp(monkeypatch):
    plant = PosePlant(GRIPS[0])
    assert plant.robot.pour_relative("register")["phase"] == "aligning"
    tick = plant.frame.tick
    check = plant.pour._preview_stroke
    attempts = []

    def reachable_on_second_heading(entry):
        assert plant.frame.tick == tick
        attempts.append(entry.copy())
        if len(attempts) == 1:
            return {"reachable": False, "segment": "stroke", "reference_s": 18.}
        return check(entry)

    monkeypatch.setattr(plant.pour, "_preview_stroke", reachable_on_second_heading)
    with pytest.raises(ValueError, match="Stale motion tick"):
        plant.robot.pour_relative("align_fast", tick=tick-1)
    for _ in range(40):
        result = plant.robot.pour_relative("align_fast")
        if result["phase"] == "ready":
            break
    assert result["phase"] == "ready" and result["entry_yaw_offset_deg"] == -30
    assert len(attempts) == 2
    np.testing.assert_allclose(attempts[0][:3, 3], attempts[1][:3, 3])
    assert plant.robot.pour_relative("align_fast")["executed"] == 0
    assert plant.robot.pour_relative("advance", steps=3)["executed"] == 3
    assert plant.robot.pour_relative("align_fast")["reason"] == "entry_can_only_change_before_playback"
    plant.robot.pour_relative("reset")
    assert plant.pour.entry_preview is None


def test_fast_alignment_rejects_all_unreachable_entries_without_disturbing_current_grasp(monkeypatch):
    plant = PosePlant(GRIPS[0])
    plant.ready()
    tick = plant.frame.tick
    entry = plant.pour.entry.copy()
    monkeypatch.setattr(plant, "inverse", lambda *args: None)
    result = plant.robot.pour_relative("align_fast")
    assert result["reason"] == "no_reachable_current_workspace_stroke"
    assert set(r["segment"] for r in result["checked_entries"]) == {"receiver_entry"}
    assert result["tick"] == tick and result["executed"] == 0 and result["phase"] == "ready"
    assert set(result["grips"]) == {"source", "receiver"}
    np.testing.assert_array_equal(plant.pour.entry, entry)


def test_outboard_receiver_is_carried_then_registered_in_fresh_rgb(monkeypatch):
    plant = PosePlant(GRIPS[0])
    plant.q[1, 1] -= .18
    plant.readback()
    left = plant.q[0].copy()
    fingers = plant.finger_targets.copy()
    plant.robot.pour_relative("register")
    # A denied first move must never count toward the measured travel.
    with monkeypatch.context() as patch:
        patch.setattr(plant, "move_pose", lambda *args: dict(executed=0, reason="swept_path_conflict"))
        stopped = plant.robot.pour_relative("align_fast")
    assert stopped["phase"] == "centering" and stopped["executed"] == 0
    assert "workspace_preflight" not in stopped
    for _ in range(20):
        initial = plant.q[1].copy()
        result = plant.robot.pour_relative("align_fast")
        assert 0 < plant.q[1,1] - initial[1] <= .018001
        np.testing.assert_allclose(plant.q[1,[0,2,3,4,5]], initial[[0,2,3,4,5]])
        np.testing.assert_array_equal(plant.q[0], left)
        if result["phase"] == "registration":
            break
    assert result["phase"] == "registration" and set(result["grips"]) == {"source"}
    assert result["registration_needed"]["receiver"] == "remeasure_centered_receiver_in_current_rgb"
    assert not plant.guarded and np.array_equal(plant.finger_targets, fingers)
    hand = plant.rims.hands["right"]
    prior = plant.observe(plant.frame)["receiver"]
    hand.anchor = SimpleNamespace(seen=plant.frame.tick-4, predict=lambda *args:prior)
    with monkeypatch.context() as patch:
        patch.setattr(plant.rims, "refresh", lambda frame: {
            "tick":frame.tick, "receiver":{"status":"wrist_predicted"}})
        assert "receiver" in plant.robot.pour_relative("register")["registration_needed"]
        assert plant.robot.pour_relative("advance")["executed"] == 0
        plant.robot.pour_relative("reset")
        assert "receiver" in plant.robot.pour_relative("register")["registration_needed"]
    assert plant.robot.pour_relative("register")["grips"]["receiver"]["tick"] == plant.frame.tick
    for _ in range(40):
        ready = plant.robot.pour_relative("align_fast")
        if ready["phase"] == "ready":
            break
    assert ready["phase"] == "ready"
    assert ready["workspace_preflight"]["checked_reference_poses"] == len(plant.pour.tape.seconds)
    assert ready["workspace_preflight"]["wrist_reserve_deg"] == 5
    assert plant.robot.pour_relative("advance", steps=1)["executed"] == 1


def test_no_wrist_correction_room_blocks_alignment_and_playback(monkeypatch):
    plant = PosePlant(GRIPS[0])
    plant.robot.pour_relative("register")
    before = plant.q.copy()
    original = plant.inverse
    # The current trajectory is reachable. Reject its very first lateral reserve probe.
    entry = plant.pour._entry_anchor()
    source = entry @ plant.pour.tape.relative[0]
    grip = plant.pour.grips["source"]
    _, normal = grip.opening(plant.frame)
    wrist0 = between(normal, source[:3,2]) * Rotation.from_rotvec(plant.q[0,3:])
    probe = source[:3,3] - wrist0.apply(grip.offset) - [.03,0,0]
    monkeypatch.setattr(plant, "inverse", lambda p,r,a,q: None if a=="left" and np.linalg.norm(p-probe)<1e-5
                       else original(p,r,a,q))
    result = plant.robot.pour_relative("align")
    assert result["workspace_preflight"]["segment"] == "wrist_correction"
    assert result["workspace_preflight"]["translation_mm"] == -30
    assert result["executed"] == 0 and plant.robot.pour_relative("advance")["executed"] == 0
    np.testing.assert_array_equal(plant.q, before)


def test_independent_registration_slip_and_episode_change_do_not_run_stale_commands():
    plant = PosePlant(GRIPS[0])
    plant.sliders[1] = 0
    plant.readback()
    first = plant.robot.pour_relative("register")
    assert set(first["grips"]) == {"source"} and first["executed"] == 0
    assert plant.robot.pour_relative("advance")["executed"] == 0
    plant.sliders[1] = .021
    plant.readback()
    plant.ready()
    plant.sliders[0] += .004
    plant.readback()
    stopped = plant.robot.pour_relative("advance")
    assert stopped["registration_needed"] == {"source": "grasp_changed"} and not plant.guarded
    assert set(stopped["grips"]) == {"receiver"}
    plant.ready()
    plant.rims.hands["right"].confirm_after = plant.frame.tick
    assert plant.robot.pour_relative("advance")["registration_needed"] == {"receiver":"grasp_changed"}
    plant.frame.episode = "another episode"
    assert not plant.robot.pour_relative("status")["grips"]


def test_hold_retains_the_acknowledged_pose_clock_and_partial_step_count():
    plant = PosePlant(GRIPS[0])
    plant.ready()
    assert plant.robot.pour_relative("hold")["reason"] == "no_current_acknowledged_joint_target"
    advance = plant.robot.pour_relative("advance", steps=12)
    cmd = plant.guarded[-1].copy()
    with pytest.raises(ValueError, match="Stale motion tick"):
        plant.robot.pour_relative("hold", steps=120, tick=plant.frame.tick-1)
    for _ in range(2):
        receipt = plant.robot.pour_relative("hold", steps=120, tick=plant.frame.tick)
        assert receipt["executed"] == 120 and receipt["reference_s"] == advance["reference_s"]
        assert receipt["phase"] == "pouring"
    np.testing.assert_array_equal(plant.guarded[-240:], np.repeat(cmd[None,:], 240, axis=0))
    plant.limit = 2
    partial = plant.robot.pour_relative("hold", steps=5)
    assert partial["executed"] == 2 and partial["reason"] == "swept_path_conflict"
    assert partial["reference_s"] == advance["reference_s"]
    plant.limit = None
    resumed = plant.robot.pour_relative("advance", steps=3)
    assert resumed["reference_s"] == pytest.approx(advance["reference_s"] + 3*8/120)


def test_original_direction_collision_ack_and_early_return_from_measured_pose():
    plant = PosePlant(GRIPS[0])
    plant.q[0, :3] += [.014, -.013, .006]
    plant.readback()
    plant.ready()
    plant.limit = 2
    result = plant.robot.pour_relative("advance", steps=30, speed=1.)
    assert result["reason"] == "swept_path_conflict" and result["executed"] == 2
    assert result["reference_s"] == pytest.approx(2/120)
    assert plant.robot.pour_relative("status")["last_stop"]["pair"] == "fixture"
    with pytest.raises(ValueError, match="Stale motion tick"):
        plant.robot.pour_relative("advance", tick=plant.frame.tick-2)
    assert plant.robot.pour_relative("advance")["reference_s"] == result["reference_s"]
    plant.limit = None
    for _ in range(5):
        plant.robot.pour_relative("advance", steps=120)
    plant.limit = 0
    before = plant.q.copy()
    plant.robot.pour_relative("recover")
    np.testing.assert_array_equal(plant.q, before)
    start = plant.pour._receiver() @ plant.pour._relative(plant.pour.time)
    measured = plant.observe(plant.frame)["source"]
    np.testing.assert_allclose(start[:3,3], measured["center_xyz"], atol=1e-10)
    np.testing.assert_allclose(start[:3,2], measured["normal_xyz"], atol=1e-10)
    plant.limit = None
    for _ in range(40):
        result = plant.robot.pour_relative("recover", steps=60)
        if result["phase"] == "recovered":
            break
    assert result["phase"] == "recovered"
    assert plant.robot.pour_relative("recover")["executed"] == 0


def test_discovery_is_optional_and_checks_fresh_camera_pixels():
    for profile in ("hybrid-direct", "hybrid-direct-no-vla", "geometry", "hybrid"):
        assert any("robo.pour_relative(" in ref for ref in specialist_tools(methods(profile), "vessel_transfer")["methods"])
        assert "pour_relative" not in planner_instructions(profile)
    assert "pour_relative" not in methods("locate-only") and "pour_relative" not in methods("pi05")
    plant = PosePlant(GRIPS[0])
    with pytest.raises(ValueError, match="exact tick"):
        plant.robot.pour_relative("register", landmarks={"source":{}}, tick=plant.frame.tick-1)
    with pytest.raises(ValueError, match="mouth and base"):
        plant.robot.pour_relative("register", landmarks={"source":{"center_xyz":[0,0,0]}}, tick=plant.frame.tick)
    assert not plant.guarded


def test_register_visible_parts_and_stereo_base_with_only_one_visible_mouth():
    from test_pyrua_rims import scene

    plant = PosePlant(GRIPS[1])
    plant.q[:, :3] += [-.36, .04, .05]
    plant.readback()
    plant.frame.images = {n: np.zeros((360,480,3), np.uint8) for n in ("top","overlook","left","right")}
    plant.sight.rig = scene()
    plant.sight.accepts_hint = lambda *args: True
    views = plant.sight.rig.views(plant.frame)
    truth = plant.observe(plant.frame)
    plant.rims.refresh = lambda frame: {"tick": frame.tick}
    marks = {}
    for role in ("source", "receiver"):
        pos = np.array(truth[role]["center_xyz"])
        axis = np.array(truth[role]["normal_xyz"])
        marks[role] = {}
        for name, xyz in (("mouth", pos), ("base", pos-axis*HEIGHT[role])):
            points = {}
            for camera, view in views.items():
                r, c, z = view.project(xyz)
                if z > .015 and 0 <= r < 359 and 0 <= c < 479:
                    points[camera] = [round(r), round(c)]
            if role == "receiver" and name == "mouth":
                cam = max(points, key=lambda k: abs(axis @ demo.unit(views[k].rays(*points[k]))))
                points = {cam: points[cam]}
            marks[role][name] = points
    result = plant.robot.pour_relative("register", tick=plant.frame.tick, landmarks=marks)
    assert result["phase"] == "aligning", result
    assert result["grips"]["receiver"]["evidence"] == "stereo_base_cad_height_and_mouth_bearing"
    for role in marks:
        pos, axis = plant.pour.grips[role].opening(plant.frame)
        assert np.linalg.norm(pos-truth[role]["center_xyz"]) < .005
        assert between(axis, truth[role]["normal_xyz"]).magnitude() < np.deg2rad(2)
    plant.robot.pour_relative("reset")
    neck = {"mouth": marks["source"]["mouth"], "neck": {}}
    pos = np.asarray(truth["source"]["center_xyz"])
    axis = np.asarray(truth["source"]["normal_xyz"])
    for i, camera in enumerate(neck["mouth"]):
        row, col, _ = views[camera].project(pos - (.065 + i*.014) * axis)
        neck["neck"][camera] = [round(row), round(col)]
    result = plant.robot.pour_relative("register", tick=plant.frame.tick, landmarks={"source":neck})
    assert result["grips"]["source"]["evidence"] == "stereo_mouth_and_neck_directions", result
    assert between(plant.pour.grips["source"].opening(plant.frame)[1], axis).magnitude() < np.deg2rad(4)
    plant.robot.pour_relative("reset")
    cam, point = next(iter(neck["neck"].items()))
    neck["neck"] = {cam:point}
    single = plant.robot.pour_relative("register", tick=plant.frame.tick, landmarks={"source":neck})
    assert single["registration_needed"]["source"] == "neck_directions_need_two_independent_views"
    plant.robot.pour_relative("reset")
    one = next(iter(marks["receiver"]["base"].items()))
    marks["receiver"]["base"] = dict([one])
    result = plant.robot.pour_relative("register", tick=plant.frame.tick, landmarks=marks)
    assert result["registration_needed"] == {"receiver":"base_need_another_view"} and result["executed"] == 0


def test_visually_observed_slip_halts_with_unchanged_finger_opening():
    plant = PosePlant(GRIPS[0])
    plant.ready()
    plant.actual["source"][1][2] += .018
    r = plant.robot.pour_relative("advance")
    assert r["registration_needed"] == {"source":"visible_opening_disagrees_with_grasp"}
    assert r["phase"] == "registration" and not plant.guarded


def test_intermediate_policy_reopening_expires_only_that_grasp():
    plant = PosePlant(GRIPS[0])
    plant.ready()
    batch = np.tile(plant.joint_command(), (4,1))
    batch[1,FINGERS[1]] = .044
    assert plant.pour.observe_grippers(24, plant.frame.wrists, batch)[0]["arm"] == "right"
    plant.frame.tick = 24
    read = plant.robot.pour_relative("advance")
    assert read["registration_needed"] == {"receiver":"grasp_changed"}
    assert set(read["grips"]) == {"source"} and read["executed"] == 0


@pytest.mark.parametrize("align", ("align", "align_fast"))
def test_model_program_can_register_align_and_advance_in_separate_cells(tmp_path, align):
    plant = PosePlant(GRIPS[0])
    arm = IsolatedArm(plant.robot, primitives="hybrid-direct", arm="cells", workspace=tmp_path,
                      program_timeout_s=8, feedback="pure", images="none")
    try:
        for op, field, expected in (("register", "phase", "aligning"), (align, "phase", "ready"),
                                    ("advance", "executed", "3"), ("hold", "executed", "3"),
                                    ("advance", "executed", "3")):
            cell = arm.execute_tool("python", {"code":f"robo.pour_relative('{op}', steps=3)['{field}']"}).result
            assert expected in str(cell.get("value")), cell
        assert plant.frame.tick == 29
    finally:
        arm.close()
