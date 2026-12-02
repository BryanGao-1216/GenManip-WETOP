"""Policy-facing WET-OP adapter. Importing its API needs no simulator or policy weights."""
from ._robot import RobotBase
from .robots import RobotAdapter


class WetopRobot(RobotBase):
    """A dual-arm Lift2/R5a. Motion and perception results are dictionaries, indexed by key."""

    NAME = "wetop_lift2"
    CAMERAS = ("overlook", "top", "left", "right")
    IMAGE_ARTIFACTS = {(view, "high"): view for view in CAMERAS}
    ABSENT_MEMBERS = frozenset({"world_map", "done"})
    VLA_PRIMITIVES = ("propose_pi05", "execute_prefix")
    _optional_tool_groups = {
        "grasp": ("approach_grasp",),
        "active_vision": ("reobserve_part", "align_two_view", "track_held_part"),
        "vessel_transfer": ("track_vessel", "track_rims", "align_openings", "tilt_step", "place_stable", "pour_relative"),
    }
    ON_MOTION_IMAGES = CAMERAS
    STATEFUL_TOOLS = frozenset({"move_to", "set_gripper", "home", "execute_prefix", "tilt_step",
                                "align_openings", "place_stable", "pour_relative", "approach_grasp", "reobserve_part", "align_two_view"})
    RESULT_TYPES = ()
    OPEN, CLOSE, KEEP = -1, 1, 0
    LEFT, RIGHT = "left", "right"

    @property
    def task(self):
        """Instruction supplied by the active worker."""
        return self._backend.frame.task

    @property
    def done(self):
        raise AttributeError("The WET-OP worker scores the episode at its end")

    def state(self, step=-1):
        """Return tick, joints_rad (12 values) and wrists[arm] with position, quaternion_wxyz, tip_midpoint_nominal, sliders_m and gripper_opening (0..1)."""
        return super().state(step)

    def _state_from_envelope(self, envelope):
        return envelope

    def _summary_dict(self):
        return self.state()

    def locate(self, text_prompt, camera="overlook", min_score=.2, point_rc=None):
        """Return found, by_camera, center_xyz and top_z. Metric coordinates can be None without calibration or cross-view agreement."""
        return self._readonly("locate", dict(text_prompt=text_prompt, camera=camera,
                              min_score=min_score, point_rc=point_rc))

    def segment(self, text_prompt=None, camera="overlook", min_score=.2, point_rc=None):
        """Ask local SAM3 for a text or native row-column point segmentation."""
        return self._readonly("segment", dict(text_prompt=text_prompt, camera=camera,
                              min_score=min_score, point_rc=point_rc))

    def back_project(self, row, col, camera="overlook", plane_z=None):
        """Estimate the visible point from silhouettes or intersect a specified horizontal plane."""
        return self._readonly("back_project", dict(row=row, col=col, camera=camera, plane_z=plane_z))

    def camera_meta(self, camera="overlook"):
        """Return shape=[height,width,3], calibrated, camera and tick. Calibrated views add intrinsic_matrix and common_from_optical."""
        return self._readonly("camera_meta", {"camera":camera})

    def track_rims(self, source, receiver, source_arm="left", hints=None):
        """Measure both held openings from calibrated RGB. Optional hints={role:{camera:[row,col]}}. Read per-view support, center, normal, radius, uncertainty and observed stream."""
        return self._readonly("track_rims", dict(source=source, receiver=receiver, source_arm=source_arm, hints=hints))

    def track_vessel(self, description, arm="right", hints=None):
        """Track mouth and base of the same vessel with multi-view ViSP moving edges. hints={'mouth':{camera:[row,col]},'base':{camera:[row,col]}}. Read status, mouth, base, axis_xyz, tilt_deg and base_gap_m."""
        return self._readonly("track_vessel", dict(description=description, arm=arm, hints=hints))

    def pour_relative(self, operation="status", steps=60, speed=8., source_arm=None, landmarks=None, tick=None):
        """Use the demonstrated flask-mouth path in the current receiver-mouth frame. Choose register, align, align_fast, align_demo, advance, hold, recover, status or reset. align_fast checks the local approach and the full reference stroke against both arms’ reach before moving. Hold freezes the reference clock for up to 120 physical steps per call."""
        args = dict(operation=operation, steps=steps, speed=speed, source_arm=source_arm,
                    landmarks=landmarks, tick=tick)
        if operation in ("status", "register", "reset"):
            return self._readonly("pour_relative", args)
        return self._stateful("pour_relative", args, dict)

    def approach_grasp(self, description, xyz, arm="right", pitch=None, yaw=None, roll=None, template=None):
        """Approach a visible object or part with open fingers. xyz is the desired pad midpoint. Uses RGB, optional CAD template ID and swept finger clearance; read reached and reason before set_gripper."""
        return self._stateful("approach_grasp", dict(description=description, xyz=xyz, arm=arm, pitch=pitch,
                              yaw=yaw, roll=roll, template=template), dict)

    def track_held_part(self, part, arm, camera="overlook", points=None):
        """Observe a named rigidly held feature from current or earlier RGB and wrist poses. Optionally supply current native {camera: [row,column]} points. Read center_xyz, uncertainty_m and left_to_right. Advances zero steps."""
        return self._readonly("track_held_part", dict(part=part, arm=arm, camera=camera, points=points))

    def reobserve_part(self, part, tick, xyz=None, camera="overlook", point_rc=None, height_m=None, arm=None, execute=True):
        """Aim a free wrist camera at a rough shoulder-frame xyz or native pixel plus height above the table in metres. Use the image tick, then inspect fresh RGB and select new pixels."""
        return self._stateful("reobserve_part", dict(part=part, tick=tick, xyz=xyz, camera=camera,
                              point_rc=point_rc, height_m=height_m, arm=arm, execute=execute), dict)

    def align_two_view(self, source, receiver, hints, tick, source_arm="left", execute=False):
        """Estimate part centers with current hints={role:{camera:[row,col]}}. Use source='gripper' for pregrasp. With held vessels, execute=True makes at most one 3 mm step towards a usable landing and stops at a coarse standoff without rim evidence."""
        return self._stateful("align_two_view", dict(source=source, receiver=receiver, hints=hints,
                              tick=tick, source_arm=source_arm, execute=execute), dict)

    def align_openings(self, max_steps=12, toward_xy=None):
        """After track_rims on two verified grasps, stop when the low-lip landing lies inside the usable aperture and both fingers have room to turn. Otherwise adjust in <=3 mm steps. Read status and reason."""
        return self._stateful("align_openings", dict(max_steps=max_steps, toward_xy=toward_xy), dict)

    def place_stable(self, arm, opening=1., max_steps=18):
        """Near the table, level and lower the tracked vessel, verify a stationary supported base and gradually open with fresh camera checks. Read status, reason and opening_stages."""
        return self._stateful("place_stable", dict(arm=arm, opening=opening, max_steps=max_steps), dict)

    def tilt_step(self, delta_deg=3., toward_xy=None, clearance_m=None):
        """After track_rims, align or tilt once (-5..5 degrees; 0 aligns). Read status, executed and after. toward_xy is a horizontal direction in the shoulder frame."""
        return self._stateful("tilt_step", dict(delta_deg=delta_deg, toward_xy=toward_xy, clearance_m=clearance_m), dict)

    def move_to(self, xyz, arm="right", gripper=0, pitch=None, yaw=None, roll=None, path="auto"):
        """Move one finger-pad midpoint via IK. Auto can lift before crossing another held object and report at_clearance_height for inspection. Use path='line' for a straight move. Read reached, tick, measured and reason."""
        return self._stateful("move_to", dict(xyz=xyz, arm=arm, gripper=gripper, pitch=pitch,
                              yaw=yaw, roll=roll, path=path), dict)

    def set_opening(self, arm, fraction):
        """Set one hand to a fraction of full travel (0 closed, 1 open). Read result["measured"]["gripper_opening"] for the measured fraction."""
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 <= fraction <= 1:
            raise ValueError("The opening fraction must be a finite number between 0 and 1")
        if fraction == 0:
            return self.set_gripper(arm, self.CLOSE)
        return self.set_gripper(arm, self.OPEN, opening=fraction)

    def set_gripper(self, arm, gripper, opening=None):
        """Set one hand with OPEN=-1 or CLOSE=1. Optional opening is a fraction. Read result["measured"]["gripper_opening"] when measured is available."""
        return self._stateful("set_gripper", dict(arm=arm, gripper=gripper, opening=opening), dict)

    def home(self, arm="both"):
        """Move the selected joints to the observed episode reset angles, keeping the grip."""
        return self._stateful("home", {"arm":arm}, dict)

    def propose_pi05(self, instruction):
        """Generate a bimanual joint trajectory for the current visual subgoal."""
        return self._readonly("propose_pi05", {"instruction": instruction})

    def execute_prefix(self, candidate, count=1):
        """Advance the assigned worker by the first count targets and return measured feedback."""
        return self._stateful("execute_prefix", {"candidate": candidate, "count": count}, dict)


ADAPTER = RobotAdapter(
    name=WetopRobot.NAME,
    robot_cls=WetopRobot,
    host="pyrualean.hosts.wetop_lift2",
    host_commands=("card", "play", "run"),
    knowledge="wetop_lift2",
    blurb="the WET-OP Lift2/R5a dual-arm simulator",
    show_examples="robo.show('overlook') or robo.show('left')",
    services="a local SAM3 service and a Lift2 visual policy when enabled",
    services_novla="a local SAM3 service",
)
