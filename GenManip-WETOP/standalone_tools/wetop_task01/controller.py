"""Scripted Lift2 demonstration for the public Task 01 layout."""

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


CYLINDER = "graduated_cylinder"
FLASK = "conical_flask"
TCP_OFFSET = 0.135  # R5a link6 +X to the center between the fingertips, in meters
PHYSICS_HZ = 120
VIDEO_FPS = 15
UP = np.array([0.0, 0.0, 1.0])


class MotionFailure(RuntimeError):
    """An attempt ended before the requested motion could be completed."""


def rotation(quaternion):
    return Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])


def quaternion(rot):
    return rot.as_quat()[[3, 0, 1, 2]]


def world_point(pose, point):
    position, orientation = pose
    return position + orientation.apply(point)


def tool_pose(object_pose, grasp_in_object):
    point, relative_rotation = grasp_in_object
    orientation = object_pose[1] * relative_rotation
    return world_point(object_pose, point), orientation


def liquid_summary(points, cylinder_pose, flask_pose, initial_count):
    """Classify particle centers and estimate fill from the cylinder graduations."""
    cylinder = cylinder_pose[1].inv().apply(points - cylinder_pose[0])
    flask = flask_pose[1].inv().apply(points - flask_pose[0])
    height = cylinder[:, 1]  # This asset's local +Y is its up axis.
    in_cylinder = (
        (np.hypot(cylinder[:, 0], cylinder[:, 2]) <= 0.021)
        & (height >= 0.007)
        & (height <= 0.278)
    )
    flask_height = flask[:, 2]
    flask_radius = np.interp(flask_height, [0.0, 0.10, 0.15], [0.045, 0.018, 0.018])
    in_flask = (
        (np.hypot(flask[:, 0], flask[:, 1]) <= flask_radius)
        & (flask_height >= -0.002)
        & (flask_height <= 0.15)
    )
    in_cylinder_count = int(in_cylinder.sum())
    if in_cylinder_count >= 10:
        liquid_top = np.percentile(height[in_cylinder], 95)
        # The 25 and 250 mL marks are at local heights 0.030 and 0.2246 m.
        fill = max(0.0, float(0.10 + 0.90 * (liquid_top - 0.030) / 0.1946))
    else:
        fill = 0.0
    return {
        "particles": len(points),
        "in_cylinder": in_cylinder_count,
        "in_flask": int(in_flask.sum()),
        "outside_particle_fraction": max(
            0, initial_count - int((in_cylinder | in_flask).sum())
        )
        / initial_count,
        "estimated_fill_fraction": fill,
    }


class PourController:
    def __init__(self, episode):
        self.episode = episode
        self.robot = episode.robot
        self.home = {name: episode.object_pose(name) for name in (CYLINDER, FLASK)}

    def move(self, arm, position, orientation, seconds):
        """Follow a Cartesian segment using GenManip's continuity-aware cuRobo IK."""
        self.episode.goal = {
            "arm": arm,
            "link6_position": np.asarray(position).tolist(),
            "link6_orientation_wxyz": quaternion(orientation).tolist(),
        }
        planner = getattr(self.robot, f"{arm}_planner")
        start_pos, start_rot = self.episode.arm_pose(arm)
        interpolation = Slerp([0, 1], Rotation.concatenate([start_rot, orientation]))
        distance = np.linalg.norm(position - start_pos)
        angle = (orientation * start_rot.inv()).magnitude()
        segments = max(1, math.ceil(distance / 0.010), math.ceil(angle / 0.07))
        ticks = max(6, math.ceil(seconds * PHYSICS_HZ / segments))
        arm_slice = self.episode.arm_slice(arm)
        for index in range(1, segments + 1):
            fraction = index / segments
            target = (
                start_pos + (position - start_pos) * fraction,
                quaternion(interpolation(fraction)),
            )
            local_pos, local_quat = self.robot._transform_goal_pose(target, arm)
            joint_target = planner.ik_single(
                np.concatenate((local_pos, local_quat)), self.episode.target[arm_slice]
            )
            previous = self.episode.target[arm_slice].copy()
            if joint_target is None or not np.isfinite(joint_target).all():
                raise MotionFailure(
                    f"{arm} arm IK failed at segment {index}/{segments}"
                )
            if np.max(np.abs(joint_target - previous)) > 0.35:
                raise MotionFailure(f"{arm} arm IK changed joint branch")
            for tick in range(1, ticks + 1):
                self.episode.target[arm_slice] = previous + (
                    joint_target - previous
                ) * (tick / ticks)
                self.episode.step()

        self.episode.hold(0.12)
        actual_pos, actual_rot = self.episode.arm_pose(arm)
        if (
            np.linalg.norm(actual_pos - position) > 0.025
            or (actual_rot * orientation.inv()).magnitude() > 0.20
        ):
            raise MotionFailure(f"{arm} arm did not track its link6 target")

    def move_object(self, arm, grasp, pose, seconds):
        position, orientation = tool_pose(pose, grasp)
        self.move(arm, position, orientation, seconds)

    def pick(self, name, arm, contact, yaw):
        self.episode.phase = f"pick_{name}"
        position, orientation = self.home[name]
        gripper_rotation = Rotation.from_euler("z", yaw, degrees=True)
        forward = gripper_rotation.apply([1.0, 0.0, 0.0])
        wrist = world_point((position, orientation), contact) - forward * TCP_OFFSET

        self.episode.set_gripper(arm, closed=False)
        self.move(arm, wrist - forward * 0.055 + UP * 0.060, gripper_rotation, 1.5)
        self.move(arm, wrist - forward * 0.055, gripper_rotation, 0.70)
        self.move(arm, wrist, gripper_rotation, 0.75)
        self.episode.set_gripper(arm, closed=True)
        self.episode.hold(0.55)

        before_lift = self.episode.object_pose(name)[0]
        wrist, actual_rotation = self.episode.arm_pose(arm)
        self.move(arm, wrist + UP * 0.060, actual_rotation, 0.90)
        lifted_position, lifted_rotation = self.episode.object_pose(name)
        if lifted_position[2] - before_lift[2] < 0.033:
            raise MotionFailure(f"{arm} gripper did not lift {name}")
        wrist, actual_rotation = self.episode.arm_pose(arm)
        return (
            lifted_rotation.inv().apply(wrist - lifted_position),
            lifted_rotation.inv() * actual_rotation,
        )

    def put_back(self, name, arm, grasp):
        self.episode.phase = f"place_{name}"
        position, orientation = self.home[name]
        self.move_object(arm, grasp, (position + UP * 0.070, orientation), 1.2)
        self.move_object(arm, grasp, (position + UP * 0.007, orientation), 1.0)
        self.episode.set_gripper(arm, closed=False)
        self.episode.hold(0.55)
        wrist, wrist_rot = self.episode.arm_pose(arm)
        self.move(arm, wrist - wrist_rot.apply([0.050, 0.0, 0.0]), wrist_rot, 0.75)

    def run(self, target_fill):
        self.episode.set_gripper("left", closed=False)
        self.episode.set_gripper("right", closed=False)
        self.episode.hold(0.5)
        cylinder_grasp = self.pick(CYLINDER, "right", [0.0, 0.134, 0.0], 90)
        self.episode.phase = "tilt_cylinder"
        cylinder_position, cylinder_orientation = self.home[CYLINDER]
        self.move_object(
            "right",
            cylinder_grasp,
            (
                cylinder_position + [0.085, 0.035, 0.065],
                Rotation.from_euler("y", -14, degrees=True) * cylinder_orientation,
            ),
            1.4,
        )
        flask_grasp = self.pick(FLASK, "left", [0.0, 0.0, 0.122], 90)

        self.episode.phase = "align_flask"
        opening = np.array([0.0, 0.0, 0.15])
        rim = world_point(self.episode.object_pose(CYLINDER), [0.0, 0.276, 0.0])
        lip_target = rim + [-0.008, 0.0, 0.042]
        _, upright = self.home[FLASK]
        flask_above = lip_target - upright.apply(opening)
        self.move_object(
            "left", flask_grasp, (flask_above + [-0.080, 0.0, 0.025], upright), 1.2
        )
        self.move_object("left", flask_grasp, (flask_above, upright), 1.0)

        self.episode.phase = "pour"
        angles = (22, 38, 53, 65, 74, 82, 90, 98)

        def pour_pose(angle):
            tilt = Rotation.from_euler("y", angle, degrees=True) * upright
            return lip_target - tilt.apply(opening), tilt

        completed_angles = []
        for angle in angles:
            self.move_object("left", flask_grasp, pour_pose(angle), 0.45)
            self.episode.hold(0.65)
            completed_angles.append(angle)
            liquid = self.episode.liquid()
            if (
                liquid["estimated_fill_fraction"] >= target_fill
                and liquid["in_cylinder"] >= 25
            ):
                break

        self.episode.phase = "stop_pour"
        for angle in reversed([0, *completed_angles[:-1]]):
            self.move_object("left", flask_grasp, pour_pose(angle), 0.28)
        self.move_object(
            "left", flask_grasp, (flask_above + [-0.080, 0.0, 0.040], upright), 1.1
        )

        self.put_back(FLASK, "left", flask_grasp)
        self.put_back(CYLINDER, "right", cylinder_grasp)
        self.episode.phase = "settle"
        self.episode.hold(2.0)
