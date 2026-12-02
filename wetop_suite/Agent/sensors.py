"""Create the reference Lift2 observation from the suite's measured joints and mounted RGB sensors."""

import numpy as np


class Sensors:
    def __init__(self, stage, metadata, robot, joint_ids, render):
        from robot import fk, load_urdf

        from .settings import SOURCE

        self.robot, self.joint_ids, self.render = robot, joint_ids, render
        self.mobile_ids = [
            robot.dof_names.index(name)
            for name in ("mobile_translate_x", "mobile_translate_y", "mobile_rotate")
        ]
        self.fk = fk
        self.chain = load_urdf(SOURCE / "GenManip/saved/assets/miscs/curobo/R5a/R5a.urdf")
        self.stage = stage
        self.camera_paths = metadata["cameras"]

    def flanges(self, joint):
        # The original worker also reports R5a FK from measured angles in each arm's mount frame.
        return [self.fk(self.chain, angles)[-1] for angles in (joint[:6], joint[8:14])]

    def profile(self, images):
        from pxr import UsdGeom
        from robot import ROOT

        # Read the live USD transforms after the four render products have produced the reset observation.
        transforms = UsdGeom.XformCache()

        def world_pose(path):
            prim = self.stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError(f"Missing Lift2 calibration prim {path}")
            return np.array(transforms.GetLocalToWorldTransform(prim)).T

        mounts = [world_pose(f"{ROOT}/{arm}/base_link") for arm in ("fl", "fr")]
        table = self.stage.GetPrimAtPath("/World/Table")
        table_z = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(table).ComputeAlignedRange().GetMax()[2]
        common = mounts[0].copy()
        common[:3, 3] = np.mean([m[:3, 3] for m in mounts], axis=0)
        common_from_world = np.linalg.inv(common)
        flanges = self.flanges(self.robot.get_joint_positions()[self.joint_ids])
        cameras = {}
        for path in self.camera_paths:
            name = path.rsplit("WETOP_", 1)[-1].removesuffix("_camera")
            camera = UsdGeom.Camera(self.stage.GetPrimAtPath(path))
            pose = world_pose(path)
            # USD looks down -Z with +Y up. Optical coordinates use +Z forward and +Y down.
            optical = pose @ np.diag([1.0, -1.0, -1.0, 1.0])
            parent = "shoulder_midpoint"
            relative = common_from_world @ optical
            if name in ("left", "right"):
                arm = 0 if name == "left" else 1
                position, rotation = flanges[arm]
                flange = np.eye(4)
                flange[:3, 3], flange[:3, :3] = position, rotation.as_matrix()
                relative = np.linalg.solve(mounts[arm] @ flange, optical)
                parent = name + "_wrist"
            h, w = images[name + "_camera"].shape[:2]
            focal = camera.GetFocalLengthAttr().Get()
            fx = w * focal / camera.GetHorizontalApertureAttr().Get()
            fy = h * focal / camera.GetVerticalApertureAttr().Get()
            cameras[name] = {
                "parent": parent,
                "size_wh": [w, h],
                "parent_from_optical": relative.tolist(),
                "K": [[fx, 0.0, w / 2], [0.0, fy, h / 2], [0.0, 0.0, 1.0]],
            }
        return {
            "frame": "shoulder_midpoint",
            "table_z_m": float((common_from_world @ [0, 0, table_z, 1])[2]),
            "common_from_world": common_from_world.tolist(),
            "cameras": cameras,
        }

    def read(self, tick, episode, instruction):
        angles = self.robot.get_joint_positions()
        joint = np.asarray(angles[self.joint_ids], dtype=float)
        poses = [[*p.tolist(), *np.roll(r.as_quat(), 1).tolist()] for p, r in self.flanges(joint)]
        state = {
            "episode_id": episode,
            "robot_id": "manip/lift2/R5a",
            "instruction": instruction,
            "timestep": tick,
            "state.joints": np.r_[joint[:6], joint[8:14]].tolist(),
            "state.gripper": np.r_[joint[6:8], joint[14:16]].tolist(),
            "state.ee_pose": poses,
            "state.base": np.asarray(angles[self.mobile_ids]).tolist(),
        }
        return state, self.render(tick)
