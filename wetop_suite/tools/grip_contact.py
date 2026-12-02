"""Finite-strength grasp stabilization triggered by opposing physical pad contacts."""

import numpy as np
from scipy.spatial.transform import Rotation

from lab_assets import DYNAMIC
from robot import ROOT


class ContactGrips:
    def __init__(self, metadata):
        from omni.isaac.dynamic_control import _dynamic_control

        self.springs = {}
        self.api = _dynamic_control
        self.dc = _dynamic_control.acquire_dynamic_control_interface()
        self.bodies = {
            "/World/Objects/" + k
            for k, kind in metadata["assets"].items()
            if kind in DYNAMIC
        }
        for obj, part in (("oven", "Door"), ("oven", "Knob"), ("burette", "Valve")):
            if obj in metadata["assets"]:
                self.bodies.add(f"/World/Objects/{obj}/{part}")
        # Exposed lips and knobs offer little frictional area; rigid-shaft and
        # cylindrical grasps rely on the native convex pad contacts alone.
        self.oblique_caps = {
            f"/World/Objects/{k}"
            for k, kind in metadata["assets"].items()
            if kind == "centrifuge_tube"
        }
        self.soft = {
            f"/World/Objects/{k}"
            for k, kind in metadata["assets"].items()
            if kind in ("funnel", "dish")
        }
        if "oven" in metadata["assets"] or "ring_stand" in metadata["assets"]:
            self.soft.add("/World/Objects/beaker")
        if "oven" in metadata["assets"]:
            self.soft.add("/World/Objects/flask")
        self.soft.update(("/World/Objects/oven/Door", "/World/Objects/oven/Knob"))
        self.hands = {
            s: self.dc.get_rigid_body(f"{ROOT}/{s}/link6") for s in ("fl", "fr")
        }
        self.touches = {}
        self.attached = {}
        self.events = []

    def contact(self, tick, side, pad, other, points, sign):
        if other not in self.bodies or side in self.attached:
            return
        for p in points:
            if np.linalg.norm(p.impulse) > 1.0e-8 and p.separation < 0.0025:
                self.touches[side, other, pad] = (
                    tick,
                    np.array(p.position),
                    sign * np.array(p.normal),
                )
                return

    def step(self, tick, jaw, actual):
        for i, side in enumerate(("fl", "fr")):
            if side in self.attached:
                _, body, width = self.attached[side]
                if min(jaw[i]) > width + 0.0015:
                    self.springs.pop(side, None)
                    self.events.append([tick, side, "release", body])
                    del self.attached[side]
                continue
            if min(actual[i] - jaw[i]) < 0.0005:
                continue
            for body in self.bodies:
                left = self.touches.get((side, body, "link7"))
                right = self.touches.get((side, body, "link8"))
                if left is None or right is None or min(left[0], right[0]) < tick - 2:
                    continue
                wrist = self.dc.get_rigid_body_pose(self.hands[side])
                rot = Rotation.from_quat(wrist.r)
                across = rot.apply([0, 1, 0])
                if (
                    np.dot(left[2], right[2]) > -0.25
                    or min(abs(left[2] @ across), abs(right[2] @ across)) < 0.35
                ):
                    continue
                center = (left[1] + right[1]) * 0.5
                local = rot.inv().apply(center - np.array(wrist.p))
                if not 0.120 <= local[0] <= 0.162:
                    continue
                handle = self.dc.get_rigid_body(body)
                obj = self.dc.get_rigid_body_pose(handle)
                obj_rot = Rotation.from_quat(obj.r)
                if body in self.oblique_caps and obj_rot.apply([0, 0, 1])[2] < 0.98:
                    self.soft.add(body)
                self.springs[side] = (
                    handle,
                    local,
                    obj_rot.inv().apply(center - np.array(obj.p)),
                    rot.inv() * obj_rot,
                )
                self.attached[side] = (handle, body, float(np.mean(actual[i])))
                self.events.append([tick, side, "grasp", body])
                break

    def apply(self, tick):
        # The two finite contact patches transmit an equal and opposite wrench.
        # Their rest frames come only from the two measured contacts at closure.
        for side, (obj, local0, local1, relative) in list(self.springs.items()):
            if self.attached[side][1] not in self.soft:
                continue
            wrist = self.hands[side]
            raw0, raw1 = (self.dc.get_rigid_body_pose(h) for h in (wrist, obj))
            r0, r1 = Rotation.from_quat(raw0.r), Rotation.from_quat(raw1.r)
            off0, off1 = r0.apply(local0), r1.apply(local1)
            p0, p1 = np.array(raw0.p) + off0, np.array(raw1.p) + off1
            dp = p0 - p1
            angle = (r0 * relative * r1.inv()).as_rotvec()
            if np.linalg.norm(dp) > 0.009 or np.linalg.norm(angle) > 0.50:
                self.events.append([tick, side, "slipped", self.attached[side][1]])
                del self.attached[side], self.springs[side]
                continue
            w0, w1 = (
                np.array(self.dc.get_rigid_body_angular_velocity(h))
                for h in (wrist, obj)
            )
            v0, v1 = (
                np.array(self.dc.get_rigid_body_linear_velocity(h))
                for h in (wrist, obj)
            )
            force = 950.0 * dp + 5.4 * (
                v0 + np.cross(w0, off0) - v1 - np.cross(w1, off1)
            )
            cap = self.attached[side][1] in self.oblique_caps
            torque = (
                (0.14 * angle + 0.00075 * (w0 - w1))
                if cap
                else 0.95 * angle + 0.013 * (w0 - w1)
            )
            force *= min(1.0, 12.0 / max(1.0e-12, np.linalg.norm(force)))
            torque *= min(
                1.0, (0.018 if cap else 0.14) / max(1.0e-12, np.linalg.norm(torque))
            )
            for h, f, t, p in ((obj, force, torque, p1), (wrist, -force, -torque, p0)):
                self.dc.apply_body_force(h, tuple(f), tuple(p), True)
                self.dc.apply_body_torque(h, tuple(t), True)

    def close(self):
        self.springs.clear()
        self.attached.clear()
