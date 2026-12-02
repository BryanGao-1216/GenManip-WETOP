"""Aggregate PhysX contact impulses into one virtual load sensor per gripper finger."""
from collections import defaultdict

import numpy as np


def subscribe_to_contacts(stage, bodies, callback):
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysxSchema, Usd

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for body in bodies:
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr().Set(0)
    return get_physx_simulation_interface().subscribe_contact_report_events(callback)


class FingerTactile:
    fingers = ("link7", "link8")
    impulse_threshold_ns = 1e-5

    def __init__(self, case):
        self.case = case
        self.start = case.sim_steps
        self.by_actor = {}
        self.impulses = defaultdict(lambda: defaultdict(float))

    def __enter__(self):
        from pxr import PhysicsSchemaTools, UsdPhysics

        self.actor_path = PhysicsSchemaTools.intToSdfPath
        stage = self.case.env.scene.world.stage
        robot = self.case.embodiment
        bodies = []
        for arm, base in (("left", robot.robot_base_left), ("right", robot.robot_base_right)):
            root = str(base.prim_path).rsplit("/", 1)[0]
            for finger in self.fingers:
                path = f"{root}/{finger}"
                body = stage.GetPrimAtPath(path)
                if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    raise ValueError(f"Missing gripper finger at {path}")
                bodies.append(body)
                self.by_actor[path] = (arm, finger)
        self.subscription = subscribe_to_contacts(stage, bodies, self._contact)
        return self

    def __exit__(self, *_):
        self.subscription = None

    def _contact(self, headers, data):
        step = self.case.sim_steps + 1
        for header in headers:
            if not header.num_contact_data:
                continue
            fingers = {self.by_actor.get(str(self.actor_path(actor))) for actor in (header.actor0, header.actor1)}
            fingers.discard(None)
            if not fingers:
                continue
            total = 0.
            for i in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                point = data[i]
                # PhysX contact normals are unit vectors. Magnitude is independent of actor ordering.
                total += abs(float(np.dot(point.impulse, point.normal)))
            if total:
                for finger in fingers:
                    self.impulses[finger][step] += total

    def read(self):
        end = self.case.sim_steps
        result = {}
        for arm in ("left", "right"):
            result[arm] = {}
            for finger in self.fingers:
                impulses = self.impulses[arm, finger]
                active = {s: v / self.case.dt for s, v in impulses.items() if v > self.impulse_threshold_ns}
                result[arm][finger] = {
                    "now_N": round(active.get(end, 0.), 3),
                    "peak_N": round(max(active.values(), default=0.), 3),
                    "loaded_steps": len(active),
                }
        sample = {"from_step_exclusive": self.start, "through_step": end, "fingers": result}
        self.impulses.clear()
        self.start = end
        return sample
