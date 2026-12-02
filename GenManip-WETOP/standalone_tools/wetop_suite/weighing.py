"""Contact-aware Task 14 waypoints in the fitted labware and R5a fingertip frames."""

import numpy as np
from instrument_looks import BALANCE_PANEL_PITCH
from lab_assets import ASSET_SCALE
from robot import FINGER_TRAVEL
from scipy.spatial.transform import Rotation, Slerp
from timeline import UP, Timeline, blend, rotation

# The flat inner pads are 143–158 mm ahead of link6, the reference TCP is at 135 mm.
PAD_FROM_TCP = np.array([0.015, 0, 0])
NOSE_FROM_TCP = np.array([0.02265, 0, 0])


class WeighingTimeline(Timeline):
    def __init__(self, assets, initial_arms):
        self.held_by = {}
        super().__init__(assets, initial_arms)
        self.rest_rot = dict(self.grasp_rot)
        self.rest_jaw = dict(self.jaw)
        self.grip_local = {"boat": (0, -0.023, 0.033), "spoon": (-0.018, 0, 0.0045)}
        self.tool_in_object = {}

    def record(self):
        super().record()
        self.frames[-1]["grasped_by"] = self.held_by.copy()

    def wrist(self, arm, goal, orient, jaw, seconds):
        start, opening = self.tcp[arm].copy(), self.jaw[arm]
        path = Slerp([0, 1], Rotation.concatenate([self.grasp_rot[arm], orient]))

        def update(f):
            self.tcp[arm] = blend(start, goal, f)
            self.grasp_rot[arm] = path(f)
            self.jaw[arm] = (1 - f) * opening + f * jaw

        self.change(seconds, update)

    def grip(self, name):
        orient = self.rot[name] * self.tool_in_object[name]
        return self.world(name, self.grip_local[name]) - orient.apply(PAD_FROM_TCP)

    def grasp(self, name, arm, orient, opening_m):
        self.tool_in_object[name] = self.rot[name].inv() * orient
        tcp = self.grip(name)
        self.wrist(arm, tcp - orient.apply([0.075, 0, 0]), orient, 1.0, 0.70)
        self.hand(arm, tcp, 1.0, 0.50)
        self.hand(arm, tcp, opening_m / (2 * FINGER_TRAVEL), 0.33)
        self.held_by[name] = arm

    def withdraw(self, arm):
        tcp = self.tcp[arm].copy()
        self.hand(arm, tcp, 1.0, 0.33)
        self.hand(arm, tcp - self.grasp_rot[arm].apply([0.085, 0, 0]), 1.0, 0.52)
        self.wrist(arm, self.rest[arm], self.rest_rot[arm], self.rest_jaw[arm], 0.78)

    def dock(self, name, support, key, arm, angle):
        target = self.anchor(support, key)
        if name == "boat":
            self.grasp(name, arm, rotation((0, 25, 90)), 0.06012)
            above = target + UP * 0.057
            self.motion(
                name, arm, [*self.xyz[name][:2], above[2]], self.rot[name], 0.85
            )
            self.motion(name, arm, above, self.rot[name], 1.45)
            self.motion(name, arm, target, self.rot[name], 0.65)
        else:
            # The right hand retained the spoon at the end of dosing.
            rest = rotation(angle)
            self.motion(name, arm, target + UP * 0.125, rest, 1.15)
            self.motion(name, arm, target, rest, 0.85)
        self.supports[name] = support
        del self.held_by[name]
        self.withdraw(arm)

    def press(self, name, part, arm, point):
        # The key translates along +Y while the finger meets the sloped yellow face.
        normal = rotation((BALANCE_PANEL_PITCH, 0, 0)).apply(UP)
        scale = ASSET_SCALE["balance"] * self.assets[name].scale_factor
        # Include the raised lettering on the contact surface.
        surface = self.world(
            name, scale * (np.array([0.075, -0.104, 0.040]) + 0.003 * normal)
        )
        orient = rotation((0, 90 - BALANCE_PANEL_PITCH, 90))
        tcp = surface - orient.apply(NOSE_FROM_TCP)
        above = tcp + normal * 0.056
        self.wrist(arm, above, orient, 0.07, 0.75)
        self.hand(arm, tcp, 0.07, 0.45)
        key = f"{name}/{part}"

        def press_to(f):
            travel = 0.0012 * f
            self.joints[key] = travel
            self.tcp[arm] = tcp + [0, travel, 0]

        self.change(0.25, press_to)
        self.change(0.17)
        self.change(0.25, lambda f: press_to(1 - f))
        self.hand(arm, above, 0.07, 0.45)
        self.wrist(arm, self.rest[arm], self.rest_rot[arm], self.rest_jaw[arm], 0.70)
        self.value[f"pressed/{key}"] = 1

    def dose(
        self, spoon, source, dest, balance, target, arm, bowl_offset, surface_height
    ):
        parked = self.rot[spoon]
        forward = rotation((0, 32, 30)).apply([1, 0, 0])
        # Pinch across the shaft. Its long axis lies in the plane of both finger pads.
        jaw_axis = np.cross(forward, parked.apply([1, 0, 0]))
        jaw_axis /= np.linalg.norm(jaw_axis)
        tool = Rotation.from_matrix(
            np.column_stack((forward, jaw_axis, np.cross(forward, jaw_axis)))
        )
        self.grasp(spoon, arm, tool, 0.0049)
        self.motion(spoon, arm, self.xyz[spoon] + UP * 0.125, parked, 0.85)

        jar = self.xyz[source] + UP * surface_height
        over_boat = self.xyz[dest] + UP * 0.059
        # Change tilt about the working end; its arc must not dip through a rim.
        scoop = rotation((0, 30, 165))
        tip = rotation((52, 30, 165))
        clear_z = max(jar[2], over_boat[2]) + 0.033

        def bowl_to(center, orient, seconds):
            self.motion(spoon, arm, center - orient.apply(bowl_offset), orient, seconds)

        jar_above = np.array([*jar[:2], clear_z])
        boat_above = np.array([*over_boat[:2], clear_z])
        bowl_to(jar_above, scoop, 1.0)
        portion = target / 3
        for _ in range(3):
            bowl_to(jar, scoop, 0.60)
            self.powder[source] -= portion
            self.powder[spoon] = portion
            bowl_to(jar_above, scoop, 0.65)
            bowl_to(boat_above, scoop, 0.85)
            bowl_to(over_boat, scoop, 0.42)
            bowl_to(over_boat, tip, 0.48)
            self.powder[dest] = self.powder.get(dest, 0) + self.powder.pop(spoon)
            self.change(0.23)
            bowl_to(boat_above, scoop, 0.55)
            bowl_to(jar_above, scoop, 0.85)

    def finish(self):
        self.phase = "settle"
        self.change(0.65)
