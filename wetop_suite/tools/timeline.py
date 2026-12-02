"""Deterministic task-space reference trajectories and reduced-order lab state."""

import copy
import math

import numpy as np
from lab_assets import GRASP, HEIGHT, ROD_LENGTH, asset_anchor
from layout import TABLE_Z
from robot import FINGER_TRAVEL
from scipy.spatial.transform import Rotation, Slerp
from tasks import WEIGHING_SPOON_REST

FPS = 15
UP = np.array([0.0, 0.0, 1.0])
REST = {"left": (-0.24, -0.37, 0.99), "right": (0.24, -0.37, 0.99)}
MASSES = {"boat": 8.4, "weigh_bottle": 14.2}


def rotation(angle):
    return Rotation.from_euler("xyz", angle, degrees=True)


def blend(start, end, f):
    return np.asarray(start) * (1 - f) + np.asarray(end) * f


class Timeline:
    def __init__(self, assets, initial_arms=None):
        self.assets = assets
        self.home = {
            name: np.asarray(spec.at) + UP * TABLE_Z for name, spec in assets.items()
        }
        self.xyz = {name: xyz.copy() for name, xyz in self.home.items()}
        self.rot = {name: rotation(spec.angle) for name, spec in assets.items()}
        self.supports = {}
        self.ml = {name: float(spec.ml) for name, spec in assets.items()}
        self.colors = {
            name: np.asarray(spec.color, dtype=float) for name, spec in assets.items()
        }
        self.solids = (
            {"boat": 5} if ("boat" in assets and "powder" not in assets) else {}
        )
        self.powder = {"powder": 0.80} if "powder" in assets else {}
        self.value = {}
        self.joints = {}
        self.rest = dict(REST)
        self.jaw = {arm: 1.0 for arm in REST}
        self.grasp_rot = {arm: rotation((0, 0, 90)) for arm in REST}
        for arm, state in (initial_arms or {}).items():
            self.rest[arm] = state["tcp_world_m"]
            self.grasp_rot[arm] = rotation(state["euler_xyz_deg"])
            self.jaw[arm] = state["jaw_fraction"]
        self.rest_rot = dict(self.grasp_rot)
        self.grips = {}
        self.holding = {}
        self.tcp = {arm: np.array(position) for arm, position in self.rest.items()}
        self.stream = None
        self.tare_offset = {}
        self.frames = []
        self.events = []
        self.phase = "reset"
        self.record()
        if "oven" in assets:
            self.rest["right"] = (0.38, -0.41, 1.10)

    def exists(self, name):
        if name not in self.assets:
            raise ValueError(f"Unknown object {name}")

    def anchor(self, support, key):
        if support == "table":
            return np.array(key) + UP * TABLE_Z
        kind = self.assets[support].kind
        if key == "inside":
            local = (0, 0, 0.007)
        elif key == "spoon_rest":
            local = WEIGHING_SPOON_REST
        elif key == "neck":
            local = (0, 0, HEIGHT[kind] - 0.055)
        else:
            local = asset_anchor(kind, key)
        return (
            self.xyz[support]
            + self.rot[support].apply(local) * self.assets[support].scale_factor
        )

    def selected_arm(self, arm, name):
        return arm if arm != "auto" else ("left" if self.xyz[name][0] < 0 else "right")

    def world(self, name, point):
        return self.xyz[name] + self.rot[name].apply(point)

    def grip(self, name):
        point, orient = self.grips[name]
        return self.world(name, point) - (self.rot[name] * orient).apply([0.015, 0, 0])

    def balance(self, name):
        pan = self.anchor(name, "pan")
        total = 0.0
        for obj, spec in self.assets.items():
            if spec.kind in MASSES and np.linalg.norm(self.xyz[obj] - pan) < 0.017:
                total += (
                    MASSES[spec.kind]
                    + 0.05 * self.solids.get(obj, 0)
                    + self.powder.get(obj, 0)
                )
        return total

    def record(self):
        self.frames.append(
            {
                "phase": self.phase,
                "grasped_by": self.holding.copy(),
                "poses": {
                    name: (pos.copy(), self.rot[name].as_quat())
                    for name, pos in self.xyz.items()
                },
                "arms": {
                    arm: (p.copy(), self.grasp_rot[arm].as_quat(), self.jaw[arm])
                    for arm, p in self.tcp.items()
                },
                "ml": self.ml.copy(),
                "colors": {k: v.copy() for k, v in self.colors.items()},
                "solids": self.solids.copy(),
                "powder": self.powder.copy(),
                "mass_g": {
                    name: max(0.0, self.balance(name) - self.tare_offset.get(name, 0.0))
                    for name, spec in self.assets.items()
                    if spec.kind == "balance"
                },
                "joints": self.joints.copy(),
                "stream": copy.deepcopy(self.stream),
                "progress": {
                    k.split("/")[1]: v
                    for k, v in self.value.items()
                    if k.startswith("progress/")
                },
            }
        )

    def change(self, seconds, update=lambda f: None):
        n = max(1, round(seconds * FPS))
        for tick in range(1, n + 1):
            f = tick / n
            update(f * f * (3.0 - 2.0 * f))
            self.record()

    def set_pose(self, name, pos, orient):
        for child, parent in tuple(self.supports.items()):
            if parent == name:
                offset = self.rot[name].inv().apply(self.xyz[child] - self.xyz[name])
                relative = self.rot[name].inv() * self.rot[child]
                self.set_pose(child, pos + orient.apply(offset), orient * relative)
        self.xyz[name], self.rot[name] = pos, orient

    def hand(self, arm, point, jaw=None, seconds=0.30):
        start = self.tcp[arm].copy()
        start_jaw = self.jaw[arm]

        def update(f):
            self.tcp[arm] = blend(start, point, f)
            self.jaw[arm] = start_jaw if jaw is None else start_jaw * (1 - f) + jaw * f

        self.change(seconds, update)

    def held(self, name, arm):
        if self.holding.get(name) == arm:
            return
        kind = self.assets[name].kind
        # Pinch round necks horizontally, or one wall of a wide vessel from above.
        point = (0, 0, GRASP[kind])
        euler = (0, 0, 90)
        width = {
            "cylinder": 0.046,
            "flask": 0.043,
            "bottle": 0.046,
            "weigh_bottle": 0.059,
            "centrifuge_tube": 0.035,
            "test_tube": 0.027,
            "stopper": 0.051,
            "funnel": 0.064,
            "rod": 0.0085,
            "bar": 0.013,
            "lamp": 0.038,
        }.get(kind, 0.012)
        if kind in ("beaker", "dish", "boat"):
            radius, z = {
                "beaker": (0.046, 0.106),
                "dish": (0.050, 0.024),
                "boat": (0.024, 0.020),
            }[kind]
            point, euler, width = (0, -radius, z + 0.002), (0, 90, 0), 0.023
            if "oven" in self.assets and kind == "beaker":
                point, euler, width = (0.043, -0.010, 0.113), (0, 18, 90), 0.018
        elif kind == "flask":
            point = (0, 0, 0.134)
        elif kind == "bottle":
            point, euler, width = (0, 0, 0.072), (0, 0, 40), 0.079
        elif kind == "funnel":
            point, euler, width = (0, -0.046, 0.114), (0, 86, 0), 0.022
        elif kind == "test_tube":
            point, euler = (0, 0, 0.101), (0, 56, 90)
        elif kind == "lamp":
            point, width = (0, 0, 0.064), 0.042
        elif kind == "bar":
            point, euler = (0, 0, 0.010), (0, 85, 0)
        elif kind == "rod":
            point = (0.065, 0, 0.003615)
            # When the shaft goes from vertical to horizontal the approach axis
            # should end above the tray, with the fingers astride the glass.
            euler = (0, 15, 70)
            width = 0.010
        elif kind == "stopper":
            point, euler, width = (0, 0, 0.030), (0, 32, 140), 0.057
        elif kind == "centrifuge_tube":
            point, euler = (0, 0, 0.136), (0, 70, 90)
        orient = rotation(euler)
        self.grips[name] = (point, self.rot[name].inv() * orient)
        tcp = self.grip(name)
        pre = tcp - orient.apply([0.080, 0, 0])
        if "oven" in self.assets and self.xyz[name][2] > TABLE_Z + 0.08:
            gate = np.array(
                [self.xyz["oven"][0] + 0.076, self.xyz["oven"][1] - 0.29, pre[2]]
            )
            self.wrist(arm, gate, orient, 1, 0.6)
        else:
            self.wrist(arm, pre + UP * 0.075, orient, 1, 0.55)
        self.hand(arm, pre, 1, 0.34)
        self.hand(arm, tcp, 1, 0.36)
        self.hand(arm, tcp, width / (2 * FINGER_TRAVEL), 0.28)
        self.holding[name] = arm
        self.supports.pop(name, None)

    def wrist(self, arm, goal, orient, jaw, seconds):
        start, opening = self.tcp[arm].copy(), self.jaw[arm]
        path = Slerp([0, 1], Rotation.concatenate([self.grasp_rot[arm], orient]))

        def update(f):
            self.tcp[arm] = blend(start, goal, f)
            self.grasp_rot[arm] = path(f)
            self.jaw[arm] = (1 - f) * opening + f * jaw

        self.change(seconds, update)

    def released(self, arm):
        for name in list(self.holding):
            if self.holding[name] == arm:
                del self.holding[name]
        point = self.tcp[arm].copy()
        self.hand(arm, point, 1, 0.24)
        pre = point - self.grasp_rot[arm].apply([0.075, 0, 0])
        self.hand(arm, pre, 1, 0.35)
        if "bath" in self.assets or "centrifuge" in self.assets:
            self.hand(arm, pre + UP * 0.080, 1, 0.4)
        self.wrist(arm, self.rest[arm], self.rest_rot[arm], 1, 0.50)

    def motion(
        self, name, arm, position, orient, seconds=0.48, effect=None, pivot=None
    ):
        start = self.xyz[name].copy()
        initial = self.rot[name]
        path = Slerp([0.0, 1.0], Rotation.concatenate([initial, orient]))
        tool_initial = self.grasp_rot[arm]

        def update(f):
            rot = path(f)
            origin = (
                blend(start, position, f)
                if pivot is None
                else pivot[0] - rot.apply(pivot[1])
            )
            self.set_pose(name, origin, rot)
            self.tcp[arm] = self.grip(name)
            self.grasp_rot[arm] = rot * initial.inv() * tool_initial
            if effect:
                effect(f)

        self.change(seconds, update)

    def dock(self, name, support, key, arm, angle):
        self.exists(name)
        a = self.selected_arm(arm, name)
        target = self.home[name] if support == "home" else self.anchor(support, key)
        end = rotation(self.assets[name].angle if support == "home" else angle)
        self.held(name, a)
        start = self.xyz[name]
        kind = self.assets[name].kind
        oven_in = support == "oven"
        oven_out = (
            "oven" in self.assets
            and np.linalg.norm(
                start
                - self.anchor("oven", "rack_left" if name == "beaker" else "rack_right")
            )
            < 0.012
        )
        if oven_in or oven_out:
            oven = self.xyz["oven"]
            inside = target if oven_in else start
            gate = np.array([oven[0] + 0.055, oven[1] - 0.225, inside[2] + 0.010])
            front = gate + [0.050, -0.050, 0.018]
            over_door = np.array([front[0], front[1], oven[2] + 0.32])
            if oven_in:
                self.motion(name, a, start + UP * 0.096, self.rot[name])
                route = [
                    [start[0], start[1], over_door[2]],
                    [start[0], front[1], over_door[2]],
                    over_door,
                    front,
                    gate,
                    [gate[0], oven[1] - 0.173, gate[2]],
                    [inside[0], oven[1] - 0.173, gate[2]],
                    inside + UP * 0.010,
                    target,
                ]
            else:
                route = [
                    inside + UP * 0.010,
                    [inside[0], oven[1] - 0.173, gate[2]],
                    [gate[0], oven[1] - 0.173, gate[2]],
                    gate,
                    front,
                    over_door,
                    [target[0], front[1], over_door[2]],
                    [*target[:2], over_door[2]],
                    target,
                ]
            for waypoint in route:
                self.motion(name, a, waypoint, end)
        elif kind == "lamp" and support == "ring_stand":
            # Slide below the ring from the free side of the stand.
            lift = target[2] + 0.025
            self.motion(name, a, [*start[:2], lift], self.rot[name])
            self.motion(name, a, [*target[:2], lift], end)
            self.motion(name, a, target, end)
        else:
            lift = (
                0.17
                if kind in ("rod", "funnel", "test_tube", "centrifuge_tube")
                else 0.10
            )
            axis = self.rot[name].apply(UP) if kind == "centrifuge_tube" else UP
            approach = end.apply(UP) if kind == "centrifuge_tube" else UP
            entry = target + approach * lift
            clear = max(start[2] + lift, entry[2])
            if kind == "rod":
                clear = max(start[2], target[2] + ROD_LENGTH / 2 + 0.12)
                lift = max(0.025, clear - start[2])
                target = target + UP * 0.004
                entry = target + UP * 0.070
            departure = start + axis * lift
            if kind == "rod":
                # A vertical 30 cm rod must clear the tops of the neighbouring
                # graduated cylinders before sweeping sideways over the tray.
                tops = [
                    self.outlet(k)[2]
                    for k, v in self.assets.items()
                    if v.kind == "cylinder"
                ]
                clear = max([clear, *(h + ROD_LENGTH / 2 + 0.02 for h in tops)])
                self.motion(name, a, [*start[:2], clear], self.rot[name])
                self.motion(name, a, [*entry[:2], clear], self.rot[name], 0.70)
            else:
                self.motion(name, a, departure, self.rot[name])
                self.motion(name, a, [*departure[:2], clear], self.rot[name])
            self.motion(name, a, [*entry[:2], clear], end, 0.70)
            self.motion(name, a, entry, end)
            if kind == "bar" and key == "inside":
                release = self.outlet(support) + UP * 0.009
                self.motion(name, a, release, end)
                self.released(a)
                self.change(
                    0.18, lambda f: self.set_pose(name, blend(release, target, f), end)
                )
                self.supports[name] = support
                return
            self.motion(name, a, target, end)
        if support in self.assets:
            self.supports[name] = support
        self.released(a)

    def outlet(self, name):
        return self.world(name, (0, 0, HEIGHT.get(self.assets[name].kind, 0.12)))

    def pour(self, source, dest, fraction, arm, through=""):
        arm = self.selected_arm(arm, source)
        available = self.ml[source]
        if available <= 0 or not 0 < fraction <= 1:
            raise ValueError(f"Invalid transfer {source} -> {dest}")
        target = self.outlet(through or dest)
        rest = self.xyz[source].copy()
        self.held(source, arm)
        self.motion(source, arm, rest + UP * 0.09, self.rot[source])
        tilt_sign = 1 if rest[0] < target[0] else -1
        axis = rotation((0, tilt_sign * 105, 0))
        upright = rotation(self.assets[source].angle)
        offset = np.array([0.0, 0.0, HEIGHT[self.assets[source].kind]])
        # A broad rim and the foot of a long cylinder both sweep below the lip
        # while tipping. Keep them clear of low receivers and the tabletop.
        clearance = (
            0.105 if through or self.assets[dest].kind in ("beaker", "dish") else 0.045
        )
        lip = target + UP * clearance
        # Rotate at a lateral stand-off before bringing the tilted lip over the receiver.
        approach = target + [-tilt_sign * 0.125, 0, 0.105]
        high = max(rest[2] + 0.10, approach[2])
        self.motion(source, arm, [*rest[:2], high], upright)
        ready = rotation((0, tilt_sign * 60, 0))
        self.motion(source, arm, approach, ready, 0.80)
        self.motion(source, arm, lip - ready.apply(offset), ready, 0.57)
        self.motion(
            source, arm, lip - axis.apply(offset), axis, 0.55, pivot=(lip, offset)
        )
        received = self.ml[dest]
        mixed_color = (
            self.colors[dest] * received + self.colors[source] * available * fraction
        ) / (received + available * fraction)

        def flowing(f):
            poured = available * fraction * f
            self.ml[source] = available - poured
            self.ml[dest] = received + poured
            self.colors[dest] = blend(origin_color, mixed_color, f)
            self.stream = (lip.copy(), target.copy(), self.colors[source].copy())

        origin_color = self.colors[dest].copy()
        self.change(1.45, flowing)
        self.stream = None
        self.motion(
            source, arm, lip - ready.apply(offset), ready, 0.55, pivot=(lip, offset)
        )
        self.motion(source, arm, approach, ready)
        self.motion(source, arm, [*rest[:2], high], upright, 0.75)
        self.motion(source, arm, rest, upright)
        self.released(arm)
        if not math.isclose(
            available + received, self.ml[source] + self.ml[dest], abs_tol=1e-8
        ):
            raise RuntimeError("Liquid not conserved")
        self.value[f"fraction/{source}/{dest}"] = (self.ml[dest] - received) / available
        self.value[f"retained/{source}/{dest}"] = (self.ml[source] + self.ml[dest]) / (
            available + received
        )

    def stir(self, rod, vessel, arm, repetitions=2):
        if self.ml[vessel] <= 0:
            raise ValueError("Cannot stir an empty vessel")
        start = self.xyz[rod].copy()
        self.held(rod, arm)
        orient = rotation((0, -90, 0))
        center = self.xyz[vessel] + UP * (ROD_LENGTH / 2 + 0.027)
        safe = max(
            self.xyz[rod][2] + 0.16, self.outlet(vessel)[2] + ROD_LENGTH / 2 + 0.024
        )
        self.motion(rod, arm, [*start[:2], safe], self.rot[rod])
        self.motion(rod, arm, [*center[:2], safe], orient)
        self.motion(rod, arm, center, orient)

        def circle(f):
            a = f * math.tau * repetitions
            self.set_pose(
                rod, center + [0.014 * math.cos(a), 0.014 * math.sin(a), -0.017], orient
            )
            self.tcp[arm] = self.grip(rod)

        self.change(1.3, circle)
        self.motion(rod, arm, [*center[:2], safe], orient)
        self.value[f"mixed/{vessel}"] = 1

    def shake(self, name, arm):
        self.held(name, arm)
        p = self.xyz[name].copy()
        r = self.rot[name]
        raised = p + UP * 0.08
        self.motion(name, arm, raised, r)

        def swing(f):
            sine = math.sin(f * math.tau * 3)
            self.set_pose(
                name, raised + [0.032 * sine, 0, 0], rotation((0, 13 * sine, 0)) * r
            )
            self.tcp[arm] = self.grip(name)

        self.change(1.3, swing)
        self.motion(name, arm, p, r)
        self.released(arm)
        self.value[f"shaken/{name}"] = 1

    def hinge(self, name, part, target, arm, point):
        def location(angle):
            if part == "Door":
                pull = np.array(asset_anchor("oven", "door_pull")) + [0, 0, 0.057]
                return self.anchor(name, "door_hinge") + self.rot[name].apply(
                    rotation((0, 0, angle)).apply(pull)
                )
            if part == "Lid":
                pull = asset_anchor("centrifuge", "lid_pull")
                return self.anchor(name, "lid_hinge") + self.rot[name].apply(
                    rotation((angle, 0, 0)).apply(pull)
                )
            if part == "Knob":
                return self.xyz[name] + np.array([0.115, -0.216, 0.306])
            if part == "Valve":
                return self.xyz[name] + np.array([0.026, -0.034, 0.254])
            return self.anchor(name, point)

        key = f"{name}/{part}"
        origin = self.joints.get(key, 0.0)
        if part == "Door":
            orient = rotation((0, 62, 118))
            width, offset = 0.027, np.array([0.015, 0, 0])
        elif part == "Lid":
            orient = rotation((0, 25, 155))
            width, offset = 0.061, np.array([0.015, 0, 0])
        else:
            orient = rotation((0, 8, 90))
            width, offset = 0.04, np.array([0.0227, 0, 0])

        def approach(angle):
            if part == "Door":
                return rotation((0, 0, 0.35 * angle)) * orient
            if part == "Lid":
                return rotation((angle, 0, 0)) * orient
            return orient

        def tcp_at(angle):
            return location(angle) - approach(angle).apply(offset)

        tcp = tcp_at(origin)
        self.wrist(
            arm, tcp - approach(origin).apply([0.09, 0, 0]), approach(origin), 1, 0.7
        )
        self.hand(arm, tcp, 1, 0.4)
        self.hand(arm, tcp, width / (2 * FINGER_TRAVEL), 0.3)

        def update(f):
            angle = origin * (1 - f) + target * f
            self.joints[key] = angle
            self.tcp[arm] = tcp_at(angle)
            self.grasp_rot[arm] = approach(angle)

        self.change(0.75, update)
        self.released(arm)
        self.value[f"opened/{key}"] = max(
            self.value.get(f"opened/{key}", 0), abs(target)
        )
        self.value[f"joint/{key}"] = target
        self.value[f"joint_abs/{key}"] = abs(target)

    def press(self, name, part, arm, point):
        orient = rotation((0, 3, 90))
        if part == "Tare":
            normal = rotation((42, 0, 0)).apply(UP)
            orient = rotation((0, 48, 90))
            p = self.world(
                name, 1.38 * (np.array([0.075, -0.104, 0.040]) + 0.003 * normal)
            )
        else:
            normal = np.array([0, -1, 0])
            p = self.anchor(name, point)
        p = p - orient.apply([0.0232, 0, 0])
        self.wrist(arm, p + normal * 0.055, orient, 0.07, 0.60)
        self.hand(arm, p, 0.07, 0.4)
        key = f"{name}/{part}"

        def update(f):
            d = (0.0012 if part == "Tare" else 0.003) * math.sin(math.pi * f)
            self.joints[key] = d
            self.tcp[arm] = p + [0, d, 0]

        self.change(0.43, update)
        self.joints[key] = 0.0
        self.released(arm)
        self.value[f"pressed/{key}"] = 1

    def appearance(self, name, tag, color, seconds):
        start = self.colors[name].copy()

        def color_change(f):
            self.colors[name] = blend(start, color, f)
            self.value[f"progress/{name}"] = f

        self.change(seconds, color_change)
        self.value[f"seen/{name}/{tag}"] = 1

    def solids_transfer(self, boat, dest, count, arm):
        if self.solids.get(boat, 0) < count:
            raise ValueError("Insufficient solids")
        self.held(boat, arm)
        pose = self.xyz[boat].copy()
        target = self.outlet(dest) + [-0.018, 0, 0.038]
        high = max(pose[2], target[2]) + 0.07
        self.motion(boat, arm, [*pose[:2], high], self.rot[boat])
        self.motion(boat, arm, [*target[:2], high], rotation((0, 65, 0)))
        self.motion(boat, arm, target, rotation((0, 65, 0)))
        for _ in range(count):
            self.solids[boat] -= 1
            self.solids[dest] = self.solids.get(dest, 0) + 1
            self.change(0.12)
        self.motion(boat, arm, [*target[:2], high], self.rot[boat])
        self.motion(boat, arm, [*pose[:2], high], rotation((0, 0, 0)))
        self.motion(boat, arm, pose, rotation((0, 0, 0)))
        self.released(arm)

    def dose(
        self,
        spoon,
        source,
        dest,
        balance,
        target,
        arm,
        bowl_offset=None,
        surface_height=None,
    ):
        self.held(spoon, arm)
        dose = target / 3
        take = self.outlet(source) + [0, 0, 0.03]
        drop = self.xyz[dest] + UP * 0.06
        scoop_rot, drop_rot, return_rot = (
            rotation((0, angle, 0)) for angle in (-37, 49, 42)
        )
        return_pos = take
        if bowl_offset is not None:
            surface = self.xyz[source] + UP * surface_height
            scoop_rot = rotation((0, 18, 180))
            drop_rot = rotation((45, 10, 180))
            return_rot = rotation((35, 15, 180))
            take = surface - scoop_rot.apply(bowl_offset)
            drop = self.xyz[dest] + UP * 0.040 - drop_rot.apply(bowl_offset)
            return_pos = surface + UP * 0.015 - return_rot.apply(bowl_offset)
        for _ in range(3):
            self.motion(spoon, arm, take, scoop_rot, 0.48)
            self.powder[source] -= dose + 0.005
            self.powder[spoon] = dose + 0.005
            self.motion(spoon, arm, drop, drop_rot, 0.58)
            self.powder[spoon] -= dose
            self.powder[dest] = self.powder.get(dest, 0) + dose
            self.change(0.19)
            self.motion(spoon, arm, return_pos, return_rot, 0.50)
            self.powder[source] += self.powder.pop(spoon)
        self.released(arm)

    def do(self, action):
        op, *args = action
        self.phase = "/".join([op, str(args[0])])
        first = len(self.frames)
        if op == "move":
            self.dock(*args)
        elif op == "pour":
            self.pour(*args)
        elif op == "mix":
            self.stir(*args)
        elif op == "shake":
            self.shake(*args)
        elif op == "actuate":
            self.hinge(*args)
        elif op == "press":
            self.press(*args)
        elif op == "tare":
            name, arm = args
            self.press(name, "Tare", arm, "tare")
            self.tare_offset[name] = self.balance(name)
            self.value[f"tare/{name}"] = int(self.tare_offset[name] > 0)
            self.change(0.35)
        elif op == "dose":
            self.dose(*args)
        elif op == "solids":
            self.solids_transfer(*args)
        elif op == "appearance":
            self.appearance(*args)
        elif op == "reaction":
            name, bath, tag, color, seconds = args
            if np.linalg.norm(self.xyz[name] - self.anchor(bath, "center")) > 0.01:
                raise ValueError("Tube is outside the simulated bath")
            self.appearance(name, tag, color, seconds)
        elif op == "titrate":
            source, dest, amount, color = args
            if self.joints.get(f"{source}/Valve", 0) < 60 or self.ml[source] < amount:
                raise ValueError("Titration requires an open valve and liquid")
            available = self.ml[source]
            received = self.ml[dest]
            origin_color = self.colors[dest].copy()
            start = self.anchor(source, "nozzle")
            end = self.outlet(dest)

            def update(f):
                self.ml[source] = available - f * amount
                self.ml[dest] = received + f * amount
                self.colors[dest] = blend(
                    origin_color, color, max(0.0, (f - 0.70) / 0.30)
                )
                self.stream = (start, end, self.colors[source].copy())
                self.value[f"progress/{dest}"] = f

            self.change(2.2, update)
            self.stream = None
            self.change(0.45)
        elif op == "dip":
            rod, vial, flask, arm = args
            self.held(rod, arm)
            orient = rotation((0, -88, 0))
            safe = (
                max(self.outlet(name)[2] for name in (vial, flask))
                + ROD_LENGTH / 2
                + 0.04
            )
            self.motion(rod, arm, [*self.xyz[rod][:2], safe + 0.04], self.rot[rod])
            for name in (vial, flask):
                self.motion(rod, arm, [*self.xyz[name][:2], safe], orient)
                self.motion(
                    rod,
                    arm,
                    self.xyz[name]
                    + UP * (ROD_LENGTH / 2 + (0.032 if name == flask else 0.011)),
                    orient,
                    0.55,
                )
                self.change(0.35)
                self.motion(rod, arm, [*self.xyz[name][:2], safe], orient)
            self.colors[flask] = self.colors[vial].copy()
            self.value[f"dipped/{rod}/{vial}"] = 1
        elif op == "nudge":
            name, arm, shift, angle = args
            self.held(name, arm)
            self.motion(name, arm, self.xyz[name] + shift, rotation(angle), 0.68)
            self.value[f"tilted/{name}"] = abs(angle[1])
        elif op == "hold":
            self.held(*args)
        elif op == "release":
            self.released(*args)
        else:
            raise ValueError(f"Unknown operation {op}")
        self.events.append(
            {
                "phase": self.phase,
                "first_frame": first,
                "last_frame": len(self.frames) - 1,
            }
        )

    def finish(self):
        self.phase = "settle"
        for arm, p in self.rest.items():
            self.hand(arm, p, 1.0)
        self.change(0.65)

    def measure(self, key):
        category, *args = key.split("/")
        if category == "at":
            name, target, anchor = args
            return int(
                np.linalg.norm(self.xyz[name] - self.anchor(target, anchor)) < 0.010
            )
        if category == "grams":
            return max(0.0, self.balance(args[0]) - self.tare_offset.get(args[0], 0.0))
        if category == "ml":
            return self.ml[args[0]]
        if category == "solids":
            return self.solids.get(args[0], 0)
        if category == "upright":
            return float(
                np.degrees(np.arccos(np.clip(self.rot[args[0]].apply(UP) @ UP, -1, 1)))
            )
        if category == "separation":
            return float(np.linalg.norm(self.xyz[args[0]] - self.xyz[args[1]]))
        if key == "lid_error_from_vertical":
            return abs(90 - self.value.get("opened/centrifuge/Lid", 0))
        if key == "rotor_separation":
            center = self.xyz["centrifuge"]
            a, b = (
                self.xyz[name][:2] - center[:2] for name in ("sample", "balance_tube")
            )
            return float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1
                        )
                    )
                )
            )
        return self.value.get(key, 0.0)
