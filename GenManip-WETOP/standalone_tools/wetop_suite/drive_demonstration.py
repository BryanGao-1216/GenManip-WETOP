"""Calibrated Lift2 motor commands recorded during successful rigid-body trials."""

from pathlib import Path

import numpy as np


class DriveDemonstration:
    period = 3

    def __init__(self, robot, indices, rows):
        self.sample_ticks = rows[:, 0].astype(int)
        self.targets = rows[:, 1:]
        self.command = robot.get_joint_positions().copy()
        self.mobile = np.array(
            [robot.dof_names.index(f"mobile_translate_{a}") for a in "xy"]
        )
        self.indices = np.r_[indices["left"], indices["right"], self.mobile[::-1]]
        self.details = {}

    @classmethod
    def load(cls, robot, indices, task, frame_count):
        with np.load(
            Path(__file__).with_name("drive_demonstrations.npz"), allow_pickle=False
        ) as data:
            key = f"task_{task}"
            if key not in data:
                return None
            rows = data[key]
        if (
            rows.shape != (frame_count, 19)
            or not np.isfinite(rows).all()
            or rows[0, 0] != 0
            or np.any(np.diff(rows[:, 0]) <= 0)
        ):
            raise ValueError(f"Invalid physical drive demonstration for task {task}")
        return cls(robot, indices, rows)

    def timing(self, stride):
        ticks = np.arange(self.sample_ticks[-1] + stride)
        return np.interp(
            ticks, self.sample_ticks, np.arange(len(self.targets))
        ), self.sample_ticks

    def step(self, t, grips):
        lo = int(t)
        hi = min(lo + 1, len(self.targets) - 1)
        self.command[self.indices] = self.targets[lo] + (t - lo) * (
            self.targets[hi] - self.targets[lo]
        )
        return self.command


class DemonstratedApproach:
    """Join a measured instrument setup to the Cartesian operations at a released rest pose."""

    def __init__(self, motion, setup, last_frame):
        self.motion = motion
        self.setup = setup
        self.last_frame = last_frame
        self.period = 3
        self.command = setup.command
        self.mobile = setup.mobile
        self.details = {}

    def timing(self, stride):
        first, first_ticks = self.setup.timing(stride)
        second, second_ticks = self.motion.timing(stride)
        split = self.last_frame + 1
        a, b = first_ticks[split], second_ticks[split]
        return np.r_[first[:a], second[b:]], [
            *first_ticks[:split],
            *(np.asarray(second_ticks[split:]) + a - b),
        ]

    def step(self, t, grips):
        active = self.setup if t < self.last_frame + 1 else self.motion
        self.command = active.step(t, grips)
        self.details = active.details
        return self.command
