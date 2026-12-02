"""Sample the demonstrated flask mouth in the frame of a measured receiver mouth.

All origins are the centers of the two inner openings. Columns of each homogeneous
transform are the frame axes. Axis z is the outward opening normal. The two x axes
fix an explicit gauge for circular openings, not a measured rotation about a rim.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

DEFAULT_TAPE = Path(__file__).with_name('pour-profile.npz')


def unit(vector):
    value = np.asarray(vector, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all() or np.linalg.norm(value) < 1e-9:
        raise ValueError('Expected one finite, nonzero 3-vector')
    return value / np.linalg.norm(value)


def mouth_frame(center, normal, x_direction):
    """Build a right-handed frame with its origin in meters at an observed opening."""
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('Expected a finite mouth center in meters')
    normal = unit(normal)
    heading = unit(x_direction)
    x = unit(heading - normal * (heading @ normal))
    out = np.eye(4)
    out[:3, :3] = np.column_stack([x, np.cross(normal, x), normal])
    out[:3, 3] = center
    return out


def receiver_anchor(center, normal, *, up=(0., 0., 1.), x_direction=None):
    """For a tilted receiver the demo x axis is normal cross gravity-up at entry.

    An application can instead supply the intended horizontal heading as x_direction.
    Keep the chosen heading through playback when refreshing a live receiver frame.
    """
    normal = unit(normal)
    heading = np.cross(normal, unit(up)) if x_direction is None else x_direction
    return mouth_frame(center, normal, heading)


class MouthTrajectory:
    def __init__(self, path=DEFAULT_TAPE):
        with np.load(path, allow_pickle=False) as profile:
            self.seconds = profile["seconds"]
            self.relative = profile["receiver_T_flask"]
            self.reference_entry = profile["reference_entry"]
            self.return_start = int(profile["return_start_index"].item())
        if (self.seconds.ndim != 1 or len(self.seconds) < 2 or self.seconds[0] != 0
                or not np.all(np.diff(self.seconds) > 0)
                or self.relative.shape != (len(self.seconds), 4, 4)
                or not np.isfinite(self.relative).all() or self.reference_entry.shape != (4, 4)
                or not 0 <= self.return_start < len(self.seconds)):
            raise ValueError("Invalid relative opening motion profile")
        self._rotation = Slerp(self.seconds, Rotation.from_matrix(self.relative[:, :3, :3]))

    def relative_at(self, seconds):
        t = float(seconds)
        if not np.isfinite(t) or not self.seconds[0] <= t <= self.seconds[-1]:
            raise ValueError(f"Time must be between 0 and {self.seconds[-1]:.6f} seconds")
        out = np.eye(4)
        out[:3, :3] = self._rotation(t).as_matrix()
        for axis in range(3):
            out[axis, 3] = np.interp(t, self.seconds, self.relative[:, axis, 3])
        return out
