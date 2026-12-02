"""Estimate target geometry in the Lift2 shoulder frame from calibrated RGB and static model dimensions."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from wetop_asset_parts import _catalog, tokens

GRID = 0.004


def profile_for(description, template, length, error):
    words = set(tokens(description))
    candidates = []
    for model in _catalog():
        profile = model.get("axial_envelope")
        if not profile or model["source_role"] != "object_model":
            continue
        if abs(profile["length_m"] - length) > 0.10 * length + error:
            continue
        if template:
            if model["id"] == template:
                return model["id"], profile
            continue
        labels = set(tokens(model["id"] + " " + model["name_zh"]))
        score = len(words & labels)
        if score:
            candidates.append((score, model["id"], profile))
    candidates.sort(key=lambda c: -c[0])
    if candidates and (len(candidates) == 1 or candidates[0][0] > candidates[1][0]):
        return candidates[0][1:]
    return None


class AxialTarget:
    """Union of the template's conservative circular slabs, registered to two visible ends."""

    def __init__(self, name, profile, base, mouth, error):
        self.source = name
        self.anchors = np.array([base["center_xyz"], mouth["center_xyz"]])
        direction = self.anchors[1] - self.anchors[0]
        length = np.linalg.norm(direction)
        self.axis = direction / length
        self.length = length
        self.end_errors = np.array([base["uncertainty_m"], mouth["uncertainty_m"]])
        self.error = error
        radii = np.array(profile["radii_m"])
        measured = np.array([base["radius_m"], mouth["radius_m"]])
        forward = np.abs(measured - radii[[0, -1]]).sum()
        reverse = np.abs(measured - radii[[-1, 0]]).sum()
        if reverse + 2 * error < forward:
            radii = radii[::-1]
        elif abs(reverse - forward) <= 2 * error:
            # Both directions are consistent with the observed ends.
            radii = np.maximum(radii, radii[::-1])
        cuts = np.r_[0, 1 + np.flatnonzero(np.diff(radii)), len(radii)]
        bounds = cuts * length / len(radii)
        self.bands = tuple(zip(bounds[:-1], bounds[1:], radii[cuts[:-1]]))

    def uncertainty_at(self, points):
        fraction = np.clip(((points - self.anchors[0]) @ self.axis) / self.length, 0, 1)
        return self.end_errors[0] * (1 - fraction) + self.end_errors[1] * fraction

    def distance(self, points):
        v = np.asarray(points) - self.anchors[0]
        height = np.einsum("...i,i->...", v, self.axis)
        radius = np.sqrt(np.maximum(0.0, np.einsum("...i,...i->...", v, v) - height**2))
        nearest = np.full(height.shape, np.inf)
        for low, high, size in self.bands:
            cap = np.maximum(low - height, height - high)
            wall = radius - size
            dist = np.hypot(np.maximum(cap, 0), np.maximum(wall, 0)) + np.minimum(np.maximum(cap, wall), 0)
            nearest = np.minimum(nearest, dist)
        return nearest


def from_track(reading, description, template=None):
    if not reading or reading.get("status") != "tracked" or reading.get("carried"):
        return None
    ends = [reading.get(k) or {} for k in ("base", "mouth")]
    for end in ends:
        if len(end.get("views", {})) < 2 or end.get("source") not in (None, "rgb", "base_length_and_rgb"):
            return None
        if not all(k in end for k in ("center_xyz", "radius_m", "uncertainty_m")):
            return None
    base, mouth = ends
    error = max(float(end["uncertainty_m"]) for end in ends)
    length = np.linalg.norm(np.subtract(mouth["center_xyz"], base["center_xyz"]))
    if not np.isfinite(length + error) or length <= 0 or not 0 < error < 0.044:
        return None
    result = profile_for(description, template, length, error)
    return AxialTarget(*result, base, mouth, error) if result else None


class SilhouetteTarget:
    """Occupied voxels of a bounded, instance-matched multi-view visual hull."""

    source = "rgb_silhouettes"

    def __init__(self, points, error):
        self.tree = cKDTree(points)
        self.error = error
        self.anchors = np.array([points.min(axis=0), points.max(axis=0), points.mean(axis=0)])

    def distance(self, points):
        return self.tree.query(points)[0] - np.sqrt(3) * GRID / 2

    def uncertainty_at(self, points):
        return np.full(np.shape(points)[:-1], self.error)


def from_silhouettes(sight, frame, description, goal):
    if sight.rig is None:
        return None
    located = sight.instance_regions(frame, description)
    if located and located["status"] == "reobserve":
        return None
    rays, scales, silhouettes = [], [], []
    for name, view in sight.rig.views(frame).items():
        silhouette = sight.instance_mask(frame, description, name, min_score=.25)
        if silhouette is None:
            continue
        mask = cv2.dilate(silhouette.astype("uint8"), np.ones((3, 3), np.uint8))
        row, col, depth = view.project(goal)
        r, c = int(round(float(row))), int(round(float(col)))
        h, w = mask.shape
        visible = depth > 0 and 0 <= r < h and 0 <= c < w
        if visible and mask[r, c]:
            ray = goal - view.pos
            rays.append(ray / np.linalg.norm(ray))
            scales.append(float(depth) / min(view.fx, view.fy))
        elif not located:
            continue
        elif visible:
            # The chosen grasp point contradicts a current identified silhouette.
            return None
        silhouettes.append((view, mask))
    if len(rays) < 2:
        return None
    separation = max(np.linalg.norm(np.cross(a, b)) for i, a in enumerate(rays) for b in rays[i + 1 :])
    error = 2 * max(scales) / max(0.01, separation) + GRID / 2
    if separation < 0.25 or error >= 0.044:
        return None
    # A goal near the middle of a tall object can be more than 128 mm from an end.
    # Expand only faces still touching occupied voxels. Never return a clipped hull.
    center = np.round(goal / GRID) * GRID
    lower, upper = np.full(3, -32), np.full(3, 32)
    for _ in range(3):
        axes = [np.arange(a, b + 1) for a, b in zip(lower, upper)]
        voxels = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        points = center + GRID * voxels
        keep = points[:, 2] >= sight.rig.table_z - GRID
        voxels, points = voxels[keep], points[keep]
        for view, mask in silhouettes:
            rows, cols, depth = view.project(points)
            rr, cc = np.rint(rows).astype(int), np.rint(cols).astype(int)
            h, w = mask.shape
            inside = (depth > 0) & (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            # Outside the field of view, a connected silhouette can extend only
            # through a border that it touches. This includes partially visible wrists.
            keep = (((rr < 0) & mask[0].any()) | ((rr >= h) & mask[-1].any()) |
                    ((cc < 0) & mask[:, 0].any()) | ((cc >= w) & mask[:, -1].any()))
            if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                keep |= depth <= 0
            keep[inside] = mask[rr[inside], cc[inside]].astype(bool)
            points, voxels = points[keep], voxels[keep]
            if len(points) < 8:
                return None
        lo, hi = voxels.min(axis=0) == lower, voxels.max(axis=0) == upper
        if not (lo.any() or hi.any()):
            return SilhouetteTarget(points, error)
        lower -= 16 * lo
        upper += 16 * hi
    return None
