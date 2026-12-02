"""Locate a rigidly held feature using calibrated RGB taken at different wrist poses."""

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from httpx import TransportError
from scipy.spatial.transform import Rotation

from pyrualean.hosts.robodojo_sight import View
from pyrua_lift2_collision import loaded_jaw
from pyrua_lift2_multiview import fit_center, native_point, reprojection
from uni_robot_agent.services.perception.client import TextQuery


VISUAL_REFRESH_STEPS = 160


def wrist_matrix(wrist):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(wrist["quaternion_wxyz"], scalar_first=True).as_matrix()
    pose[:3, 3] = wrist["position"]
    return pose


def apply_pose(pose, xyz):
    return pose[:3, :3] @ xyz + pose[:3, 3]


@dataclass
class Snapshot:
    tick: int
    views: dict
    wrists: dict
    images: dict

    @classmethod
    def capture(cls, frame, views):
        images = {}
        for name, rgb in frame.images.items():
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            ok, encoded = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise ValueError("Could not retain RGB luminance")
            images[name] = encoded
        return cls(frame.tick, views, {arm: wrist_matrix(w) for arm, w in frame.wrists.items()}, images)

    def gray(self, camera):
        return cv2.imdecode(self.images[camera], cv2.IMREAD_GRAYSCALE)

    def relative_view(self, rig, arm, camera):
        view = self.views[camera]
        return View(rig.cameras[camera][0], np.linalg.solve(self.wrists[arm], view.pose), view.shape)


def flow_pixel(before, after, rc, radius):
    """Track the neighbourhood surrounding a part centre, including an untextured centre."""
    if before.shape != after.shape:
        return None
    xy = np.asarray(rc[::-1], np.float32)
    lo = np.maximum(0, np.floor(xy - radius).astype(int))
    hi = np.minimum(before.shape[::-1], np.ceil(xy + radius + 1).astype(int))
    patch = before[lo[1] : hi[1], lo[0] : hi[0]]
    if min(patch.shape) < 8:
        return None
    points = cv2.goodFeaturesToTrack(patch, 64, 0.008, 3, blockSize=5)
    if points is None or len(points) < 5:
        return None
    points += lo.astype(np.float32)
    params = dict(winSize=(19, 19), maxLevel=3)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **params)
    reverse, back, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **params)
    cycle = np.linalg.norm(reverse - points, axis=2).ravel()
    valid = ok.ravel().astype(bool) & back.ravel().astype(bool) & (cycle <= 1.25)
    if valid.sum() < 5:
        return None
    old = points[valid, 0]
    new = moved[valid, 0]
    affine, inliers = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC, ransacReprojThreshold=1.8)
    if affine is None or inliers.sum() < max(5, 0.65 * len(old)):
        return None
    support = cv2.convexHull(old[inliers.ravel().astype(bool)])
    if cv2.pointPolygonTest(support, tuple(map(float, xy)), True) < -radius * 0.25:
        return None
    scale = np.linalg.norm(affine[:, 0])
    result = affine[:, :2] @ xy + affine[:, 2]
    if not 0.75 <= scale <= 1.30 or np.any(result < 1) or np.any(result >= np.asarray(after.shape[::-1]) - 1):
        return None
    return result[::-1]


def match_patch(before, after, rc, radius, near=None):
    """Choose a unique translation of the local texture when a smooth boundary has few corners."""
    xy = np.asarray(rc[::-1], dtype=float)
    size = (2 * radius + 1, 2 * radius + 1)
    if np.any(xy - radius < 0) or np.any(xy + radius >= np.array(before.shape[::-1]) - 1):
        return None
    patch = cv2.getRectSubPix(before, size, tuple(xy))
    if np.std(patch) < 3.0:
        return None
    middle = xy if near is None else np.asarray(near)[::-1]
    lo = np.maximum(0, np.floor(middle - 3 * radius).astype(int))
    hi = np.minimum(after.shape[::-1], np.ceil(middle + 3 * radius + 1).astype(int))
    if np.any(hi - lo < 2 * radius + 1):
        return None
    scores = cv2.matchTemplate(after[lo[1] : hi[1], lo[0] : hi[0]], patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, peak = cv2.minMaxLoc(scores)
    y, x = np.ogrid[: scores.shape[0], : scores.shape[1]]
    other = (x - peak[0]) ** 2 + (y - peak[1]) ** 2 > max(6.0, radius * 0.38) ** 2
    if best < 0.73 or (np.any(other) and best - scores[other].max() < 0.065):
        return None
    return (lo + peak + radius)[::-1].astype(float)


def track_pixel(before, after, rc, radius):
    where = flow_pixel(before, after, rc, radius)
    if where is None:
        where = match_patch(before, after, rc, radius)
        if where is not None:
            back = match_patch(after, before, where, radius)
            if back is None or np.linalg.norm(back - rc) > 2.0:
                return None
    return where


def ray_search(first, other, rc):
    """Project the possible depths of this feature into a past RGB in the same grip."""
    ray = first.rays(*rc)
    ray /= np.linalg.norm(ray)
    along = -first.pos @ ray
    closest = first.pos + along * ray
    # This bounds the optical search, not the contact or motion workspace.
    reach_sq = 0.56**2 - closest @ closest
    if reach_sq <= 0 or along + np.sqrt(reach_sq) <= 0.02:
        return None
    reach = np.sqrt(reach_sq)
    points = first.pos + np.linspace(max(0.02, along - reach), along + reach, 61)[:, None] * ray
    r, c, depth = other.project(points)
    good = depth > 0.03
    if np.count_nonzero(good) < 2:
        return None
    towards = closest - other.pos
    sine = np.linalg.norm(np.cross(ray, towards)) / max(1.0e-8, np.linalg.norm(towards))
    return sine, np.column_stack((c[good], r[good]))[[0, -1]]


def epipolar_pixel(before, after, rc, radius, endpoints):
    """Find a distinctive patch *in the image* along the finite epipolar strip."""
    xy = np.asarray(rc[::-1], dtype=float)
    if np.any(xy - radius < 0) or np.any(xy + radius >= np.array(before.shape[::-1]) - 1):
        return None
    side = 2 * radius + 1
    patch = cv2.getRectSubPix(before, (side, side), tuple(xy))
    if np.std(patch) < 3:
        return None
    endpoints = np.rint(np.clip(endpoints, -1.0e6, 1.0e6)).astype(int)
    visible, a, b = cv2.clipLine(
        (0, 0, after.shape[1], after.shape[0]), tuple(endpoints[0]), tuple(endpoints[1])
    )
    if not visible:
        return None
    lo = np.maximum(0, np.minimum(a, b) - 2 * radius)
    hi = np.minimum(after.shape[::-1], np.maximum(a, b) + 2 * radius + 1)
    search = after[lo[1] : hi[1], lo[0] : hi[0]]
    scores = np.full(search.shape, -1.0, np.float32)
    band = np.zeros(search.shape, np.uint8)
    cv2.line(band, tuple(a - lo), tuple(b - lo), 1, 17)
    for scale in (0.85, 1.0, 1.15):
        r = round(radius * scale)
        if min(search.shape) < 2 * r + 1:
            continue
        template = cv2.resize(patch, (2 * r + 1, 2 * r + 1))
        inner = scores[r:-r, r:-r]
        np.maximum(inner, cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED), out=inner)
    scores[band == 0] = -1
    _, peak, _, at = cv2.minMaxLoc(scores)
    yy, xx = np.ogrid[: scores.shape[0], : scores.shape[1]]
    alternatives = (xx - at[0]) ** 2 + (yy - at[1]) ** 2 > max(7.0, radius * 0.45) ** 2
    if peak < 0.55 or (np.any(alternatives) and peak - float(scores[alternatives].max()) < 0.075):
        return None
    return (lo + at)[::-1].astype(float)


def contour_pixel(gray, rc, offsets):
    """Measure a held part's outer contour in its own wrist camera despite changing interior colour."""
    xy = np.asarray(rc)[::-1]
    span = np.ptp(offsets, axis=0).max()
    search = int(np.clip(span * 0.25, 10, 32))
    lo = np.maximum(0, np.floor(xy + offsets.min(0) * 1.15 - search - 4).astype(int))
    hi = np.minimum(gray.shape[::-1], np.ceil(xy + offsets.max(0) * 1.15 + search + 5).astype(int))
    if np.any(hi - lo < 8):
        return None
    crop = gray[lo[1] : hi[1], lo[0] : hi[0]]
    edges = cv2.Canny(cv2.GaussianBlur(crop, (3, 3), 0.7), 16, 45, L2gradient=True)
    distance = cv2.distanceTransform(1 - (edges > 0).astype("uint8"), cv2.DIST_L2, 3)
    dx, dy = np.meshgrid(np.arange(-search, search + 1, 2), np.arange(-search, search + 1, 2))
    centers = xy - lo + np.column_stack((dx.ravel(), dy.ravel()))
    losses, scales = [], (0.88, 1.0, 1.12)
    for scale in scales:
        points = np.rint(centers[:, None] + offsets * scale).astype(int)
        out = np.any((points < 0) | (points >= (hi - lo)), axis=2)
        xx, yy = np.clip(points, 0, hi - lo - 1).transpose(2, 0, 1)
        residual = np.where(out, 7.0, np.minimum(distance[yy, xx], 7.0))
        # An isolated line crossing the centre cannot support a whole part boundary.
        losses.append(residual.mean(axis=1))
    losses = np.stack(losses)
    s, i = np.unravel_index(losses.argmin(), losses.shape)
    separate = np.linalg.norm(centers - centers[i], axis=1) > max(6.0, 0.08 * span)
    if losses[s, i] > 2.1 or (separate.any() and losses[:, separate].min() - losses[s, i] < 0.6):
        return None
    return (centers[i] + lo)[::-1], scales[s]


@dataclass
class Part:
    name: str
    local: np.ndarray
    error: float
    anchor_tick: int
    last_visual: int
    reference: Snapshot
    appearance: dict
    confirmed: bool
    initial_world: np.ndarray
    previous_world: np.ndarray
    checked_tick: int
    semantic_tick: int
    conflict_tick: int | None = None
    travel: float = 0.0
    calibration_views: tuple = ()
    direct_views: tuple = ()


@dataclass
class Grip:
    since: int | None = None
    sliders: np.ndarray | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=96))
    keyframes: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict)
    invalidations: dict = field(default_factory=dict)
    selected: str | None = None
    selected_camera: str = "overlook"
    last_attempt: int = -1
    last_reason: str | None = None
    visual_samples: dict = field(default_factory=dict)

    def clear(self, reason):
        self.invalidations.update(dict.fromkeys(self.parts, reason))
        if self.selected is not None:
            self.invalidations[self.selected] = reason
        self.since = self.sliders = None
        self.history.clear()
        self.keyframes.clear()
        self.visual_samples.clear()
        self.parts.clear()
        self.last_attempt = -1
        self.last_reason = None

    def remember_pixel(self, snap, arm, camera, rc):
        """Store direct feature detections from materially different views of this grip."""
        bank = self.visual_samples.setdefault(camera, [])
        pose = np.linalg.solve(snap.wrists[arm], snap.views[camera].pose)
        # A stationary camera seeing another object in the ROI must not accumulate votes.
        similar = [i for i, (p, _, _) in enumerate(bank)
                   if np.linalg.norm(p[:3, 3] - pose[:3, 3]) < .015 and
                   np.linalg.norm(p[:3, :3] - pose[:3, :3]) < .10]
        if similar:
            bank.pop(similar[-1])
        bank.append((pose, snap, rc))
        if len(bank) > 12:
            poses = np.array([p[:3].ravel() for p, _, _ in bank])
            distances = np.linalg.norm(poses[:, None] - poses, axis=2)
            np.fill_diagonal(distances, np.inf)
            del bank[np.argmin(distances.min(axis=1))]

    def retain(self, snap, arm):
        self.history.append(snap)
        # The other wrist may move for hundreds of steps while this object is stationary.
        # Preserve earlier baselines for each observing camera independently of the recent buffer.
        for camera, view in snap.views.items():
            bank = self.keyframes.setdefault(camera, [])
            pose = np.linalg.solve(snap.wrists[arm], view.pose)
            if any(
                np.linalg.norm(p[:3, 3] - pose[:3, 3]) < 0.025
                and np.linalg.norm(p[:3, :3] - pose[:3, :3]) < 0.12
                for p, _ in bank
            ):
                continue
            bank.append((pose, snap))
            if len(bank) > 16:
                poses = np.array([p[:3, :].ravel() for p, _ in bank])
                distances = np.linalg.norm(poses[:, None] - poses, axis=2)
                np.fill_diagonal(distances, np.inf)
                del bank[np.argmin(distances.min(axis=1))]


class HeldParts:
    def __init__(self, sight):
        self.sight = sight
        self.episode = self.tick = None
        self.grips = {arm: Grip() for arm in ("left", "right")}

    def _sync_episode(self, frame):
        if frame.episode != self.episode or (self.tick is not None and frame.tick < self.tick):
            self.grips = {arm: Grip() for arm in self.grips}
            self.episode, self.tick = frame.episode, None

    def select(self, frame, part, arm, camera=None, *, if_unset=False):
        """Register a requested feature even before this hand has closed."""
        if arm not in self.grips or not isinstance(part, str) or not part.strip():
            raise ValueError("Supply a held part description, its holding arm and a calibrated camera")
        self._sync_episode(frame)
        grip = self.grips[arm]
        if if_unset and grip.selected is not None:
            return grip.selected
        cameras = self.sight.rig.cameras
        if camera is None:
            camera = grip.selected_camera if grip.selected_camera in cameras else next(iter(cameras))
        if camera not in cameras:
            raise ValueError("Choose a calibrated camera for the feature")
        name = part.strip()
        if grip.selected != name:
            grip.visual_samples.clear()
            grip.last_attempt = -1
            grip.last_reason = None
        grip.selected, grip.selected_camera = name, camera
        return name

    def capture(self, frame, commands):
        """Consume acknowledged finger targets and the RGB/wrist readback at their final tick."""
        self._sync_episode(frame)
        if frame.tick == self.tick:
            return
        self.tick = frame.tick
        targets = np.asarray(commands)
        poses = {arm: wrist_matrix(w) for arm, w in frame.wrists.items()}
        saved = None
        for i, (arm, grip) in enumerate(self.grips.items()):
            sliders = np.asarray(frame.wrists[arm]["sliders_m"])
            jaw = targets[:, i]
            if not loaded_jaw(sliders, jaw[-1]):
                if grip.since is not None:
                    grip.clear("grip_released")
                continue
            if grip.sliders is not None:
                if np.max(np.abs(grip.sliders - sliders)) > 0.003:
                    grip.clear("finger_opening_changed")
                elif np.any(jaw >= grip.sliders - 0.0015):
                    grip.clear("grip_command_reopened")
            if grip.since is None:
                grip.since, grip.sliders = frame.tick, sliders.copy()
            if frame.tick - grip.since < 10 or not frame.images:
                continue
            due = False
            if grip.selected is not None and (grip.last_attempt < 0 or frame.tick - grip.last_attempt >= 35):
                current = self.reading(frame, arm, grip.selected)
                due = current["center_xyz"] is None or current.get("visual_refresh_due", False)
            last = grip.history[-1] if grip.history else None
            if last:
                elapsed = frame.tick - last.tick
                # Both wrists are possible observers. Preserve a useful baseline across a long pause.
                changed = any(
                    np.linalg.norm(p[:3, 3] - last.wrists[a][:3, 3]) > 0.003
                    or np.linalg.norm(p[:3, :3] - last.wrists[a][:3, :3]) > 0.045
                    for a, p in poses.items()
                )
                keep = elapsed >= 5 and (changed or elapsed >= 100)
                if not keep and not due and not any(frame.tick - p.checked_tick >= 10 for p in grip.parts.values()):
                    continue
            if saved is None:
                saved = Snapshot.capture(frame, self.sight.rig.views(frame))
            if last is None or keep:
                grip.retain(saved, arm)
            for part in list(grip.parts.values()):
                self.check_visual(grip, part, saved, frame, arm)
                if not grip.parts:
                    break
            if due and grip.history and self.reading(frame, arm, grip.selected).get("reason") != "visual_disagreement":
                self.observe(frame, grip.selected, arm, grip.selected_camera)

    def check_visual(self, grip, part, snap, frame, arm):
        if snap.tick <= part.checked_tick:
            return
        part.checked_tick = snap.tick
        expected = apply_pose(snap.wrists[arm], part.local)
        part.travel += float(np.linalg.norm(expected - part.previous_world))
        part.previous_world = expected
        supports = conflicts = 0
        follows = False
        for camera, (rc, radius, bias, outline) in part.appearance.items():
            view = snap.views[camera]
            pixel, visible = reprojection(view, expected)
            if not visible:
                continue
            # Wrist prediction only selects the search region. Confirm appearance against the
            # original RGB, rather than integrating reflections or background optical flow.
            gray = snap.gray(camera)
            edge = contour_pixel(gray, pixel + bias, outline) if outline is not None else None
            # A transparent part often has two concentric edges. A different inner
            # edge alone does not establish motion toward the camera.
            actual = edge[0] if edge is not None and edge[1] == 1.0 else None
            if actual is None and edge is None:
                actual = match_patch(part.reference.gray(camera), gray, rc, radius, pixel + bias)
            size_changed = False
            if (
                outline is not None
                and actual is None
                and snap.tick - part.last_visual >= 25
                and snap.tick - part.semantic_tick >= 25
            ):
                part.semantic_tick = snap.tick
                fresh = self.seed(frame, arm, part.name, camera, view)
                if fresh is not None:
                    curve = fresh[2]
                    reference = outline + np.asarray(rc)[::-1]
                    ratio = np.ptp(curve, axis=0) / np.maximum(1.0, np.ptp(reference, axis=0))
                    if np.all((ratio > 0.65) & (ratio < 1.5)):
                        # The interior of a mask can change colour or become partial.
                        # Recheck the two extremities along each native image axis.
                        displacement = (
                            (curve.min(0) - reference.min(0)) + (curve.max(0) - reference.max(0))
                        ) / 2
                        actual = np.asarray(rc) + displacement[::-1]
                        size_changed = bool(np.all(ratio < 0.88) or np.all(ratio > 1.12))
            if actual is None:
                continue
            tolerance_px = max(6.0, 0.18 * radius)
            if outline is not None:
                # In an eye-in-hand close-up a small, unresolved displacement can be
                # many pixels. The patch search window is capped for cost; the feature
                # diameter and metric calibration precision bound the slip test instead.
                depth = view.project(expected)[2]
                diameter = np.ptp(outline, axis=0).max()
                metric_px = part.error * min(view.fx, view.fy) / depth
                tolerance_px = max(tolerance_px, min(.10 * diameter, metric_px))
            if np.linalg.norm(actual - pixel - bias) > tolerance_px or size_changed:
                conflicts += 1
            else:
                supports += 1
                fixed_rc, fixed_visible = reprojection(view, part.initial_world)
                follows |= not fixed_visible or np.linalg.norm(actual - fixed_rc - bias) > 8.0
        if conflicts:
            self.disagreement(grip, part, snap.tick)
            return
        if supports:
            part.conflict_tick = None
            part.confirmed = part.confirmed or bool(follows)
            part.last_visual = snap.tick

    @staticmethod
    def disagreement(grip, part, tick):
        if part.conflict_tick is not None and part.conflict_tick != tick:
            grip.clear("visual_slip")
        else:
            part.conflict_tick = tick

    def seed(self, frame, arm, name, camera, view):
        """Local semantic selection near the held object; clipped or competing islands are ambiguous."""
        if not hasattr(self.sight.client, "segment"):
            return None
        tip = frame.wrists[arm]["tip_midpoint_nominal"]
        row, col, depth = view.project(tip)
        if depth <= 0.015:
            return None
        radius = int(np.clip(0.14 * view.fx / depth, 48, max(view.shape)))
        lo = np.maximum(0, np.floor([col - radius, row - radius]).astype(int))
        hi = np.minimum(view.shape[::-1], np.ceil([col + radius, row + radius]).astype(int))
        if np.any(hi - lo < 16):
            return None
        rgb = frame.images[camera][lo[1] : hi[1], lo[0] : hi[0]]
        feature, sep, _ = name.casefold().partition(" of ")
        opening = feature in {"opening", "circular opening", "mouth", "rim"}
        queries = [name]
        if sep and opening:
            queries.append("circular opening")
        for query in queries:
            try:
                hit = self.sight.client.segment(rgb, query=TextQuery(text=query), min_score=0.2)
            except (TransportError, RuntimeError, OSError):
                return None
            if hit.mask is not None:
                seed = self.mask_seed(hit.mask, lo, opening)
                if seed and self.sight.accepts_hint(frame, name, camera, seed[0]):
                    return seed
        return None

    @staticmethod
    def mask_seed(mask, lo, opening):
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        if count < 2:
            return None
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
        x, y, width, height, area = stats[order[0]]
        if (
            area < 24
            or (len(order) > 1 and stats[order[1], cv2.CC_STAT_AREA] > 0.20 * area)
            or min(x, y) < 2
            or x + width >= mask.shape[1] - 1
            or y + height >= mask.shape[0] - 1
        ):
            return None
        rc = np.rint((centers[order[0]] + lo)[::-1]).astype(int).tolist()
        outlines, _ = cv2.findContours(
            (labels == order[0]).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        curve = max(outlines, key=cv2.contourArea)[:, 0]
        if opening:
            if len(curve) < 5:
                return None
            center, diameters, _ = cv2.fitEllipse(curve)
            ellipse_area = np.pi * np.prod(diameters) / 4
            if (min(diameters) < max(5, .18 * max(diameters)) or
                    not .70 <= cv2.contourArea(curve) / max(1, ellipse_area) <= 1.18):
                return None
            rc = np.rint((np.asarray(center) + lo)[::-1]).astype(int).tolist()
        curve = curve[:: max(1, len(curve) // 96)] + lo
        return rc, int(np.clip(0.6 * max(width, height), 14, 45)), curve

    def fit(self, grip, snap, arm, camera, points, radius, *, automatic=False):
        """Express image rays in the moving wrist frame; use only distinct viewing directions."""
        views, pixels, samples, directions = {}, {}, {}, []

        def add(s, cam, rc):
            view = s.relative_view(self.sight.rig, arm, cam)
            direction = view.rays(*rc)
            direction /= np.linalg.norm(direction)
            if any(direction @ previous > np.cos(np.deg2rad(3)) for previous in directions):
                return
            directions.append(direction)
            key = f"{s.tick}/{cam}"
            views[key], pixels[key], samples[key] = view, list(map(int, np.rint(rc))), s
            return key

        direct = set()
        add(snap, camera, points[camera])
        if automatic:
            direct.add(f"{snap.tick}/{camera}")
        for cam, rc in points.items():
            if cam != camera:
                key = add(snap, cam, rc)
                if automatic and key:
                    direct.add(key)
        if automatic:
            for cam, bank in grip.visual_samples.items():
                for _, past, rc in reversed(bank):
                    if past.tick != snap.tick:
                        key = add(past, cam, rc)
                        if key:
                            direct.add(key)
        rc = points[camera]
        image = snap.gray(camera)
        for old in reversed(grip.history):
            if old.tick >= snap.tick:
                continue
            older = old.gray(camera)
            rc = track_pixel(image, older, rc, radius)
            if rc is None:
                break
            add(old, camera, rc)
            image = older
            if len(views) >= 12:
                break
        fit = fit_center(views, pixels)
        key = f"{snap.tick}/{camera}"
        if fit["center_xyz"] is None or key not in fit["support_views"]:
            # A texture can disappear between two good keyframes. Search them independently,
            # constrained by the camera rays and actual wrist motion. Never interpolate a pixel.
            current = snap.gray(camera)
            first = views[key]
            candidates = []
            previous = {s.tick: s for _, s in grip.keyframes.get(camera, ())}
            previous.update((s.tick, s) for s in grip.history)
            for old in previous.values():
                if old.tick >= snap.tick:
                    continue
                search = ray_search(first, old.relative_view(self.sight.rig, arm, camera), points[camera])
                if search is not None and search[0] > 0.15:
                    candidates.append((search[0], old, search[1]))
            tried = []
            for _, old, endpoints in sorted(candidates, key=lambda c: -c[0]):
                if any(abs(old.tick - tick) < 20 for tick in tried):
                    continue
                tried.append(old.tick)
                older = old.gray(camera)
                found = epipolar_pixel(current, older, points[camera], radius, endpoints)
                if found is not None:
                    other = old.relative_view(self.sight.rig, arm, camera)
                    reverse = ray_search(other, first, found)
                    back = (
                        None if reverse is None else epipolar_pixel(older, current, found, radius, reverse[1])
                    )
                    if back is not None and np.linalg.norm(back - points[camera]) <= 5.0:
                        add(old, camera, found)
                if len(tried) >= 10 or len(views) >= 12:
                    break
            fit = fit_center(views, pixels)
        if fit["center_xyz"] is None:
            return None, fit.get("reason", "need_more_parallax")
        support = fit["support_views"]
        if key not in support:
            return None, "current_pixel_disagrees"
        local = np.asarray(fit["center_xyz"])
        xyz = apply_pose(snap.wrists[arm], local)
        # A stationary background feature near the hand cannot certify rigid attachment.
        follows = False
        for k in support:
            s = samples[k]
            if s.tick == snap.tick:
                continue
            cv = s.views[k.split("/")[1]]
            static_rc, visible = reprojection(cv, xyz)
            if not visible or np.linalg.norm(static_rc - pixels[k]) > max(7.0, fit["residual_px"][k] + 5.0):
                follows = True
                break
        fit["follows_wrist"] = follows
        fit["direct_rgb_support"] = sorted(direct.intersection(support))
        fit["frame"] = arm + "_wrist"
        fit["pixels_rc"] = {k: pixels[k] for k in support}
        if any(samples[k].tick != snap.tick for k in support):
            pixel_scale = max(views[k].project(local)[2] / min(views[k].fx, views[k].fy) for k in support)
            # Patch matches on a transparent or foreshortened feature can be several native pixels wide.
            error = (0.5 * fit["ray_gap_m"] + max(4.0, radius * 0.2) * pixel_scale) / np.sin(
                np.deg2rad(fit["parallax_deg"])
            )
            fit["uncertainty_m"] = max(fit["uncertainty_m"], float(error))
        return fit, None

    def reading(self, frame, arm, part):
        grip = self.grips[arm]
        result = dict(
            arm=arm,
            part=part,
            tick=frame.tick,
            frame="shoulder_midpoint",
            units="m",
            center_xyz=None,
            uncertainty_m=None,
        )
        if frame.episode != self.episode or frame.tick != self.tick:
            return dict(result, status="reobserve", reason="need_current_grip_readback")
        item = grip.parts.get(part)
        if item is None:
            return dict(result, status="reobserve", reason=grip.invalidations.get(part, "part_not_acquired"),
                        acquisition_reason=grip.last_reason, last_attempt_tick=grip.last_attempt)
        age = frame.tick - item.last_visual
        if item.conflict_tick is not None:
            return dict(result, status="reobserve", reason="visual_disagreement", last_visual_tick=item.last_visual)
        if not item.confirmed and frame.tick != item.anchor_tick:
            return dict(result, status="reobserve", reason="await_visual_carry")
        pose = wrist_matrix(frame.wrists[arm])
        xyz = apply_pose(pose, item.local)
        tip = np.asarray(frame.wrists[arm]["tip_midpoint_nominal"])
        travel = item.travel + np.linalg.norm(xyz - item.previous_world)
        error = float(item.error + age * 0.00002 + travel * 0.025)
        status = "wrist_prediction_rgb_checked" if age == 0 else "wrist_prediction"
        if frame.tick == item.anchor_tick:
            status = "visual_estimate"
        return dict(
            result,
            status=status if item.confirmed else "current_views_only",
            center_xyz=xyz.tolist(),
            wrist_local_xyz=item.local.tolist(),
            offset_from_tip_xyz_m=(xyz - tip).tolist(),
            distance_from_tip_m=float(np.linalg.norm(xyz - tip)),
            uncertainty_m=error,
            anchor_tick=item.anchor_tick,
            last_visual_tick=item.last_visual,
            grip_start_tick=grip.since,
            visual_refresh_due=age > VISUAL_REFRESH_STEPS,
            carriage_verified=item.confirmed,
            calibration_views=list(item.calibration_views),
            direct_rgb_views=list(item.direct_views),
        )

    def observe(self, frame, part, arm, camera="overlook", points=None):
        name = self.select(frame, part, arm, camera)
        result = self._observe_selected(frame, name, arm, camera, points)
        self.grips[arm].last_reason = result.get("reason")
        return result

    def _observe_selected(self, frame, name, arm, camera, points):
        grip = self.grips[arm]
        grip.last_attempt = frame.tick
        if frame.tick != self.tick or not grip.history or not frame.images:
            result = self.reading(frame, arm, name)
            return dict(
                result,
                status="reobserve",
                reason=grip.invalidations.get(name, "need_stable_grip"),
                center_xyz=None,
                uncertainty_m=None,
            )
        views = self.sight.rig.views(frame)
        if points is not None and (
            not isinstance(points, dict)
            or camera not in points
            or any(c not in views or not native_point(views[c], rc) for c, rc in points.items())
        ):
            raise ValueError("points maps native camera names to current [row,column] and includes camera")
        snap = grip.history[-1]
        if snap.tick != frame.tick:
            snap = Snapshot.capture(frame, views)
        existing = grip.parts.get(name)
        if existing is not None:
            self.check_visual(grip, existing, snap, frame, arm)
            current = self.reading(frame, arm, name)
            if not grip.history or (existing.conflict_tick is not None and points is None):
                return current
            if points is None and current["center_xyz"] is not None and not current["visual_refresh_due"]:
                return current
        automatic = points is None
        outlines = {}
        if automatic:
            points, radii = {}, {}
            for cam in dict.fromkeys((camera, arm, *views)):
                if cam not in views:
                    continue
                seed = self.seed(frame, arm, name, cam, views[cam])
                if seed is not None:
                    points[cam], radii[cam], outlines[cam] = seed
                    grip.remember_pixel(snap, arm, cam, points[cam])
            if not points:
                return dict(self.reading(frame, arm, name), reason="no_isolated_rgb_part")
        else:
            radii = dict.fromkeys(points, 25)
        for primary in (points if automatic else [camera]):
            fit, reason = self.fit(grip, snap, arm, primary, points, radii[primary], automatic=automatic)
            if fit is not None:
                break
        if fit is None:
            return dict(self.reading(frame, arm, name), seed_pixels_rc=points, reason=reason)
        local = np.asarray(fit["center_xyz"])
        center = apply_pose(snap.wrists[arm], local)
        tip = np.asarray(frame.wrists[arm]["tip_midpoint_nominal"])
        if np.linalg.norm(center - tip) > 0.40:
            return dict(self.reading(frame, arm, name), reason="outside_held_workspace")
        if (
            existing is not None
            and np.linalg.norm(local - existing.local) > existing.error + fit["uncertainty_m"]
        ):
            self.disagreement(grip, existing, frame.tick)
            return self.reading(frame, arm, name)
        if not fit["follows_wrist"]:
            # Only a simultaneous calibrated fit can be reported without attachment evidence.
            simultaneous = [c for c in fit["support_views"] if c.startswith(f"{snap.tick}/")]
            if len(simultaneous) < 2:
                return dict(self.reading(frame, arm, name), reason="no_visual_evidence_of_carriage")
        grip.invalidations.pop(name, None)
        appearance = {}
        for cam, rc in points.items():
            if f"{snap.tick}/{cam}" in fit["support_views"]:
                pixel, _ = reprojection(views[cam], center)
                outline = None
                if self.sight.rig.cameras[cam][2] == arm + "_wrist":
                    if cam not in outlines and hasattr(self.sight.client, "segment"):
                        extra = self.seed(frame, arm, name, cam, views[cam])
                        if extra is not None and np.linalg.norm(np.subtract(extra[0], rc)) <= extra[1] * 0.35:
                            outlines[cam] = extra[2]
                    if cam in outlines:
                        outline = outlines[cam] - np.asarray(rc)[::-1]
                appearance[cam] = (rc, radii[cam], np.asarray(rc) - pixel, outline)
        # A compatible fresh estimate in the same uninterrupted grip can renew
        # the reference while preserving previously observed carriage.
        confirmed = fit["follows_wrist"] or (existing is not None and existing.confirmed)
        initial_world = existing.initial_world if existing is not None else center
        grip.parts[name] = Part(
            name,
            local,
            fit["uncertainty_m"],
            frame.tick,
            frame.tick,
            snap,
            appearance,
            confirmed,
            initial_world,
            center,
            frame.tick,
            frame.tick,
            calibration_views=tuple(fit["support_views"]),
            direct_views=tuple(fit["direct_rgb_support"]),
        )
        return dict(self.reading(frame, arm, name), fit=fit)

    def feedback(self, frame, *, reacquire=False):
        """Pair the most recently requested landmarks on the two hands, with explicit identities."""
        if frame.episode != self.episode or frame.tick != self.tick:
            return {"parts": {}}
        if reacquire and frame.images:
            for arm, grip in self.grips.items():
                if grip.selected is None or len(grip.history) < 2:
                    continue
                reading = self.reading(frame, arm, grip.selected)
                if (
                    reading["center_xyz"] is None
                    and reading.get("reason") != "visual_disagreement"
                    and (grip.last_attempt < 0 or frame.tick - grip.last_attempt >= 50)
                ):
                    # Re-identify the requested feature from today's RGB. Pixels and a grasp-relative
                    # point belonging to a previous grip are never inputs to a new acquisition.
                    self.observe(frame, grip.selected, arm, grip.selected_camera)
        readings = {
            arm: self.reading(frame, arm, grip.selected)
            for arm, grip in self.grips.items()
            if grip.selected is not None
        }
        result = {"parts": readings}
        if all(arm in readings and readings[arm]["center_xyz"] is not None for arm in self.grips):
            left, right = readings["left"], readings["right"]
            delta = np.asarray(right["center_xyz"]) - left["center_xyz"]
            error = left["uncertainty_m"] + right["uncertainty_m"]
            forward = float(delta[0])
            direction = "unresolved"
            if abs(forward) > error:
                direction = "forward" if forward > 0 else "backward"
            result["left_to_right"] = dict(
                delta_xyz_m=delta.tolist(),
                distance_m=float(np.linalg.norm(delta)),
                horizontal_distance_m=float(np.linalg.norm(delta[:2])),
                uncertainty_m=error,
                fore_aft=dict(offset_m=forward, interval_m=[forward - error, forward + error], direction=direction),
            )
        return result
