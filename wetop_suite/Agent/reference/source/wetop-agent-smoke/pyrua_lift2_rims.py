"""Measure held circular openings from calibrated RGB. Coordinates use the shoulder midpoint."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from pyrua_lift2_instances import instance_name
from scipy.optimize import least_squares

from pyrua_lift2_grasp import GraspMemory, tip_pose

UP = np.array([0.0, 0.0, 1.0])
ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
ROLES = ("source", "receiver")


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def basis(normal):
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    first = unit(np.cross(normal, ref))
    return np.array([first, np.cross(normal, first)])


@dataclass
class Ring:
    center: np.ndarray
    normal: np.ndarray
    radius: float

    def points(self):
        return self.center + self.radius * (CIRCLE @ basis(self.normal))

    def low_edge(self, toward):
        down = self.normal * self.normal[2] - UP
        if np.linalg.norm(down) < 0.10 and np.linalg.norm(toward) > 0.5:
            down = toward - np.dot(toward, self.normal) * self.normal
        return self.center + self.radius * unit(down)


def project(view, points):
    row, col, depth = view.project(points)
    return np.stack((col, row), axis=-1), depth


def intersections(views, picks):
    """Only use intersecting forward rays with appreciable parallax."""
    for a, b in combinations(picks, 2):
        va, vb = views[a], views[b]
        for uv_a in picks[a]:
            for uv_b in picks[b]:
                ra = unit(va.rays(uv_a[1], uv_a[0]))
                rb = unit(vb.rays(uv_b[1], uv_b[0]))
                if np.linalg.norm(np.cross(ra, rb)) < 0.22:
                    continue
                dist = np.linalg.lstsq(np.column_stack((ra, -rb)), vb.pos - va.pos, rcond=None)[0]
                if min(dist) <= 0:
                    continue
                pa, pb = va.pos + dist[0] * ra, vb.pos + dist[1] * rb
                if np.linalg.norm(pa - pb) < 0.055:
                    yield (pa + pb) / 2


class Edges:
    """Distance to a luminance edge with the expected image-space normal, in native pixels."""

    BINS = 8

    def __init__(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(12, 12)).apply(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0.65)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        phase = np.arctan2(dy, dx)
        pixels = cv2.Canny(gray, 13, 34, L2gradient=True) > 0
        self.fields = []
        for angle in np.arange(self.BINS) * np.pi / self.BINS:
            mask = pixels & (np.abs(np.cos(phase - angle)) >= np.cos(np.deg2rad(35)))
            self.fields.append(cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 3))
        self.fields = np.stack(self.fields)
        self.h, self.w = gray.shape

    def residual(self, view, points):
        uv, depth = project(view, points)
        tangent = np.roll(uv, -1, axis=-2) - np.roll(uv, 1, axis=-2)
        angle = np.arctan2(tangent[..., 0], -tangent[..., 1])
        bins = np.rint(angle * self.BINS / np.pi).astype(int) % self.BINS
        x, y = uv[..., 0], uv[..., 1]
        ix = np.clip(np.floor(x).astype(int), 0, self.w - 2)
        iy = np.clip(np.floor(y).astype(int), 0, self.h - 2)
        fx, fy = np.clip(x - ix, 0, 1), np.clip(y - iy, 0, 1)
        f = self.fields
        d = (1 - fy) * ((1 - fx) * f[bins, iy, ix] + fx * f[bins, iy, ix + 1]) + fy * (
            (1 - fx) * f[bins, iy + 1, ix] + fx * f[bins, iy + 1, ix + 1]
        )
        return np.where(
            (depth > 0.02) & (x >= 1) & (x < self.w - 1) & (y >= 1) & (y < self.h - 1), d, 12.0
        )


def mask_ends(mask, view):
    """Visible silhouette ends keyed by gravity direction. A sensor edge cannot identify a rim."""
    if mask is None:
        return {}
    rows, cols = np.nonzero(mask)
    if len(rows) < 25 or len(rows) > 0.5 * mask.size:
        return {}
    pts = np.column_stack((cols, rows))
    middle = pts.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(pts.T))
    along = (pts - middle) @ vecs[:, -1]
    bands = (pts[along <= np.percentile(along, 6)], pts[along >= np.percentile(along, 94)])
    # Project gravity at the object pixels. The wrist itself may be behind its camera.
    at = view.pos + view.rays(middle[1], middle[0])
    up = project(view, at + .10 * UP)[0] - middle
    if np.linalg.norm(up) < 2:
        return {}
    ends = {}
    for label, band in zip(("mouth", "base"), sorted(bands, key=lambda b: -b.mean(0) @ up)):
        if (band.min(0) <= 1).any() or (band.max(0) >= np.array(mask.shape[::-1]) - 2).any():
            continue
        ends[label] = band.mean(0)
    return ends


def seed_centers(views, picks, tip=None):
    possibilities = []
    for point in intersections(views, picks):
        if tip is not None and (np.linalg.norm(point - tip) > 0.27 or point[2] < tip[2] - 0.01):
            continue
        errors = []
        for name, candidates in picks.items():
            uv, depth = project(views[name], point)
            errors.append(min(np.linalg.norm(uv - c) for c in candidates) if depth > 0 else 100.0)
        # A third corroborating view is preferred, even before refining the contour.
        errors.sort()
        score = np.mean(errors[:3]) - 0.4 * np.count_nonzero(np.array(errors) < 11)
        possibilities.append((score, point))
    selected = []
    for _, p in sorted(possibilities, key=lambda x: x[0]):
        if all(np.linalg.norm(p - prev) > 0.009 for prev in selected):
            selected.append(p)
        if len(selected) == 4:
            break
    return selected


def evidence(ring, views, edges):
    points = ring.points()
    reports = {}
    for name, view in views.items():
        uv, depths = project(view, points)
        d = edges[name].residual(view, points)
        sections = np.median(d.reshape(8, -1), axis=1)
        spread = np.sqrt(np.maximum(0.0, 2 * np.linalg.eigvalsh(np.cov(uv.T))))
        reports[name] = dict(
            residual_px=float(np.mean(np.minimum(d, 5.0))),
            sectors=int(np.count_nonzero(sections < 1.65)),
            scale=float(np.mean(depths) / np.sqrt(view.fx * view.fy)),
            minor_px=float(spread[0]),
            major_px=float(spread[1]),
        )
    return reports


def independent(views, names, point):
    rays = [unit(point - views[k].pos) for k in names]
    return all(np.linalg.norm(np.cross(a, b)) > 0.18 for a, b in combinations(rays, 2))


def refine_regions(views, edges, center, anchors):
    """Search around two approximate clicks in metric space, verifying against all RGBs."""
    scale = np.median([float(views[k].project(center)[2]) / views[k].fx for k in anchors])
    step = np.clip(4.0 * scale, 0.004, 0.012)
    offsets = np.stack(np.meshgrid(*([np.arange(-2, 3) * step] * 3), indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    centers = center + offsets
    radii = np.array([0.010, 0.017, 0.025, 0.037, 0.052])
    shapes = radii[:, None, None] * (CIRCLE @ basis(UP))
    points = centers[:, None, None, :] + shapes
    residuals = np.stack(
        [np.mean(np.minimum(edges[k].residual(v, points), 5), axis=-1) for k, v in views.items()]
    )
    costs = np.sort(residuals, axis=0)[:3].mean(axis=0).min(axis=1)
    costs += 0.035 * np.linalg.norm(offsets, axis=1) / step
    selected = [center]
    for i in np.argsort(costs):
        if all(np.linalg.norm(centers[i] - p) > step * 1.05 for p in selected):
            selected.append(centers[i])
        if len(selected) == 6:
            break
    return selected


def refine_circles(shortlist, views, edges, prior, mouth_regions, plane_weight):
    fits = []
    tried = []
    for _, start, rep in shortlist:
        if any(
            np.linalg.norm(start.center - c) < 0.003 and abs(start.radius - r) < 0.004 for c, r in tried
        ):
            continue
        tried.append((start.center, start.radius))
        tangents = basis(start.normal)
        pairs = [p for p in combinations(rep, 2) if independent(views, p, start.center)]
        if not pairs:
            continue
        # Two edge-on views can fit a line almost perfectly without resolving the plane.
        pair = min(
            pairs,
            key=lambda p: sum(rep[v]["residual_px"] for v in p)
            + plane_weight / max(0.25, max(rep[v]["minor_px"] for v in p)),
        )
        span = min(0.010, prior.radius * 0.43) if prior else 0.024
        dr = start.radius * (0.055 if prior else 0.40)

        def shape(v):
            return Ring(start.center + v[:3], unit(start.normal + v[3:5] @ tangents), start.radius + v[5])

        def residual(v):
            points = shape(v).points()
            measured = [np.minimum(edges[k].residual(views[k], points), 8.0) for k in pair]
            return np.concatenate(
                [*measured, v[:3] / (span * 0.35 if prior else span), v[3:5], [v[5] / dr]]
            )

        limit = np.array([span] * 3 + ([0.22] * 2 if prior else [0.65] * 2) + [dr])
        opt = least_squares(
            residual,
            np.zeros(6),
            bounds=(-limit, limit),
            x_scale=limit,
            max_nfev=28,
            loss="soft_l1",
            f_scale=1.3,
        )
        ring = shape(opt.x)
        rep = evidence(ring, views, edges)
        good = [
            k
            for k, q in rep.items()
            if q["sectors"] >= 6 and q["residual_px"] <= 1.55 and q["major_px"] >= 3.2
        ]
        held = [k for k in good if k not in pair and independent(views, (*pair, k), ring.center)]
        partial = []
        if (
            prior
            and np.linalg.norm(ring.center - prior.center) < 0.30 * prior.radius
            and ring.normal @ prior.normal > np.cos(np.deg2rad(12))
        ):
            partial = [
                k
                for k, q in rep.items()
                if k not in pair
                and k not in held
                and q["sectors"] >= 4
                and q["residual_px"] < 2.15
                and q["major_px"] >= 3.2
                and independent(views, (*pair, k), ring.center)
            ]
        semantic = [
            k
            for k, points in mouth_regions.items()
            if min(np.linalg.norm(project(views[k], ring.center)[0] - p) for p in points)
            <= max(5.0, 1.25 * rep[k]["major_px"])
        ]
        identified = prior is not None or len(semantic) >= 2
        quality = np.mean(sorted(q["residual_px"] for q in rep.values())[:3])
        resolved_shape = any(rep[k]["minor_px"] >= 1.8 for k in good)
        fits.append(
            (
                not (identified and set(pair) <= set(good) and (held or partial) and resolved_shape),
                float(quality),
                ring,
                rep,
                pair,
                held,
                partial,
            )
        )
        if len(tried) >= (2 if prior else 7):
            break
    return fits


def fit_ring(views, edges, seeds, prior, mouth_regions):
    """Fit a 3D circle on two cameras; certify its contour on independent cameras."""
    if not seeds:
        return None, {"status": "need_mouth_regions"}
    normals = (
        [prior.normal]
        if prior
        else [UP, unit(np.array([0.32, 0.18, 1.0])), unit(np.array([-0.32, -0.18, 1.0]))]
    )
    radii = [prior.radius] if prior else [0.009, 0.015, 0.023, 0.034, 0.050]
    starts = []
    for center in seeds:
        for normal in normals:
            for radius in radii:
                ring = Ring(center, normal, radius)
                rep = evidence(ring, views, edges)
                best = sorted(q["residual_px"] for q in rep.values())[:3]
                starts.append((float(np.mean(best)), ring, rep))
    shortlist = sorted(starts, key=lambda item: item[0])
    fits = refine_circles(shortlist, views, edges, prior, mouth_regions, plane_weight=0.0)
    if not fits:
        return None, {"status": "insufficient_parallax"}
    if all(candidate[0] for candidate in fits):
        # Try a better resolved view of the aperture when the clearest two edges are edge-on.
        fits = refine_circles(shortlist, views, edges, prior, mouth_regions, plane_weight=1.0)
    invalid, quality, ring, rep, pair, held, partial = min(fits, key=lambda item: item[:2])
    info = {
        "status": "insufficient_rim_evidence" if invalid else "measured",
        "fit_views": list(pair),
        "check_views": held,
        "partial_check_views": partial,
        "by_camera": {
            k: {"edge_error_px": round(q["residual_px"], 2), "arc_sectors_of_8": q["sectors"]}
            for k, q in rep.items()
        },
    }
    if invalid:
        return None, info
    for bad, other_score, other, *_ in fits:
        if (
            not bad
            and other_score <= quality + 0.15
            and (
                np.linalg.norm(other.center - ring.center) > 0.55 * ring.radius
                or abs(other.radius - ring.radius) > 0.32 * ring.radius
            )
        ):
            return None, {**info, "status": "ambiguous_rims"}
    used = [*pair, *(held or partial)]
    rays = np.array([unit(ring.center - views[k].pos) for k in used])
    conditioning = np.linalg.eigvalsh(sum(np.eye(3) - np.outer(r, r) for r in rays))[0]
    scale = np.median([rep[k]["scale"] for k in used])
    uncertainty = float(
        scale * (1.35 + max(rep[k]["residual_px"] for k in used)) / np.sqrt(max(conditioning, 0.05))
    )
    if not held:
        uncertainty *= 1.25
    if prior:
        disagreement = np.linalg.norm(ring.center - prior.center)
        uncertainty = max(uncertainty, float(disagreement + 0.75 * scale))
    if uncertainty > 0.48 * ring.radius:
        return None, {**info, "status": "opening_unresolved", "uncertainty_m": uncertainty}
    # Reserve a native pixel on either edge where the glass thickness cannot be resolved.
    info.update(
        center_xyz=ring.center.tolist(),
        normal_xyz=ring.normal.tolist(),
        radius_m=ring.radius,
        usable_radius_m=float(ring.radius - 1.5 * scale),
        uncertainty_m=uncertainty,
    )
    return ring, info


def wrist(frame, arm):
    return tip_pose(frame.wrists[arm])


def separate_openings(ring, other, views, edges):
    """Exclude the other vessel's projected neck and check that the edge ends the tube."""
    points = ring.points()
    neck = np.vstack((other.points(), other.points() - 2.5 * other.radius * other.normal))
    support = {}
    for name, view in views.items():
        uv, depth = project(view, points)
        rival, other_depth = project(view, neck)
        if min(depth) <= 0 or min(other_depth) <= 0:
            continue
        hull = cv2.convexHull(rival.astype("float32"))
        clear = np.array([cv2.pointPolygonTest(hull, tuple(p), True) < -1.5 for p in uv])
        distances = edges[name].residual(view, points)
        arcs = int(np.count_nonzero(((distances < 1.8) & clear).reshape(8, -1).sum(axis=1) >= 3))
        if arcs < 3:
            continue
        # Repeated side walls, printing, or another vessel's edge can match an arbitrary slice.
        baseline = np.minimum(distances, 4.0).mean()
        shifts = [-1.0, -0.55, 0.55, 1.0]
        displaced = [
            np.minimum(edges[name].residual(view, points + s * ring.radius * ring.normal), 4.0).mean()
            for s in shifts
        ]
        if min(displaced) - baseline > 0.12:
            support[name] = arcs
    return support


def agrees_with_vessel_shape(ring, uncertainty, reading):
    if not reading or not reading.get("shape_reference") or not reading.get("base", {}).get("views"):
        return True
    base = reading["base"]
    offset = ring.center - np.asarray(base["center_xyz"])
    length = reading["length_m"]
    tolerance = max(0.006, 2 * np.hypot(base["uncertainty_m"], uncertainty))
    if abs(np.linalg.norm(offset) - length) > tolerance or unit(offset) @ ring.normal < np.cos(
        np.deg2rad(18)
    ):
        return False
    # A lone base cannot determine pitch or yaw. Enforce the observed direction only when
    # both ends are visible or an independently verified grasp supplies the rotation.
    if reading.get("mouth", {}).get("views") or reading.get("grasp_verified"):
        return (
            np.linalg.norm(offset - length * np.asarray(reading["axis_xyz"]))
            <= tolerance + reading["mouth"]["uncertainty_m"]
        )
    return True


class RimTracker:
    def __init__(self, sight):
        from pyrua_lift2_pour import alignment

        self.sight = sight
        self._alignment = alignment
        self.config = self.frame_key = self.report = None
        self.revision = 0
        self.review_pending = False
        self.last = {}
        self.rings = {}
        self.hands = {arm: GraspMemory() for arm in ("left", "right")}
        self.hand_episode = None
        self.hand_tick = -1
        self.event_sink = None

    def hand_event(self, tick, arm, reason):
        hand = self.hands[arm]
        event = dict(tick=tick, arm=arm, event=reason)
        if reason == "anchored":
            anchor = hand.anchor
            event.update(center_in_gripper_m=anchor.center_local.tolist(),
                         normal_in_gripper=anchor.normal_local.tolist(), radius_m=anchor.radius)
        else:
            body = getattr(self.sight, "vessels", {}).get(arm)
            if body is not None:
                body.invalidate_grasp(tick, reason)
            if self.config is not None:
                role = "source" if self.config[3] == arm else "receiver"
                self.last.pop(role, None)
                self.rings.pop(role, None)
                self.revision += 1
                self.frame_key = self.report = None
        if self.event_sink is not None:
            self.event_sink(event)
        return event

    def regrasp(self, tick, arm):
        hand = self.hands[arm]
        role = None if self.config is None else ("source" if self.config[3] == arm else "receiver")
        body = getattr(self.sight, "vessels", {}).get(arm)
        already_tracking = hand.anchor is not None or role in self.last or (body is not None and body.held is not None)
        hand.invalidate(tick, "gripper_command_changed")
        if already_tracking:
            return self.hand_event(tick, arm, hand.invalid_reason)

    def command_gripper(self, tick, arm, wrist_state, targets):
        hand = self.hands[arm]
        sliders = np.asarray(wrist_state["sliders_m"])
        # A new set point can still squeeze both pads against the same object.
        # An opening command, or a measured change in either pad, starts a new grasp.
        if (hand.target is not None and np.all(sliders-hand.target >= .0015)
                and np.all(sliders-np.asarray(targets) >= .0015)):
            return
        return self.regrasp(tick,arm)

    def observe_grippers(self, episode, tick, wrists, targets):
        if episode != self.hand_episode or tick < self.hand_tick:
            self.hands = {arm: GraspMemory() for arm in self.hands}
            self.hand_episode = episode
            self.last.clear()
            self.rings.clear()
            self.frame_key = self.report = None
            self.revision += 1
        self.hand_tick = tick
        events = []
        for arm, hand in self.hands.items():
            reason = hand.observe(tick, wrists[arm], targets[arm])
            if reason:
                events.append(self.hand_event(tick, arm, reason))
            body = getattr(self.sight, "vessels", {}).get(arm)
            if body is not None:
                loss = body.observe_hand(episode, tick, wrists[arm], hand)
                if loss == "grasp_changed" and not reason:
                    hand.invalidate(tick, "finger_opening_changed")
                    events.append(self.hand_event(tick, arm, hand.invalid_reason))
        return events

    def measure(self, frame, source, receiver, source_arm="left", hints=None):
        if not all(isinstance(p, str) and p.strip() for p in (source, receiver)) or source_arm not in (
            "left",
            "right",
        ):
            raise ValueError("Supply two vessel descriptions and the arm holding the source")
        config = (frame.episode, source, receiver, source_arm)
        if self.config != config:
            if self.hand_episode is not None and self.hand_episode != frame.episode:
                self.hands = {arm: GraspMemory() for arm in self.hands}
                self.hand_episode = frame.episode
            elif self.config is not None:
                for hand in self.hands.values():
                    hand.anchor = None
                    hand.before_lift = None
            self.last.clear()
            self.frame_key = self.report = None
            self.config = config
            self.revision += 1
        if not self.sight.rig:
            self.rings.clear()
            self.report = {"tick": frame.tick, "status": "uncalibrated", "ready": False}
            return self.report
        if self.frame_key == (frame.episode, frame.tick) and hints is None:
            return self.report
        views = self.sight.rig.views(frame)
        if len(views) < 3:
            self.rings.clear()
            self.report = {"tick": frame.tick, "status": "need_three_calibrated_views", "ready": False}
            return self.report
        if (hints is not None and not isinstance(hints, dict)) or set(hints or {}) - set(ROLES):
            raise ValueError("hints maps source/receiver to {camera: [row, column]}")
        for role, camera_points in (hints or {}).items():
            if not isinstance(camera_points, dict) or set(camera_points) - set(views):
                raise ValueError("Mouth hints require calibrated camera names")
            for cam, rc in camera_points.items():
                if (
                    not isinstance(rc, (list, tuple))
                    or len(rc) != 2
                    or any(type(n) is not int or not 0 <= n < lim for n, lim in zip(rc, views[cam].shape))
                ):
                    raise ValueError("Use native integer [row, column] mouth pixels")
        self.frame_key = None
        self.review_pending = False
        if hints:
            self.revision += 1
        self.rings = {}
        report = {
            "tick": frame.tick,
            "frame": "shoulder_midpoint",
            "source_arm": source_arm,
            "ready": False,
        }
        edges = {k: Edges(frame.images[k]) for k in views}
        pending = {}
        regions = {}
        held_predictions = {}
        blocked_predictions = set()
        for role, prompt, arm in zip(
            ROLES, (source, receiver), (source_arm, "right" if source_arm == "left" else "left")
        ):
            hints_cam = {cam: rc for cam, rc in (hints or {}).get(role, {}).items()
                         if self.sight.accepts_hint(frame, prompt, cam, rc)}
            located = self.sight.instance_regions(frame, prompt)
            tip, _ = wrist(frame, arm)
            body = getattr(self.sight, "vessels", {}).get(arm)
            verified = (self.hands[arm].anchor is not None or
                        (body and body.episode == frame.episode and body.prompt
                         and instance_name(body.prompt) == instance_name(prompt)
                         and body.held and body.held.confirmed))
            if located and located["status"] == "reobserve" and not verified:
                report[role] = {"status": "reobserve", "instance_regions": located}
                regions[role] = {}
                blocked_predictions.add(role)
                continue
            body_read = None
            tracking_estimate = None
            if (body is not None and body.prompt and body.episode == frame.episode
                    and instance_name(body.prompt) == instance_name(prompt)):
                body_read = body.observe(self.sight, frame, body.prompt, reacquire=False)
                tracking_estimate = body_read.get("tracking_estimate")
                if body_read["status"] in ("unverified_vessel_shape","unverified_vessel_axis","rigid_length_disagrees"):
                    blocked_predictions.add(role)
                    if tracking_estimate is None and len(hints_cam)<2:
                        report[role] = dict(status=body_read["status"],reason="reobserve_mouth_and_base")
                        regions[role] = {cam:[*rc,76] for cam,rc in hints_cam.items()}
                        continue
                if body_read.get("estimate_use"):
                    m = body_read["mouth"]
                    tracking_estimate = dict(status="wrist_predicted", method="visp_wrist_and_base",
                        center_xyz=m["center_xyz"], normal_xyz=body_read["axis_xyz"],
                        base_xyz=body_read["base"]["center_xyz"], radius_m=m["radius_m"],
                        usable_radius_m=(0. if body_read["estimate_use"]=="search_only" else
                                         max(0.,m["radius_m"]-.6*m["uncertainty_m"])),
                        uncertainty_m=m["uncertainty_m"], anchor_tick=body_read["anchor_tick"],
                        last_visual_tick=m["last_visual_tick"], estimate_use=body_read["estimate_use"])
                if body_read["status"] == "tracked" and body_read.get("estimate_use") in (None,"verified_grasp"):
                    mouth = body_read["mouth"]
                    body_ring = body.rings["mouth"]
                    # A visually tracked base constrains the mouth axis. Independently check
                    # the actual mouth contour and require a third camera before using it.
                    rep = evidence(body_ring, views, edges)
                    good = [k for k in mouth["views"] if rep[k]["sectors"] >= 4 and rep[k]["residual_px"] < 2.]
                    valid = any(independent(views, group, body_ring.center) for group in combinations(good, 3))
                    uncertainty = mouth["uncertainty_m"]
                    if (valid and "inferred_from" not in mouth and uncertainty < .45*body_ring.radius
                            and (not hints_cam or body_read.get("grasp_verified"))):
                        self.rings[role] = body_ring
                        report[role] = dict(status="measured", method="visp_mouth_and_base",
                                center_xyz=body_ring.center.tolist(), normal_xyz=body_ring.normal.tolist(),
                                radius_m=body_ring.radius, usable_radius_m=body_ring.radius-uncertainty*.6,
                                uncertainty_m=uncertainty, fit_views=good[:2], check_views=good[2:],
                                base_xyz=body_read["base"]["center_xyz"])
                        pending[role] = (body_ring, frame.tick)
                        regions[role] = {}
                        continue
                if tracking_estimate and tracking_estimate["estimate_use"] in ("verified_grasp","bounded_prediction"):
                    held_predictions[role] = tracking_estimate
                    # Independent circle fitting can refine the held pose. A fresh desktop click
                    # cannot seed a different object while the current grasp is verified.
                    if body_read.get("grasp_verified"):
                        hints_cam = {}
            prior = None
            hand = self.hands[arm]
            reference_type = "current_rgb"
            if tracking_estimate is not None and tracking_estimate["estimate_use"] != "search_only":
                prior = Ring(np.array(tracking_estimate["center_xyz"]),np.array(tracking_estimate["normal_xyz"]),
                             tracking_estimate["radius_m"])
                reference_type = tracking_estimate["estimate_use"]
            elif not hints_cam:
                anchored = hand.anchor.predict(frame.wrists[arm], frame.tick) if hand.anchor is not None else None
                if anchored is not None:
                    prior = Ring(np.array(anchored["center_xyz"]), np.array(anchored["normal_xyz"]), anchored["radius_m"])
                    reference_type = "verified_gripper"
                else:
                    world = self.last.get(role)
                    if world is not None and not 0 <= frame.tick - world[1] <= 150:
                        self.last.pop(role)
                        world = None
                    if world is None and body_read is not None and body.last_visual is not None:
                        visual_frame, _, visual_rings, _ = body.last_visual
                        if 0 <= frame.tick - visual_frame.tick <= 150:
                            world = visual_rings["mouth"], visual_frame.tick
                    if world is not None:
                        prior = world[0]
                        reference_type = "last_world_measurement"
            picks = {}
            mouth_regions = {}
            if prior is None:
                for cam in views:
                    if cam in hints_cam:
                        picks[cam] = [np.array(hints_cam[cam][::-1])]
                        mouth_regions[cam] = picks[cam]
                        continue
                    mask = self.sight.instance_mask(frame, prompt, cam)
                    view = views[cam]
                    mouth = mask_ends(mask, view).get("mouth")
                    text_match = mouth is not None
                    if mask is None and frame.wrists[arm]["gripper_opening"] < 0.95:
                        # Seeds inside an upright held body, not an estimate of the rim height.
                        for height in (0.045, 0.085):
                            uv, depth = project(view, tip + height * UP)
                            rc = np.rint(uv[::-1]).astype(int).tolist()
                            if depth > 0.02 and all(0 <= i < n for i, n in zip(rc, view.shape)):
                                point_mask = self.sight.instance_mask(frame, prompt, cam, point_rc=rc)
                                mouth = mask_ends(point_mask, view).get("mouth")
                                if mouth is not None:
                                    break
                    if mouth is not None:
                        picks[cam] = [mouth]
                        if text_match:
                            mouth_regions[cam] = picks[cam]
            # The planner can inspect enlarged native-RGB regions when the fit is refused.
            regions[role] = {}
            for cam, view in views.items():
                if cam in picks:
                    uv = picks[cam][0]
                    side = 76
                elif located and cam in located["bbox_xyxy"] and prior is None:
                    x0, y0, x1, y1 = located["bbox_xyxy"][cam]
                    uv = np.array([(x0+x1)/2, (y0+y1)/2])
                    side = max(76, x1-x0, y1-y0)
                elif located and prior is None:
                    continue
                else:
                    uv, depth = project(view, prior.center if prior else tip + 0.075 * UP)
                    if depth <= 0.02:
                        continue
                    side = 76 if prior else 144
                rc = np.rint(uv[::-1]).astype(int)
                if all(0 <= c < n for c, n in zip(rc, view.shape)):
                    regions[role][cam] = [*rc.tolist(), side]
            if prior is None and len(mouth_regions) < 2:
                # A point on an arm identifies neither the transparent vessel nor its open end.
                report[role] = {
                    "status": "need_mouth_hints",
                    "suggested_regions_rc": {
                        k: [np.rint(p[::-1]).astype(int).tolist() for p in ps] for k, ps in picks.items()
                    },
                }
                continue
            anchors = {k:[np.array(rc[::-1])] for k,rc in hints_cam.items()}
            seeds = (
                [prior.center]
                if prior
                else seed_centers(views, anchors if len(anchors) >= 2 else picks, None if located else tip)
            )
            if prior is not None and tracking_estimate is not None and anchors:
                # Hints can contribute alternative local seeds. They never replace the
                # wrist transform directly, and an outlier cannot drag the search away.
                gate = min(.035,max(prior.radius,2*tracking_estimate["uncertainty_m"]))
                seeds.extend(p for p in seed_centers(views,anchors,tip)
                             if np.linalg.norm(p-prior.center)<=gate)
            elif len(anchors) == 2 and seeds:
                seeds = refine_regions(views, edges, seeds[0], anchors)
            ring, result = fit_ring(views, edges, seeds, prior, mouth_regions)
            if ring is None and reference_type == "last_world_measurement":
                # A real lift may leave the old search window. Only test the alternate
                # location in RGB. Require an independent camera before returning a fit.
                trial = hand.trial_pose(frame.tick, frame.wrists[arm])
                if trial is not None:
                    trial_ring = Ring(*trial, prior.radius)
                    lifted, fit = fit_ring(views, edges, [trial_ring.center], trial_ring, mouth_regions)
                    if lifted is not None and fit.get("check_views"):
                        ring, result = lifted, fit
                        reference_type = "trial_move_rgb"
            result["search_reference"] = reference_type
            if ring is not None and not agrees_with_vessel_shape(ring,result["uncertainty_m"],body_read):
                ring, result = None, {"status":"rim_disagrees_with_vessel_shape"}
                blocked_predictions.add(role)
            if (ring is not None and role in held_predictions and
                    (np.linalg.norm(ring.center-prior.center) > min(.012, 2*result["uncertainty_m"]) or
                     abs(ring.radius-prior.radius) > .30*prior.radius or
                     np.dot(ring.normal,prior.normal) < np.cos(np.deg2rad(15)))):
                ring, result = None, {"status":"rim_disagrees_with_held_vessel"}
            if tracking_estimate is not None and tracking_estimate["method"]=="last_visual":
                if ring is None or not result.get("check_views"):
                    report[role] = dict(status="reobserve",tracking_estimate=tracking_estimate,
                                        visual_status=result["status"])
                    blocked_predictions.add(role)
                    continue
                tracking_estimate = None
            if (ring is not None and tracking_estimate is not None and
                    (not body_read.get("grasp_verified") or body_read["mouth"]["source"]!="wrist_and_rgb")):
                body_read = body.correct_from_opening(frame,views,self.hands[arm],self.sight.rig.table_z,ring,result)
            if tracking_estimate is not None and tracking_estimate["estimate_use"]!="verified_grasp":
                if not body_read.get("grasp_verified"):
                    if tracking_estimate["estimate_use"]=="search_only":
                        blocked_predictions.add(role)
                    report[role] = dict(status="awaiting_vessel_motion_in_rgb",
                                        tracking_estimate=tracking_estimate,visual_status=result["status"])
                    if ring is not None:
                        report[role]["visual_center_xyz"] = result["center_xyz"]
                    continue
            if ring is not None and tracking_estimate is not None and body_read.get("grasp_verified"):
                # A transparent lip can yield the correct centre and an ambiguous ellipse
                # normal. Use the same rigid axis for alignment and for future jaw readbacks.
                # Keep the independent circle visible in the report for comparison.
                fused = body.rings["mouth"]
                uncertainty = max(result["uncertainty_m"],body_read["mouth"]["uncertainty_m"])
                both_ends_visible = all(body_read[n].get("views") for n in ("mouth","base"))
                wrist_axis = not both_ends_visible and (
                    not result.get("check_views") or float(ring.normal @ fused.normal)<float(np.cos(np.deg2rad(15))))
                result = dict(result, method="rim_fit_and_vessel_axis",
                              visual_center_xyz=ring.center.tolist(),visual_normal_xyz=ring.normal.tolist(),
                              center_xyz=fused.center.tolist(),normal_xyz=fused.normal.tolist(),
                              radius_m=fused.radius,uncertainty_m=uncertainty,axis_from_wrist=wrist_axis,
                              usable_radius_m=max(0.,min(result["usable_radius_m"],fused.radius-.6*uncertainty)))
                ring = fused
            report[role] = result
            if ring is not None:
                self.rings[role] = ring
                # World references are refreshed only after an RGB fit. The verified
                # gripper transform lives separately in GraspMemory.
                pending[role] = (ring, frame.tick)
        report["ready"] = len(self.rings) == 2
        if report["ready"]:
            src, dst = self.rings["source"], self.rings["receiver"]
            if (
                np.linalg.norm(src.center - dst.center)
                < report["source"]["uncertainty_m"] + report["receiver"]["uncertainty_m"]
                and abs(np.dot(src.normal, dst.normal)) > 0.87
            ):
                self.rings.clear()
                pending.clear()
                report["ready"] = False
                report["status"] = "vessels_indistinguishable"
            else:
                for role, ring, other in (("source", src, dst), ("receiver", dst, src)):
                    clear = separate_openings(ring, other, views, edges)
                    report[role]["distinct_arc_views"] = clear
                    if not any(
                        independent(views, group, ring.center) for group in combinations(clear, 3)
                    ):
                        self.rings.pop(role)
                        pending.pop(role)
                        report[role]["status"] = "mouth_edge_ambiguous"
                        report["ready"] = False
        # A verified individual rim can be attached even when the other mouth is hidden.
        visual_pair_conflict = report.get("status") == "vessels_indistinguishable"
        predicted = any(report[role].get("axis_from_wrist") for role in self.rings)
        for role, arm in zip(ROLES, (source_arm, "right" if source_arm == "left" else "left")):
            hand = self.hands[arm]
            if role in pending:
                event = hand.register(frame.tick, frame.wrists[arm], self.rings[role], report[role])
                if event is not None:
                    self.hand_event(frame.tick, arm, event)
                    if event != "anchored":
                        pending.pop(role)
                        report[role] = {"status": event}
                if hand.anchor is not None:
                    report[role]["anchor_tick"] = hand.anchor.tick
            elif not visual_pair_conflict and role not in blocked_predictions and (role in held_predictions or hand.anchor is not None):
                estimate = held_predictions.get(role)
                if estimate is None:
                    estimate = hand.anchor.predict(frame.wrists[arm], frame.tick)
                if estimate is not None:
                    candidate = Ring(np.array(estimate["center_xyz"]),np.array(estimate["normal_xyz"]),estimate["radius_m"])
                    body = getattr(self.sight,"vessels",{}).get(arm)
                    reading = body.report if body is not None and body.episode==frame.episode else None
                    if (reading and reading.get("tick")==frame.tick and
                            not agrees_with_vessel_shape(candidate,estimate["uncertainty_m"],reading)):
                        report[role] = {"status":"rim_disagrees_with_vessel_shape"}
                        continue
                    estimate["visual_status"] = report[role]["status"]
                    report[role] = estimate
                    self.rings[role] = candidate
                    predicted = True
            if hand.anchor is None and hand.invalid_reason and role not in held_predictions:
                report[role]["grasp_state"] = "relocalize"
                report[role]["grasp_event"] = hand.invalid_reason
        self.last.update(pending)
        for role, prompt in zip(ROLES, (source, receiver)):
            located = self.sight.instance_regions(frame, prompt)
            if located is not None:
                report[role]["instance_regions"] = located
        for role, arm in zip(ROLES, (source_arm, "right" if source_arm == "left" else "left")):
            body = getattr(self.sight, "vessels", {}).get(arm)
            if body is not None and body.prompt and self.hands[arm].anchor is not None:
                body.carried = True
        report["ready"] = len(self.rings) == 2
        report.setdefault("status", "wrist_prediction" if predicted and report["ready"] else
                          ("measured" if report["ready"] else "reobserve"))
        if report["ready"]:
            report.update(self._alignment(frame, views, self.rings))
            if predicted and report.get("alignment_status") == "measured":
                report["alignment_status"] = "wrist_prediction"
        if not report["ready"] or predicted:
            report["review_regions_rc_side"] = regions
            self.review_pending = True
        self.report = report
        self.frame_key = (frame.episode, frame.tick)
        return report

    def refresh(self, frame):
        if self.config is None or self.config[0] != frame.episode:
            return {"ready": False, "status": "call_track_rims", "tick": frame.tick}
        return self.measure(frame, *self.config[1:])
