"""RGB evidence for cross-checking a hand sweep and keeping track of released loads."""

from dataclasses import dataclass

import cv2
import httpx
import numpy as np

from pyrua_lift2_instances import mask_iou
from pyrua_lift2_multiview import fit_center
from uni_robot_agent.services.errors import HttpCallError
from uni_robot_agent.services.perception.client import PointQuery


def grip_site(hand):
    return hand[0] + hand[1].apply([-0.020, 0.0, 0.0])


def pixel(view, xyz):
    row, col, depth = view.project(xyz)
    r, c = int(round(row)), int(round(col))
    return (r, c) if depth > 0.015 and 0 <= r < view.shape[0] and 0 <= c < view.shape[1] else None


def independent(first, second, anchor):
    rays = np.asarray([anchor - first.pos, anchor - second.pos])
    lengths = np.linalg.norm(rays, axis=1)
    return min(lengths) > 0.015 and np.linalg.norm(np.cross(*(rays / lengths[:, None]))) >= np.sin(
        np.deg2rad(15)
    )


def point_mask(client, image, rc):
    if rc is None:
        return None
    try:
        mask = client.segment(image, query=PointQuery(point=rc), min_score=0.2).mask
    except (HttpCallError, httpx.TransportError):
        return None
    if mask is None or mask.shape != image.shape[:2] or not mask[rc]:
        return None
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    return labels == labels[rc]


def kernel(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)


def outline_planes(view, mask):
    """Supporting half-spaces for the cone of a completely visible pixel region."""
    if any(edge.any() for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1])):
        return None
    polygon = cv2.convexHull(cv2.findNonZero(mask.astype(np.uint8)))[:, 0]
    rays = view.rays(polygon[:, 1], polygon[:, 0])
    planes = np.cross(rays, np.roll(rays, -1, axis=0))
    lengths = np.linalg.norm(planes, axis=1)
    planes = planes[lengths > 1e-10] / lengths[lengths > 1e-10, None]
    if len(planes) < 3:
        return None
    planes[(planes @ rays.mean(axis=0)) > 0] *= -1
    return planes


def bearing_in_grip(view, hand):
    ray = hand[1].inv().apply(view.pos - grip_site(hand))
    return ray / max(np.linalg.norm(ray), 1e-9)


def visible_contour(mask, gray, hand_pixels):
    binary = mask.astype(np.uint8)
    contour = (binary - cv2.erode(binary, kernel(1))).astype(bool)
    contour &= cv2.dilate(cv2.Canny(gray, 25, 70), kernel(2)) > 0
    contour &= ~cv2.dilate(hand_pixels, kernel(4)).astype(bool)
    contour[:4] = False
    contour[-4:] = False
    contour[:, :4] = False
    contour[:, -4:] = False
    return contour


def matching_contours(old, now, metres_per_pixel):
    """Check both visible outlines and require edges constraining both image axes."""
    if min(old.sum(), now.sum()) < 35:
        return None
    tolerance = float(np.clip(0.0015 / metres_per_pixel, 2, 6))
    matched = []
    for a, b in ((old, now), (now, old)):
        distance = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
        common = a & (distance <= tolerance)
        if common.sum() < 0.60 * a.sum():
            return None
        matched.append(common)
    common = matched[0]
    y, x = np.nonzero(common)
    if min(np.ptp(y), np.ptp(x)) * metres_per_pixel < 0.010:
        return None
    # Structure-tensor normals distinguish a rim/corner from a straight wall
    # which could slip along its own edge without changing its projection.
    field = cv2.GaussianBlur(old.astype(np.float32), (5, 5), 1)
    dx = cv2.Sobel(field, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(field, cv2.CV_32F, 0, 1)
    band = cv2.dilate(common.astype(np.uint8), kernel(1)).astype(bool)
    gradients = np.array([dx[band], dy[band]])
    low, high = np.linalg.eigvalsh(gradients @ gradients.T)
    if high <= 0 or low < 0.10 * high:
        return None
    return dict(
        method="mounted_contour",
        supported_pixels=int(len(x)),
        coverage=round(float(min(a.sum() / b.sum() for a, b in zip(matched, (old, now)))), 3),
    )


def mounted_surface(observation, owner):
    """Features on a segmented, non-robot surface in the carrier's own wrist camera."""
    if owner in observation.grip_surfaces:
        return observation.grip_surfaces[owner]
    parent = ("left_wrist", "right_wrist")[owner]
    name = next((n for n in observation.views if observation.rig.cameras[n][2] == parent), None)
    result = None
    if name is not None:
        site = grip_site(observation.hands[owner])
        view = observation.views[name]
        rc = pixel(view, site)
        if rc is not None:
            key = name, rc
            if key not in observation.masks:
                observation.masks[key] = point_mask(observation.client, observation.frame.images[name], rc)
            mask = observation.masks[key]
            if mask is not None and mask.mean() < 0.65:
                gray = cv2.cvtColor(observation.frame.images[name], cv2.COLOR_RGB2GRAY)
                hand_pixels = np.isfinite(observation.depth_image(name)).astype(np.uint8)
                visible = mask & ~cv2.dilate(hand_pixels, kernel(5)).astype(bool)
                pts = cv2.goodFeaturesToTrack(gray, 70, 0.015, 5, mask=visible.astype(np.uint8))
                contour = visible_contour(mask, gray, hand_pixels)
                result = name, gray, visible, pts, view.project(site)[2] / view.fx, contour
    observation.grip_surfaces[owner] = result
    return result


def registered_surface(previous, current, owner):
    key = previous.frame.tick, owner
    if key in current.registrations:
        return current.registrations[key]
    old = mounted_surface(previous, owner)
    now = mounted_surface(current, owner)
    report = None
    if old is not None and now is not None and old[0] == now[0]:
        pts = old[3]
        after, ok, _ = (
            cv2.calcOpticalFlowPyrLK(old[1], now[1], pts, None, winSize=(15, 15), maxLevel=2)
            if pts is not None and len(pts) >= 5
            else (None, None, None)
        )
        if after is not None:
            back, valid, _ = cv2.calcOpticalFlowPyrLK(
                now[1], old[1], after, None, winSize=(15, 15), maxLevel=2
            )
            if back is not None:
                height, width = now[1].shape
                xy = after[:, 0]
                x, y = np.rint(xy).astype(int).T
                observed = (ok.ravel() & valid.ravel()).astype(bool)
                observed &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
                observed &= now[2][y.clip(0, height - 1), x.clip(0, width - 1)]
                observed &= np.linalg.norm((back - pts)[:, 0], axis=1) <= 1.5
                fixed = observed & (np.linalg.norm(xy - pts[:, 0], axis=1) * old[4] < 0.0025)
                if fixed.sum() >= max(5, 0.65 * observed.sum()):
                    span = np.ptp(pts[fixed, 0], axis=0) * old[4]
                    if min(span) >= 0.004 and max(span) >= 0.012:
                        report = dict(
                            camera=old[0], fixed_points=int(fixed.sum()), matched_points=int(observed.sum())
                        )
        if report is None:
            shape = matching_contours(old[5], now[5], max(old[4], now[4]))
            if shape is not None:
                report = dict(camera=old[0], **shape)
    current.registrations[key] = report
    return report


class VisualObservation:
    """One real frame, posed with its own measured wrists. Segment only when a check needs it."""

    def __init__(self, frame, rig, client, hands, hand_cloud):
        self.frame, self.rig, self.client, self.hands = frame, rig, client, hands
        self.views = rig.views(frame)
        self.hand_cloud = hand_cloud
        self.depths = {}
        self.masks = {}
        self.witnesses = {}
        self.grip_surfaces = {}
        self.registrations = {}
        self.outer_witnesses = {}
        self.bounded_witnesses = {}

    def depth_image(self, name):
        if name not in self.depths:
            view = self.views[name]
            rr, cc, ds = view.project(np.vstack([self.hand_cloud(hand) for hand in self.hands]))
            r, c = np.rint(rr).astype(int), np.rint(cc).astype(int)
            h, w = view.shape
            ok = (ds > 0.015) & (r >= 0) & (r < h) & (c >= 0) & (c < w)
            depth = np.full((h, w), np.inf, np.float32)
            np.minimum.at(depth, (r[ok], c[ok]), ds[ok])
            self.depths[name] = depth
        return self.depths[name]

    def witness(self, name, anchor, rc=None, *, allow_clipped=False):
        view = self.views[name]
        rc = pixel(view, anchor) if rc is None else rc
        if rc is None:
            return None
        key = name, rc
        identity = key, tuple(np.round(anchor, 4)), allow_clipped
        if identity not in self.witnesses:
            self.witnesses[identity] = self._witness(name, view, rc, key, anchor, allow_clipped)
        return self.witnesses[identity]

    def _witness(self, name, view, rc, key, anchor, allow_clipped):
        if key not in self.masks:
            self.masks[key] = point_mask(self.client, self.frame.images[name], rc)
        mask = self.masks[key]
        if mask is None or mask.mean() > 0.70:
            return None
        clipped = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
        if not allow_clipped and clipped:
            # A cropped piece cannot establish free space past a missing contour.
            return None
        depth = view.project(anchor)[2]
        if depth <= 0.015:
            return None
        sample_px = int(np.clip(np.ceil(0.002 * view.fx / depth), 1, 12))
        front = cv2.dilate((self.depth_image(name) <= depth + 0.006).astype(np.uint8), kernel(sample_px))
        if np.count_nonzero(front & mask) > 0.35 * mask.sum():
            return None  # The seed can land on a wrist housing in front of the load.
        # free() requires the entire projected ball inside the sensor and checks
        # robot occlusion there. Cropping one end does not hide visible pixels
        # elsewhere in the image. A clipped mask never supplies outer planes.
        return MaskWitness(self, name, mask, anchor)

    def outer_witness(self, name, owner):
        """Conservative outline for a historical view; include enclosing SAM proposals."""
        key = name, owner
        if key in self.outer_witnesses:
            return self.outer_witnesses[key]
        site = grip_site(self.hands[owner])
        hand = self.hands[owner]
        view = self.views[name]
        other = grip_site(self.hands[1 - owner])
        seeds = [site]
        if pixel(view, site) is not None:
            # A single centre pixel often belongs to a finger or a marking. Sample the
            # measured open strip between the pads, never a scene-specific offset.
            half_gap = 0.4 * min(hand[2])
            for along in (-0.030, -0.010, 0.0):
                for across in (-half_gap, half_gap):
                    seeds.append(hand[0] + hand[1].apply([along, across, 0.0]))
        result = None
        union = np.zeros(view.shape, np.uint8)
        supporting = 0
        for xyz in seeds:
            rc = pixel(view, xyz)
            if rc is None:
                continue
            if union[rc]:
                supporting += 1
                continue
            seen = self.witness(name, site, rc)
            if seen is not None and not seen.overlaps(other):
                union |= seen.mask.astype(np.uint8)
                supporting += 1
        if supporting >= 2:
            y, x = np.where(union)
            rc = np.asarray(pixel(view, site))
            for dr, dc in (
                (y.min() - rc[0], 0),
                (y.max() - rc[0], 0),
                (0, x.min() - rc[1]),
                (0, x.max() - rc[1]),
            ):
                candidate = tuple(map(int, np.rint(rc + 1.15 * np.array([dr, dc]))))
                if not (0 <= candidate[0] < view.shape[0] and 0 <= candidate[1] < view.shape[1]):
                    continue
                shape = self.witness(name, site, candidate)
                if shape is not None and np.count_nonzero(shape.mask & union) >= 0.55 * len(y):
                    union |= shape.mask.astype(np.uint8)
            hull = cv2.fillConvexPoly(union, cv2.convexHull(cv2.findNonZero(union)), 1).astype(bool)
            expanded = MaskWitness(self, name, hull, site)
            if expanded.covers_grip(hand) and not expanded.overlaps(other):
                # A connected carried object's projection is connected. Include all
                # robot pixels that could hide an adjoining part. A separate gripper
                # across a visible gap cannot widen this object's projection.
                occluders = cv2.dilate(np.isfinite(self.depth_image(name)).astype(np.uint8), kernel(4))
                _, components = cv2.connectedComponents(np.uint8(hull | occluders.astype(bool)))
                visible_bound = components == components[tuple(rc)]
                expanded.outer_planes = outline_planes(view, visible_bound)
                result = expanded
        self.outer_witnesses[key] = result
        return result

    def bounded_witness(self, witness, anchor, radius):
        """Project a placed track's existing world bound before connecting possible occluders."""
        radius = np.ceil(radius / 0.02) * 0.02
        key = (witness, tuple(anchor), radius)
        if key in self.bounded_witnesses:
            return self.bounded_witnesses[key]
        self.bounded_witnesses[key] = None
        view = witness.view
        displacement = anchor - view.pos
        distance = np.linalg.norm(displacement)
        depth = view.project(anchor)[2]
        if depth <= radius + 0.015 or distance <= radius:
            return None
        # A finger outside the track's viewing cone cannot hide any part of it.
        # Keep foreground fingers in front of the farthest possible surface.
        h, w = view.shape
        y, x = np.ogrid[:h, :w]
        u, v = (x - view.cx) / view.fx, (view.cy - y) / view.fy
        local = displacement @ view.rot
        dot = u * local[0] + v * local[1] - local[2]
        in_cone = (dot > 0) & (dot**2 >= (distance**2 - radius**2) * (1 + u**2 + v**2))
        seed = witness.mask
        if (seed & ~in_cone).any():
            return None
        d = depth - radius
        pad = int(np.ceil(0.003 * max(view.fx, view.fy) / d)) + 2
        robot = cv2.dilate(np.uint8(witness.hand_depth <= depth + radius + 0.003), kernel(pad))
        occupied = seed | (robot.astype(bool) & in_cone)
        _, labels = cv2.connectedComponents(occupied.astype(np.uint8))
        ids = np.unique(labels[seed])
        bounds = np.isin(labels, ids)
        edges = (bounds[0], bounds[-1], bounds[:, 0], bounds[:, -1])
        if any(edge.any() for edge in edges):
            # A component can leave the sensor and re-enter at another border.
            border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
            bounds |= np.isin(labels, border[border != 0])
        seen = MaskWitness(self, witness.name, bounds, anchor)
        seen.outer_planes = outline_planes(view, bounds)
        self.bounded_witnesses[key] = seen
        return seen


class MaskWitness:
    def __init__(self, observation, name, mask, anchor):
        self.name, self.mask = name, mask
        self.rgb = observation.frame.images[name]
        self.hand_depth = observation.depth_image(name)
        self.view = observation.views[name]
        # The exterior field alone suffices to certify clearance. Negative distances are
        # also needed to tell an approach from withdrawal for a previously placed load.
        binary = mask.astype(np.uint8)
        self.field = cv2.distanceTransform(1 - binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        self.field -= cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        r, c, d = self.view.project(anchor)
        rows, cols = np.nonzero(mask)
        self.extent = d * np.hypot((rows - r) / self.view.fy, (cols - c) / self.view.fx).max()
        self.foreground = {}
        self.outer_planes = None

    def covers_grip(self, hand):
        center = grip_site(hand)
        span = hand[1].apply([0.0, 0.5 * min(hand[2]), 0.0])
        pixels = [pixel(self.view, p) for p in (center - span, center + span)]
        return all(rc is not None and self.mask[rc] for rc in pixels)

    def overlaps(self, point):
        rc = pixel(self.view, point)
        return rc is not None and self.mask[rc]

    def projection(self, points):
        row, col, ds = self.view.project(points)
        r, c = np.rint(row).astype(int), np.rint(col).astype(int)
        h, w = self.view.shape
        valid = (ds > 0.015) & (r >= 0) & (r < h) & (c >= 0) & (c < w)
        return r.clip(0, h - 1), c.clip(0, w - 1), ds, valid

    def gap(self, points):
        r, c, ds, valid = self.projection(points)
        return np.where(valid, self.field[r, c] * ds / max(self.view.fx, self.view.fy), -np.inf)

    def free(self, points, margin, *, check_hands=True):
        """Prove the margin ball is outside the silhouette and visible from this camera."""
        r, c, ds, valid = self.projection(points)
        v = self.view
        # Bound the perspective projection of the entire ball, including off-axis magnification.
        slope = np.sqrt(1 + ((r - v.cy) / v.fy) ** 2 + ((c - v.cx) / v.fx) ** 2)
        radius_px = margin * max(v.fx, v.fy) * slope / np.maximum(0.015, ds - margin) + 2
        radii = np.ceil(radius_px).astype(int)
        h, w = v.shape
        valid &= (
            (r >= radii) & (c >= radii) & (r + radii < h) & (c + radii < w) & (self.field[r, c] > radius_px)
        )
        if check_hands and valid.any():
            # CAD samples are discretized too. Occluding fingers are unknown even where SAM
            # returns background. Depth testing keeps a hand behind the swept point from vetoing it.
            sample_px = np.ceil(0.002 * max(v.fx, v.fy) / np.maximum(ds - margin, 0.015)).astype(int)
            total = radii + sample_px
            for radius in np.unique(total[valid]):
                idx = valid & (total == radius)
                if radius not in self.foreground:
                    self.foreground[radius] = cv2.erode(self.hand_depth, kernel(int(radius)))
                valid[idx] &= self.foreground[radius][r[idx], c[idx]] > ds[idx] + margin
        if self.outer_planes is not None and not valid.all():
            ids = np.flatnonzero(~valid)
            # Signed distances to supporting planes use metres even behind the optical
            # centre. A two-pixel reserve accounts for a rasterized exterior outline.
            local = points[ids] - v.pos
            allowance = margin + 2 * np.linalg.norm(local, axis=1) / min(v.fx, v.fy)
            valid[ids] |= (local @ self.outer_planes.T).max(axis=1) > allowance
        return valid


class RegisteredOutline:
    """A fixed camera's two observations of one load, connected by measured wrist poses."""

    def __init__(self, current, previous, before, now):
        self.current, self.previous = current, previous
        self.before, self.now = before[0], now[0]
        self.back = before[1] * now[1].inv()

    def free(self, points, margin):
        old = self.before + self.back.apply(points - self.now)
        # Both complete silhouettes must exclude the sample. At least one frame
        # must actually see the free space, including the registration tolerance.
        a = self.current.free(points, margin, check_hands=False)
        b = self.previous.free(old, margin + 0.002, check_hands=False)
        candidates = np.flatnonzero(a & b)
        free = np.zeros(len(points), bool)
        if len(candidates):
            free[candidates] = self.current.free(points[candidates], margin) | self.previous.free(
                old[candidates], margin + 0.002
            )
        return free


@dataclass
class HeldHistory:
    last: VisualObservation
    clear: VisualObservation

    def __post_init__(self):
        self.start_tick = self.width_since = self.last.frame.tick
        self.steady_width = None
        self.settled = False
        self.references = []
        self.recent = []

    def update(self, current, owner):
        now = current.hands[owner]
        if self.steady_width is None:
            self.steady_width = self.last.hands[owner][2]
        if np.max(abs(now[2] - self.steady_width)) > 0.001:
            self.width_since, self.steady_width = current.frame.tick, now[2]
            self.clear = current
            self.references.clear()
            self.recent.clear()
            self.settled = False
        elif current.frame.tick - self.width_since >= 10:
            self.settled = True
        old = self.clear.hands[owner]
        age = current.frame.tick - self.clear.frame.tick
        steady = (
            np.linalg.norm(now[0] - old[0]) < 0.002
            and (now[1] * old[1].inv()).magnitude() < np.deg2rad(1)
            and np.max(abs(now[2] - old[2])) < 0.002
        )

        def separation(obs):
            return np.linalg.norm(grip_site(obs.hands[owner]) - grip_site(obs.hands[1 - owner]))

        if not steady or age > 180 or separation(current) >= separation(self.clear):
            self.clear = current
        self.last = current
        if self.settled:
            self.remember(current, owner)

    def remember(self, observation, owner):
        hand = observation.hands[owner]
        fixed = next(
            (
                n
                for n, v in observation.views.items()
                if observation.rig.cameras[n][2] == "shoulder_midpoint"
                and pixel(v, grip_site(hand)) is not None
            ),
            None,
        )
        if fixed is None:
            return
        direction = bearing_in_grip(observation.views[fixed], hand)
        separation = np.linalg.norm(grip_site(hand) - grip_site(observation.hands[1 - owner]))
        record = direction, separation, observation
        last = self.recent[-1][2] if self.recent else None
        if last is None or (
            observation.frame.tick - last.frame.tick >= 10
            and (
                np.linalg.norm(hand[0] - last.hands[owner][0]) > 0.002
                or (hand[1] * last.hands[owner][1].inv()).magnitude() > np.deg2rad(2)
                or np.linalg.norm(grip_site(observation.hands[1 - owner]) - grip_site(last.hands[1 - owner])) > 0.015
                or observation.frame.tick - last.frame.tick >= 25
            )
        ):
            self.recent.append(record)
            if len(self.recent) > 16:
                self.recent.pop(0)
        for i, (ray, old_separation, _) in enumerate(self.references):
            if direction @ ray >= np.cos(np.deg2rad(12)):
                if separation > old_separation + 0.015:
                    self.references[i] = record
                return
        self.references.append(record)
        if len(self.references) > 8:
            self.references.pop(0)

    def carried_views(self, owner, primary, points, margin, unresolved, sources):
        current = self.last
        now = current.hands[owner]
        main_ray = bearing_in_grip(primary.view, now)
        reviews = []
        checked = set()
        for _, _, previous in (*reversed(self.recent), *reversed(self.references)):
            if previous.frame.tick in checked:
                continue
            checked.add(previous.frame.tick)
            old = previous.hands[owner]
            if previous is current or np.max(abs(old[2] - now[2])) > 0.0015:
                continue
            for name, view in previous.views.items():
                if pixel(view, grip_site(old)) is None:
                    continue
                sine = np.linalg.norm(np.cross(main_ray, bearing_in_grip(view, old)))
                idx = np.flatnonzero(unresolved)
                wide = sine >= np.sin(np.deg2rad(15))
                if not wide:
                    # A negative silhouette test does not triangulate a centre. A smaller
                    # baseline is useful only for samples whose depth ambiguity moves by
                    # more than two uncertainty margins in the second projection.
                    sightline = now[1].apply(main_ray)
                    lever = np.abs((points[idx] - grip_site(now)) @ sightline)
                    idx = idx[lever * sine > 2 * (margin + 0.004)]
                if not len(idx):
                    continue
                seen = previous.outer_witness(name, owner)
                if seen is None:
                    continue
                rotation = old[1] * now[1].inv()

                def transform(samples, origin=old[0], turning=rotation):
                    return origin + turning.apply(samples - now[0])

                old_points = transform(points[idx])
                free = seen.free(old_points, margin + 0.004)
                if not free.any() and not seen.free(old_points, 0.004).any():
                    continue
                confirmation = registered_surface(previous, current, owner)
                if confirmation is None:
                    continue
                if wide:
                    sources.append((seen, transform, 0.004))
                unresolved[idx[free]] = False
                reviews.append(
                    dict(
                        camera=name,
                        tick=current.frame.tick,
                        prior_tick=previous.frame.tick,
                        method="grip_relative_view",
                        parallax_deg=round(float(np.rad2deg(np.arcsin(min(sine, 1)))), 1),
                        grip_confirmation=confirmation,
                        cleared_samples=int(free.sum()),
                    )
                )
                if not unresolved.any():
                    return reviews
        return reviews

    def registered_outlines(self, owner, current):
        now = current.hands[owner]
        snapshots = dict.fromkeys(
            (self.clear, *(r[2] for r in self.references), *(r[2] for r in reversed(self.recent)))
        )
        for name in current.views:
            if current.rig.cameras[name][2] != "shoulder_midpoint":
                continue
            raw = current.witness(name, grip_site(now))
            if raw is None or not raw.covers_grip(now) or raw.overlaps(grip_site(current.hands[1 - owner])):
                continue
            for previous in snapshots:
                if previous is current:
                    continue
                before = previous.hands[owner]
                if np.max(abs(before[2] - now[2])) > 0.0015:
                    continue
                older = previous.witness(name, grip_site(before))
                if (
                    older is None or not older.covers_grip(before)
                    or older.overlaps(grip_site(previous.hands[1 - owner]))
                    or mask_iou(raw.mask, older.mask) < 0.75
                ):
                    continue
                confirmation = registered_surface(previous, current, owner)
                if confirmation is None:
                    continue
                yield RegisteredOutline(raw, older, before, now), dict(
                    camera=name, tick=current.frame.tick, prior_tick=previous.frame.tick,
                    method="registered_rgb_outline", grip_confirmation=confirmation,
                )

    def check_other_views(self, owner, primary, points, margin, *, refine=None):
        current, previous = self.last, self.clear
        site = grip_site(current.hands[owner])
        unresolved = np.ones(len(points), bool)
        used, attempted, sources = [], [], []
        for name, view in current.views.items():
            if name == primary.camera or not independent(primary.view, view, site):
                continue
            attempted.append(name)
            # A centre seed can lie on the finger itself. Try the inter-pad strip;
            # its outer hull includes both the object and enclosing proposals.
            seen = current.outer_witness(name, owner) if self.settled else None
            if seen is None:
                seen = current.witness(name, site, allow_clipped=True)
            if seen is None:
                continue
            certified = seen.free(points, margin)
            prior_tick = None
            # Only a fixed view of the same stable load may fill a currently hand-occluded
            # patch. The current mask must agree in identity AND still exclude the candidate.
            ambiguous = not seen.covers_grip(current.hands[owner]) or seen.overlaps(
                grip_site(current.hands[1 - owner])
            )
            if previous is not current and current.rig.cameras[name][2] == "shoulder_midpoint":
                older = previous.witness(name, grip_site(previous.hands[owner]))
                if (
                    older is not None
                    and older.covers_grip(previous.hands[owner])
                    and not older.overlaps(grip_site(previous.hands[1 - owner]))
                    and mask_iou(older.mask, seen.mask) >= 0.45
                ):
                    ambiguous = False
                    before, now = previous.hands[owner], current.hands[owner]
                    old_points = before[0] + (before[1] * now[1].inv()).apply(points - now[0])
                    from_past = seen.free(points, margin, check_hands=False) & older.free(
                        old_points, margin + 0.002
                    )
                    if np.any(from_past & ~certified & unresolved):
                        prior_tick = previous.frame.tick
                        certified |= from_past
            if ambiguous:
                continue
            sources.append((seen, np.asarray, 0.0))
            newly = certified & unresolved
            used.append(
                dict(
                    camera=name,
                    tick=current.frame.tick,
                    prior_tick=prior_tick,
                    cleared_samples=int(newly.sum()),
                )
            )
            unresolved &= ~certified
            if not unresolved.any():
                break
        refined = 0

        def refine_remaining():
            nonlocal refined
            ids = np.flatnonzero(unresolved)
            if refine is None or not sources or not 0 < len(ids) <= 2048:
                return
            dense, parents, radius_m = refine(ids)
            free = np.zeros(len(dense), bool)
            for witness, transform, error in sources:
                remaining = np.flatnonzero(~free)
                if not len(remaining):
                    break
                free[remaining] = witness.free(transform(dense[remaining]), radius_m + error)
            at_risk = np.bincount(parents[~free], minlength=len(ids)) > 0
            unresolved[ids] = at_risk
            refined += int(np.count_nonzero(~at_risk))

        if sources and unresolved.any():
            refine_remaining()
        if sources and unresolved.any() and self.settled:
            for outline, witness in self.registered_outlines(owner, current):
                remaining = np.flatnonzero(unresolved)
                clear = outline.free(points[remaining], margin)
                if not clear.any() and not outline.free(points[remaining], 0.001).any():
                    continue
                sources.append((outline, np.asarray, 0.0))
                unresolved[remaining[clear]] = False
                used.append(dict(witness, cleared_samples=int(clear.sum())))
                refine_remaining()
                if not unresolved.any():
                    break
        if unresolved.any() and self.settled:
            used.extend(self.carried_views(owner, primary, points, margin, unresolved, sources))
            refine_remaining()
        return dict(
            cleared=not unresolved.any(),
            at_risk_samples=len(points),
            unresolved_samples=int(unresolved.sum()),
            views=used,
            attempted_views=attempted,
            certified_by_refined_cad=refined,
        )


class PlacedLoad:
    """Track one released instance in a world-fixed frame, independently of its former wrist."""

    def __init__(self, serial, owner, history, release_tick):
        released = history.last
        self.serial, self.owner = serial, owner
        self.release_hand = released.hands[owner]
        self.opening_at_release = True
        self.anchor = grip_site(released.hands[owner]).copy()
        self.last_seen = self.last_held_tick = released.frame.tick
        self.release_tick = release_tick
        self.depth_seen = self.last_held_tick
        self.tick = None
        self.witnesses = {}
        self.source = {}
        for name in released.views:
            if released.rig.cameras[name][2] == "shoulder_midpoint":
                w = released.witness(name, self.anchor)
                if w is not None:
                    self.source[name] = w
        self.rc = {n: pixel(w.view, self.anchor) for n, w in self.source.items()}
        self.radius = self.size(self.source)

    @staticmethod
    def size(witnesses):
        return max((v.extent for v in witnesses.values()), default=0.044) + 0.025

    def update(self, observation):
        if self.tick == observation.frame.tick:
            return
        from pyrua_lift2_held_parts import flow_pixel

        self.tick = observation.frame.tick
        hand = observation.hands[self.owner]
        if (
            np.linalg.norm(hand[0] - self.release_hand[0]) > 0.004
            or (hand[1] * self.release_hand[1].inv()).magnitude() > np.deg2rad(2)
            or np.any(hand[2] < self.release_hand[2] - 0.001)
            or np.all(hand[2] >= 0.043)
        ):
            self.opening_at_release = False
        found, matched, picks = {}, set(), {}
        fixed = [n for n in observation.views if observation.rig.cameras[n][2] == "shoulder_midpoint"]
        for name in fixed:
            prior = self.source.get(name)
            rc = pixel(observation.views[name], self.anchor)
            moved = None
            if prior is not None and self.rc.get(name) is not None:
                before = cv2.cvtColor(prior.rgb, cv2.COLOR_RGB2GRAY)
                after = cv2.cvtColor(observation.frame.images[name], cv2.COLOR_RGB2GRAY)
                radius = int(np.clip(np.sqrt(prior.mask.sum()) / 3, 10, 48))
                moved = flow_pixel(before, after, self.rc[name], radius)
                if moved is not None:
                    rc = tuple(map(round, moved))
            hit = observation.witness(name, self.anchor, rc) if rc is not None else None
            if hit is None:
                continue
            if prior is not None:
                shift = np.subtract(rc, self.rc[name])[::-1] if moved is not None else (0, 0)
                warp = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
                predicted = cv2.warpAffine(
                    prior.mask.astype(np.uint8), warp, hit.view.shape[::-1], flags=cv2.INTER_NEAREST
                ).astype(bool)
                if mask_iou(predicted, hit.mask) < 0.40:
                    continue
                matched.add(name)
            picks[name] = list(rc)
            found[name] = hit
        self.witnesses = {}
        if not matched:
            return
        # A new view can join only after an existing identity is associated. The tracked
        # pixel is the original grip site, not the changing centre of a partial silhouette.
        if len(found) >= 2:
            fitted = fit_center(observation.views, picks)
            if fitted["center_xyz"] is not None:
                self.anchor = np.asarray(fitted["center_xyz"])
                self.depth_seen = self.tick
                found = {n: found[n] for n in fitted["support_views"]}
            else:
                found = {n: w for n, w in found.items() if n in matched}
                if len(found) > 1:
                    # Conflicting associated rays cannot carve free space for one another.
                    return
        if self.depth_seen != self.tick and len(found) == 1:
            name = next(iter(found))
            view = found[name].view
            # One camera measures lateral motion only. Keep the last supported depth;
            # it cannot overrule another view until a new triangulation agrees.
            depth = view.project(self.anchor)[2]
            self.anchor = view.pos + depth * view.rays(*picks[name])
        self.witnesses = found
        self.source.update(found)
        self.rc.update({n: tuple(picks[n]) for n in found})
        self.radius = self.size(found) if len(found) >= 2 else max(self.radius, self.size(found))
        self.last_seen = self.tick

    def gap(self, points):
        region = np.linalg.norm(points - self.anchor, axis=1) - self.radius
        if self.witnesses:
            return np.maximum.reduce([region, *(w.gap(points) for w in self.witnesses.values())])
        return region

    def centered(self, site):
        return (
            len(self.witnesses) >= 2
            and np.linalg.norm(site - self.anchor) <= self.radius
            and all((rc := pixel(w.view, site)) is not None and w.mask[rc] for w in self.witnesses.values())
        )

    def grasped_again(self, observation, hand):
        site = grip_site(hand)
        if np.linalg.norm(site - self.anchor) > self.radius:
            return False
        # With no old view seeing the new grip, require a current triangulation of
        # the old anchor and two independent positive observations spanning both sites.
        agreeing = [w.view for w in self.witnesses.values() if w.overlaps(site)]
        if not agreeing and (self.depth_seen != observation.frame.tick or len(self.witnesses) < 2):
            return False
        if any(independent(a, b, site) for i, a in enumerate(agreeing) for b in agreeing[:i]):
            return True
        for name, view in observation.views.items():
            if name in self.witnesses:
                continue
            # Positive identity can be visible in a cropped wrist image. The very same
            # connected component must span the old anchor and the new measured jaw.
            # Its missing outline is never used as evidence of empty space.
            witness = observation.witness(name, self.anchor, allow_clipped=True)
            if witness is not None and witness.overlaps(site) and witness.covers_grip(hand):
                if any(independent(first, view, site) for first in agreeing):
                    return True
                agreeing.append(view)
        return False

    def check_other_views(self, observation, points, margin):
        primary = next(iter(self.witnesses.values()))
        unresolved = np.ones(len(points), bool)
        used, attempted = [], []
        if observation.frame.tick - self.depth_seen <= 20:
            localized = self.depth_seen == observation.frame.tick and any(
                independent(primary.view, w.view, self.anchor) for w in self.witnesses.values() if w is not primary
            )
            if localized:
                for name, witness in self.witnesses.items():
                    bounded = observation.bounded_witness(witness, self.anchor, self.radius)
                    if bounded is None:
                        continue
                    free = bounded.free(points[unresolved], margin, check_hands=False)
                    remaining = np.flatnonzero(unresolved)
                    unresolved[remaining[free]] = False
                    used.append(dict(camera=name, tick=observation.frame.tick,
                                     method="bounded_rgb_outline", cleared_samples=int(free.sum())))
                    if not unresolved.any():
                        break
            for name, view in observation.views.items():
                if not unresolved.any():
                    break
                if name in self.witnesses or not independent(primary.view, view, self.anchor):
                    continue
                attempted.append(name)
                witness = observation.witness(name, self.anchor, allow_clipped=True)
                if witness is None or witness.overlaps(grip_site(observation.hands[1 - self.owner])):
                    continue
                # Near release the owner's jaw can still project onto the object.
                # Only use that view when the anchor was independently triangulated
                # this frame. free() tests both hands at each disputed point.
                if witness.overlaps(grip_site(observation.hands[self.owner])) and not localized:
                    continue
                free = witness.free(points, margin)
                used.append(
                    dict(
                        camera=name,
                        tick=observation.frame.tick,
                        cleared_samples=int((free & unresolved).sum()),
                    )
                )
                unresolved &= ~free
                if not unresolved.any():
                    break
        return dict(
            cleared=not unresolved.any(),
            at_risk_samples=len(points),
            unresolved_samples=int(unresolved.sum()),
            views=used,
            attempted_views=attempted,
        )
