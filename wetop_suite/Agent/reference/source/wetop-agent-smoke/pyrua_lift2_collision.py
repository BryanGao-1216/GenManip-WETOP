"""Lift2 motion checks using wrist and finger CAD, the table plane and current calibrated RGB."""

from contextlib import contextmanager
from functools import lru_cache
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from probe import ARMS, FINGERS, PARTITION
from online_pour_policy import SLIDER
from sam3_rgb import MESH_DIR, finger_vertices
from pyrua_lift2_grasp import tip_pose
from pyrua_lift2_instances import mask_iou
from pyrua_clearance_rgb import HeldHistory, PlacedLoad, VisualObservation, grip_site, pixel, point_mask
from uni_robot_agent.services.errors import HttpCallError
from uni_robot_agent.services.perception.client import PointQuery


# Surface triangles have <=4 mm edges, snapped sample centres are <=1.8 mm
# from vertices and poses are sampled at <=3 mm travel. Round their sum up.
SWEEP_ALLOWANCE = 0.006
PAD_OFFSET = 0.158
WAYPOINT_DISTANCE = 0.018
WAYPOINT_ANGLE = np.deg2rad(7)


def single_view_warning(stop):
    if not stop or stop.get("reason") != "swept_path_conflict":
        return False
    check = stop.get("collision", {})
    return (
        check.get("evidence") in ("loaded_jaw_rgb_projection", "released_object_rgb")
        and len(check.get("views", ())) == 1
        and not check.get("cross_view", {}).get("cleared")
    )


def path_review(stop, tick):
    return dict(
        kind="original_path_steps",
        from_tick=tick,
        trigger=stop["collision"],
        readbacks=0,
        first_step_tick=None,
        last_review_tick=None,
        views_checked=[],
        attempted_views=[],
    )


@lru_cache(maxsize=1)
def pads():
    shapes = []
    for link, side in ((7, 1), (8, -1)):
        points = np.unique(np.rint(finger_vertices(link) / 0.002), axis=0) * 0.002
        shapes.append(points + [0.08657 - PAD_OFFSET, side * 0.0249, -0.000244])
    return shapes


def loaded_jaw(sliders, targets):
    """Both pads stopped short under squeeze, outside the Lift2 empty mechanical stop."""
    return bool(0.06 < np.mean(sliders) / SLIDER < 0.95 and np.all(np.asarray(sliders) - targets > 0.0015))


def hand_pose(wrist):
    tip, rotation = tip_pose(wrist)
    sliders = wrist["sliders_m"] if "sliders_m" in wrist else [wrist["gripper_opening"] * 0.044] * 2
    return tip, rotation, np.asarray(sliders, dtype=float)


def finger_sweep(obstacle, start, end):
    """Check both CAD fingers along a simultaneous rotation, translation and jaw movement."""
    tip, rotation, sliders = start
    movement = end[0] - tip
    turn = (end[1] * rotation.inv()).as_rotvec()
    aperture = end[2] - sliders
    travel = np.linalg.norm(movement) + 0.16 * np.linalg.norm(turn) + np.max(np.abs(aperture))
    meshes = pads()
    # Include both endpoints. The mesh/pose sampling allowance is shared with the grasp tool.
    count = max(1, int(np.ceil(travel / 0.003)))
    minimum = np.full(2, np.inf)
    for i in range(count + 1):
        f = i / count
        rot = Rotation.from_rotvec(f * turn) * rotation
        opening = sliders + f * aperture
        gaps = np.array(
            [
                obstacle.distance(tip + f * movement + rot.apply(mesh + [0.0, sign * opening[j], 0.0])).min()
                for j, (mesh, sign) in enumerate(zip(meshes, (1.0, -1.0)))
            ]
        )
        if i == 0:
            initial = gaps
        minimum = np.minimum(minimum, gaps)
    buffer = obstacle.error + SWEEP_ALLOWANCE
    # Allow withdrawal from an existing overlap only when the threatened fingers
    # improve and the path never pushes farther into the obstacle.
    at_risk = minimum <= buffer
    retreat = bool(
        at_risk.any()
        and np.all(initial[at_risk] <= buffer)
        and gaps[at_risk].min() > initial[at_risk].min() + 0.0001
        and np.all(minimum[at_risk] >= initial[at_risk] - 0.0002)
    )
    clear = bool(not at_risk.any())
    return dict(
        status="clear" if clear else ("retreat" if retreat else "blocked"),
        evidence=obstacle.source,
        limiting_finger=("link7", "link8")[int(minimum.argmin())],
        initial_gap_m=float(initial.min()),
        final_gap_m=float(gaps.min()),
        minimum_gap_m=float(minimum.min()),
        margin_m=float(buffer),
    )


def interpolate_pose(start, end, fraction):
    turn = (end[1] * start[1].inv()).as_rotvec()
    return (
        start[0] + fraction * (end[0] - start[0]),
        Rotation.from_rotvec(fraction * turn) * start[1],
        start[2] + fraction * (end[2] - start[2]),
    )


@lru_cache(maxsize=1)
def hand_parts():
    # link6 is rigid with the measured wrist. The two finger meshes translate along their slider axes.
    palm = np.unique(np.rint(finger_vertices(6) / 0.002), axis=0) * 0.002 - [PAD_OFFSET, 0, 0]
    return (palm, *pads())


@lru_cache(maxsize=1)
def fine_hand_surface():
    """Assign dense, unrounded CAD samples to their nearest coarse vertex on the same link."""
    import trimesh

    offsets, counts = [], []
    max_edge, extent = 0.0, 0.0
    for link, coarse, shift in zip(
        (6, 7, 8),
        hand_parts(),
        (
            [-PAD_OFFSET, 0.0, 0.0],
            [0.08657 - PAD_OFFSET, 0.0249, -0.000244],
            [0.08657 - PAD_OFFSET, -0.0249, -0.000244],
        ),
        strict=True,
    ):
        mesh = trimesh.load(MESH_DIR / f"link{link}.STL", force="mesh")
        vertices, faces = trimesh.remesh.subdivide_to_size(
            mesh.vertices, mesh.faces, max_edge=0.0015, max_iter=9
        )
        for i in range(3):
            edges = vertices[faces[:, i]] - vertices[faces[:, (i + 1) % 3]]
            max_edge = max(max_edge, float(np.linalg.norm(edges, axis=1).max()))
        points = np.unique(vertices, axis=0) + shift
        extent = max(extent, float(np.linalg.norm(points, axis=1).max()) + (SLIDER if link != 6 else 0.0))
        parent = cKDTree(coarse).query(points)[1]
        offsets.append((points - coarse[parent])[np.argsort(parent, kind="stable")])
        counts.extend(np.bincount(parent, minlength=len(coarse)))
    return np.vstack(offsets), np.r_[0, np.cumsum(counts)], max_edge, extent


def refine_hand_samples(points, sample_ids, rotations, indices, travel, turning=0.0):
    offsets, bounds, edge, extent = fine_hand_surface()
    dense, groups = [], []
    start = 0
    for coarse, rotation in zip(sample_ids, rotations, strict=True):
        selected = np.flatnonzero((indices >= start) & (indices < start + len(coarse)))
        if len(selected):
            roots = indices[selected]
            local = coarse[roots - start]
            lengths = bounds[local + 1] - bounds[local]
            if lengths.sum():
                intervals = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in local])
                dense.append(np.repeat(points[roots], lengths, axis=0) + rotation.apply(offsets[intervals]))
                groups.append(np.repeat(selected, lengths))
        start += len(coarse)
    vertices = np.vstack(dense) if dense else np.empty((0, 3))
    owners = np.concatenate(groups) if groups else np.empty(0, int)
    # The largest empty disk centred on a triangle has radius at most L/sqrt(3),
    # for longest edge L (an equilateral face attains the bound).
    return vertices, owners, edge / np.sqrt(3) + travel + extent * turning


@lru_cache(maxsize=1)
def hand_trees():
    return [(cKDTree(mesh), mesh.min(axis=0), mesh.max(axis=0)) for mesh in hand_parts()]


def hand_cloud(pose):
    tip, rotation, sliders = pose
    offsets = (0.0, sliders[0], -sliders[1])
    local = np.vstack([mesh + [0, dy, 0] for mesh, dy in zip(hand_parts(), offsets)])
    return tip + rotation.apply(local)


def hand_distance(points, hand):
    """Use CAD surfaces near the other hand and a conservative box lower bound farther away."""
    local = hand[1].inv().apply(points - hand[0])
    minimum = np.inf
    for (tree, lower, upper), dy in zip(hand_trees(), (0.0, hand[2][0], -hand[2][1])):
        p = local - [0, dy, 0]
        outside = np.maximum(np.maximum(lower - p, p - upper), 0).max(axis=1)
        close = outside < 2 * SWEEP_ALLOWANCE
        gap = tree.query(p[close])[0].min() if np.any(close) else np.inf
        if not np.all(close):
            gap = min(gap, outside[~close].min())
        minimum = min(minimum, gap)
    return minimum


class HeldSilhouette:
    """A visible foreground region at a loaded jaw. A single projection cannot measure contact depth."""

    def __init__(self, view, mask, anchor, camera, padding=0.0):
        self.view, self.camera = view, camera
        self.mask, self.padding = mask, padding
        binary = mask.astype(np.uint8)
        self.field = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5) - cv2.distanceTransform(
            binary, cv2.DIST_L2, 5
        )
        row, col, self.depth = view.project(anchor)
        rr, cc = np.nonzero(binary)
        # The apparent object span at the measured grip gives a local depth window.
        # It is an uncertainty region, not a reconstructed object surface.
        self.extent = self.depth * np.hypot((rr - row) / view.fy, (cc - col) / view.fx).max()
        self.grip_z = float(anchor[2])
        ray = np.asarray(anchor) - view.pos
        # A vertical extension projects only its component transverse to the viewing ray.
        # In a nearly overhead view the visible width provides no useful upper depth cut-off.
        horizontal = np.linalg.norm(ray[:2])
        self.upper_extent = self.extent * np.linalg.norm(ray) / horizontal if horizontal > 1e-6 else np.inf

    def distance(self, points, *, upper_carry=False):
        r, c, depth = self.view.project(points)
        h, w = self.view.shape
        ridx, cidx = np.rint(r).clip(0, h - 1).astype(int), np.rint(c).clip(0, w - 1).astype(int)
        signed = self.field[ridx, cidx] * np.maximum(0.0, depth) / max(self.view.fx, self.view.fy)
        span = self.extent
        if upper_carry:
            span = np.where(points[:, 2] >= self.grip_z, self.upper_extent, span)
        return np.maximum(signed, np.abs(depth - self.depth) - span) - self.padding

    @staticmethod
    def image_edges(rgb, tolerance):
        edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 40, 90)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1,) * 2)
        return cv2.dilate(edges, kernel).astype(bool)

    def visible_outline(self, rgb):
        interior = cv2.erode(self.mask.astype(np.uint8), np.ones((3, 3), np.uint8))
        return self.mask & ~interior.astype(bool) & self.image_edges(rgb, 1)

    def obscured_by(self, hand, outline=None, rgb=None):
        """Verify foreground hand CAD and, for partial occlusion, the still-visible payload contour."""
        rows, cols, z = self.view.project(hand_cloud(hand))
        height, width = self.mask.shape
        rr, cc = np.rint(rows).astype(int), np.rint(cols).astype(int)
        front = ((z > .015) & (z < self.depth - self.upper_extent - SWEEP_ALLOWANCE)
                 & (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width))
        if not front.any():
            return False
        occupied = np.zeros(self.mask.shape, dtype=np.uint8)
        occupied[rr[front], cc[front]] = 1
        # Close only the spacing between projected CAD surface samples.
        radius = int(np.clip(np.ceil(.002 * self.view.fx / np.median(z[front])), 1, 3))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        covered = cv2.dilate(occupied, kernel).astype(bool)
        fraction = np.count_nonzero(covered & self.mask) / np.count_nonzero(self.mask)
        if fraction > .5:
            return True
        if fraction < .25 or outline is None or rgb is None:
            return False
        # With partial occlusion, require current RGB support for a substantial,
        # spatially distributed portion of the original silhouette outside the hand.
        exclude = cv2.dilate(covered.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        visible = outline & ~exclude
        count = np.count_nonzero(visible)
        if count < max(12, .25 * np.count_nonzero(outline)):
            return False
        confirmed = visible & self.image_edges(rgb, 2)
        rr, cc = np.nonzero(confirmed)
        if len(rr) < (2. / 3.) * count:
            return False
        yr, xc = np.nonzero(outline)
        return np.ptp(rr) >= .25 * np.ptp(yr) and np.ptp(cc) >= .25 * np.ptp(xc)


class ReviewedSilhouette:
    """Carry the disputed projection with the grasp, across changing segmentations."""

    ambiguous = True

    def __init__(self, camera, view, previous, before, current, now):
        self.camera = camera
        self.previous, self.current = previous, current
        self.old_origin, self.origin = before[0], now[0]
        self.back = before[1] * now[1].inv()
        self.view = SimpleNamespace(pos=now[0] + self.back.inv().apply(view.pos - before[0]))

    def distance(self, points, *, upper_carry=False):
        if self.previous is None:
            # The claimant disappeared before it could be identified. Every point
            # is disputed until independent RGB geometry excludes it.
            return np.full(len(points), -1.0)
        old = self.old_origin + self.back.apply(points - self.origin)
        gap = self.previous.distance(old, upper_carry=upper_carry)
        if self.current is not None:
            gap = np.minimum(gap, self.current.distance(points, upper_carry=upper_carry))
        return gap


class StationaryLoad:
    """Short-lived RGB reference for the stationary hand during a prechecked raised crossing."""

    def __init__(self, arm, frame, carrier, moving_hand, views):
        self.arm, self.episode, self.carrier = arm, frame.episode, carrier
        self.views = {v.camera: v for v in views}
        self.outlines = {v.camera: v.visible_outline(frame.images[v.camera]) for v in views}
        self.last_seen = {v.camera: (frame.tick, moving_hand[0].copy()) for v in views}
        self.occluded_ticks = {}

    def steady(self, carrier):
        tip, rotation, sliders = self.carrier
        return (np.linalg.norm(carrier[0] - tip) < .002 and
                (carrier[1] * rotation.inv()).magnitude() < np.deg2rad(.5) and
                np.max(abs(carrier[2] - sliders)) < .002)

    def associate(self, name, mask, moving_hand, tick, rgb):
        reference = self.views.get(name)
        if reference is None:
            return None, 0.
        if mask is not None and mask_iou(reference.mask, mask) >= .5:
            self.last_seen[name] = tick, moving_hand[0].copy()
            return reference.mask | mask, 0.
        seen, tip = self.last_seen[name]
        if (0 <= tick - seen <= 50 and np.linalg.norm(moving_hand[0] - tip) <= SLIDER + SWEEP_ALLOWANCE
                and reference.obscured_by(moving_hand, self.outlines[name], rgb)):
            self.occluded_ticks.setdefault(name, []).append(tick)
            return reference.mask, SWEEP_ALLOWANCE
        return None, 0.


class MotionClearance:
    """Screen direct and policy actions without consulting task IDs, tool history or simulation objects."""

    def __init__(self, motion):
        self.motion = motion
        self.image_key = None
        self.masks = {}
        self.stationary = None
        self.rgb_frame = None
        self.loads = {}
        self.placed = []
        self.serial = 0
        self.active_review = None
        self.review_reference = None

    @contextmanager
    def watch_stationary_load(self, arm):
        hands, _ = self.scene()
        i = ARMS.index(arm)
        views = self.held_views(arm, hands[i], hands[1 - i])
        watch = StationaryLoad(arm, self.motion.backend.frame, hands[i], hands[1 - i], views)
        self.stationary = watch
        try:
            yield watch
        finally:
            self.stationary = None
            self.image_key = None

    def grip_mask(self, frame, name, view, seed, other_seed):
        row, col, depth = view.project(seed)
        y, x = int(round(row)), int(round(col))
        h, w = view.shape
        if depth <= .015 or not (0 <= y < h and 0 <= x < w):
            return None
        try:
            hit = self.motion.backend.sight.client.segment(frame.images[name], query=PointQuery(point=(y, x)), min_score=.2)
        except (HttpCallError, httpx.TransportError):
            return None
        mask = hit.mask
        if mask is None or mask.shape != (h, w) or not mask[y, x]:
            return None
        _, labels = cv2.connectedComponents(mask.astype(np.uint8))
        mask = labels == labels[y, x]
        if np.any(mask[0]) or np.any(mask[-1]) or np.any(mask[:, 0]) or np.any(mask[:, -1]):
            return None
        a, b, z = view.project(other_seed)
        v, u = int(round(a)), int(round(b))
        if z > .015 and 0 <= v < h and 0 <= u < w and mask[v, u]:
            return None
        return mask

    def held_views(self, arm, hand, other):
        frame = self.motion.backend.frame
        sight = self.motion.backend.sight
        if not getattr(sight, "rig", None) or not callable(
            getattr(getattr(sight, "client", None), "segment", None)
        ):
            return []
        key = frame.episode, frame.tick
        if self.image_key != key:
            self.masks.clear()
            self.image_key = key
        key_arm = arm
        if self.active_review is not None and self.active_review["trigger"].get("pair", "").endswith(
            f"_{arm}_payload"
        ):
            key_arm = arm, id(self.active_review)
        if key_arm in self.masks:
            return self.masks[key_arm]
        found = []
        # Sample between the pads, 20 mm back from the nominal fingertip. Exclude
        # wrist views of the hand itself, clipped regions and merged silhouettes.
        seed = hand[0] + hand[1].apply([-0.020, 0, 0])
        other_seed = other[0] + other[1].apply([-0.020, 0, 0])
        for name, view in sight.rig.views(frame).items():
            if sight.rig.cameras[name][2] in ("left_wrist", "right_wrist"):
                continue
            mask = self.grip_mask(frame, name, view, seed, other_seed)
            ambiguous = False
            if mask is None and key_arm != arm and name in self.active_review["trigger"]["views"]:
                # A merged silhouette cannot identify the load, but is a conservative
                # region to cross-check. It cannot by itself clear a disputed sweep.
                rc = pixel(view, seed)
                other_rc = pixel(view, other_seed)
                if rc is not None and other_rc is not None and self.rgb_frame is not None:
                    mk = name, rc
                    if mk not in self.rgb_frame.masks:
                        self.rgb_frame.masks[mk] = point_mask(sight.client, frame.images[name], rc)
                    candidate = self.rgb_frame.masks[mk]
                    if (
                        candidate is not None
                        and candidate[other_rc]
                        and candidate.mean() < 0.5
                        and not any(
                            x.any() for x in (candidate[0], candidate[-1], candidate[:, 0], candidate[:, -1])
                        )
                    ):
                        mask, ambiguous = candidate, True
            padding = 0.0
            if self.stationary is not None and self.stationary.arm == arm:
                mask, padding = self.stationary.associate(name, mask, other, frame.tick, frame.images[name])
            if mask is not None:
                silhouette = HeldSilhouette(view, mask, hand[0], name, padding)
                silhouette.ambiguous = ambiguous
                found.append(silhouette)
        if key_arm != arm:
            review = self.active_review
            camera = review["trigger"]["views"][0]
            if self.rgb_frame is not None and camera in self.rgb_frame.views:
                live = next((v for v in found if v.camera == camera), None)
                if self.review_reference is None or self.review_reference[0] is not review:
                    self.review_reference = (
                        review,
                        self.rgb_frame.views[camera],
                        live,
                        hand,
                        self.loads.get(ARMS.index(arm)),
                    )
                _, view, past, before, _ = self.review_reference
                found = [ReviewedSilhouette(camera, view, past, before, live, hand)]
        self.masks[key_arm] = found
        return found

    def scene(self):
        frame = self.motion.backend.frame
        hands = [hand_pose(frame.wrists[a]) for a in ARMS]
        targets = self.motion.finger_targets.reshape(2, 2)
        held = [loaded_jaw(hand[2], targets[i]) for i, hand in enumerate(hands)]
        self.observe(frame, hands, held)
        return hands, held

    def observe(self, frame, hands, held):
        sight = self.motion.backend.sight
        if not getattr(sight, "rig", None) or not callable(
            getattr(getattr(sight, "client", None), "segment", None)
        ):
            return
        if self.rgb_frame is not None:
            prev = self.rgb_frame.frame
            if frame.episode == prev.episode and frame.tick == prev.tick:
                return
            if frame.episode != prev.episode or frame.tick < prev.tick:
                self.loads.clear()
                self.placed.clear()
                self.serial = 0
        self.rgb_frame = current = VisualObservation(frame, sight.rig, sight.client, hands, hand_cloud)
        for i, loaded in enumerate(held):
            history = self.loads.get(i)
            if loaded:
                if history is None:
                    self.loads[i] = HeldHistory(current, current)
                else:
                    history.update(current, i)
            elif history is not None:
                self.loads.pop(i)
                if history.settled:
                    self.serial += 1
                    track = PlacedLoad(self.serial, i, history, frame.tick)
                    if track.source:
                        self.placed.append(track)
        for track in self.placed:
            track.update(current)
        self.placed = [
            t
            for t in self.placed
            if frame.tick - t.last_seen <= 120
            and not any(
                h.settled
                and t.release_tick <= h.start_tick
                and frame.tick - h.start_tick <= 40
                and t.grasped_again(current, hands[i])
                for i, h in self.loads.items()
            )
        ]

    def check(self, scene, start, end, *, evidence=None, reserve_for=None, request_review=False):
        reference, held = scene
        travel = [
            np.linalg.norm(b[0] - a[0]) + 0.16 * (b[1] * a[1].inv()).magnitude() + max(abs(b[2] - a[2]))
            for a, b in zip(start, end)
        ]
        if max(travel) < 1.0e-5:
            return None
        active = [i for i, t in enumerate(travel) if t >= 1.0e-5]
        rig = getattr(self.motion.backend.sight, "rig", None)
        masks = [
            self.held_views(arm, reference[i], reference[1 - i]) if held[i] else []
            for i, arm in enumerate(ARMS)
        ]
        if self.stationary is not None:
            owner = ARMS.index(self.stationary.arm)
            if (
                self.motion.backend.frame.episode != self.stationary.episode
                or not all(held)
                or not self.stationary.steady(reference[owner])
                or not masks[owner]
            ):
                return dict(reached=False, reason="reobserve_held_payload", arm=self.stationary.arm)
        margins = {"opposite_hands": SWEEP_ALLOWANCE}
        placed = {}
        for track in self.placed:
            for i in active:
                a, b = start[i], end[i]
                fixed = np.linalg.norm(b[0] - a[0]) + 0.16 * (b[1] * a[1].inv()).magnitude() < 1.0e-5
                if fixed and (
                    i == track.owner
                    and track.opening_at_release
                    and np.all(b[2] >= a[2])
                    or np.all(b[2] <= a[2])
                    and track.centered(grip_site(a))
                ):
                    continue
                key = f"{ARMS[i]}_against_placed_{track.serial}"
                placed[key] = (i, track)
                margins[key] = SWEEP_ALLOWANCE
        if rig:
            margins.update({f"{ARMS[i]}_table": 0.0 for i in active})
        # Allow for the hand surface sampling error at a visible, depth-bounded payload.
        for owner, views in enumerate(masks):
            if views:
                # Preflight a raised traversal with the same extra margin that its
                # stationary silhouette will need if the moving wrist hides it.
                margin = 2 * SWEEP_ALLOWANCE if ARMS[owner] == reserve_for else SWEEP_ALLOWANCE
                margins[f"{ARMS[1 - owner]}_against_{ARMS[owner]}_payload"] = margin
        initial, minimum, final = {}, {}, {}
        disputed, sample_ids, rotations = {}, {}, {}
        steps = max(1, int(np.ceil(sum(travel) / 0.003)))
        for k in range(steps + 1):
            hands = [interpolate_pose(a, b, k / steps) for a, b in zip(start, end)]
            clouds = [hand_cloud(h) for h in hands]
            gaps = {"opposite_hands": hand_distance(clouds[0], hands[1])}
            for key, (i, track) in placed.items():
                distances = track.gap(clouds[i])
                gaps[key] = float(distances.min())
                if track.witnesses and gaps[key] <= margins[key]:
                    disputed.setdefault(key, []).append(clouds[i][distances <= margins[key]])
            if rig:
                gaps.update({f"{ARMS[i]}_table": clouds[i][:, 2].min() - rig.table_z for i in active})
            for owner, views in enumerate(masks):
                if not views:
                    continue
                # Transform the candidate into the carrier's measured pose so
                # a bimanual move is checked in relative coordinates.
                carrier = hands[owner]
                ref = reference[owner]
                points = ref[0] + (ref[1] * carrier[1].inv()).apply(clouds[1 - owner] - carrier[0])
                key = f"{ARMS[1 - owner]}_against_{ARMS[owner]}_payload"
                distances = np.maximum.reduce(
                    [view.distance(points, upper_carry=held[1 - owner]) for view in views]
                )
                gaps[key] = distances.min()
                if len(views) == 1 and owner in self.loads and gaps[key] <= margins[key]:
                    ids = np.flatnonzero(distances <= margins[key])
                    disputed.setdefault(key, []).append(points[ids])
                    sample_ids.setdefault(key, []).append(ids)
                    rotation = ref[1] * carrier[1].inv() * hands[1 - owner][1]
                    rotations.setdefault(key, []).append(rotation)
            if k == 0:
                initial = minimum = gaps
            else:
                minimum = {name: min(minimum[name], value) for name, value in gaps.items()}
            final = gaps
        for name, margin in margins.items():
            gap = minimum[name]
            check = dict(
                pair=name,
                initial_m=float(initial[name]),
                minimum_m=float(gap),
                final_m=float(final[name]),
                margin_m=margin,
            )
            if name.endswith("_payload"):
                owner = ARMS.index(name.split("_against_")[1].split("_")[0])
                check.update(evidence="loaded_jaw_rgb_projection", views=[v.camera for v in masks[owner]])
            elif name in placed:
                track = placed[name][1]
                check.update(
                    evidence="released_object_rgb" if track.witnesses else "last_seen_region",
                    released_by_arm=ARMS[track.owner],
                    last_held_tick=track.last_held_tick,
                    release_tick=track.release_tick,
                    last_seen_tick=track.last_seen,
                    views=list(track.witnesses),
                )
            else:
                check["evidence"] = "hand_CAD_and_table" if name.endswith("_table") else "opposing_hand_CAD"
            if evidence is not None:
                evidence.append(check)
            ambiguous = name.endswith("_payload") and any(
                getattr(v, "ambiguous", False) for v in masks[owner]
            )
            if gap > margin or (
                not ambiguous
                and initial[name] <= margin
                and gap >= initial[name] - 0.0002
                and final[name] >= initial[name] - 0.0001
            ):
                continue
            if name in disputed:
                points = np.vstack(disputed[name])
                if request_review and len(check["views"]) == 1:
                    review = dict(
                        cleared=False,
                        at_risk_samples=len(points),
                        unresolved_samples=len(points),
                        views=[],
                        status="review_on_original_prefix",
                    )
                elif name in placed:
                    review = placed[name][1].check_other_views(self.rgb_frame, points, margin)
                else:
                    owner = ARMS.index(name.split("_against_")[1].split("_")[0])
                    options = {}
                    if name in sample_ids:
                        # Bound the motion of a material point in the load's frame to
                        # its nearest temporal sample, including the rotating carrier.
                        other = 1 - owner
                        separation = max(np.linalg.norm(p[other][0] - p[owner][0]) for p in (start, end))
                        angle = [(b[1] * a[1].inv()).magnitude() for a, b in zip(start, end)]
                        shifts = [b[0] - a[0] for a, b in zip(start, end)]
                        sweep = (
                            np.linalg.norm(shifts[other] - shifts[owner])
                            + np.max(abs(end[other][2] - start[other][2]))
                            + separation * angle[owner]
                        )
                        extra = sweep / (2 * steps) + max(0.0, margin - SWEEP_ALLOWANCE)
                        turning = sum(angle) / (2 * steps)

                        def refine(indices):
                            return refine_hand_samples(
                                points, sample_ids[name], rotations[name], indices, extra, turning
                            )

                        options["refine"] = refine
                    review = self.loads[owner].check_other_views(
                        owner, masks[owner][0], points, margin, **options
                    )
                check["cross_view"] = review
                if self.active_review is not None:
                    saved = self.active_review
                    saved["last_cross_view"] = review
                    for camera in review.get("attempted_views", ()):
                        if camera not in saved["attempted_views"]:
                            saved["attempted_views"].append(camera)
                    for view in review.get("views", ()):
                        for camera in (view["camera"], view.get("grip_confirmation", {}).get("camera")):
                            if camera and camera not in saved["views_checked"]:
                                saved["views_checked"].append(camera)
                if review["cleared"]:
                    continue
            return dict(
                reached=False,
                reason="swept_path_conflict",
                collision=check,
                next_action="Choose a path that increases the measured separation or obtain another view.",
            )
        return None

    def cartesian(self, arm, waypoints, rotation, gripper, *, reserve_for=None, request_review=False):
        scene = self.scene()
        index = ARMS.index(arm)
        poses = list(scene[0])
        sliders = poses[index][2]
        if gripper == -1:
            sliders = np.full(2, 0.044)
        elif gripper == 1 and not scene[1][index]:
            sliders = np.zeros(2)
        options = {"reserve_for": reserve_for} if reserve_for is not None else {}
        if request_review:
            options["request_review"] = True
        for target in waypoints:
            after = list(poses)
            after[index] = np.asarray(target), rotation, sliders
            conflict = self.check(scene, poses, after, **options)
            if conflict:
                return conflict
            poses = after
        return None

    def raised_crossing(self, arm, xyz, rotation, conflict):
        """Find a short, level passage over the opposite load, keeping the current grasp and wrist."""
        i = ARMS.index(arm)
        other = ARMS[1 - i]
        pair = conflict.get("collision", {}).get("pair")
        if pair not in (f"{arm}_against_{other}_payload", f"{other}_against_{arm}_payload"):
            return None
        hands, held = self.scene()
        origin, current, _ = hands[i]
        carrier = hands[1 - i][0]
        lateral = xyz[:2] - origin[:2]
        if (
            not all(held)
            or origin[2] <= carrier[2]
            or np.linalg.norm(lateral) <= SWEEP_ALLOWANCE
            or np.dot(lateral, carrier[:2] - origin[:2]) <= 0
            or (rotation * current.inv()).magnitude() > 1e-5
        ):
            return None
        if not self.held_views(other, hands[1 - i], hands[i]):
            return None
        # Search within one full jaw span above the higher endpoint. Check the vertical
        # leg too: a clearer endpoint alone does not make the transit safe.
        base_z = max(origin[2], xyz[2])
        for lift in np.arange(0.0, 2 * SLIDER + 1e-9, 2 * SWEEP_ALLOWANCE):
            height = base_z + lift
            above_start = np.r_[origin[:2], height]
            above_goal = np.r_[xyz[:2], height]
            path = [above_start, above_goal] if height > origin[2] + 1e-6 else [above_goal]
            if self.cartesian(arm, path, current, 0, reserve_for=other) is None:
                return path
        return None

    def reviewed_prefix(self, commands, review):
        """Release only a short prefix of the supplied joint trajectory, using this RGB readback."""
        frame = self.motion.backend.frame
        tick = self.motion.backend.tick
        original = review["trigger"]

        def hold(reason):
            return 0, dict(
                reached=False,
                reason="swept_path_conflict",
                collision=original,
                review_stop=reason,
                next_action="Reobserve the disputed path from the measured pose.",
            )

        if frame.tick != tick:
            return hold("missing_current_readback")
        scene = self.scene()
        hands, held = scene
        pair = original["pair"]
        if original["evidence"] == "loaded_jaw_rgb_projection":
            owner = ARMS.index(pair.split("_against_")[1].split("_")[0])
            self.active_review = review
            try:
                witnessed = held[owner] and self.held_views(ARMS[owner], hands[owner], hands[1 - owner])
            finally:
                self.active_review = None
            if not witnessed:
                return hold("held_silhouette_unavailable")
            if self.review_reference is not None and self.review_reference[0] is review:
                _, _, _, before, history = self.review_reference
                if (
                    self.loads.get(owner) is not history
                    or np.max(np.abs(before[2] - hands[owner][2])) > 0.002
                ):
                    return hold("held_grasp_changed")
        elif not any(pair.endswith(f"_placed_{track.serial}") and track.witnesses for track in self.placed):
            return hold("placed_silhouette_unavailable")
        # Bound translation and rotation separately, including out-and-back motion. Each
        # row still goes through the ordinary swept CAD, table, placed and held checks.
        measured = [(h[0], h[1]) for h in hands]
        previous = measured
        sent = getattr(self.motion.backend, "sent_joint_target", None)
        if sent is not None and sent[:2] == (frame.episode, tick):
            last = sent[2]
            previous = [self.motion.forward(last[part], arm) for arm, part in zip(ARMS, PARTITION)]
        distance, angle = np.zeros(2), np.zeros(2)
        count = 0
        for cmd in commands:
            q = np.asarray(cmd["action"])
            poses = [self.motion.forward(q[part], arm) for arm, part in zip(ARMS, PARTITION)]
            distance += [np.linalg.norm(p - old[0]) for (p, _), old in zip(poses, previous)]
            angle += [(r * old[1].inv()).magnitude() for (_, r), old in zip(poses, previous)]
            # Setpoint increments bound the newly requested motion. The servo can
            # still be catching up; the complete measured-to-target sweep is tested
            # by prefix(), and the look-ahead is capped at one ordinary waypoint.
            if (
                max(distance) > WAYPOINT_DISTANCE / 2
                or max(angle) > WAYPOINT_ANGLE / 2
                or any(
                    np.linalg.norm(p - m[0]) > WAYPOINT_DISTANCE
                    or (r * m[1].inv()).magnitude() > WAYPOINT_ANGLE
                    for (p, r), m in zip(poses, measured)
                )
            ):
                break
            previous = poses
            count += 1
        if count == 0:
            return hold("native_increment_exceeds_review_step")
        self.active_review = review
        try:
            permitted, stop = self.prefix(commands[:count])
        finally:
            self.active_review = None
        if review["last_review_tick"] != tick:
            review["readbacks"] += 1
            review["last_review_tick"] = tick
        if permitted and review["first_step_tick"] is None:
            review["first_step_tick"] = tick
        # A later disputed row has not been sent. Obtain a new frame after the
        # verified prefix and test that row again, without substituting any command.
        if permitted and single_view_warning(stop):
            stop = None
        return permitted, stop

    def prefix(self, commands, *, request_review=False):
        scene = self.scene()
        poses = scene[0]
        previous = self.motion.backend.frame.joints.reshape(2, 6)
        command_start = self.motion.finger_targets.reshape(2, 2)
        for i, cmd in enumerate(commands):
            target = np.asarray(cmd["action"])
            joints = np.stack([target[part] for part in PARTITION])
            delta = joints - previous
            divisions = max(1, int(np.ceil(np.abs(delta).sum(axis=1).max() / np.deg2rad(5))))
            for j in range(1, divisions + 1):
                following = []
                for k, arm in enumerate(ARMS):
                    tcp, rot = self.motion.forward(previous[k] + delta[k] * j / divisions, arm)
                    sliders = target[FINGERS[k]]
                    measured = scene[0][k][2]
                    # Preserve actual jaw width while a command maintains squeeze;
                    # otherwise include opening and closure in the swept geometry.
                    if scene[1][k]:
                        sliders = np.where(
                            sliders > command_start[k] + 0.0001, np.maximum(measured, sliders), measured
                        )
                    following.append((tcp, rot, sliders))
                conflict = self.check(scene, poses, following, request_review=True) if request_review else self.check(scene, poses, following)
                if conflict:
                    return i, conflict
                poses = following
            previous = joints
        return len(commands), None
