"""Track a vessel's two end contours with ViSP moving edges in calibrated RGB."""
from itertools import combinations
from pathlib import Path
import struct
import subprocess

import cv2
import numpy as np
from scipy.optimize import least_squares

from pyrua_lift2_grasp import tip_pose
from pyrua_lift2_instances import instance_name
from pyrua_lift2_rims import Edges, Ring, UP, evidence as rim_evidence, independent, intersections, mask_ends, project, unit, wrist
from pyrua_lift2_shape import RimAppearance, ShapeObservation, independent_side_views, separate_views


NATIVE = Path(__file__).with_name(".visp") / "edge-sites"
ENDS = ("mouth", "base")


def edge_observations(frame, views, rings, search):
    """Native ViSP searches along each projected contour normal. Keep camera/landmark identities."""
    packets, partitions = [], []
    for camera, view in views.items():
        gray = cv2.cvtColor(frame.images[camera], cv2.COLOR_RGB2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(12, 12)).apply(gray)
        samples = []
        for name, ring in rings.items():
            uv, depth = project(view, ring.points())
            tangent = np.roll(uv, -1, axis=0) - np.roll(uv, 1, axis=0)
            normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            normals /= np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))
            pad = search + 5
            keep = ((depth > .03) & (uv > pad).all(axis=1) &
                    (uv < np.array(gray.shape[::-1]) - pad).all(axis=1))
            if np.count_nonzero(keep) < 12:
                continue
            angles = np.arctan2(normals[keep, 1], normals[keep, 0])
            samples.append(np.column_stack((uv[keep], angles)))
            partitions.append((camera, name, keep, normals[keep]))
        if samples:
            sites = np.vstack(samples).astype("<f4")
            packets.extend((struct.pack("<5I", *gray.shape, len(sites), search, 1), gray.tobytes(), sites.tobytes()))
    if not packets:
        return {}
    run = subprocess.run([NATIVE], input=b"".join(packets), capture_output=True, check=True, timeout=6,
                         env={"LC_ALL": "C", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    results = np.frombuffer(run.stdout, dtype="<f4").reshape(-1, 3)
    observations = {key: {} for key in rings}
    offset = 0
    for camera, name, keep, normals in partitions:
        end = offset + len(normals)
        match = results[offset:end]
        if len(match) != len(normals):
            raise RuntimeError("Incomplete ViSP moving-edge response")
        offset = end
        ok = match[:, 2] == 1
        if ok.sum() >= 12:
            observations[name][camera] = (np.flatnonzero(keep)[ok], match[ok, :2], normals[ok])
    return observations


def triangulate(views, points):
    picks = {k: [v] for k, v in points.items()}
    best = None
    for candidate in intersections(views, picks):
        errors = {k: np.linalg.norm(project(views[k], candidate)[0] - p) for k, p in points.items()}
        good = [k for k, e in errors.items() if e <= 7]
        if len(good) < 2:
            continue
        score = (-len(good), np.mean([errors[k] for k in good]))
        if best is None or score < best[0]:
            best = score, candidate, good
    if best is None:
        return None
    _, candidate, good = best
    return least_squares(lambda p: np.concatenate([project(views[k], p)[0] - points[k] for k in good]),
                         candidate, loss="soft_l1", f_scale=2).x


def fit_end(ring, views, observations, search, new):
    if len(observations) < 2:
        return None
    offsets = ring.points() - ring.center

    def errors(p, k):
        indices, hits, normals = observations[k]
        uv, _ = project(views[k], ring.center + p[:3] + offsets[indices] * p[3])
        return np.sum((uv - hits) * normals, axis=1)

    def residual(p):
        return np.r_[np.concatenate([errors(p, k) for k in observations]),
                     p[:3] / .012, (p[3] - 1) / (.40 if new else .08)]
    result = least_squares(residual, [0., 0., 0., 1.], loss="soft_l1", f_scale=.95,
                           bounds=([-.023, -.023, -.023, .70], [.023, .023, .023, 1.38]), max_nfev=28)
    p = result.x
    center = ring.center + p[:3]
    certified = {}
    for k, (indices, xy, _) in observations.items():
        err = abs(errors(p, k))
        good = err <= 1.75
        sectors = len(set((indices[good] // 6).tolist()))
        if good.sum() >= 15 and sectors >= 5 and np.median(err) <= 1.55:
            certified[k] = round(float(np.median(err)), 3)
    rays = [unit(center - views[k].pos) for k in certified]
    if len(rays) < 2 or max(np.linalg.norm(np.cross(a, b)) for a, b in combinations(rays, 2)) < .23:
        return None
    scale = [float(project(views[k], center)[1]) / np.sqrt(views[k].fx * views[k].fy) for k in certified]
    conditioning = np.linalg.eigvalsh(sum(np.eye(3) - np.outer(r, r) for r in rays))[0]
    error = float(np.median(scale) * (1.25 + np.median(list(certified.values()))) / np.sqrt(max(.05, conditioning)))
    return Ring(center, ring.normal, float(ring.radius * p[3])), dict(views=certified, uncertainty_m=error)


def fit_contours(frame, views, rings, search, new):
    edges = edge_observations(frame,views,rings,search)
    return {n:fit_end(r,views,edges.get(n,{}),search,new) for n,r in rings.items()}


def contour_contrast(gray, view, points):
    uv, depth = project(view, points)
    if (depth <= .03).any() or (uv < 4).any() or (uv >= np.array(gray.shape[::-1])-4).any():
        return None
    tangent = np.roll(uv,-1,axis=0) - np.roll(uv,1,axis=0)
    normal = np.column_stack((-tangent[:,1],tangent[:,0]))
    normal /= np.maximum(1e-8, np.linalg.norm(normal,axis=1,keepdims=True))
    xy = (uv[:,None,:] + np.array([-3,-2,-1,1,2,3])[None,:,None]*normal[:,None,:]).astype("float32")
    pixels = cv2.remap(gray, xy[...,0], xy[...,1], cv2.INTER_LINEAR)
    return np.abs(pixels[:,:3].mean(axis=1) - pixels[:,3:].mean(axis=1))


class ContourMotion:
    """Compare the moving and world-stationary contours in the reference and current RGB."""
    def __init__(self, frame, views, rings, arm):
        self.views = views
        self.gray = {k:cv2.cvtColor(frame.images[k], cv2.COLOR_RGB2GRAY) for k in views}
        self.points = {n:r.points() for n,r in rings.items()}
        self.tip, self.rot = wrist(frame, arm)
        self.tick = frame.tick

    def displacement(self, tip, rot):
        turn = rot*self.rot.inv()
        return max(np.linalg.norm(tip+turn.apply(p.mean(0)-self.tip)-p.mean(0)) for p in self.points.values())

    def votes(self, frame, views, tip, rot, accepted):
        supporters = {}
        turn = rot*self.rot.inv()
        gray = {k:cv2.cvtColor(frame.images[k],cv2.COLOR_RGB2GRAY) for k in views}
        for n, (_, evidence) in accepted.items():
            still = self.points[n]
            moving = tip + turn.apply(still-self.tip)
            good = []
            for k in evidence["views"]:
                old, now = self.views[k], views[k]
                if np.mean(np.linalg.norm(project(now,moving)[0]-project(now,still)[0],axis=1)) < 1.5:
                    continue
                old_still = contour_contrast(self.gray[k],old,still)
                old_move = contour_contrast(self.gray[k],old,moving)
                new_still = contour_contrast(gray[k],now,still)
                new_move = contour_contrast(gray[k],now,moving)
                if any(p is None for p in (old_still,old_move,new_still,new_move)):
                    continue
                # An unrelated tabletop edge can fit perfectly in a single image. Demand a
                # gain at the moving contour and a relative gain over the stationary hypothesis.
                gain = new_move-old_move
                sector_gain = np.median((gain - (new_still-old_still)).reshape(8,-1),axis=1)
                if np.median(gain) >= 1.5 and np.count_nonzero(sector_gain > 3.) >= 4:
                    good.append(k)
            if any(independent(views,pair,moving.mean(0)) for pair in combinations(good,2)):
                supporters[n] = good
        return supporters


class HeldVessel:
    """Freeze the two RGB landmarks in one measured gripper frame for this grasp."""
    def __init__(self, frame, views, arm, hand, rings, errors, *, visual_frame=None, visual_views=None):
        tick, wrist_state = frame.tick, frame.wrists[arm]
        tip, rot = tip_pose(wrist_state)
        self.tick = tick
        # A pickup may start during occlusion. Pair the last RGB geometry with the wrist
        # at load onset, not with a later wrist that may already have lifted the object.
        if visual_frame is not None:
            load_tick, load_tip, load_rot, _ = hand.load_start
            if visual_frame.tick <= load_tick:
                self.tick, tip, rot = load_tick, load_tip, load_rot
            else:
                self.tick = visual_frame.tick
                tip, rot = wrist(visual_frame, arm)
        self.last_rgb_tick = frame.tick if visual_frame is None else visual_frame.tick
        self.pickup_rgb_tick = self.last_rgb_tick
        self.settling = visual_frame is not None
        self.confirm_after = hand.confirm_after
        self.sliders = np.array(wrist_state["sliders_m"])
        self.start = np.stack([rings[n].center for n in ENDS])
        self.local = rot.inv().apply(self.start-tip)
        self.bias_local = np.zeros_like(self.local)
        self.length = float(np.linalg.norm(self.local[0]-self.local[1]))
        self.radii = [rings[n].radius for n in ENDS]
        self.errors = np.array([errors[n] for n in ENDS])
        if visual_frame is not None:
            visual_tip, visual_rot = wrist(visual_frame,arm)
            swept = tip + (rot*visual_rot.inv()).apply(self.start-visual_tip)
            jaw_change = np.max(np.abs(self.sliders-visual_frame.wrists[arm]["sliders_m"]))
            self.errors = np.hypot(self.errors,np.linalg.norm(swept-self.start,axis=1)+jaw_change)
        self.seen = [self.last_rgb_tick, self.last_rgb_tick]
        self.confirmed = False
        self.motion_verified = False
        self.motion_tick = None
        self.motion_views = {}
        self.reference = ContourMotion(frame if visual_frame is None else visual_frame,
                                       views if visual_views is None else visual_views,rings,arm)
        self.reference.tip, self.reference.rot = tip, rot
        self.last_hand_tick = self.tick
        self.last_pose = (tip, rot)
        self.unseen_travel = 0.

    def check_hand(self, hand, tick, wrist_state):
        sliders = np.asarray(wrist_state["sliders_m"])
        if self.settling and hand.target is not None and hand.load_start is not None:
            # The pads can still close onto the vessel during the first few readbacks.
            if (tick-self.tick <= 15 and not self.confirmed and np.all(sliders <= self.sliders+.0005)
                    and np.all(sliders-hand.target >= .0015)):
                self.sliders = sliders.copy()
            if hand.loaded_motion or tick-self.tick > 15:
                self.settling = False
        if (hand.confirm_after != self.confirm_after or hand.target is None or
                np.max(np.abs(sliders-self.sliders)) > .003 or
                np.any(np.asarray(hand.target) > self.sliders+.001)):
            return "grasp_changed"
        tip, rot = tip_pose(wrist_state)
        old_tip, old_rot = self.last_pose
        self.unseen_travel += float(np.linalg.norm(tip-old_tip) + np.linalg.norm(self.local,axis=1).max()
                                    * (rot*old_rot.inv()).magnitude())
        self.last_pose = (tip, rot)
        self.last_hand_tick = tick
        return None

    def centers(self, tip, rot, corrected):
        local = self.local + self.bias_local if corrected else self.local
        return tip + rot.apply(local)

    def rings_at(self, tip, rot):
        points = self.centers(tip, rot, True)
        axis = unit(points[0]-points[1])
        return {n: Ring(points[i], axis, self.radii[i]) for i,n in enumerate(ENDS)}

    def correct(self, frame, views, arm, tip, rot, fits, hand):
        """Fuse independent RGB fits around the fixed kinematic prior, preserving rigid length."""
        tick = frame.tick
        # A moving jaw can disturb the glass or occlude its foot while the fingers
        # are still closing. Keep predicting until the two pads have settled.
        moved_under_load = hand.loaded_motion and (self.confirmed or hand.pads_steady(tick))
        nominal = self.centers(tip, rot, False)
        accepted = {}
        comotion = False
        for i, n in enumerate(ENDS):
            if fits[n] is None:
                continue
            ring, info = fits[n]
            sigma = info["uncertainty_m"]
            innovation = ring.center - nominal[i]
            if sigma > .010 or np.linalg.norm(innovation) > min(.012, max(.004, 2.*sigma)):
                continue
            travel = nominal[i] - self.start[i]
            distance = np.linalg.norm(travel)
            # An edge that stayed on the table cannot verify an object that followed a test lift.
            if distance >= .006 and np.dot(ring.center-self.start[i], travel) < .5*distance**2:
                continue
            accepted[n] = fits[n]
            if moved_under_load and distance >= .006:
                comotion = True
        if len(accepted) == 2:
            observed_length = np.linalg.norm(accepted["mouth"][0].center-accepted["base"][0].center)
            if abs(observed_length-self.length) > .010:
                return {}
        shift_from_reference = self.reference.displacement(tip,rot)
        if shift_from_reference >= .006:
            votes = self.reference.votes(frame,views,tip,rot,accepted)
            self.motion_verified = bool(votes) and moved_under_load
            if not self.motion_verified:
                return {}
            self.confirmed |= comotion
            self.motion_tick, self.motion_views = tick, votes
        else:
            self.motion_verified = self.confirmed
        if not accepted:
            return {}
        shifts = {}
        for i, n in enumerate(ENDS):
            if n in accepted:
                ring, info = accepted[n]
                sigma = info["uncertainty_m"]
                # The invariant wrist-relative anchor prevents repeated residuals from accumulating.
                wrist_sigma = .003
                gain = wrist_sigma**2 / (wrist_sigma**2 + sigma**2)
                shifts[n] = gain * (ring.center-nominal[i])
                self.seen[i] = tick
        if len(shifts) == 1:
            shift = next(iter(shifts.values()))
            corrected = nominal + shift
        else:
            points = nominal + np.stack([shifts[n] for n in ENDS])
            half = .5*self.length*unit(points[0]-points[1])
            corrected = points.mean(axis=0) + np.stack((half, -half))
        self.bias_local = rot.inv().apply(corrected-nominal)
        self.last_rgb_tick = tick
        self.unseen_travel = 0.
        if self.motion_tick == tick or (not self.confirmed and np.max(np.linalg.norm(nominal-self.start,axis=1)) < .001):
            self.reference = ContourMotion(frame,views,self.rings_at(tip,rot),arm)
        return accepted


def hint_pixels(hints, views):
    if hints is not None and not isinstance(hints, dict):
        raise ValueError("hints maps mouth/base to {camera:[row,column]}")
    picks = {n: {} for n in ENDS}
    for name, pts in (hints or {}).items():
        if name not in ENDS or not isinstance(pts, dict):
            raise ValueError("hints maps mouth/base to {camera:[row,column]}")
        for k, rc in pts.items():
            if (k not in views or not isinstance(rc, (list,tuple)) or len(rc) != 2 or
                any(type(x) is not int or not 0 <= x < limit for x, limit in zip(rc, views[k].shape))):
                raise ValueError("Supply native integer row,column in a calibrated view")
            picks[name][k] = np.array(rc[::-1], dtype=float)
    return picks


class VesselTrack:
    """A visually measured rigid axis. Jaw motion predicts search regions but cannot certify either end."""
    def __init__(self, arm):
        self.arm = arm
        self.prompt = self.episode = self.report = self.rings = None
        self.last_tick = self.last_good = -1000
        self.height = self.rest_z = None
        self.carried = False
        self.event_sink = None
        self.held = None
        self.last_base_tick = -1000
        self.visual_errors = {}
        self.last_grasp_loss = None
        self.shape_reference = None
        self.length_samples = []
        self.last_shape_check = self.last_axis_tick = -1000
        self.axis_base = None
        self.appearances = []
        self.last_visual = None
        self.last_reacquire = -1000
        self.seed_views = {}

    def due(self, tick, hand):
        interval = 5 if self.held is not None or hand.load_start is not None else 15
        return self.rings is not None and self.last_tick != tick and tick % interval == 0

    def reset_visual(self, episode, prompt):
        sink = self.event_sink
        self.__init__(self.arm)
        self.episode, self.prompt, self.event_sink = episode, prompt, sink

    def invalidate_grasp(self, tick, reason):
        self.last_visual = None
        if self.held is not None:
            h = self.held
            last = h.centers(*h.last_pose, False)
            settling_in_place = not h.confirmed and np.max(np.linalg.norm(last-h.start,axis=1)) <= .003
            self.held = None
            self.last_grasp_loss = dict(tick=tick, reason=reason)
            # The fingers can settle twice before the test lift. Drop the transform but
            # keep a still-visible world contour as a search seed for the next squeeze.
            if not settling_in_place:
                self.last_good = self.last_base_tick = -1000
            self.last_tick = -1000
            self.report = None

    def observe_hand(self, episode, tick, wrist_state, hand):
        if self.held is not None and self.episode == episode:
            if tick < self.held.last_hand_tick:
                raise ValueError("Out-of-order wrist readback for an active grasp")
            was_confirmed = self.held.confirmed
            reason = self.held.check_hand(hand, tick, wrist_state)
            if reason:
                self.invalidate_grasp(tick, reason)
                return reason if was_confirmed else None

    def _begin_grasp(self, frame, views, hand, rings, errors, *, both_visible):
        if hand.load_start is None or hand.target is None:
            return
        if self.shape_reference and frame.tick-self.last_axis_tick>30:
            return
        tick, old_tip, old_rot, old_sliders = hand.load_start
        w = frame.wrists[self.arm]
        tip, rot = wrist(frame, self.arm)
        sliders = np.array(w["sliders_m"])
        previously_verified = False
        if both_visible and hand.anchor is not None:
            center, normal = hand.anchor.geometry(w)
            mouth = rings["mouth"]
            previously_verified = (np.linalg.norm(center-mouth.center) <= max(.006,hand.anchor.error+errors["mouth"])
                                   and normal@mouth.normal >= np.cos(np.deg2rad(15)))
        # Capture before the lift, while the commanded squeeze has stopped at both fingers.
        settled = (frame.tick-tick >= 15 and np.max(np.abs(sliders-old_sliders)) <= .001 and
                   np.linalg.norm(tip-old_tip) <= .003 and (rot*old_rot.inv()).magnitude() <= np.deg2rad(3))
        if np.min(sliders-hand.target) < .0015 or not (settled or previously_verified):
            return
        base, mouth = rings["base"], rings["mouth"]
        axis = unit(mouth.center-base.center)
        along = np.dot(tip-base.center, axis)
        if (not -.012 <= along <= np.linalg.norm(mouth.center-base.center)+.012 or
                np.linalg.norm(tip-base.center-along*axis) > max(mouth.radius,base.radius)+.018):
            return
        self.held = HeldVessel(frame, views, self.arm, hand, rings, errors)
        self.held.confirmed = self.held.motion_verified = bool(previously_verified)
        self.last_grasp_loss = None

    def _seed_moving_grasp(self, frame, views, hand):
        if self.last_visual is None or hand.load_start is None or hand.target is None:
            return False
        previous, previous_views, rings, errors = self.last_visual
        load_tick, load_tip, _, _ = hand.load_start
        if (not 0 <= frame.tick-previous.tick <= 15 or previous.tick < hand.confirm_after
                or abs(previous.tick-load_tick)>15 or frame.tick-self.last_axis_tick>30):
            return False
        sliders = np.asarray(frame.wrists[self.arm]["sliders_m"])
        if np.min(sliders-hand.target) < .0015:
            return False
        mouth, base = rings["mouth"], rings["base"]
        axis = unit(mouth.center-base.center)
        along = (load_tip-base.center) @ axis
        if (not -.012 <= along <= self.height+.012 or
                np.linalg.norm(load_tip-base.center-along*axis) > max(base.radius,mouth.radius)+.018):
            return False
        self.held = HeldVessel(frame,views,self.arm,hand,rings,errors,
                               visual_frame=previous,visual_views=previous_views)
        if self.held.check_hand(hand,frame.tick,frame.wrists[self.arm]):
            self.held = None
            return False
        self.last_grasp_loss = None
        return True

    def _last_visual_search(self, frame, hand):
        if self.last_visual is None or self.carried:
            return None
        previous, _, rings, errors = self.last_visual
        age = frame.tick-previous.tick
        if not 0 <= age <= 30 or previous.tick < hand.confirm_after:
            return None
        mouth = rings["mouth"]
        old_tip,old_rot = wrist(previous,self.arm)
        tip,rot = wrist(frame,self.arm)
        wrist_hypothesis = tip+(rot*old_rot.inv()).apply(mouth.center-old_tip)
        return dict(method="last_visual", estimate_use="search_only", last_visual_tick=previous.tick,
                    center_xyz=mouth.center.tolist(),normal_xyz=mouth.normal.tolist(),radius_m=mouth.radius,
                    base_xyz=rings["base"].center.tolist(),usable_radius_m=0.,
                    uncertainty_m=float(errors["mouth"]+.00025*age+np.linalg.norm(wrist_hypothesis-mouth.center)))

    def _held_reading(self, tick, wrist_state, table_z, accepted, checked):
        h = self.held
        tip, rot = tip_pose(wrist_state)
        nominal = h.centers(tip, rot, False)
        rings = h.rings_at(tip, rot)
        normal = rings["mouth"].normal
        ends = {}
        for i,n in enumerate(ENDS):
            seen = h.seen[i]
            uncertainty = float(h.errors[i] + .001 + .04*h.unseen_travel
                                + .000015*(tick-(h.tick if seen is None else seen)))
            side = dict(center_xyz=rings[n].center.tolist(), radius_m=rings[n].radius,
                        wrist_prior_xyz=nominal[i].tolist(), views={}, source="wrist",
                        uncertainty_m=uncertainty, last_visual_tick=seen)
            if n in accepted:
                fit, evidence = accepted[n]
                side.update(source="wrist_and_rgb", visual_center_xyz=fit.center.tolist(),
                            views=evidence["views"], uncertainty_m=max(uncertainty,evidence["uncertainty_m"]))
            elif accepted:
                other = next(iter(accepted))
                # One point fixes translation, not orientation. Rotation still comes from the wrist.
                side.update(source=f"{other}_rgb_and_wrist_axis", inferred_from=other,
                            uncertainty_m=float(np.hypot(uncertainty,np.linalg.norm(h.errors))))
            ends[n] = side
        status = ("tracked" if len(accepted)==2 else
                  ("wrist_rgb_partial" if accepted else "wrist_predicted"))
        unverified_motion = bool(h.reference.displacement(tip,rot) >= .006)
        recent = tick-h.last_rgb_tick <= 120 and h.unseen_travel <= .075
        verified = h.confirmed and h.motion_verified and not unverified_motion and recent
        can_coast = h.confirmed and recent and ends["mouth"]["uncertainty_m"] < .65*rings["mouth"].radius
        if not (verified or can_coast) and len(accepted) < 2:
            status = "wrist_search_only" if h.confirmed else "grasp_pending"
        return dict(tick=tick, arm=self.arm, backend="ViSP 3.5 vpMeSite", prompt=self.prompt,
                    status=status, carried=self.carried, grasp_verified=verified, anchor_tick=h.tick,
                    estimate_use="verified_grasp" if verified else ("bounded_prediction" if can_coast else "search_only"),
                    pickup_rgb_tick=h.pickup_rgb_tick, rgb_age_ticks=tick-h.last_rgb_tick,
                    unseen_travel_m=h.unseen_travel,
                    awaiting_motion_evidence=unverified_motion,
                    motion_verified_tick=h.motion_tick, motion_views=h.motion_views,
                    last_rgb_tick=h.last_rgb_tick, checked_views=list(checked),
                    axis_xyz=normal.tolist(), length_m=h.length,
                    shape_reference=self.shape_reference, base_to_mouth_xyz=(h.length*normal).tolist(),
                    base_to_mouth_in_gripper_m=rot.inv().apply(h.length*normal).tolist(),
                    tilt_deg=float(np.rad2deg(np.arccos(np.clip(normal[2],-1,1)))),
                    base_gap_m=float(rings["base"].center[2]-(table_z if self.rest_z is None else self.rest_z)),
                    rest_reference=self.rest_z is not None, **ends)

    def predict_from_wrist(self, episode, tick, wrist_state, hand, table_z):
        """Read back between camera frames; never refresh a visual timestamp or certify support."""
        if self.episode != episode or self.held is None or tick < max(self.last_tick,self.held.last_hand_tick):
            return None
        self.observe_hand(episode, tick, wrist_state, hand)
        if self.held is None:
            return None
        reading = self._held_reading(tick, wrist_state, table_z, {}, ())
        if tick>self.last_tick and (self.report is None or self.report.get("tick")!=tick):
            self.report = reading
            if self.event_sink:
                self.event_sink(reading)
        return reading

    def correct_from_opening(self, frame, views, hand, table_z, ring, fit):
        """Feed an independently checked mouth-circle fit into the same rigid-body estimate."""
        h = self.held
        if h is None or not fit.get("check_views"):
            return self.report
        cameras = [*fit["fit_views"], *fit["check_views"]]
        quality = dict(uncertainty_m=fit["uncertainty_m"],
                       views={k:fit["by_camera"][k]["edge_error_px"] for k in cameras})
        tip,rot = wrist(frame,self.arm)
        accepted = h.correct(frame,views,self.arm,tip,rot,{"mouth":(ring,quality),"base":None},hand)
        if not accepted:
            return self.report
        self.carried |= h.confirmed
        self.rings = h.rings_at(tip,rot)
        reading = self._held_reading(frame.tick,frame.wrists[self.arm],table_z,accepted,views)
        reading["mouth"]["measurement"] = "independent_rim_fit"
        return self._report_held(reading,views,None)

    def _report_held(self, reading, views, hints):
        if hints is not None:
            # Additional clicks at the same sensor timestamp only diagnose disagreement.
            errors = {}
            for n,points in hint_pixels(hints,views).items():
                xyz = triangulate(views,points)
                if xyz is not None:
                    errors[n] = float(np.linalg.norm(xyz-self.rings[n].center))
            reading = dict(reading,hint_error_m=errors,reseeded=False)
        self.report = reading
        if self.event_sink:
            self.event_sink(reading)
        return reading

    def _seeds(self, sight, frame, views, hints, *, fresh_dimensions=False):
        picks = hint_pixels(hints, views)
        picks = {end: {k: uv for k, uv in cameras.items()
                       if sight.accepts_hint(frame, self.prompt, k, uv[::-1])}
                 for end, cameras in picks.items()}
        masks = {}
        whole_masks = {}
        fields = None
        for k, view in views.items():
            if all(k in picks[n] for n in ENDS):
                mid = np.rint((picks["mouth"][k]+picks["base"][k])*.5).astype(int)
                mask = sight.instance_mask(frame, self.prompt, k, point_rc=mid[::-1].tolist())
            else:
                mask = sight.instance_mask(frame, self.prompt, k)
            if mask is None or not np.any(mask):
                continue
            whole_masks[k] = mask
            ends = mask_ends(mask, view)
            if not ends:
                continue
            if all(k in picks[n] for n in ENDS):
                length = np.linalg.norm(picks["mouth"][k]-picks["base"][k])
                # Explicit mouth/base labels also describe tilted or inverted vessels.
                if length < 12 or any(min(np.linalg.norm(picks[n][k]-p) for n in ENDS) > max(6,.20*length)
                                      for p in ends.values()):
                    continue
            masks[k] = mask
            for n, p in ends.items():
                picks[n].setdefault(k, p)
        self.seed_views = {name: list(by_view) for name, by_view in picks.items()}
        centers = {n: triangulate(views, p) for n, p in picks.items()}
        if any(p is None for p in centers.values()):
            return None
        axis = centers["mouth"] - centers["base"]
        if not .055 < np.linalg.norm(axis) < .50:
            return None
        axis = unit(axis)
        guess = {}
        for name, center in centers.items():
            radii = []
            for k, mask in masks.items():
                v = views[k]
                a, depth = project(v, center)
                other, _ = project(v, centers["base" if name == "mouth" else "mouth"])
                length = np.linalg.norm(other-a)
                if length < 18:
                    continue
                along = (other-a) / length
                pts = np.column_stack(np.nonzero(mask)[::-1]) - a
                at_end = np.abs(pts @ along) <= max(3, .11*length)
                if at_end.sum() > 8:
                    widths = pts[at_end] @ [-along[1], along[0]]
                    radii.append(np.ptp(np.percentile(widths, [4,96])) * .5 * depth / np.sqrt(v.fx*v.fy))
            if self.rings is not None and not fresh_dimensions:
                radius = self.rings[name].radius
            elif radii:
                radius = float(np.clip(np.median(radii), .008, .07))
            else:
                # Only image points were supplied. Search ring sizes against visible oriented edges.
                from pyrua_lift2_rims import Edges
                if fields is None:
                    fields = {k: Edges(frame.images[k]) for k in views}
                def cost(radius):
                    ring = Ring(center, axis, radius)
                    vals = [np.minimum(fields[k].residual(v, ring.points()), 4.).mean()
                            for k,v in views.items()]
                    return np.mean(sorted(vals)[:3])
                radius = min(np.arange(.008, .070, .002), key=cost)
            guess[name] = Ring(center, axis, radius)
        if (self.rings is None or fresh_dimensions) and len(picks["mouth"]) >= 3:
            from pyrua_lift2_rims import Edges, fit_ring
            if fields is None:
                fields = {k: Edges(frame.images[k]) for k in views}
            mouth, _ = fit_ring(views, fields, [centers["mouth"]], None,
                                {k:[p] for k,p in picks["mouth"].items()})
            if mouth is not None:
                guess["mouth"] = Ring(mouth.center, unit(mouth.center-centers["base"]), mouth.radius)
        return guess,ShapeObservation(frame,views,guess,whole_masks)

    def _shape_evidence(self, views, fitted, shape):
        if not all(fitted.values()):
            return None
        rings = {n: fitted[n][0] for n in ENDS}
        length = np.linalg.norm(rings["mouth"].center - rings["base"].center)
        if not 0.055 < length < 0.50 or (
            self.height is not None and abs(length - self.height) > max(0.008, 0.045 * self.height)
        ):
            return None
        votes = shape.verify(rings)
        if votes:
            direction = unit(rings["mouth"].center - rings["base"].center)
            shape_resolved = independent_side_views(views,votes["mouth"],rings["mouth"].center,direction)
            base_resolved = separate_views(views,votes["base"],rings["base"].center)
            if shape_resolved and base_resolved and all(
                    set(votes[n]).intersection(fitted[n][1]["views"]) for n in ENDS):
                return dict(method="multi_view_outer_contour", views=votes)
            return None
        # Without a usable silhouette a new geometric reference needs an independent
        # third view. Two-view updates between references cannot recalibrate the segment.
        rgb = {n: list(fitted[n][1]["views"]) for n in ENDS}
        if all(separate_views(views, rgb[n], rings[n].center, 3) for n in ENDS):
            return dict(method="multi_view_rings", views=rgb)
        return None

    def _acquire_shape(self, frame, views, seeds, shape, *, fresh_dimensions=False):
        fitted = fit_contours(frame, views, seeds, 5, True)
        evidence = self._shape_evidence(views, fitted, shape)
        if evidence or not shape.fields:
            return fitted, evidence
        # The strongest circle can be a graduation inside a transparent vessel. Reconstruct
        # the *ends* of its visual hull independently, then refit the local ViSP contours.
        trial = dict(seeds)
        if fitted["base"] is not None:
            trial["base"] = fitted["base"][0]
        else:
            base = shape.candidates("base", trial, None)
            if base is not None:
                trial["base"] = base
        mouth = shape.candidates("mouth", trial, None if fresh_dimensions else self.height)
        if mouth is None:
            return fitted, None
        normal = unit(mouth.center - trial["base"].center)
        trial = {"mouth": mouth, "base": Ring(trial["base"].center, normal, trial["base"].radius)}
        alternative = fit_contours(frame, views, trial, 3, True)
        evidence = self._shape_evidence(views, alternative, shape)
        return (alternative, evidence) if evidence else (fitted, None)

    def _refresh_shape(self, sight, frame, views, rings):
        masks = {}
        tip, _ = wrist(frame, self.arm)
        for k, view in views.items():
            base, mouth = (rings[n].center for n in ("base", "mouth"))
            mid, depth = project(view, (base + mouth) / 2)
            jaw, _ = project(view, tip)
            if np.linalg.norm(mid - jaw) < 22:
                ends = [project(view, base + u * (mouth - base))[0] for u in (0.32, 0.70)]
                mid = max(ends, key=lambda p: np.linalg.norm(p - jaw))
            rc = np.rint(mid[::-1]).astype(int)
            if depth > 0.03 and all(0 <= i < lim for i, lim in zip(rc, view.shape)):
                masks[k] = sight.instance_mask(frame, self.prompt, k, point_rc=rc.tolist())
        return ShapeObservation(frame, views, rings, masks)

    def _remember_shape(self, tick, length, evidence):
        if self.height is None:
            self.height = length
        if evidence is None:
            return
        self.last_axis_tick = tick
        if not self.carried and (not self.length_samples or tick - self.length_samples[-1][0] >= 10):
            self.length_samples = [*self.length_samples[-6:], (tick, length)]
            self.height = float(np.median([sample for _, sample in self.length_samples]))
        self.shape_reference = dict(
            length_m=self.height, tick=tick, length_samples=len(self.length_samples), **evidence
        )

    def _mouth_from_base(self, frame, views, rings, base_fit, fields):
        if not self.appearances or base_fit is None or self.height is None:
            return None
        base, quality = base_fit
        if quality["uncertainty_m"] > 0.009:
            return None
        matches = [
            match
            for template in self.appearances
            for match in template.locate(frame, views, base, rings["mouth"], self.height)
        ]
        if not matches:
            return None
        if not fields:
            fields = {k: Edges(frame.images[k]) for k in views}
        valid = []
        for score, cam, ring in sorted(matches, key=lambda m: -m[0]):
            rep = rim_evidence(ring, views, fields)
            good = {
                k: r["residual_px"]
                for k, r in rep.items()
                if r["major_px"] >= 3.2 and r["sectors"] >= 5 and r["residual_px"] <= 1.85
            }
            if cam not in good or not any(
                independent(views, (cam, k), ring.center) for k in good if k != cam
            ):
                continue
            ray = unit(ring.center - views[cam].pos)
            pixel_sigma = rep[cam]["scale"] * 1.5
            # Include both radial measurement error and the conditioning of ray/sphere depth.
            shape_sigma = (
                max(0.003, float(np.median(np.abs([s - self.height for _, s in self.length_samples]))))
                if self.length_samples
                else 0.004
            )
            sigma = np.hypot(pixel_sigma, np.hypot(shape_sigma, quality["uncertainty_m"])) / max(
                0.34, abs(ray @ ring.normal)
            )
            valid.append(
                (
                    score,
                    ring,
                    dict(
                        views=good,
                        uncertainty_m=float(sigma),
                        inferred_from="base",
                        source="base_length_and_rgb",
                        template_view=cam,
                        template_score=round(score, 3),
                    ),
                )
            )
        if not valid:
            return None
        score, best, info = valid[0]
        if any(
            score - alt_score < 0.07 and np.linalg.norm(alt.center - best.center) > 0.012
            for alt_score, alt, _ in valid[1:]
        ):
            return None
        return best, info

    def observe(self, sight, frame, prompt, hints=None, *, reacquire=True):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Provide the visible vessel's description")
        changed = self.prompt is not None and instance_name(self.prompt) != instance_name(prompt)
        restart = frame.tick==0 and self.last_tick>0
        if self.episode==frame.episode and frame.tick<self.last_tick and not restart:
            raise ValueError("Out-of-order vessel observation")
        if self.episode==frame.episode and (changed or restart):
            reason = "vessel_identity_changed" if changed else "episode_reset"
            sight.rims.hands[self.arm].invalidate(frame.tick,reason)
            sight.rims.hand_event(frame.tick,self.arm,reason)
        if self.episode!=frame.episode or self.prompt is None or changed or restart:
            self.reset_visual(frame.episode, prompt)
        hand = sight.rims.hands[self.arm]
        self.observe_hand(frame.episode, frame.tick, frame.wrists[self.arm], hand)
        regions = sight.instance_regions(frame, prompt)
        if regions and regions["status"] == "reobserve" and not (self.held and self.held.confirmed):
            self.last_tick = frame.tick
            self.report = dict(tick=frame.tick, arm=self.arm, status="reobserve", instance_regions=regions)
            return self.report
        if (self.held is not None and self.last_tick==frame.tick and self.report is not None
                and self.report.get("anchor_tick")==self.held.tick):
            if hints is not None:
                return self._report_held(self.report,sight.rig.views(frame),hints)
            return self.report
        if self.last_tick == frame.tick and hints is None and self.report is not None and (
                self.report["status"] == "tracked" or not reacquire):
            return self.report
        views = sight.rig.views(frame)
        tip, rot = wrist(frame, self.arm)
        self.last_tick = frame.tick
        info = dict(tick=frame.tick, arm=self.arm, backend="ViSP 3.5 vpMeSite", prompt=self.prompt)
        def finish(status, **extra):
            if status != "tracked" and (self.held is not None or self._seed_moving_grasp(frame,views,hand)):
                self.rings = self.held.rings_at(tip,rot)
                r = self._held_reading(frame.tick,frame.wrists[self.arm],sight.rig.table_z,{},())
                return self._report_held(dict(r,visual_status=status),views,hints)
            self.report = dict(info, status=status, carried=self.carried, **extra)
            if regions is not None:
                self.report["instance_regions"] = regions
            if status!="tracked":
                search = self._last_visual_search(frame,hand)
                if search is not None:
                    self.report["tracking_estimate"] = search
            if self.last_grasp_loss is not None:
                self.report["last_grasp_loss"] = self.last_grasp_loss
            if self.event_sink:
                self.event_sink(self.report)
            return self.report
        # A still-visible tabletop contour must not win by default after the wrist
        # has started carrying a possible load. Compare it with the moving hypothesis.
        if self.held is None and hand.loaded_motion and hand.pads_steady(frame.tick):
            self._seed_moving_grasp(frame,views,hand)
        if self.held is not None:
            rings = self.held.rings_at(tip, rot)
            fits = fit_contours(frame,views,rings,3,False)
            accepted = self.held.correct(frame, views, self.arm, tip, rot, fits, hand)
            self.carried |= self.held.confirmed
            self.rings = self.held.rings_at(tip, rot)
            if "base" in accepted:
                self.last_base_tick = frame.tick
            if len(accepted) == 2:
                self.last_good = frame.tick
            r = self._held_reading(frame.tick, frame.wrists[self.arm], sight.rig.table_z, accepted, views)
            return self._report_held(r,views,hints)
        recent = 0 <= frame.tick-self.last_good <= 90 or 0 <= frame.tick-self.last_base_tick <= 20
        new = self.rings is None or hints is not None or not recent
        calibration = None
        if new:
            if not reacquire and not hints:
                if (self.rings is None or not hasattr(sight.client,"segment")
                        or frame.tick-self.last_reacquire<30):
                    return finish("need_mouth_and_base_hints")
            self.last_reacquire = frame.tick
            self.prompt = prompt
            seed = self._seeds(sight, frame, views, hints)
            if seed is None:
                return finish("need_mouth_and_base_hints", visible_endpoint_views=self.seed_views)
            rings,shape = seed
            self.last_shape_check = frame.tick
            fitted,calibration = self._acquire_shape(frame,views,rings,shape)
            if calibration is None and hints and self.height is not None:
                # New multi-view clicks may recover an object whose previous ring radii or
                # direction drifted. Rebuild candidates independently, checking their length
                # against the stored object before replacing any landmarks.
                fresh = self._seeds(sight,frame,views,hints,fresh_dimensions=True)
                if fresh is not None:
                    revised,other_shape = fresh
                    other_fits,other_evidence = self._acquire_shape(
                        frame,views,revised,other_shape,fresh_dimensions=True)
                    if other_evidence is not None:
                        rings,shape,fitted,calibration = revised,other_shape,other_fits,other_evidence
        else:
            rings = self.rings
            if frame.tick-self.last_shape_check>=30 and hasattr(sight.client,"segment"):
                shape = self._refresh_shape(sight,frame,views,rings)
                self.last_shape_check = frame.tick
                fitted,calibration = self._acquire_shape(frame,views,rings,shape)
            else:
                shape = None
                fitted = fit_contours(frame,views,rings,3,False)
                if not hasattr(sight.client,"segment") and all(fitted.values()):
                    rgb = {n:list(fitted[n][1]["views"]) for n in ENDS}
                    if all(separate_views(views,rgb[n],fitted[n][0].center,3) for n in ENDS):
                        calibration = dict(method="multi_view_rings",views=rgb)
        # If the projected mouth itself is visible in one resolved view, its camera ray
        # intersects the sphere about the measured foot. Check that solution against a
        # different camera before accepting its direction or attaching it to the gripper.
        template_fit = self._mouth_from_base(frame,views,rings,fitted["base"],shape.fields if shape else None)
        if template_fit is not None:
            independent_mouth = fitted["mouth"]
            conflict = (calibration is not None and independent_mouth is not None and
                        np.linalg.norm(independent_mouth[0].center-template_fit[0].center)>.012)
            if conflict and template_fit[1]["template_score"]<.80:
                return finish("unverified_vessel_shape",reason="template_and_outer_contour_disagree",
                              reference_m=self.height)
            if conflict:
                calibration = None
            self.last_axis_tick = frame.tick
        if shape is not None and all(fitted.values()) and calibration is None and template_fit is None:
            candidate = {n:fitted[n][0] for n in ENDS}
            length = float(np.linalg.norm(candidate["mouth"].center-candidate["base"].center))
            return finish("unverified_vessel_shape",candidate_length_m=length,reference_m=self.height,
                          terminal_views=shape.verify(candidate),
                          reason="outer_ends_lack_independent_support")
        if calibration and fitted["mouth"] is not None and (new or not self.appearances):
            # Update visual identity only on an independent two-end calibration. Always
            # retain the original appearance to prevent frame-to-frame template drift.
            appearance = RimAppearance(frame,views,fitted["mouth"][0],fitted["mouth"][1]["views"])
            if appearance.templates:
                self.appearances = [*self.appearances[:1],appearance]
        measured_length = (np.linalg.norm(fitted["mouth"][0].center-fitted["base"][0].center)
                           if calibration else None)
        if template_fit is not None:
            fitted["mouth"] = template_fit
        base_fit = fitted["base"]
        fresh_axis = calibration is not None or template_fit is not None
        if fresh_axis and base_fit is not None:
            self.axis_base = base_fit[0].center.copy()
        axis_recent = (self.shape_reference is None or fresh_axis or
                       (self.axis_base is not None and 0<=frame.tick-self.last_axis_tick<=30 and
                        base_fit is not None and np.linalg.norm(base_fit[0].center-self.axis_base)<=.006))
        if not axis_recent and base_fit is not None:
            # A free vessel can rotate about a nearly stationary foot or be pushed sideways.
            # Preserve the observed foot as a search region; the old direction cannot locate the mouth.
            base,quality = base_fit
            if self.rings is not None and np.linalg.norm(base.center-self.rings["base"].center)<=.015:
                shift = base.center-self.rings["base"].center
                self.rings = {n:Ring(r.center+shift,r.normal,r.radius) for n,r in self.rings.items()}
                self.last_base_tick = frame.tick
            return finish("unverified_vessel_axis",length_m=self.height,shape_reference=self.shape_reference,
                          base=dict(center_xyz=base.center.tolist(),source="rgb",**quality),
                          reason="shaft_direction_unverified")
        if not all(fitted.values()):
            visible = [n for n,f in fitted.items() if f]
            extra = {}
            if not new and len(visible)==1 and self.height is not None and 0<=frame.tick-self.last_good<=30:
                n = visible[0]
                observed,quality = fitted[n]
                shift = observed.center-rings[n].center
                if (quality["uncertainty_m"]<=.008 and np.linalg.norm(shift)<=.007 and
                        (n=="base" or self.shape_reference is None or frame.tick-self.last_axis_tick<=30)):
                    # One visible endpoint translates the segment. Without a grasp its last
                    # observed axis is only a search prior and cannot authorize manipulation.
                    seed = {k:Ring(r.center+shift,r.normal,r.radius) for k,r in rings.items()}
                    other = "mouth" if n=="base" else "base"
                    extra = dict(shape_reference=self.shape_reference,axis_xyz=seed[n].normal.tolist(),
                        length_m=self.height,base_to_mouth_xyz=(seed["mouth"].center-seed["base"].center).tolist())
                    extra[n] = dict(center_xyz=observed.center.tolist(),source="rgb",**quality)
                    extra[other] = dict(center_xyz=seed[other].center.tolist(),source=f"{n}_rgb_and_last_axis",
                        inferred_from=n,views={},uncertainty_m=float(quality["uncertainty_m"]+
                        np.linalg.norm(list(self.visual_errors.values()))+.10*self.height))
                    if n=="base":
                        self.last_base_tick=frame.tick
                    if self.visual_errors:
                        self._begin_grasp(frame,views,hand,seed,self.visual_errors,both_visible=False)
            return finish("insufficient_contour_evidence",visible_ends=visible,**extra)
        mouth, base = (fitted[n][0] for n in ENDS)
        height = float(np.linalg.norm(mouth.center - base.center))
        if self.height is not None and abs(height - self.height) > max(.008, .045*self.height):
            return finish("rigid_length_disagrees", length_m=height, reference_m=self.height)
        normal = unit(mouth.center - base.center)
        self._remember_shape(frame.tick,height if measured_length is None else measured_length,calibration)
        # One rigid segment also applies before capture. Independently drifting rim fits
        # otherwise change the distance between the two landmarks while the vessel is at rest.
        base_error = fitted["base"][1]["uncertainty_m"]
        mouth_error = fitted["mouth"][1]["uncertainty_m"]
        fraction = base_error**2 / (base_error**2 + mouth_error**2)
        if self.rest_z is not None and not self.carried and abs(base.center[2]-self.rest_z) <= .004:
            fraction = 0.   # Use the independently observed stationary foot as the pivot.
        foot = base.center + fraction*(height-self.height)*normal
        centers = {"base":foot, "mouth":foot+self.height*normal}
        self.rings = {n: Ring(centers[n], normal, fitted[n][0].radius if self.rings is None else self.rings[n].radius)
                      for n in ENDS}
        self.last_good = frame.tick
        self.last_base_tick = frame.tick
        self.visual_errors = {n: fitted[n][1]["uncertainty_m"] for n in ENDS}
        self.last_visual = (frame,views,self.rings.copy(),self.visual_errors.copy())
        tilt = float(np.rad2deg(np.arccos(np.clip(normal[2], -1, 1))))
        if (self.rest_z is None and not self.carried and frame.tick <= 60 and tilt < 6 and
                abs(base.center[2] - sight.rig.table_z) <= .011):
            self.rest_z = float(base.center[2])
        self._begin_grasp(frame, views, hand, self.rings, self.visual_errors, both_visible=True)
        along = (tip - base.center) @ normal
        near = (-.012 <= along <= height+.012 and
                np.linalg.norm(tip-base.center-along*normal) <= max(mouth.radius,base.radius)+.022)
        if near and (hand.loaded_motion or hand.anchor is not None):
            self.carried = True
        ends = {n: dict(center_xyz=self.rings[n].center.tolist(), radius_m=self.rings[n].radius,
                        **fitted[n][1]) for n in ENDS}
        origin = self.rest_z if self.rest_z is not None else sight.rig.table_z
        return finish("tracked", **ends, axis_xyz=normal.tolist(), tilt_deg=tilt, length_m=self.height,
                      shape_reference=self.shape_reference,base_to_mouth_xyz=(self.height*normal).tolist(),
                      base_gap_m=float(foot[2]-origin), rest_reference=self.rest_z is not None)
