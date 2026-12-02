"""Calibrated RGB perception for PyRUA's WET-OP backend. All distances are metres."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from pyrualean.hosts import robodojo_kinematics, robodojo_sight as sight
from pyrualean.hosts.robodojo_tools import ROUGH_MATCH, SEED_APART_PX, object_geometry
from uni_robot_agent.services.perception.backend import SegmentationResult
from uni_robot_agent.services.perception.client import PerceptionClient, PointQuery, TextQuery
from wetop_cameras import camera_label
from pyrua_lift2_instances import InstanceReference, MaskAssociation, distinct_objects, instance_name, mask_iou, task_object_names


class CameraRig:
    """Optical axes are right, down, forward. Poses map optical coordinates into their parent."""

    def __init__(self, profile):
        if profile["frame"] != "shoulder_midpoint":
            raise ValueError("Calibrate the rig in Lift2 shoulder-midpoint coordinates")
        self.table_z = float(profile["table_z_m"])
        if not np.isfinite(self.table_z):
            raise ValueError("Table height must be finite")
        self.cameras = {}
        for name, spec in profile["cameras"].items():
            parent = spec["parent"]
            k = np.array(spec["K"], dtype=float)
            t = np.array(spec["parent_from_optical"], dtype=float)
            size = tuple(spec["size_wh"])
            if (
                parent not in ("shoulder_midpoint", "left_wrist", "right_wrist")
                or k.shape != (3, 3)
                or not np.isfinite(k).all()
                or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], [0, 0, 1])
                or not np.allclose([k[0, 1], k[1, 0]], 0)
                or t.shape != (4, 4)
                or not np.isfinite(t).all()
                or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-4)
                or len(size) != 2
                or any(type(s) is not int or s < 2 for s in size)
            ):
                raise ValueError(f"Invalid camera calibration for {name}")
            self.cameras[name] = (k, t, parent, size)
        if not self.cameras:
            raise ValueError("Camera profile is empty")

    @classmethod
    def read(cls, path, *, worker_cameras=False):
        rig = cls(json.loads(Path(path).read_text()))
        if worker_cameras:
            expected = {"left": "left_wrist", "right": "right_wrist",
                        "top": "shoulder_midpoint", "overlook": "shoulder_midpoint"}
            for name, (_, _, parent, _) in rig.cameras.items():
                if expected.get(name) != parent:
                    raise ValueError(f"Worker camera {name} has incompatible calibration parent {parent}")
        return rig

    def views(self, frame):
        views = {}
        for name, (k, mount, parent, size) in self.cameras.items():
            if name not in frame.images or frame.images[name].shape[1::-1] != size:
                raise ValueError(f"Active {name} image does not match the calibrated resolution {size}")
            pose = mount
            if parent != "shoulder_midpoint":
                wrist = frame.wrists[parent.split("_")[0]]
                common = np.eye(4)
                common[:3, :3] = Rotation.from_quat(
                    wrist["quaternion_wxyz"], scalar_first=True
                ).as_matrix()
                common[:3, 3] = wrist["position"]
                pose = common @ mount
            views[name] = sight.View(k, pose @ np.diag([1.0, -1.0, -1.0, 1.0]), size[::-1])
        return views


class Lift2Sight:
    def __init__(self, rig=None, *, client=None, locate_only=False):
        self.rig = rig
        self.locate_only = locate_only
        self.client = client or PerceptionClient("http://127.0.0.1:18762", timeout_s=60)
        self.frame_id = None
        from pyrua_rgb_motion import RGBHistory
        self.rgb_history = RGBHistory()
        self.cache = {}
        self.latest_masks = {}
        self.latest_prompt = None
        self.located_masks = {}
        self.mask_selections = {}
        self.surface = None
        self.instances = {}
        self.rims = None
        self.vessels = {}
        self.held_parts = None
        if not locate_only:
            from pyrua_lift2_rims import RimTracker
            from pyrua_lift2_visp import VesselTrack
            from pyrua_lift2_held_parts import HeldParts

            self.rims = RimTracker(self)
            self.vessels = {arm: VesselTrack(arm) for arm in ("left", "right")}
            if rig is not None:
                self.held_parts = HeldParts(self)

    def track_held_part(self, frame, part, arm, camera="overlook", points=None):
        if self.held_parts is None:
            return dict(tick=frame.tick, status="reobserve", reason="need_calibration", center_xyz=None)
        reading = self.held_parts.observe(frame, part, arm, camera, points)
        return {**reading, **self.held_parts.feedback(frame)}

    def track_vessel(self, frame, description, arm="right", hints=None):
        """Track the directed base-to-mouth segment using calibrated RGB and the measured wrist during a grasp."""
        if self.rig is None or arm not in self.vessels:
            raise ValueError("Choose a calibrated left or right arm")
        body = self.vessels[arm]
        previous = body.report
        reading = body.observe(self, frame, description, hints)
        if self.held_parts is not None:
            self.held_parts.select(frame, f"opening of {description}", arm, if_unset=True)
        if previous is not reading:
            self.rims.frame_key = None
        return reading

    def track_rims(self, frame, source, receiver, source_arm="left", hints=None):
        from pyrua_lift2_multiview import part_centers
        from pyrua_lift2_pour_path import landing_observation, template_profile
        from pyrua_rgb_landing import add_temporal_landing
        centers = {}
        if self.rig and hints:
            centers = part_centers(self, frame, {"source": source, "receiver": receiver}, hints)
            hints = {role: {cam: rc for cam, rc in clicked.items()
                            if cam not in centers[role]["rejected_views"]}
                     for role, clicked in hints.items()}
        result = self.rims.measure(frame, source, receiver, source_arm, hints)
        landing = landing_observation(result, self.rims.rings.get("receiver"))
        profile = template_profile(receiver) if self.rims.rings.get("receiver") is not None else None
        landing = add_temporal_landing(
            landing, self.rgb_history, frame, {**result, "source_arm": source_arm}, self.rims.rings,
            self.rig.views(frame) if self.rig else {}, hints, profile.get("length_m") if profile else None)
        report = {**result, "two_view_centers": centers, "landing": landing}
        if self.held_parts is not None:
            opposite = "right" if source_arm == "left" else "left"
            for role, arm, description in (("source", source_arm, source), ("receiver", opposite, receiver)):
                part = f"opening of {description}"
                points = (hints or {}).get(role)
                if points:
                    camera = "overlook" if "overlook" in points else next(iter(points))
                    self.held_parts.observe(frame, part, arm, camera, points)
                else:
                    self.held_parts.select(frame, part, arm)
            feedback = self.held_parts.feedback(frame, reacquire=True)
            if feedback["parts"]:
                report["held_parts"] = feedback
        return report

    def _begin_frame(self, frame):
        if (frame.episode, frame.tick) != self.frame_id:
            if self.frame_id is None or self.frame_id[0] != frame.episode or frame.tick < self.frame_id[1]:
                self.instances.clear()
            else:
                self.instances = {k: v for k, v in self.instances.items() if frame.tick - v.tick <= 120}
            self.cache.clear()
            self.latest_masks.clear()
            self.latest_prompt = None
            self.located_masks.clear()
            self.mask_selections.clear()
            self.surface = None
            self.frame_id = (frame.episode, frame.tick)

    def _located_owner(self, identity):
        # Only a named owner can constrain a part query. Same-class neighbours
        # with a different colour or ordinal must never inherit its geometry.
        owners = [name for name in self.located_masks
                  if identity.endswith(" of " + name) or identity.startswith(name + " s ")]
        return max(owners, key=len, default=None)

    def instance_regions(self, frame, prompt):
        """Native current-image boxes for geometry searches. An empty result requests reobservation."""
        self._begin_frame(frame)
        identity = instance_name(prompt)
        owner = identity if identity in self.located_masks else self._located_owner(identity)
        masks = self.located_masks.get(owner)
        if masks is None:
            return None
        boxes = {}
        for name, mask in masks.items():
            rows, cols = np.nonzero(mask)
            boxes[name] = [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]
        return {"tick": frame.tick, "status": "located" if boxes else "reobserve", "bbox_xyxy": boxes,
                "object": owner, "scope": "object" if owner == identity else "owner_search_region"}

    def instance_mask(self, frame, prompt, camera, min_score=.2, point_rc=None):
        """Reuse today's identified silhouette or associate a fresh query with the named instance."""
        self._begin_frame(frame)
        identity = instance_name(prompt)
        confirmed = self.located_masks.get(identity)
        if confirmed is not None:
            mask = confirmed.get(camera)
            if mask is not None and point_rc is not None and not mask[tuple(point_rc)]:
                return None
            return mask
        if not hasattr(self.client, "segment"):
            return None
        owner = self._located_owner(identity)
        if owner and camera not in self.located_masks[owner]:
            return None
        key = (identity, min_score)
        if key not in self.mask_selections:
            views = self.rig.views(frame) if self.rig else {}
            selected, _, association, _ = self._select_masks(
                frame, views, prompt, camera, min_score, None, identity)
            self.mask_selections[key] = selected, association
        selected, association = self.mask_selections[key]
        mask = selected[camera].mask if camera in selected else None
        if point_rc is not None and (mask is None or not mask[tuple(point_rc)]):
            mask = None
            hit = self._query(frame, camera, None, point_rc, min_score)
            if association.accepts(camera, hit, kind="geometry_point", point=point_rc):
                mask = hit.mask
        return mask

    def accepts_hint(self, frame, prompt, camera, rc):
        """A click can indicate a transparent opening inside its current outer silhouette."""
        self._begin_frame(frame)
        key = instance_name(prompt)
        masks = self.located_masks.get(key)
        if masks is None:
            masks = self.located_masks.get(self._located_owner(key))
        if masks is None:
            return True
        mask = masks.get(camera)
        if mask is None:
            return False
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        xy = (float(rc[1]), float(rc[0]))
        return any(cv2.pointPolygonTest(cv2.convexHull(c), xy, True) >= -3 for c in contours)

    def _query(self, frame, camera, prompt, point_rc, min_score):
        if camera not in frame.images:
            raise ValueError("Choose a camera in the current observation")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between zero and one")
        self._begin_frame(frame)
        point = None if point_rc is None else tuple(point_rc)
        if point is not None:
            shape = frame.images[camera].shape
            if len(point) != 2 or any(
                type(v) is not int or not 0 <= v < shape[i] for i, v in enumerate(point)
            ):
                raise ValueError(
                    f"point_rc must be [row, column] in the native {shape[1]}x{shape[0]} image"
                )
            query = PointQuery(point=point)
        else:
            query = TextQuery(text=prompt)
        key = (camera, prompt if point is None else None, point, min_score)
        if key not in self.cache:
            if len(self.cache) >= 64:
                self.cache.clear()
            self.cache[key] = self.client.segment(frame.images[camera], query=query, min_score=min_score)
        return self.cache[key]

    def describe(self, mask, camera, prompt):
        summary = {"status": mask.status, "score": mask.score, "bbox_xyxy": mask.box_xyxy}
        if mask.mask is not None:
            rows, cols = np.nonzero(mask.mask)
            summary.update(
                area_px=len(rows),
                centroid_rc=[round(float(rows.mean()), 1), round(float(cols.mean()), 1)],
            )
            overlaps = {}
            for (other_camera, other_prompt, _, _), previous in self.cache.items():
                if (
                    other_camera != camera
                    or not other_prompt
                    or not prompt
                    or other_prompt.casefold() == prompt.casefold()
                    or previous.mask is None
                ):
                    continue
                iou = mask_iou(mask.mask, previous.mask)
                if iou >= 0.85:
                    overlaps[other_prompt] = round(max(iou, overlaps.get(other_prompt, 0)), 4)
            if overlaps:
                summary["overlap_with_other_text_prompts_iou"] = overlaps
        return summary

    def segment(self, frame, text_prompt=None, camera="overlook", min_score=0.2, point_rc=None):
        if (text_prompt is None) == (point_rc is None):
            raise ValueError("Provide a text prompt or a point_rc")
        mask = self._query(frame, camera, text_prompt, point_rc, min_score)
        if self.latest_prompt != text_prompt:
            self.latest_masks.clear()
        self.latest_prompt = text_prompt
        self.latest_masks[camera] = mask.mask
        return {
            "tick": frame.tick,
            "camera": camera,
            "size_wh": list(frame.images[camera].shape[1::-1]),
            **self.describe(mask, camera, text_prompt),
        }

    def locate(self, frame, text_prompt, camera="overlook", min_score=0.2, point_rc=None):
        if not isinstance(text_prompt, str) or not text_prompt.strip() or camera not in frame.images:
            raise ValueError("Provide a visible object description and a camera name")
        report = self._measure(frame, text_prompt, camera, min_score, point_rc)
        if self.rig:
            report["instance_regions"] = self.instance_regions(frame, text_prompt)
            refused = report["instance_regions"]["status"] == "reobserve"
            if refused:
                self.latest_masks = dict.fromkeys(frame.images)
            if self.rims and (point_rc is not None or refused):
                identity = instance_name(text_prompt)
                for arm, hand in self.rims.hands.items():
                    body = self.vessels[arm]
                    if hand.anchor is not None or (body.held and body.held.confirmed):
                        continue
                    if body.episode == frame.episode and body.prompt and instance_name(body.prompt) == identity:
                        body.reset_visual(frame.episode, body.prompt)
                    config = self.rims.config
                    if config and config[0] == frame.episode:
                        source = arm == config[3]
                        if instance_name(config[1 if source else 2]) == identity:
                            role = "source" if source else "receiver"
                            self.rims.last.pop(role, None)
                            self.rims.rings.pop(role, None)
                            self.rims.revision += 1
                            hand.before_lift = None
        return report

    def _select_masks(self, frame, views, text_prompt, camera, min_score, point_rc, identity):
        matches = {}
        for name in frame.images:
            if name == camera or text_prompt:
                matches[name] = self._query(
                    frame, name, text_prompt, point_rc if name == camera else None, min_score
                )
            else:
                matches[name] = SegmentationResult(status="no_match")
        # An explicit click can reselect a moved instance or another one of the same class.
        reference = self.instances.get(identity) if point_rc is None else None
        projections = {n: reference.in_view(v) for n, v in views.items()} if reference is not None else {}
        semantic = dict(matches)
        if point_rc is not None:
            semantic[camera] = SegmentationResult(status="no_match")
        owner = self._located_owner(identity) if identity else None
        association = MaskAssociation(text_prompt, semantic, self.cache, projections, self.located_masks.get(owner))
        # Even two confident names can select the same pixels. Check the objects named
        # by the task on this frame regardless of which one the planner asks about first.
        rivals = ()
        if text_prompt:
            known = tuple(ref.prompt or k for k, ref in self.instances.items())
            known += task_object_names(getattr(frame, "task", ""))
            if self.rims and self.rims.config:
                known += self.rims.config[1:3]
            rivals = [p for p in {p.casefold(): p for p in known}.values() if distinct_objects(text_prompt, p)]
        selected = {}
        by_camera = {}
        for name, raw in matches.items():
            for other in rivals:
                if other not in association.rivals[name]:
                    association.add_rival(name, other, self._query(frame, name, other, None, min_score))
            kind = "explicit_point" if name == camera and point_rc is not None else "text"
            selection = None
            if association.accepts(name, raw, kind=kind, point=point_rc if name == camera else None):
                selected[name] = raw
                selection = kind
            elif name in projections:
                # Reproject the old RGB surface solely to query today's image for new evidence.
                best_coverage = 0.
                for rc in projections[name].seeds():
                    candidate = self._query(frame, name, None, rc, min_score)
                    if not association.accepts(name, candidate, kind="projected_point", point=rc):
                        continue
                    coverage = projections[name].coverage(candidate.mask)
                    if coverage > best_coverage:
                        selected[name], best_coverage = candidate, coverage
                        selection = "projected_point"
                    if coverage >= .75:
                        break
            info = self.describe(raw, name, text_prompt)
            if name in selected and selected[name] is not raw:
                info = {**self.describe(selected[name], name, text_prompt), "raw_candidate": info}
            elif name not in selected and raw.mask is not None:
                info["raw_status"] = raw.status
                info["status"] = "rejected"
            by_camera[name] = {**info, "selection": selection, "rejected_candidates": association.rejected[name]}
        self.latest_masks = {n: selected[n].mask if n in selected else None for n in matches}
        self.latest_prompt = text_prompt
        return selected, by_camera, association, reference

    def _measure(self, frame, text_prompt, camera, min_score, point_rc):
        self._begin_frame(frame)
        self.surface = None
        views = self.rig.views(frame) if self.rig is not None else {}
        identity = instance_name(text_prompt) if text_prompt else None
        if identity and views:
            # Every exit before a verified fit leaves this identity unavailable for contact.
            self.located_masks[identity] = {}
            for name in list(self.located_masks):
                if self._located_owner(name) == identity:
                    self.located_masks.pop(name)
            self.mask_selections.clear()
            if point_rc is not None:
                self.instances.pop(identity, None)
            if self.rims is not None:
                self.rims.frame_key = None
        selected, by_camera, association, reference = self._select_masks(
            frame, views, text_prompt, camera, min_score, point_rc, identity)
        requested = camera
        # Recover when the overview misses a small object. An explicitly pointed
        # instance is kept as the anchor, even if another same-class object is visible.
        if views and point_rc is None and (camera not in views or camera not in selected):
            eligible = []
            for name, view in views.items():
                if name in selected and len(
                    sight.seeds(sight.Sight(view, selected[name].mask), base_z=self.rig.table_z)
                ):
                    eligible.append(name)
            if eligible:
                camera = max(eligible, key=lambda name: selected[name].score or 0.)
        report = {
            "tick": frame.tick,
            "frame": "shoulder_midpoint",
            "primary": camera,
            "requested_camera": requested,
            "by_camera": by_camera,
            "found": camera in selected,
            "center_xyz": None,
            "views": 0,
            "match": None,
        }
        if reference is not None:
            report["reference_tick"] = reference.tick
        if not views:
            return {**report, "note": "2D only: camera calibration unavailable"}
        if camera not in views or camera not in selected:
            return {
                **report, "status": "reobserve",
                "note": "No calibrated primary silhouette.",
            }
        main = sight.Sight(views[camera], selected[camera].mask)
        seeds = sight.seeds(main, base_z=self.rig.table_z)
        target = reference.center if reference is not None else (np.median(seeds, axis=0) if len(seeds) else None)
        # Without either a spatial reference or an instance click, anonymous point
        # masks cannot resolve a disagreement about the class of the object.
        need_named_support = reference is None and point_rc is None and association.text_conflict
        others = []
        candidate_masks = {}
        for name, view in views.items():
            if name == camera or np.linalg.norm(view.pos - main.view.pos) < 0.01:
                continue
            candidates = [selected[name].mask] if name in selected else []
            if target is not None:
                rays = np.array([target - main.view.pos, target - view.pos])
                rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-9)
                if np.linalg.norm(np.cross(*rays)) < .18:
                    by_camera[name]["geometry_candidates"] = 0
                    by_camera[name]["geometry_note"] = "insufficient_parallax"
                    continue
            tried = []
            if len(seeds) and not need_named_support:
                rows, cols, ds = view.project(seeds)
                for row, col, d in zip(rows, cols, ds):
                    r, c = int(round(row)), int(round(col))
                    if (
                        d <= 0.02
                        or not (0 <= r < view.shape[0] and 0 <= c < view.shape[1])
                        or any(abs(r - a) + abs(c - b) < SEED_APART_PX for a, b in tried)
                        or any(mask[r, c] for mask in candidates)
                    ):
                        continue
                    tried.append((r, c))
                    candidate = self._query(frame, name, None, (r, c), min_score)
                    if association.accepts(name, candidate, kind="geometry_point", point=(r, c)):
                        candidates.append(candidate.mask)
            report["by_camera"][name]["geometry_candidates"] = len(candidates)
            if candidates:
                others.append([sight.Sight(view, m) for m in candidates])
                candidate_masks[name] = candidates
        result = sight.measure(main, others, base_z=self.rig.table_z) if others else None
        if result is None or result["views"] < 2:
            reason = ("Conflicting object identities across views."
                      if need_named_support else "No independent silhouette agreed on object height")
            return {**report, "status": "reobserve", "views": 1, "note": reason}
        report.update(views=int(result["views"]), match=result["match"])
        # Upstream footprint estimator has a fixed table datum. Translate into it and back.
        shift = robodojo_kinematics.TABLE_Z - self.rig.table_z
        shape = object_geometry(result["points"] + [0.0, 0.0, shift])
        if shape is None:
            return {**report, "note": "Insufficient surface above the table"}
        shape["center_xyz"][2] -= shift
        shape["top_z"] -= shift
        if reference is not None:
            drift = float(np.linalg.norm(np.asarray(shape["center_xyz"]) - reference.center))
            if drift > max(.012, .25 * reference.width):
                return {**report, "status": "reobserve", "center_change_m": round(drift, 4),
                        "reference_tick": reference.tick,
                        "note": "3D position changed beyond the recent RGB support."}
        if identity and result["match"] is not None and result["match"] >= ROUGH_MATCH:
            current = InstanceReference.measured(frame.tick, result, shape)
            current.prompt = text_prompt
            self.instances[identity] = current
            masks = {camera: selected[camera].mask}
            for name, candidates in candidate_masks.items():
                projected = current.in_view(views[name])
                coverage, index = max((projected.coverage(mask), i) for i, mask in enumerate(candidates))
                if coverage >= .20:
                    masks[name] = candidates[index]
            if len(masks) >= 2:
                self.located_masks[identity] = masks
            self.latest_masks = dict(self.located_masks[identity])
        elif identity and point_rc is not None:
            # The click selected a new location. A rough fit may not seed the next
            # frame, but subsequent searches must not jump back to the old location.
            self.instances.pop(identity, None)
        # The upstream footprint helper also suggests a gripper angle. Only its measured axis belongs here.
        shape.pop("grasp_yaw", None)
        self.surface = (frame.episode, frame.tick, camera, result)
        note = (
            "Rough cross-view agreement."
            if result["match"] is None or result["match"] < ROUGH_MATCH
            else None
        )
        return {**report, **shape, "status": "measured", "note": note}

    def camera_meta(self, frame, camera="overlook"):
        if camera not in frame.images:
            raise ValueError("Choose a current camera")
        meta = {
            "camera": camera,
            "tick": frame.tick,
            "shape": list(frame.images[camera].shape),
            "mount": camera_label(getattr(frame, "camera_sources", None), camera),
            "frame": "shoulder_midpoint",
            "calibrated": bool(self.rig and camera in self.rig.cameras),
        }
        if meta["calibrated"]:
            view = self.rig.views(frame)[camera]
            meta.update(
                intrinsic_matrix=self.rig.cameras[camera][0].tolist(),
                common_from_optical=(view.pose @ np.diag([1.0, -1.0, -1.0, 1.0])).tolist(),
                optical_axes="right, down, forward",
                calibration_parent=self.rig.cameras[camera][2],
                table_z_m=self.rig.table_z,
            )
        return meta

    def back_project(self, frame, row, col, camera="overlook", plane_z=None):
        if self.rig is None:
            return {"xyz": None, "note": "Camera calibration unavailable"}
        views = self.rig.views(frame)
        if camera not in views:
            raise ValueError("Choose a calibrated camera")
        view = views[camera]
        if (
            type(row) is not int
            or type(col) is not int
            or not (0 <= row < view.shape[0] and 0 <= col < view.shape[1])
        ):
            raise ValueError("Pixel outside the native image")
        if plane_z is None:
            pixel = (row, col)
            for attempt in range(2):
                if self.surface is not None and self.surface[:3] == (frame.episode, frame.tick, camera):
                    result = self.surface[3]
                    at = np.flatnonzero((result["rows"] == row) & (result["cols"] == col))
                    if len(at):
                        return {
                            "xyz": result["points"][at[0]].tolist(),
                            "surface": "RGB silhouette estimate",
                            "views": int(result["views"]),
                            "match": result["match"],
                            "frame": "shoulder_midpoint",
                            "tick": frame.tick,
                        }
                if attempt == 0:
                    self._measure(frame, None, camera, 0.2, pixel)
            return {
                "xyz": None,
                "surface": "unresolved",
                "note": "Pixel has no multiview surface estimate",
            }
        z = float(plane_z)
        if not np.isfinite(z):
            raise ValueError("Plane height must be finite")
        ray = view.rays(np.array([row]), np.array([col]))[0]
        distance = (z - view.pos[2]) / ray[2] if abs(ray[2]) > 1e-8 else -1
        return {
            "xyz": (view.pos + distance * ray).tolist() if distance > 0 else None,
            "frame": "shoulder_midpoint",
            "surface": "requested_plane",
            "plane_z": z,
            "tick": frame.tick,
        }
