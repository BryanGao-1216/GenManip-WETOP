"""Associate current RGB silhouettes with recent multiview measurements in the shoulder frame."""
from dataclasses import dataclass
from functools import lru_cache
import re

import cv2
import numpy as np

from wetop_asset_parts import _catalog, matching_models, tokens


@lru_cache(maxsize=128)
def template_ids(prompt):
    models = matching_models(prompt)
    if models:
        return frozenset(m["id"] for m in models)
    # Keep the CAD noun in natural descriptions such as "the flask beside ...".
    # Multiple nouns remain ambiguous and can overlap any of their own classes.
    return frozenset(m["id"] for name in task_object_names(prompt) for m in matching_models(name))


def distinct_objects(first, second):
    a, b = template_ids(first), template_ids(second)
    return bool(a and b and a.isdisjoint(b))


def instance_name(description):
    # Retain colours, numbers, part names and word order so two instances stay distinct.
    words = re.findall(r"[^\W_]+", description.casefold())
    return " ".join("conical" if w == "erlenmeyer" else w for w in words if w not in ("the", "an", "a"))


@lru_cache(maxsize=64)
def task_object_names(instruction):
    """Whole-object names explicitly present in the public task, retaining the user's wording."""
    words = re.findall(r"[a-zA-Z0-9]+", instruction)
    labels = {re.sub(r"_v\d+$", "", m["id"]).replace("_", " ") for m in _catalog()}
    by_length = {}
    for label in labels:
        by_length.setdefault(len(label.split()), set()).add(frozenset(tokens(label)))
    names, covered = [], set()
    for count in sorted(by_length, reverse=True):
        for i in range(len(words) - count + 1):
            phrase = " ".join(words[i:i+count])
            if covered.isdisjoint(range(i, i+count)) and frozenset(tokens(phrase)) in by_length[count]:
                names.append(phrase)
                covered.update(range(i, i+count))
    for m in _catalog():
        name = m["name_zh"].split("（")[0]
        if name and name in instruction:
            names.append(name)
    return tuple(dict.fromkeys(names))


def mask_iou(a, b):
    intersection = np.count_nonzero(a & b)
    return intersection / (np.count_nonzero(a) + np.count_nonzero(b) - intersection)


@dataclass
class InstanceReference:
    tick: int
    samples: np.ndarray
    center: np.ndarray
    width: float
    prompt: str = ""

    @classmethod
    def measured(cls, tick, result, shape):
        points = result["points"]
        take = np.linspace(0, len(points) - 1, min(256, len(points)), dtype=int)
        return cls(tick, points[take].copy(), np.array(shape["center_xyz"]),
                   min(shape["width_m"], shape["length_m"]))

    def in_view(self, view):
        rows, cols, depths = view.project(self.samples)
        height, width = view.shape
        rc = np.rint(np.column_stack((rows, cols))).astype(int)
        inside = ((depths > .02) & (rc[:, 0] >= 0) & (rc[:, 0] < height)
                  & (rc[:, 1] >= 0) & (rc[:, 1] < width))
        # Convert an 8 mm search margin into native pixels for this pose and camera.
        margin = (int(np.clip(.008 * max(view.fx, view.fy) / np.median(depths[inside]), 2, 40))
                  if inside.any() else 2)
        return ProjectedReference(rc[inside], margin)


@dataclass
class ProjectedReference:
    rc: np.ndarray
    margin: int

    def coverage(self, mask):
        if len(self.rc) < 4:
            return 0.
        radius = self.margin
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        expanded = cv2.dilate(mask.astype(np.uint8), kernel)
        low = np.maximum(0, self.rc.min(axis=0) - radius)
        high = self.rc.max(axis=0) + radius + 1
        inside = np.count_nonzero(mask[low[0]:high[0], low[1]:high[1]]) / np.count_nonzero(mask)
        return min(float(expanded[self.rc[:, 0], self.rc[:, 1]].mean()), inside)

    def seeds(self):
        if len(self.rc) < 4:
            return []
        # Use points actually on the previously measured surface, including when clipped.
        targets = np.percentile(self.rc, [50, 25, 75], axis=0)
        return list(dict.fromkeys(tuple(map(int, self.rc[np.argmin(np.linalg.norm(self.rc - p, axis=1))]))
                                  for p in targets))


class MaskAssociation:
    def __init__(self, prompt, matches, cache, projections, parent_masks=None):
        self.matches = matches
        self.projections = projections
        self.parent_masks = parent_masks
        self.rivals = {name: {} for name in matches}
        self.rejected = {name: {} for name in matches}
        self.text_conflict = False
        if not prompt:
            return
        for (camera, other, _, _), candidate in cache.items():
            if other and other != prompt and distinct_objects(prompt, other):
                self.add_rival(camera, other, candidate)

    def add_rival(self, camera, other, candidate):
        if candidate.mask is not None:
            self.rivals[camera][other] = candidate

    def accepts(self, name, candidate, *, kind, point=None):
        if candidate.mask is None:
            return False
        reason = None
        if point is not None and not candidate.mask[tuple(point)]:
            reason = "missed_prompt_pixel"
        if self.parent_masks is not None:
            parent = self.parent_masks.get(name)
            if parent is None or np.count_nonzero(candidate.mask & parent) < .65 * np.count_nonzero(candidate.mask):
                reason = "outside_selected_owner"
            elif mask_iou(candidate.mask, parent) >= .85:
                reason = "whole_owner_returned_for_part"
        own = self.matches[name]
        for other, rival in self.rivals[name].items():
            if mask_iou(candidate.mask, rival.mask) < .85:
                continue
            # A point score describes the pixel's mask, not the requested object class.
            semantic_score = ((own.score or 0.) if own.mask is not None
                              and (kind == "text" or mask_iou(candidate.mask, own.mask) >= .85) else 0.)
            if (rival.score or 0.) >= semantic_score - .05:
                reason = "conflicts_with:" + other
                if kind == "text":
                    self.text_conflict = True
                break
        projection = self.projections.get(name)
        if reason is None and projection is not None and projection.coverage(candidate.mask) < .20:
            reason = "outside_recent_rgb_support"
        if reason:
            counts = self.rejected[name]
            key = f"{kind}/{reason}"
            counts[key] = counts.get(key, 0) + 1
        return reason is None
