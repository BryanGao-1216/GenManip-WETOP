"""Current-frame part centres from independent calibrated RGB clicks."""
from itertools import combinations

import numpy as np


def native_point(view, rc):
    return (isinstance(rc, (list, tuple)) and len(rc) == 2
            and all(type(i) is int and 0 <= i < n for i, n in zip(rc, view.shape)))


def reprojection(view, xyz):
    row, col, depth = view.project(xyz)
    visible = bool(depth > .015 and 0 <= row < view.shape[0] and 0 <= col < view.shape[1])
    return np.array([row, col]), visible


def neck_axis(views, mouths, inward, mouth_fit, accepts=None):
    """Intersect camera planes containing the projected centreline of a partly hidden neck."""
    if not isinstance(inward, dict):
        raise ValueError("Map camera names to native [row, column] on the neck centreline")
    normals, labels = [], []
    for name, rc in inward.items():
        if name not in views or not native_point(views[name], rc) or name not in mouths:
            raise ValueError("Each neck direction needs a native point and a mouth in the same view")
        if name not in mouth_fit["support_views"] or np.linalg.norm(np.subtract(rc, mouths[name])) < 15:
            continue
        if accepts and not accepts(name, rc):
            continue
        view = views[name]
        plane = np.cross(view.rays(*mouths[name]), view.rays(*rc))
        normals.append(plane / np.linalg.norm(plane))
        labels.append(name)
    if len(normals) < 2 or max(np.linalg.norm(np.cross(a,b)) for a,b in combinations(normals,2)) < .30:
        return None, "neck_directions_need_two_independent_views"
    _, _, vt = np.linalg.svd(normals, full_matrices=True)
    center = np.asarray(mouth_fit["center_xyz"])
    for normal in (vt[-1], -vt[-1]):
        for name in labels:
            middle, _ = reprojection(views[name], center)
            lower, visible = reprojection(views[name], center - .04*normal)
            projected = lower - middle
            marked = np.subtract(inward[name], mouths[name])
            if (not visible or np.linalg.norm(projected) < 4 or
                    projected @ marked < .985*np.linalg.norm(projected)*np.linalg.norm(marked)):
                break
        else:
            return normal, None
    return None, "neck_directions_disagree"


def fit_center(views, points, accepts=None, *, explain=False):
    """Reject poorly conditioned or mutually inconsistent rays. No rim normal is inferred."""
    if not isinstance(points, dict):
        raise ValueError("Supply camera names mapped to native [row, column] points")
    rejected, rays = {}, {}
    for name, rc in points.items():
        if name not in views or not native_point(views[name], rc):
            raise ValueError(f"Invalid native point in {name}")
        if accepts and not accepts(name, rc):
            rejected[name] = "outside_current_instance"
            continue
        direction = views[name].rays(*rc)
        rays[name] = direction / np.linalg.norm(direction)
    report = dict(status="reobserve", center_xyz=None, support_views=[], rejected_views=rejected)
    if explain:
        report.update(input_views=sorted(rays), pair_checks=[])
    candidates = []
    for a, b in combinations(sorted(rays), 2):
        va, vb = views[a], views[b]
        u, v = rays[a], rays[b]
        sine = np.linalg.norm(np.cross(u, v))
        pair = {}
        if explain:
            pair = {"views": [a, b], "parallax_deg": float(np.degrees(np.arcsin(np.clip(sine, 0, 1))))}
            report["pair_checks"].append(pair)
        if sine < np.sin(np.deg2rad(15)):
            pair["reason"] = "insufficient_parallax"
            continue
        distances = np.linalg.lstsq(np.column_stack([u, -v]), vb.pos - va.pos, rcond=None)[0]
        if min(distances) <= .015:
            pair["reason"] = "intersection_not_in_front_of_both_cameras"
            continue
        pa, pb = va.pos + distances[0] * u, vb.pos + distances[1] * v
        center = (pa + pb) / 2
        gap = float(np.linalg.norm(pa - pb))
        # Use a physical ceiling, plus image resolution at this depth for close views.
        scales = [abs(view.project(center)[2]) / min(view.fx, view.fy) for view in (va, vb)]
        max_gap = min(.008, max(.002, 8 * np.hypot(*scales)))
        if gap > max_gap:
            pair.update(reason="rays_miss", ray_gap_m=gap, max_ray_gap_m=float(max_gap))
            continue
        # A close wrist magnifies the same metric error much more than the overview.
        # For an off-centre fit balance the reprojection residuals in native pixels.
        if max(np.linalg.norm(reprojection(views[c], center)[0] - points[c]) for c in (a, b)) > 8:
            pa_normal = (np.eye(3) - np.outer(u, u)) / scales[0] ** 2
            pb_normal = (np.eye(3) - np.outer(v, v)) / scales[1] ** 2
            center = np.linalg.solve(pa_normal + pb_normal, pa_normal @ va.pos + pb_normal @ vb.pos)
        support, residuals = [], []
        for cam in rays:
            pixel, visible = reprojection(views[cam], center)
            residual = float(np.linalg.norm(pixel - points[cam]))
            if visible and residual <= 12:
                support.append(cam)
                residuals.append(residual)
        if a not in support or b not in support:
            pair["reason"] = "reprojection_disagreement"
            continue
        pair["reason"] = "consistent"
        error = max(.003, (gap / 2 + 4 * max(scales)) / sine)
        # Prefer independent confirmations, then native reprojection and depth conditioning.
        cost = float(np.sqrt(np.mean(np.square(residuals)))) + (1 / sine - 1)
        candidates.append((len(support), cost, error, center, support, gap, sine))
    if not candidates:
        return {**report, "reason": "need_two_consistent_views" if len(rays) > 1 else "need_another_view"}
    candidates.sort(key=lambda item: (-item[0], item[1]))
    count, cost, error, center, support, gap, sine = candidates[0]
    for n, other_cost, spread, other, *_ in candidates[1:]:
        if n == count and other_cost <= cost + 2 and np.linalg.norm(other - center) > error + spread:
            return {**report, "reason": "ambiguous_correspondence"}
    residuals = {}
    for cam in rays:
        pixel, visible = reprojection(views[cam], center)
        residuals[cam] = round(float(np.linalg.norm(pixel - points[cam])), 2)
        if cam not in support:
            rejected[cam] = "inconsistent_pixel" if visible else "predicted_out_of_view"
    return dict(status="coarse_center", center_xyz=center.tolist(), support_views=sorted(support),
                rejected_views=rejected, residual_px=residuals, ray_gap_m=gap,
                parallax_deg=float(np.degrees(np.arcsin(np.clip(sine, 0, 1)))),
                uncertainty_m=float(error))


def part_centers(sight, frame, descriptions, hints):
    if not isinstance(hints, dict) or set(hints) - descriptions.keys():
        raise ValueError("hints maps source/receiver to {camera: [row, column]}")
    views = sight.rig.views(frame)
    return {role: fit_center(views, hints.get(role, {}), lambda cam, rc: sight.accepts_hint(frame, part, cam, rc),
                             explain=True)
            for role, part in descriptions.items()}
