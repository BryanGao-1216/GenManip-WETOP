"""Causal RGB evidence for discharge, projected landing, and a change inside a receiver."""

from itertools import combinations, product

import cv2
import numpy as np

from pyrua_rgb_motion import RegisteredClip, registered_clip


def unit(v):
    return v / max(1.0e-9, float(np.linalg.norm(v)))


def search_box(rc_side, shape):
    row, col, side = map(float, rc_side)
    radius = max(8.0, side / 2)
    h, w = shape[:2]
    return [
        max(0, int(col - radius)),
        max(0, int(row - radius)),
        min(w, int(col + radius + 1)),
        min(h, int(row + radius + 1)),
    ]


def rim_candidates(rgb, point, side):
    x, y, r, b = search_box([point[1], point[0], side * 1.5], rgb.shape)
    if min(b - y, r - x) < 20:
        return []
    gray = cv2.cvtColor(rgb[y:b, x:r], cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (3, 3), 0),
        cv2.HOUGH_GRADIENT,
        1,
        max(6, side * 0.13),
        param1=45,
        param2=15,
        minRadius=max(5, int(0.13 * side)),
        maxRadius=max(7, int(0.53 * side)),
    )
    return [
        np.array([cx + x, cy + y, rad])
        for cx, cy, rad in ([] if circles is None else circles[0])
        if np.linalg.norm(np.array([cx + x, cy + y]) - point) <= 0.56 * side
    ][:8]


def rim_candidate(rgb, point, side):
    return next(
        (
            c
            for c in rim_candidates(rgb, point, side)
            if np.linalg.norm(c[:2] - point) <= min(0.25 * side, 0.55 * c[2])
        ),
        None,
    )


def fixed_rim_clip(samples, name, rc, anchor, area):
    """Use the fixed image grid only when the same rim recurs before and after flow."""
    point = np.asarray(rc[1::-1])
    sampled = samples[::3]
    if sampled[-1][0] != samples[-1][0]:
        sampled = sampled + [samples[-1]]
    groups = [rim_candidates(images[name], point, rc[2]) for _, images in sampled]
    choices = []
    for seed in (v for group in groups for v in group[:3]):
        support = []
        score = 0.0
        for i, group in enumerate(groups):
            for rank, v in enumerate(group):
                if (
                    np.linalg.norm(v[:2] - seed[:2]) <= 0.22 * seed[2]
                    and abs(v[2] - seed[2]) <= 0.23 * seed[2]
                ):
                    support.append((i, v))
                    score += 1 / (1 + 0.38 * rank)
                    break
        if (
            len(support) < max(4, 0.68 * len(groups))
            or support[0][0] > 1
            or support[-1][0] != len(groups) - 1
        ):
            continue
        circle = np.median([v for _, v in support], axis=0)
        score = score / len(groups) - 0.17 * np.linalg.norm(circle[:2] - point) / rc[2]
        choices.append((score, circle))
    if not choices:
        return None
    choices.sort(key=lambda p: -p[0])
    best, circle = choices[0]
    if any(best - s < 0.07 and np.linalg.norm(c[:2] - circle[:2]) > 0.65 * circle[2] for s, c in choices[1:]):
        return None
    x, y, right, bottom = area
    clip = RegisteredClip(
        name,
        [t for t, _ in samples],
        [im[name][y:bottom, x:right] for _, im in samples],
        [True] * len(samples),
        [1.0] * len(samples),
        area,
        anchor,
        best,
    )
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = circle[:2] + circle[2] * np.column_stack([np.cos(angles), np.sin(angles)])
    return clip, ring


def image_aperture(images, point, side):
    """Require a repeatable local rim in registered images before measuring a 2-D offset."""
    centers = [
        p for rgb in images[:: max(1, len(images) // 6)] if (p := rim_candidate(rgb, point, side)) is not None
    ]
    if len(centers) < 3:
        return None
    centers = np.asarray(centers)
    cx, cy, r = np.median(centers, axis=0)
    errors = np.linalg.norm(centers[:, :2] - [cx, cy], axis=1) + np.abs(centers[:, 2] - r)
    if np.median(errors) > 0.24 * r:
        return None
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])


def color_masks(images):
    # The existing WET-OP stream observer supports blue/cyan liquid. A changing
    # colored pixel alone is insufficient evidence of material leaving a vessel.
    hsv = [cv2.cvtColor(im, cv2.COLOR_RGB2HSV) for im in images]
    return np.array(
        [(v[:, :, 0] >= 73) & (v[:, :, 0] <= 110) & (v[:, :, 1] >= 35) & (v[:, :, 2] >= 46) for v in hsv]
    )


def source_wrist_region(samples, name):
    """Look for a repeatedly visible lip bordering colored material in the holding wrist."""
    candidates = []
    for tick, images in samples[:: max(1, len(samples) // 6)]:
        rgb = images[name]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 22, 68)
        liquid = color_masks([rgb])[0]
        short = min(gray.shape)
        for contour in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(contour) < 32:
                continue
            (x, y), (small, big), angle = cv2.fitEllipse(contour)
            if not (
                0.05 * short < small <= big < 0.65 * short
                and small / big > 0.23
                and 0 < x < gray.shape[1]
                and 0 < y < gray.shape[0]
            ):
                continue
            theta = np.deg2rad(angle)
            rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            coords = (contour[:, 0] - [x, y]) @ rotation / [small / 2, big / 2]
            on = np.abs(np.linalg.norm(coords, axis=1) - 1) < 0.14
            coverage = len(
                np.unique(np.floor((np.arctan2(coords[on, 1], coords[on, 0]) + np.pi) * 8 / np.pi))
            )
            quality = min(1.0, coverage / 16) * on.mean()
            if quality < 0.48:
                continue
            x0, y0, x1, y1 = search_box([y, x, big * 1.25], rgb.shape)
            fraction = liquid[y0:y1, x0:x1].mean()
            if 0.04 < fraction < 0.70:
                candidates.append((tick, np.array([y, x]), big, quality))
    clusters = []
    for _, point, size, _ in candidates:
        hits = [
            c for c in candidates if np.linalg.norm(c[1] - point) < 0.30 * size and 0.55 < c[2] / size < 1.8
        ]
        by_tick = {}
        for t, p, d, q in hits:
            if t not in by_tick or by_tick[t][2] < q:
                by_tick[t] = (p, d, q)
        if len(by_tick) >= 3 and samples[-1][0] - max(by_tick) <= 40:
            pts, ds, qs = zip(*by_tick.values())
            clusters.append((sum(qs), np.median(pts, axis=0), np.median(ds)))
    if not clusters:
        return None
    clusters.sort(key=lambda item: -item[0])
    score, center, size = clusters[0]
    if any(q > 0.8 * score and np.linalg.norm(p - center) > 0.65 * size for q, p, _ in clusters[1:]):
        return None
    return [*center, 1.2 * size]


def source_edge(background, center, radius, source_hint):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(background.astype(np.uint8))
    candidates = []
    for label in range(1, n):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < 0.65 * radius**2:
            continue
        y, x = np.nonzero(labels == label)
        points = np.stack([x, y], axis=1)
        ref = center if source_hint is None else source_hint
        distance = np.linalg.norm(points - ref, axis=1)
        edge = np.median(points[distance <= np.quantile(distance, 0.025)], axis=0)
        if np.linalg.norm(edge - center) < 0.85 * radius or np.linalg.norm(edge - ref) > (
            5 * radius if source_hint is None else 1.75 * radius
        ):
            continue
        # Printed ticks and glass reflections form thin fragments. A reservoir
        # needs a filled interior in addition to a boundary near the outlet.
        local = (labels == label).astype(np.uint8)
        if cv2.distanceTransform(local, cv2.DIST_L2, 3).max() < 0.26 * radius:
            continue
        score = np.min(distance) / radius - 0.85 * np.log1p(area / radius**2)
        candidates.append((float(score), edge, local.astype(bool)))
    if not candidates:
        return None
    _, edge, mask = min(candidates, key=lambda c: c[0])
    return edge, mask


def direction_xy(vector, margin):
    horizontal = "left" if vector[0] < -margin else "right" if vector[0] > margin else ""
    vertical = "upper" if vector[1] < -margin else "lower" if vector[1] > margin else ""
    if horizontal and vertical:
        return vertical + "_" + horizontal
    return horizontal or {"upper": "up", "lower": "down", "": "center"}[vertical]


def trusted_window(clip):
    used = []
    for i in range(len(clip.ticks) - 1, -1, -1):
        if clip.registered[i] and clip.coverage[i] > 0.85:
            if used and clip.ticks[used[-1]] - clip.ticks[i] > 25:
                break
            used.append(i)
    if not used or used[0] != len(clip.ticks) - 1:
        return [], np.array([], int)
    used.reverse()
    return [clip.crops[i] for i in used], np.asarray([clip.ticks[i] for i in used])


def outlet_only(clip, rc_side):
    """Look for a growing exterior strand relative to the independently registered source."""
    anchor = np.asarray(rc_side[1::-1], float) - clip.context[:2]
    images, ticks = trusted_window(clip)
    if len(images) < 6 or ticks[-1] - ticks[0] < 20:
        return {}
    masks = color_masks(images)
    base_count = max(2, len(images) // 5)
    base = np.mean(masks[:base_count], axis=0) >= 0.5
    r = max(5.0, rc_side[2] * 0.30)
    yy, xx = np.indices(base.shape)
    rel = np.stack([xx - anchor[0], yy - anchor[1]], axis=-1)
    rad = np.linalg.norm(rel, axis=2)
    reservoir = base & (rad < 2.4 * r) & (rad > 0.4 * r)
    if reservoir.sum() < 0.15 * r * r:
        return {}
    inward = np.mean(rel[reservoir], axis=0)
    if np.linalg.norm(inward) < 0.45 * r:
        return {}
    static = cv2.dilate(base.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    events = []
    for i in range(base_count, len(images)):
        mask = masks[i]
        _, labels = cv2.connectedComponents(mask.astype(np.uint8))
        roots = np.unique(labels[reservoir & mask])
        connected = np.isin(labels, roots[roots > 0])
        # Liquid can run out sideways over the low lip. Infer its heading
        # from newly occupied exterior pixels, independently of bottle tilt.
        tip = connected & ~static & (rad > 0.5 * r) & (rad < 3.4 * r) & ((rel @ unit(inward)) < 0.62 * rad)
        n, pieces, stats, _ = cv2.connectedComponentsWithStats(tip.astype(np.uint8))
        strands = []
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < max(5, 0.025 * r * r):
                continue
            part = pieces == k
            reach = np.quantile(rad[part], 0.92)
            if rad[part].min() > 1.3 * r or reach < 1.25 * r or reach - rad[part].min() < 0.40 * r:
                continue
            selected = part & (rad >= np.quantile(rad[part], 0.65))
            axis = unit(np.median(rel[selected], axis=0))
            # The root can fan across the lip. Measure the width of the
            # exterior strand itself, where the direction was estimated.
            edges = np.percentile(rel[selected] @ np.array([-axis[1], axis[0]]), [5, 95])
            width = edges[1] - edges[0]
            if width > 1.40 * r or reach < 1.6 * width:
                continue
            strands.append((reach, axis))
        if strands:
            events.append((i, max(strands, key=lambda s: s[0])[1]))
    events = [(i, v) for i, v in events if ticks[-1] - ticks[i] <= 45]
    if len(events) < 3 or ticks[-1] - ticks[events[-1][0]] > 10:
        return {}
    axis = unit(np.median([v for _, v in events], axis=0))
    coherence = np.quantile([axis @ v for _, v in events], 0.2)
    if coherence < 0.90:
        return {}
    return dict(
        outlet="visible_outgoing_trace",
        source_edge_xy=list(map(float, rc_side[1::-1])),
        outlet_reference="source_registered",
        outlet_radius_px=r,
        exit_unit_xy=axis.round(4).tolist(),
        outlet_ticks=[int(ticks[i]) for i, _ in events],
        exit_angle_error_deg=round(max(8.0, np.rad2deg(np.arccos(np.clip(coherence, -1, 1)))), 2),
    )


def rim_activity(
    images, masks, baseline_count, ticks, aperture, relative, radial, radius, lip, center, reservoir
):
    """Inspect the receiving region independently when the jaw hides the middle of the jet."""
    hue = cv2.cvtColor(images[0], cv2.COLOR_RGB2HSV)[:, :, 0]
    sample = hue[reservoir & masks[0]]
    if len(sample) < 12:
        return {}
    material_hue = float(np.median(sample))
    material = np.asarray(
        [
            mask & (np.abs(cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[:, :, 0].astype(float) - material_hue) <= 12)
            for im, mask in zip(images, masks)
        ]
    )
    static = cv2.dilate(
        (np.mean(material[:baseline_count], axis=0) >= 0.4).astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    forward = relative @ unit(center - lip)
    positions = []
    bounds = []
    beyond = []
    overlap = []
    for i in np.flatnonzero(ticks >= max(ticks[baseline_count], ticks[-1] - 40)):
        moving = material[i] & ~static & (radial < 2.5 * radius)
        connected = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        total, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
        active = np.zeros_like(moving)
        for label in range(1, total):
            if stats[label, cv2.CC_STAT_AREA] < max(6, 0.05 * radius**2):
                continue
            comp = (labels == label) & moving
            axial = forward[comp]
            if (
                not axial.size
                or np.ptp(axial) < 0.7 * radius
                or np.min(axial) > -0.25 * radius
                or cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3).max() > 0.65 * radius
            ):
                continue
            active |= comp
        if np.count_nonzero(active & aperture) >= max(5, 0.025 * radius**2):
            # A thin cross section near the opening centre avoids counting the
            # long upstream part of the jet as a lateral displacement.
            at_plane = active & (radial <= 1.2 * radius) & (np.abs(forward) < 0.50 * radius)
            if at_plane.sum() >= 4:
                overlap.append(int(ticks[i]))
                positions.append(np.median(relative[at_plane], axis=0))
                # A single camera cannot assign a depth to the streak. Vary
                # the candidate slice over the whole projected aperture.
                bounds.append(np.percentile(relative[active & (radial <= 1.2 * radius)], [10, 90], axis=0))
        if np.count_nonzero(active & ~aperture & (forward > 0.05 * radius) & (radial < 1.9 * radius)) >= max(
            5, 0.035 * radius**2
        ):
            beyond.append(int(ticks[i]))
    result = {}
    if len(overlap) >= 3 and ticks[-1] - overlap[-1] <= 10:
        median = np.median(positions, axis=0)
        low, high = np.median(bounds, axis=0)
        margin = 0.15 * radius
        signed = np.where(low > margin, low, np.where(high < -margin, high, 0.0))
        result.update(
            overlap="projected_stream_overlaps_opening",
            overlap_ticks=overlap,
            median_offset_xy_px=median.round(2).tolist(),
            direction=direction_xy(signed, 0.0) if np.any(signed) else "unclear",
            projected_range_xy_px=np.stack([low, high]).round(2).tolist(),
            overlap_evidence="time_varying_material_at_receiver",
        )
    if len(beyond) >= 3 and ticks[-1] - beyond[-1] <= 10:
        result.update(spill="projected_stream_beyond_rim", outside_ticks=beyond)
    # A newly persistent patch on previously uniform surroundings gives a
    # separate cue. Its material and support surface are still image estimates.
    if len(images) >= 8:
        core = np.all(material[-4:], axis=0) & ~static & (radial > 1.8 * radius) & (radial < 4.5 * radius)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
        before = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY)
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if (
                not max(5, 0.012 * radius**2) <= area <= 0.42 * radius**2
                or min(w, h) < 2
                or max(w, h) > 3 * min(w, h)
            ):
                continue
            margin = max(3, int(0.15 * radius))
            if (
                x - margin < 0
                or y - margin < 0
                or x + w + margin >= before.shape[1]
                or y + h + margin >= before.shape[0]
            ):
                continue
            tile = before[y - margin : y + h + margin, x - margin : x + w + margin]
            now = images[-1][y - margin : y + h + margin, x - margin : x + w + margin]
            changed = np.abs(cv2.cvtColor(now, cv2.COLOR_RGB2GRAY).astype(float) - tile)
            if np.std(tile) < 9 and np.median(changed) < 5:
                result.update(exterior_spot="new_persistent_colored_spot", exterior_ticks=ticks[-4:].tolist())
                break
    return result


def analyze_view(clip, receiver_rc_side, source_rc_side=None, outline=None, interior=None):
    offset = np.asarray(clip.context[:2])
    evidence = dict(
        camera=clip.camera,
        outlet="unknown",
        overlap="unknown",
        receiver_gain="unknown",
        spill="unknown",
        tick=clip.ticks[-1],
    )
    images, ticks = trusted_window(clip)
    if len(images) < 6 or ticks[-1] - ticks[0] < 20:
        return dict(evidence, reason="insufficient_registered_history")
    evidence["from_tick"] = int(ticks[0])
    hint = np.asarray(receiver_rc_side[1::-1], float) - offset
    ring = (
        np.asarray(outline) - offset
        if outline is not None
        else image_aperture(images, hint, receiver_rc_side[2])
    )
    if ring is None:
        return dict(evidence, reason="unverified_receiver_outline")
    center = ring.mean(axis=0)
    radius = float(np.sqrt(cv2.contourArea(ring.astype(np.float32)) / np.pi))
    if radius < 4:
        return dict(evidence, reason="receiver_too_small")
    evidence.update(
        receiver_center_xy=(center + offset).round(1).tolist(),
        equivalent_radius_px=round(radius, 2),
        outline_source="projected_rim" if outline is not None else "temporal_rgb_circle",
    )
    masks = color_masks(images)
    base_count = max(2, len(masks) // 5)
    baseline = np.mean(masks[:base_count], axis=0) >= 0.5
    kernel = np.ones((3, 3), np.uint8)
    static = cv2.dilate(baseline.astype(np.uint8), kernel).astype(bool)
    yy, xx = np.indices(static.shape)
    xy = np.stack((xx, yy), axis=-1)
    relative = xy - center
    radial = np.linalg.norm(relative, axis=2)
    aperture = np.zeros(static.shape, np.uint8)
    cv2.fillPoly(aperture, [np.int32(np.round(ring))], 1)
    aperture = aperture.astype(bool)
    start = source_edge(
        baseline,
        center,
        radius,
        None if source_rc_side is None else np.asarray(source_rc_side[1::-1]) - offset,
    )

    if interior is not None:
        body = np.zeros(static.shape, np.uint8)
        cv2.fillConvexPoly(body, np.int32(np.round(interior - offset)), 1)
        # A side view with a separate interior provides accumulation evidence.
        region = body.astype(bool) & (radial > 1.6 * radius)
        if region.sum() > 40:
            gains = (masks[:, region] & ~static[region]).sum(axis=1)
            tail = gains[-3:]
            margin = max(2, int(np.ceil(0.25 * radius)))
            surround = cv2.dilate(body, np.ones((2 * margin + 1,) * 2, np.uint8)).astype(bool)
            surround &= ~body.astype(bool) & (radial > 1.6 * radius)
            outside_rate = (masks[-3:, surround] & ~static[surround]).mean() if surround.sum() > 12 else 0
            if (
                np.min(tail) > max(6, max(0.012, 1.3 * outside_rate) * region.sum())
                and np.min(tail) > np.median(gains[:base_count]) + 4
            ):
                evidence.update(receiver_gain="visible_interior_increase", gain_ticks=ticks[-3:].tolist())
    if start is None:
        return dict(evidence, reason="outlet_material_not_identified")
    lip, source_mask = start
    evidence["source_edge_xy"] = (lip + offset).round(1).tolist()
    evidence.update(
        rim_activity(
            images, masks, base_count, ticks, aperture, relative, radial, radius, lip, center, source_mask
        )
    )
    toward = unit(center - lip)
    across = np.array([-toward[1], toward[0]])
    longitudinal = (xy - lip) @ toward
    transverse = np.abs((xy - lip) @ across)
    # This includes the surroundings of the aperture, including the upstream
    # side. A front near the outlet is never itself counted as crossing the rim.
    zone = (radial < 5 * radius) & (longitudinal > 0) & (transverse < 3 * radius)
    contact = cv2.dilate(source_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    events = []
    for i in range(base_count, len(masks)):
        mask = masks[i]
        total, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        active = np.zeros(mask.shape, bool)
        for label in np.unique(labels[contact & mask]):
            if label and stats[label, cv2.CC_STAT_AREA] >= 0.08 * radius**2:
                active |= labels == label
        novel = active & ~static & zone
        y, x = np.nonzero(novel)
        if len(x) < max(4, 0.015 * radius**2):
            continue
        points = np.column_stack([x, y])
        far = np.quantile(longitudinal[y, x], 0.92)
        if far < 0.4 * radius:
            continue
        distal = points[longitudinal[y, x] >= far]
        front = np.median(distal, axis=0)
        # A translated body sweeps a broad band. Require a narrow extension
        # near the outlet and verify its direction across multiple frames.
        near = points[
            (longitudinal[y, x] > 0.15 * radius) & (longitudinal[y, x] < min(1.5 * radius, far) + 1)
        ]
        if len(near) < 4:
            continue
        if np.ptp((near - lip) @ across) > 1.25 * radius:
            continue
        axis = unit(
            np.mean(
                near[longitudinal[near[:, 1], near[:, 0]] >= np.median(longitudinal[near[:, 1], near[:, 0]])],
                axis=0,
            )
            - lip
        )
        if np.linalg.norm(axis) < 0.9:
            continue
        events.append((i, axis, front, novel))
    recent = [e for e in events if ticks[-1] - ticks[e[0]] <= 45]
    if len(recent) < 3 or ticks[-1] - ticks[recent[-1][0]] > 10:
        return dict(evidence, reason="no_continuous_trace_from_reservoir")
    axis = unit(np.median([e[1] for e in recent], axis=0))
    alignment = np.array([axis @ e[1] for e in recent])
    if np.quantile(alignment, 0.2) < 0.87:
        return dict(evidence, reason="outlet_directions_disagree")
    evidence.update(
        outlet="visible_outgoing_trace",
        outlet_ticks=[int(ticks[e[0]]) for e in recent],
        exit_unit_xy=axis.round(4).tolist(),
        exit_angle_error_deg=round(
            max(6.0, np.rad2deg(np.arccos(np.clip(np.quantile(alignment, 0.15), -1, 1)))), 2
        ),
    )
    # Report a 2-D direction only for moving liquid actually at the projected aperture.
    positions = []
    rims = []
    outside = []
    for i, _, front, mask in recent:
        touch = mask & aperture
        if touch.sum() >= max(4, 0.012 * radius**2):
            sample = mask & (radial <= 1.15 * radius)
            positions.append(np.median(relative[sample], axis=0))
            rims.append(int(ticks[i]))
        beyond = mask & ~aperture & ((relative @ toward) > 0.20 * radius) & (radial < 2.3 * radius)
        if beyond.sum() >= max(5, 0.025 * radius**2):
            outside.append(int(ticks[i]))
    if len(rims) >= 3 and ticks[-1] - rims[-1] <= 10 and "projected_range_xy_px" not in evidence:
        delta = np.median(positions, axis=0)
        evidence.update(
            overlap="projected_stream_overlaps_opening",
            overlap_ticks=rims,
            median_offset_xy_px=delta.round(2).tolist(),
            direction=direction_xy(delta, 0.25 * radius),
        )
    if len(outside) >= 3 and ticks[-1] - outside[-1] <= 10:
        evidence.update(spill="projected_stream_beyond_rim", outside_ticks=outside)
    return evidence


def flight_envelope(views, evidence, lip, receiver, uncertainty):
    """Bound a gravity-only flight for unknown nonnegative discharge speed."""
    from pyrua_lift2_rims import project

    normals = {}
    for name, obs in evidence.items():
        if obs.get("outlet") != "visible_outgoing_trace" or name not in views:
            continue
        view = views[name]
        uv, depth = project(view, np.array([lip]))
        if depth[0] <= 0 or np.linalg.norm(uv[0] - obs["source_edge_xy"]) > obs.get(
            "outlet_radius_px", obs.get("equivalent_radius_px", 0)
        ):
            continue
        a = np.asarray(obs["exit_unit_xy"])
        angle = np.deg2rad(obs["exit_angle_error_deg"])
        ray = unit(view.rays(uv[0, 1], uv[0, 0]))
        planes = []
        for alpha in (0, -angle, angle):
            direction = a * np.cos(alpha) + np.array([-a[1], a[0]]) * np.sin(alpha)
            uv2 = uv[0] + 16 * direction
            planes.append(unit(np.cross(ray, view.rays(uv2[1], uv2[0]))))
        normals[name] = planes
    if len(normals) < 2:
        return {"status": "unknown", "reason": "need_independent_exit_directions"}
    a, b = max(
        combinations(normals, 2),
        key=lambda pair: np.linalg.norm(np.cross(normals[pair[0]][0], normals[pair[1]][0])),
    )
    n = receiver.normal
    g = np.array([0.0, 0.0, -1.0])
    height = (lip - receiver.center) @ n
    if height <= 0 or n @ g >= -0.2:
        return {"status": "unknown", "reason": "receiving_plane_not_below_outlet"}
    vertical = lip - height * g / (n @ g)
    ends = [vertical]
    for na, nb in product(normals[a], normals[b]):
        cross = np.cross(na, nb)
        if np.linalg.norm(cross) < 0.20:
            return {"status": "unknown", "reason": "insufficient_stereo_parallax"}
        axis = unit(cross)
        for sign in (1, -1):
            d = sign * axis
            aligned = True
            for name in normals:
                uv, z = project(views[name], np.stack([lip, lip + 0.01 * d]))
                aligned &= z.min() > 0 and unit(uv[1] - uv[0]) @ evidence[name]["exit_unit_xy"] > 0.85
            if aligned:
                break
        if not aligned or d @ n >= -0.08:
            return {"status": "unknown", "reason": "unbounded_or_inconsistent_flight"}
        ends.append(lip - height * d / (n @ d))
    points = np.asarray(ends)
    from pyrua_lift2_rims import basis

    local = np.float32((points - receiver.center) @ basis(n).T)
    hull = cv2.convexHull(local)
    near = max(0.0, -cv2.pointPolygonTest(hull, (0.0, 0.0), True))
    far = np.linalg.norm(local, axis=1).max()
    relation = (
        "inside"
        if far + uncertainty < receiver.radius
        else "outside"
        if near - uncertainty > receiver.radius
        else "could_be_inside_or_outside"
    )
    return dict(
        status="estimated_range",
        frame="shoulder_midpoint",
        support_views=[a, b],
        basis="visible_exit_tangents_gravity_unknown_speed",
        plane_samples_xyz_m=points.round(5).tolist(),
        aperture_relation=relation,
        bounds_min_xyz_m=(points.min(0) - uncertainty).round(5).tolist(),
        bounds_max_xyz_m=(points.max(0) + uncertainty).round(5).tolist(),
        uncertainty_m=float(uncertainty),
    )


def temporal_landing(
    history,
    frame,
    regions,
    *,
    outlines=None,
    interiors=None,
    views=None,
    lip=None,
    receiver=None,
    uncertainty=0.0,
    source_camera=None,
):
    samples = history.window(frame)
    result = {}
    sources = dict(regions.get("source", {}))
    wrist_auto = False
    mounts = getattr(frame, "camera_sources", None) or {}
    if (
        len(samples) >= 6
        and source_camera in frame.images
        and source_camera not in sources
        and mounts.get(source_camera) == f"{source_camera}_camera"
    ):
        picked = source_wrist_region(samples, source_camera)
        if picked is not None:
            sources[source_camera] = picked
            wrist_auto = True
    for name, rc in regions.get("receiver", {}).items():
        if name not in frame.images:
            continue
        rgb = frame.images[name]
        anchor = search_box(rc, rgb.shape)
        src = sources.get(name)
        area = search_box([rc[0], rc[1], 4.5 * rc[2]], rgb.shape)
        if src is not None:
            sb = search_box(src, rgb.shape)
            area = [min(area[0], sb[0]), min(area[1], sb[1]), max(area[2], sb[2]), max(area[3], sb[3])]
        interior = (interiors or {}).get(name)
        if interior is not None:
            size = np.array(rgb.shape[1::-1])
            lo = np.clip(np.floor(interior.min(0)) - 4, 0, size).astype(int)
            hi = np.clip(np.ceil(interior.max(0)) + 5, 0, size).astype(int)
            if np.all(lo < hi):
                area = np.r_[np.minimum(area[:2], lo), np.maximum(area[2:], hi)].tolist()
        outline = (outlines or {}).get(name)
        stable = (
            fixed_rim_clip(samples, name, rc, anchor, area)
            if outline is None and name in ("overlook", "top") and len(samples) >= 6
            else None
        )
        if stable is not None:
            clip, visual_ring = stable
            if outline is None:
                outline = visual_ring
        else:
            clip = registered_clip(samples, name, anchor, area)
        result[name] = analyze_view(clip, rc, src, outline, interior)
        if stable is not None:
            result[name]["registration"] = "repeated_rim_in_fixed_view"
            if name not in (outlines or {}):
                result[name]["outline_source"] = "temporal_rgb_circle"
    for name, rc in sources.items():
        if name not in frame.images:
            continue
        rgb = frame.images[name]
        box = search_box(rc, rgb.shape)
        context = search_box([rc[0], rc[1], 3 * rc[2]], rgb.shape)
        local = outlet_only(registered_clip(samples, name, box, context), rc)
        view = result.setdefault(
            name,
            dict(
                camera=name,
                tick=frame.tick,
                outlet="unknown",
                overlap="unknown",
                receiver_gain="unknown",
                spill="unknown",
            ),
        )
        if wrist_auto and name == source_camera:
            view["source_region_provenance"] = "repeated_wrist_rgb_ellipse"
        view["source_region_rc_side"] = list(map(float, rc))
        if local:
            view.update(local)

    def supporting(field, value):
        return [k for k, r in result.items() if r.get(field) == value]

    outlets = supporting("outlet", "visible_outgoing_trace")
    overlaps = supporting("overlap", "projected_stream_overlaps_opening")
    gains = supporting("receiver_gain", "visible_interior_increase")
    spills = sorted(
        set(supporting("spill", "projected_stream_beyond_rim"))
        | set(supporting("exterior_spot", "new_persistent_colored_spot"))
    )
    forecast = {"status": "unknown", "reason": "need_calibrated_opening_and_exit_trace"}
    if views and lip is not None and receiver is not None:
        forecast = flight_envelope(views, result, np.asarray(lip), receiver, uncertainty)
    corroborated = (
        receiver is not None
        and views is not None
        and any(
            np.linalg.norm(
                np.cross(unit(views[a].pos - receiver.center), unit(views[b].pos - receiver.center))
            )
            > 0.22
            for a, b in combinations(gains, 2)
            if a in views and b in views
        )
    )
    return dict(
        tick=frame.tick,
        from_tick=samples[0][0],
        outlet="observed" if outlets else "unknown",
        image_overlap_views=overlaps,
        possible_landing=forecast,
        receiver_gain="corroborated_visual_increase"
        if corroborated
        else "possible_increase"
        if gains
        else "unknown",
        gain_views=gains,
        spill="possible_spill" if spills else "unknown",
        spill_views=spills,
        views=result,
    )


def add_temporal_landing(landing, history, frame, reading, rings, views, hints, receiver_length=None):
    """Use the same RGB review regions available to the planner, even if stereo failed."""
    from pyrua_lift2_rims import project

    regions = {
        role: dict(reading.get("review_regions_rc_side", {}).get(role, {})) for role in ("source", "receiver")
    }
    outlines = {}
    interiors = {}
    valid_rings = {}
    for role in regions:
        for cam, rc in (hints or {}).get(role, {}).items():
            if cam in frame.images:
                side = regions[role].get(cam, [0, 0, 76])[2]
                regions[role][cam] = [*rc, side]
        info = reading.get(role, {})
        ring = rings.get(role)
        if (
            ring is None
            or info.get("estimate_use") == "search_only"
            or info.get("usable_radius_m", ring.radius) <= 0
        ):
            continue
        valid_rings[role] = ring
        for cam, view in views.items():
            uv, depth = project(view, ring.points())
            cent = uv.mean(0)
            h, w = frame.images[cam].shape[:2]
            if depth.min() <= 0.02 or not (0 <= cent[0] < w and 0 <= cent[1] < h):
                continue
            side = max(16, int(np.ceil(1.45 * np.ptp(uv, axis=0).max())))
            regions[role][cam] = [float(cent[1]), float(cent[0]), min(side, max(w, h))]
            if role == "receiver":
                outlines[cam] = uv
                # Central band below the lip; separation from the projected rim
                # is checked per camera to avoid interpreting overlap as fill.
                inner = ring.center + 0.40 * (ring.points() - ring.center)
                depth = max(4 * ring.radius, 0.88 * receiver_length) if receiver_length else 4 * ring.radius
                body, z = project(
                    view, np.concatenate([inner - d * ring.normal for d in (2 * ring.radius, depth)])
                )
                if z.min() > 0.02:
                    interiors[cam] = cv2.convexHull(body.astype(np.float32)).reshape(-1, 2)
    error = sum(reading.get(role, {}).get("uncertainty_m", 0.0) or 0.0 for role in regions)
    temporal = temporal_landing(
        history,
        frame,
        regions,
        outlines=outlines,
        interiors=interiors,
        views=views,
        lip=reading.get("low_lip_xyz") if reading.get("ready") and "source" in valid_rings else None,
        receiver=valid_rings.get("receiver"),
        uncertainty=error,
        source_camera=reading.get("source_arm"),
    )
    overlaps = temporal["image_overlap_views"]
    gain = temporal["gain_views"]
    impact = landing.get("observed_impact_xyz_m")
    if impact is not None:
        crossing = dict(
            status="observed_plane_crossing",
            frame="shoulder_midpoint",
            xyz_m=impact,
            aperture_relation=landing["status"],
            tick=frame.tick,
            support_views=reading.get("stream", {}).get("trace_views", []),
        )
    elif temporal["possible_landing"]["status"] == "estimated_range":
        crossing = temporal["possible_landing"]
    elif overlaps:
        crossing = dict(
            status="image_overlap_only",
            directions={v: temporal["views"][v].get("direction", "unclear") for v in overlaps},
            support_views=overlaps,
        )
    else:
        crossing = dict(status="unknown", reason=temporal["possible_landing"]["reason"])
    recv = valid_rings.get("receiver")
    separate = recv is not None and any(
        np.linalg.norm(np.cross(unit(views[a].pos - recv.center), unit(views[b].pos - recv.center))) > 0.22
        for a in overlaps
        for b in gain
        if a != b and a in views and b in views
    )
    confirmed = (
        landing.get("status") == "inside_usable_aperture"
        or temporal["receiver_gain"] == "corroborated_visual_increase"
        or separate
    )
    return {
        **landing,
        "crossing": crossing,
        "entry_evidence": "supported" if confirmed else "unconfirmed",
        "temporal_rgb": temporal,
    }
