"""Receiver aperture and finger clearance from RGB, static geometry and wrist readback."""

from functools import lru_cache

import numpy as np

from wetop_asset_parts import matching_models


def landing_window(reading, destination, predicted, clearance, desired=None):
    """Distance inside the usable receiving disk, in its tilted plane."""
    flow = reading.get("stream", {})
    observed = flow.get("status") == "observed"
    hit = np.asarray(flow["impact_xyz"] if observed else predicted)
    error = reading["source"]["uncertainty_m"] + reading["receiver"]["uncertainty_m"]
    reserve = error + (flow["half_width_m"] + flow["uncertainty_m"] if observed else 0.0)
    radius = reading["receiver"]["usable_radius_m"] - reserve
    offset = float(np.linalg.norm(hit - destination.center))
    margin = float(radius - offset)
    # Translating a source horizontally changes the intersection with an oblique
    # receiving plane. The XY component of the in-plane displacement gives that shift.
    fraction = 0.0 if offset == 0 or margin >= 0 or radius <= 0 else min(1.0, (-margin + 0.0005) / offset)
    correction = fraction * (destination.center - hit)[:2]
    nominal = max(destination.radius if desired is None else desired, error + 0.005)
    lower, upper = error + 0.002, nominal + destination.radius
    return dict(
        impact_source="visible_stream" if observed else "low_lip_gravity",
        impact_xyz=hit.tolist(),
        offset_m=offset,
        usable_margin_m=margin,
        effective_radius_m=float(radius),
        inside=bool(radius > 0 and margin >= 0),
        height_ok=bool(lower <= clearance <= upper),
        height_band_m=[float(lower), float(upper)],
        nominal_height_m=float(nominal),
        horizontal_correction_m=correction.tolist(),
    )


def landing_observation(reading, receiver):
    """Describe what the RGB supports about the stream at the receiving plane."""
    if not reading.get("ready") or receiver is None or "gravity_impact_xyz" not in reading:
        return {"status": "unresolved", "reason": reading.get("alignment_status", reading.get("status", "need_rims"))}
    lip = np.asarray(reading["low_lip_xyz"])
    projection = np.asarray(reading["gravity_impact_xyz"])
    flow = reading["stream"]
    result = dict(stream_status=flow["status"], zero_horizontal_speed_projection_xyz_m=(
        projection.tolist() if lip[2] > projection[2] else None))
    if flow["status"] != "observed":
        # Project the usable aperture into XY relative to the outlet. The stream's
        # horizontal exit speed and width are still unknown.
        radius = (reading["receiver"]["usable_radius_m"] - reading["receiver"]["uncertainty_m"]
                  - reading["source"]["uncertainty_m"])
        normal_xy = receiver.normal[:2]
        length = np.linalg.norm(normal_xy)
        center_drop = float(lip[2] - receiver.center[2])
        if center_drop + receiver.radius * length <= 0:
            return {**result, "status": "unresolved", "reason": "outlet_at_or_below_entire_aperture"}
        if radius > 0:
            minor = normal_xy / length if length > 1e-8 else np.array([1., 0.])
            major = np.array([-minor[1], minor[0]])
            result["aperture_from_outlet_xy_m"] = dict(
                center=(receiver.center[:2] - lip[:2]).tolist(),
                semiaxis_vectors=[(radius * major).tolist(), (radius * abs(receiver.normal[2]) * minor).tolist()],
                center_drop_m=center_drop, entirely_below_outlet=bool(center_drop > radius * length))
        return {**result, "status": "unconfirmed"}

    hit = np.asarray(flow["impact_xyz"])
    if hit[2] >= lip[2]:
        return {**result, "status": "unresolved", "reason": "trace_does_not_descend_to_plane"}
    window = landing_window(reading, receiver, projection, reading["rim_clearance_m"])
    reserve = reading["receiver"]["usable_radius_m"] - window["effective_radius_m"]
    if window["inside"]:
        status = "inside_usable_aperture"
    elif window["offset_m"] - reserve > receiver.radius:
        status = "outside_aperture"
    else:
        status = "edge_uncertain"
    return dict(**result, status=status, observed_impact_xyz_m=hit.tolist(),
                outlet_to_impact_xyz_m=(hit - lip).tolist(), usable_margin_m=window["usable_margin_m"])


@lru_cache(maxsize=32)
def template_profile(description):
    if not description:
        return None
    profiles = [
        m["axial_envelope"]
        for m in matching_models(description)
        if m.get("source_role") == "object_model" and m.get("axial_envelope")
    ]
    return profiles[0] if len(profiles) == 1 else None


class ReceiverWall:
    """Closed receiver mouth and upper wall. A finger entering the opening also blocks a pour."""

    def __init__(self, ring, error, receiver_tip, profile):
        self.center, self.axis = ring.center, ring.normal
        self.radius = ring.radius
        self.depth = max(ring.radius, float((ring.center - receiver_tip) @ ring.normal) + ring.radius)
        if profile:
            # Guard the upper body through the receiving grip using its authored envelope.
            radii = np.asarray(profile["radii_m"])
            if abs(radii[0] - ring.radius) < abs(radii[-1] - ring.radius):
                radii = radii[::-1]
            self.depth = min(self.depth, profile["length_m"])
            count = max(1, int(np.ceil(len(radii) * self.depth / profile["length_m"])))
            self.radius = max(self.radius, float(max(radii[-count:])))
        self.error = float(error)
        self.source = "receiver_rim_and_upper_wall"

    def distance(self, points):
        v = points - self.center
        h = np.einsum("ij,j->i", v, self.axis)
        wall = np.sqrt(np.maximum(0.0, np.einsum("ij,ij->i", v, v) - h * h)) - self.radius
        cap = np.maximum(h, -self.depth - h)
        return np.hypot(np.maximum(0.0, wall), np.maximum(0.0, cap)) + np.minimum(np.maximum(wall, cap), 0.0)
