"""Independent RGB evidence for the directed segment from the vessel's base to its mouth."""

from itertools import combinations

import cv2
import numpy as np

from pyrua_lift2_rims import Edges, Ring, independent, intersections, project, unit


def separate_views(views, names, center, count=2):
    return any(independent(views, group, center) for group in combinations(names, count))


def independent_side_views(views, names, center, axis):
    """Opposite profiles see the same shaft plane and cannot disambiguate its transverse tilt."""
    directions = {}
    for name in names:
        ray = unit(views[name].pos - center)
        side = ray - (ray @ axis) * axis
        if np.linalg.norm(side) > 0.35:
            directions[name] = unit(side)
    return any(
        independent(views, (a, b), center) and np.linalg.norm(np.cross(directions[a], directions[b])) > 0.45
        for a, b in combinations(directions, 2)
    )


class VesselSilhouette:
    """A side view of the whole object. The rim must terminate the segmented body in this view."""

    def __init__(self, mask, pixels, axis_plane):
        self.caps = pixels
        self.axis_plane = axis_plane
        edge = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8"))
        self.boundary = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 3)

    @classmethod
    def from_mask(cls, mask, view, rings):
        if mask is None:
            return None
        xy = np.column_stack(np.nonzero(mask)[::-1])
        if not 32 <= len(xy) <= 0.16 * mask.size:
            return None
        base, mouth = (project(view, rings[n].center)[0] for n in ("base", "mouth"))
        length = np.linalg.norm(mouth - base)
        along = unit(mouth - base)
        across = np.array([-along[1], along[0]])
        longitudinal = (xy - base) @ along
        lateral = (xy - base) @ across
        low, high = np.percentile(longitudinal, [0.7, 99.3])
        width = np.ptp(np.percentile(lateral, [5, 95]))
        # A foreshortened end-on image or a mask belonging to the gripper cannot measure height.
        if (
            length < max(20.0, 1.65 * width)
            or not 0.65 * length < high - low < 1.55 * length
            or low > 0.25 * length
            or high < 0.75 * length
            or abs(np.median(lateral)) > max(5.0, 0.58 * width)
        ):
            return None
        pixels = {}
        for name, center, limit, percentile in (("base", base, low, 10), ("mouth", mouth, high, 90)):
            uv, depth = project(view, rings[name].points())
            if np.any(depth <= 0.02):
                return None
            near = abs(longitudinal - limit) < np.clip(0.35 * width, 3.0, 9.0)
            if np.count_nonzero(near) < 4:
                return None
            axial_offset = np.percentile((uv - center) @ along, percentile)
            cross_center = np.mean(np.percentile(lateral[near], [10, 90]))
            pixels[name] = base + (limit - axial_offset) * along + cross_center * across
        # Section midpoints follow the projected centre line even for a tapered flask.
        # Omit the ends, where the lip and the foot have different widths.
        sections = []
        for at in np.linspace(low + 0.19 * (high - low), low + 0.77 * (high - low), 9):
            band = np.abs(longitudinal - at) <= max(1.5, 0.025 * (high - low))
            if np.count_nonzero(band) >= 4:
                sections.append((at, np.mean(np.percentile(lateral[band], [8, 92]))))
        plane = None
        if len(sections) >= 6:
            sections = np.asarray(sections)
            slopes = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in combinations(sections, 2)]
            slope = np.median(slopes)
            intercept = np.median(sections[:, 1] - slope * sections[:, 0])
            residual = abs(sections[:, 1] - slope * sections[:, 0] - intercept)
            if np.median(residual) <= max(1.25, 0.07 * width) and abs(intercept) <= max(4.0, 0.4 * width):
                line = base + intercept * across + np.array([low, high])[:, None] * (along + slope * across)
                rays = [view.rays(y, x) for x, y in line]
                plane = unit(np.cross(*rays))
        return cls(mask, pixels, plane)

    def residuals(self, uv, centers, other, name):
        # The outward half of the ellipse bounds the silhouette. A graduation or a reflection
        # inside the mask may be a strong RGB edge but leaves this arc inside the vessel.
        directions = centers - other
        directions /= np.maximum(1e-8, np.linalg.norm(directions, axis=-1, keepdims=True))
        disp = np.sum((uv - centers[:, None, :]) * directions[:, None, :], axis=-1)
        outside = np.argsort(disp, axis=-1)[:, -uv.shape[1] // 2 :]
        arc = np.take_along_axis(uv, outside[:, :, None], axis=1)
        distance = cv2.remap(
            self.boundary,
            arc[:, :, 0].astype("float32"),
            arc[:, :, 1].astype("float32"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=12,
        )
        boundary_error = np.median(distance, axis=1)
        # Also require the end to be in the correct region of the mask. This rejects unrelated
        # boundaries crossing the ring (for example, fingers or a nearby vessel).
        cap_error = np.linalg.norm(centers - self.caps[name], axis=-1)
        return boundary_error, cap_error


class ShapeObservation:
    """Build candidates from silhouette end caps and verify against oriented RGB edges."""

    def __init__(self, frame, views, seeds, masks):
        self.views = views
        self.silhouettes = {}
        for k, mask in masks.items():
            silhouette = VesselSilhouette.from_mask(mask, views[k], seeds)
            if silhouette is not None:
                self.silhouettes[k] = silhouette
        self.fields = {k: Edges(frame.images[k]) for k in views} if len(self.silhouettes) >= 2 else {}

    def _cost(self, name, candidates, points, other):
        edge_cost, cap_cost, qualified = [], [], {}
        for k, view in self.views.items():
            center_uv, depths = project(view, candidates)
            uv, _ = project(view, points)
            residual = self.fields[k].residual(view, points)
            edge_cost.append(np.mean(np.minimum(residual, 5.0), axis=1))
            if k not in self.silhouettes:
                continue
            other_uv, _ = project(view, other)
            boundary, cap = self.silhouettes[k].residuals(uv, center_uv, other_uv, name)
            span = np.max(np.linalg.norm(uv - center_uv[:, None, :], axis=-1), axis=1)
            limit = np.clip(0.65 * span, 3.5, 7.0)
            qualified[k] = (depths > 0.03) & (boundary <= 1.6) & (cap <= limit)
            cap_cost.append(np.minimum(boundary, 7.0) + 0.32 * np.minimum(cap, 12.0))
        # Keep the third RGB view in the score even when one camera's segmentation is occluded.
        return (
            np.mean(np.sort(edge_cost, axis=0)[:3], axis=0) + np.mean(np.sort(cap_cost, axis=0)[:2], axis=0)
        ), qualified

    def candidates(self, name, rings, reference):
        original = rings[name]
        other = rings["base" if name == "mouth" else "mouth"].center
        pixels = {k: [mask.caps[name]] for k, mask in self.silhouettes.items()}
        seeds = [original.center, *intersections(self.views, pixels)]
        length = np.linalg.norm(original.center - other)
        planes = [s.axis_plane for s in self.silhouettes.values() if s.axis_plane is not None]
        for a, b in combinations(planes, 2):
            axis = np.cross(a, b)
            if np.linalg.norm(axis) > 0.23:
                direction = unit(axis) * np.sign(axis @ (original.center - other))
                seeds.append(other + (reference or length) * direction)
        sign = 1.0 if name == "mouth" else -1.0
        centers, radii, points = [], [], []
        for center in seeds:
            direction = unit(center - other)
            # Sweep the proposed segment along its own axis. No vessel dimensions or world
            # orientation are supplied. Each hypothesis is tested against independent images.
            if reference is not None and name == "mouth":
                # Allow the independently measured length its calibration tolerance. Enforcing
                # the first measurement exactly would suppress better later observations.
                width = max(0.008, 0.045 * reference)
                distances = reference + np.linspace(-width, width, 9)
            else:
                length = np.linalg.norm(center - other)
                window = np.clip(0.18 * length, 0.009, 0.045) if name == "mouth" else 0.009
                distances = length + np.linspace(-window, window, 11)
            for distance in distances:
                for scale in (0.8, 1.0, 1.2):
                    trial = Ring(other + distance * direction, sign * direction, original.radius * scale)
                    centers.append(trial.center)
                    radii.append(trial.radius)
                    points.append(trial.points())
        centers, points = np.array(centers), np.array(points)
        cost, qualified = self._cost(name, centers, points, other)
        options = [(i, [k for k, good in qualified.items() if good[i]]) for i in np.argsort(cost)]
        for i, cameras in options:
            resolved = (independent_side_views(self.views,cameras,centers[i],unit(centers[i]-other))
                        if name=="mouth" else separate_views(self.views,cameras,centers[i]))
            if resolved:
                return Ring(centers[i], sign * unit(centers[i] - other), radii[i])
        return None

    def verify(self, rings):
        if not self.fields:
            return {}
        votes = {}
        for n, other in (("mouth", "base"), ("base", "mouth")):
            ring = rings[n]
            _, good = self._cost(n, ring.center[None], ring.points()[None], rings[other].center)
            votes[n] = [k for k, v in good.items() if v[0]]
        return votes


class RimAppearance:
    """Remember how a well-resolved mouth looks. A measured foot and length resolve its depth."""

    def __init__(self, frame, views, mouth, cameras):
        self.templates = {}
        for k in cameras:
            view = views[k]
            center, z = project(view, mouth.center)
            uv, _ = project(view, mouth.points())
            axes = np.sqrt(2 * np.maximum(0.0, np.linalg.eigvalsh(np.cov(uv.T))))
            if z <= 0 or axes[0] < 3 or axes[0] < 0.36 * axes[1]:
                continue
            size = np.maximum(7, 2 * np.ceil(np.max(abs(uv - center), axis=0) * 1.20).astype(int) + 3)
            gray = cv2.cvtColor(frame.images[k], cv2.COLOR_RGB2GRAY)
            if np.any(center - size / 2 < 0) or np.any(center + size / 2 >= np.array(gray.shape[::-1])):
                continue
            patch = cv2.getRectSubPix(gray, tuple(size), tuple(center))
            if np.std(patch) >= 8.0:
                self.templates[k] = (patch, np.maximum(1.0, np.ptp(uv, axis=0)))

    def locate(self, frame, views, base, mouth, length):
        """Return sphere-constrained candidates. A single match is a prediction until another view checks it."""
        found = []
        previous = unit(mouth.center - base.center)
        for k, (patch, start_span) in self.templates.items():
            view = views[k]
            center, z = project(view, mouth.center)
            uv, _ = project(view, mouth.points())
            scale = np.ptp(uv, axis=0) / start_span
            if z <= 0.03 or np.min(scale) < 0.68 or np.max(scale) > 1.46:
                continue
            size = np.maximum(5, (np.array(patch.shape[::-1]) * scale / 2).astype(int) * 2 + 1)
            template = cv2.resize(patch, tuple(size), interpolation=cv2.INTER_LINEAR)
            gray = cv2.cvtColor(frame.images[k], cv2.COLOR_RGB2GRAY)
            travel = np.clip(0.35 * length * np.sqrt(view.fx * view.fy) / z, 10.0, 80.0)
            lo = np.maximum(0, np.floor(center - travel - size / 2).astype(int))
            hi = np.minimum(gray.shape[::-1], np.ceil(center + travel + size / 2).astype(int))
            if np.any(hi - lo < size):
                continue
            response = cv2.matchTemplate(gray[lo[1] : hi[1], lo[0] : hi[0]], template, cv2.TM_CCOEFF_NORMED)
            _, peak, _, at = cv2.minMaxLoc(response)
            if peak < 0.65:
                continue
            at = np.array(at)
            # Two similar interior rings can look identical. Do not use this view to
            # choose a branch of the sphere if it has no unique visual match.
            y, x = np.ogrid[: response.shape[0], : response.shape[1]]
            far = (x - at[0]) ** 2 + (y - at[1]) ** 2 > max(4.0, 0.48 * max(size)) ** 2
            if np.any(far) and peak - float(response[far].max()) < 0.06:
                continue
            pixel = lo + at + (size - 1) / 2
            ray = unit(view.rays(pixel[1], pixel[0]))
            to_base = base.center - view.pos
            along = ray @ to_base
            discr = length**2 - np.linalg.norm(to_base - along * ray) ** 2
            if discr <= 0:
                continue
            for depth in (along - np.sqrt(discr), along + np.sqrt(discr)):
                point = view.pos + depth * ray
                direction = unit(point - base.center)
                if depth > 0.03 and direction @ previous > 0.86 and abs(ray @ direction) > 0.34:
                    found.append((float(peak), k, Ring(point, direction, mouth.radius)))
        return sorted(found, key=lambda x: -x[0])
