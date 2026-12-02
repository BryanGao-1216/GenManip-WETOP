"""WET-OP visual assistance from RGB images, calibrated cameras and robot proprioception."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from wetop_cameras import LEGACY_CAMERAS, camera_order

# Positive pixels selected on the skill-only seed 000 initial RGBs. Used only at step zero.
# Coordinates are (column, row) on the original 640 x 480 image.
INITIAL_POINTS = {
    "overlook": {"cylinder": (349, 229), "flask": (300, 231)},
    "front_debug": {"cylinder": (296, 242), "flask": (335, 264)},
    "left_debug": {"cylinder": (326, 222), "flask": (293, 272)},
    "right_debug": {"cylinder": (323, 235), "flask": (340, 251)},
}
COLORS = {"cylinder": (255, 170, 20), "flask": (0, 214, 237)}
MESH_DIR = Path(__file__).resolve().parents[1] / "GenManip/saved/assets/miscs/curobo/R5a/meshes"
GRID = .004
GUIDANCE = (
    " The left 640x480 panel shows the whole camera image. For native 1280x960 cameras, "
    "double panel coordinates when using the supplied native calibration. The right panel "
    "magnifies its work area: orange contour=cylinder, cyan=flask, L/R marks the nominal inner "
    "tips of each hand. No contour means the RGB tracker could not verify that instance in that view. "
    "rgb_sam3 contains estimates from current visible silhouettes and camera calibration. "
    "Voxel spacing is 4 mm; occlusion or a wrong outline can bias estimates substantially more. "
    "finger_surface_distance_mm is an approximate unsigned distance to visible reconstructed volume, "
    "in link7,link8 order. tip_slice describes the vessel at current fingertip WORLD HEIGHT; "
    "delta_world_mm is from tip-gap midpoint to slice centre. closing_offset_mm is the same offset "
    "along local +Y. Compare its magnitude with half the remaining opening after section width. "
    "Use the skill to decide whether and where to move. A missing or incomplete visual volume gives "
    "unknown clearance. Verify any suspected contact, tilt, and lift in the raw camera views."
)


def projected(points, camera):
    intrinsics, camera_world = camera
    xyz = (np.atleast_2d(points) - camera_world[:3, 3]) @ camera_world[:3, :3]
    uvw = xyz @ intrinsics.T
    return uvw[:, :2] / np.maximum(uvw[:, 2:], .00001), xyz[:, 2]


def mask_center(mask):
    m = cv2.moments(mask, binaryImage=True)
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def translated(mask, shift):
    matrix = np.array([[1., 0, shift[0]], [0, 1., shift[1]]], dtype=np.float32)
    return cv2.warpAffine(mask, matrix, mask.shape[::-1], flags=cv2.INTER_NEAREST)


def track_shift(gray, new_gray, mask):
    features = cv2.goodFeaturesToTrack(gray, 50, .015, 3, mask=cv2.dilate(mask, np.ones((3, 3), np.uint8)))
    if features is None or len(features) < 3:
        return np.zeros(2), 0
    pts, ok, _ = cv2.calcOpticalFlowPyrLK(gray, new_gray, features, None, winSize=(15, 15), maxLevel=2)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(new_gray, gray, pts, None, winSize=(15, 15), maxLevel=2)
    shifts = (pts - features)[:, 0]
    keep = ok.ravel().astype(bool) & valid.ravel().astype(bool)
    keep &= (np.linalg.norm((back - features)[:, 0], axis=1) < 1.2) & (np.linalg.norm(shifts, axis=1) < 32)
    if keep.sum() < 3:
        return np.zeros(2), int(keep.sum())
    median = np.median(shifts[keep], axis=0)
    inliers = keep & (np.linalg.norm(shifts - median, axis=1) < 3.)
    return (np.median(shifts[inliers], axis=0) if inliers.sum() >= 3 else median), int(inliers.sum())


def inner_prompt(mask, xy):
    inner = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    y, x = np.nonzero(inner >= min(3., .65 * float(inner.max())))
    idx = np.argmin((x - xy[0]) ** 2 + (y - xy[1]) ** 2)
    return np.array([x[idx], y[idx]], dtype=float)


def intersect_rays(rows):
    lhs = np.zeros((3, 3))
    rhs = np.zeros(3)
    for mask, (intrinsics, pose) in rows:
        uv = np.r_[mask_center(mask), 1.]
        ray = pose[:3, :3] @ np.linalg.solve(intrinsics, uv)
        ray /= np.linalg.norm(ray)
        plane = np.eye(3) - np.outer(ray, ray)
        lhs += plane
        rhs += plane @ pose[:3, 3]
    return np.linalg.solve(lhs, rhs)


OFFSETS = np.stack(np.meshgrid(*([np.arange(-.156, .157, GRID)] * 3), indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float32)


def visual_hull(masks, cameras):
    names = list(masks)
    if len(names) < 3:
        return None
    rows = [(masks[name], cameras[name]) for name in names]
    center = intersect_rays(rows)
    points = OFFSETS + np.round(center / GRID).astype(np.float32) * GRID
    # Intersect *current* silhouettes; unobserved surfaces and occluded sections can disappear.
    # An enlarged contour accommodates pixel discretization. Empty space outside is unverified.
    for mask, (K, T) in rows:
        if not len(points):
            return None
        bigger = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        uv, z = projected(points, (K.astype(np.float32), T.astype(np.float32)))
        x, y = np.rint(uv).astype(np.int32).T
        h, w = mask.shape
        inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        inside[inside] = bigger[y[inside], x[inside]].astype(bool)
        points = points[inside]
    if len(points) < 32:
        return None
    return points


@lru_cache(maxsize=2)
def finger_vertices(link):
    import trimesh
    mesh = trimesh.load(MESH_DIR / f"link{link}.STL", force="mesh")
    # Densify long flat faces for nearest-surface estimates.
    vertices, _ = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=.004, max_iter=6)
    return np.unique(np.round(vertices, 5), axis=0)


def finger_geometry(pose):
    pos = np.array(pose["position"])
    rot = Rotation.from_quat(pose["quaternion_wxyz"], scalar_first=True)
    half = np.clip(pose["gripper_opening"], 0, 1) * .044
    tips = pos + rot.apply([[.158, half, 0], [.158, -half, 0]])
    mesh = []
    for link, side in ((7, 1), (8, -1)):
        off = [.08657, side * (.0249 + half), -.000244]
        mesh.append(pos + rot.apply(finger_vertices(link) + off))
    return tips, mesh, rot


def compare_hand(cloud, tree, fingers):
    tips, meshes, rot = fingers
    mid = tips.mean(axis=0)
    gaps = [round(1000 * float(np.min(tree.query(surface)[0])), 1) for surface in meshes]
    row = {"finger_surface_distance_mm": gaps, "nominal_gap_mm": round(1000 * np.linalg.norm(tips[0]-tips[1]), 1)}
    slice_points = cloud[np.abs(cloud[:, 2] - mid[2]) < .0061]
    if len(slice_points) >= 8:
        low, high = np.percentile(slice_points, [2, 98], axis=0)
        delta = (low + high) * .5 - mid
        axis = rot.apply([0, 1, 0])
        bounds = np.percentile(slice_points @ axis, [2, 98])
        row["tip_slice"] = dict(delta_world_mm=(1000 * delta).round(1).tolist(),
                                closing_offset_mm=round(float(1000 * (delta @ axis)), 1),
                                section_width_mm=round(float(1000 * (bounds[1]-bounds[0])), 1))
    return row


class RGBSam:
    def __init__(self, folder, initial_points=None):
        from uni_robot_agent.services.perception.client import PerceptionClient

        self.folder = Path(folder)
        self.initial_points = initial_points
        self.client = PerceptionClient("http://127.0.0.1:18762", timeout_s=50)
        info = self.client.info()
        if "sam3" not in info.model.lower() or "point" not in str(info.capabilities):
            raise RuntimeError(f"Incompatible local SAM service: {info}")
        self.jobs = ThreadPoolExecutor(max_workers=2)
        self.prev = {}
        self.previous_gray = {}
        self.step = None
        self.clouds = {}
        self.masks = {}

    def close(self):
        self.jobs.shutdown(wait=True)
        self.client.close()

    def prepare_request(self, content):
        observation = json.loads(content[0]["text"])
        step = observation["physics_steps"]
        images = [item for item in content[1:] if item["type"] == "input_image"]
        views = observation["image_order"]
        if self.step != step:
            raw = self.folder / "raw_frames" / f"{step:04d}"
            raw.mkdir(parents=True, exist_ok=True)
            frames = {}
            for view, item in zip(views, images, strict=True):
                data = base64.b64decode(item["image_url"].split(",", 1)[1], validate=True)
                (raw / f"{view}.jpg").write_bytes(data)
                with Image.open(io.BytesIO(data)) as image:
                    frames[view] = np.asarray(image.convert("RGB"))
            packet, panels = self.observe(step, frames, observation["camera_calibration"], observation["eef"])
            self.encoded = []
            for view in views:
                stream = io.BytesIO()
                Image.fromarray(panels[view]).save(stream, "JPEG", quality=91)
                self.encoded.append({"type": "input_image", "image_url": "data:image/jpeg;base64," +
                                     base64.b64encode(stream.getvalue()).decode("ascii")})
        return [content[0], *self.encoded, {"type": "input_text", "text":
                json.dumps({"rgb_sam3": self.packet}, separators=(",", ":"), allow_nan=False)}]

    def _segment(self, frame, xy, radius=None):
        from uni_robot_agent.services.perception.client import PointQuery

        h, w = frame.shape[:2]
        x, y = np.clip(np.rint(xy).astype(int), [0, 0], [w-1, h-1])
        x0, y0, x1, y1 = (0, 0, w, h) if radius is None else (
            max(0, x-radius), max(0, y-radius), min(w, x+radius+1), min(h, y+radius+1))
        result = self.client.segment(np.ascontiguousarray(frame[y0:y1, x0:x1]),
                                     query=PointQuery(point=(int(y-y0), int(x-x0))), min_score=.42)
        if result.mask is None:
            return None, float(result.score or 0)
        mask = np.zeros((h, w), np.uint8)
        mask[y0:y1, x0:x1] = result.mask
        return mask, float(result.score)

    def _track_one(self, job, *, click=None):
        name, obj, frame, gray, step, mounted = job
        key = (name, obj)
        state = self.prev.get(key) if click is None else None
        old = None
        missed = 0
        xy = click
        if state is not None:
            previous, previous_point, missed = state
            shift, inliers = track_shift(self.previous_gray[name], gray, previous)
            if not mounted or (inliers >= 3 and missed == 0):
                old = translated(previous, shift)
                xy = previous_point + shift
        if state is None:
            points = self.initial_points if self.initial_points is not None else ({} if mounted else INITIAL_POINTS)
            if xy is None and step == 0:
                xy = points.get(name, {}).get(obj)
        if xy is None and mounted:
            from uni_robot_agent.services.perception.client import TextQuery
            label = {"cylinder": "graduated cylinder", "flask": "conical flask"}[obj]
            found = self.client.segment(frame, query=TextQuery(text=label), min_score=.42)
            if found.mask is not None:
                candidate = np.asarray(found.mask, dtype=np.uint8)
                if 70 <= np.count_nonzero(candidate) <= .5 * candidate.size:
                    old = candidate
                    xy = inner_prompt(candidate, mask_center(candidate))
        if xy is None:
            return key, None, {"status": "no_visible_match"}, None
        # A tighter first-frame crop helps keep the second vessel out of the point mask.
        radii = (90, None) if step == 0 else (None, 90)
        best_score = 0.
        for radius in radii:
            mask, score = self._segment(frame, xy, radius)
            best_score = max(score, best_score)
            max_area_fraction = .5 if mounted else .035
            if mask is None or not 70 <= np.count_nonzero(mask) <= max_area_fraction * mask.size:
                continue
            px = np.rint(xy).astype(int)
            if not (0 <= px[0] < mask.shape[1] and 0 <= px[1] < mask.shape[0] and mask[px[1], px[0]]):
                continue
            if old is not None:
                overlap = np.count_nonzero(old & mask) / max(1, np.count_nonzero(old | mask))
                ratio = np.count_nonzero(mask) / max(1, np.count_nonzero(old))
                if overlap < .27 or not .32 < ratio < 2.5:
                    continue
            point = inner_prompt(mask, xy)
            return key, mask, {"status": "tracked", "score": round(score, 3),
                               "box_xywh": list(cv2.boundingRect(mask))}, (mask, point, 0)
        replacement = (old, np.asarray(xy), missed+1) if old is not None else None
        return key, None, {"status": "uncertain", "best_candidate_score": round(best_score, 3)}, replacement

    def observe(self, step, frames, cameras, wrists):
        if self.step == step:
            return self.packet, self.panels
        mounted = camera_order(frames) != LEGACY_CAMERAS
        if set(frames) != set(cameras):
            raise ValueError("Camera images and calibration must have matching names")
        cameras = {v: tuple(np.asarray(x, dtype=float) for x in camera) for v, camera in cameras.items()}
        frames = dict(frames)
        for view, im in frames.items():
            if im.shape == (960, 1280, 3):
                frames[view] = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
                intrinsics, pose = cameras[view]
                cameras[view] = (np.diag([.5, .5, 1.]) @ intrinsics, pose)
            elif im.shape != (480, 640, 3):
                raise ValueError(f"Unexpected RGB dimensions for {view}: {im.shape}")
        grays = {v: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for v, im in frames.items()}
        jobs = [(v, o, im, grays[v], step, mounted) for v, im in frames.items() for o in COLORS]
        masks = {o: {} for o in COLORS}
        report = {o: {"views": {}} for o in COLORS}
        for (v, o), mask, rec, new_state in self.jobs.map(self._track_one, jobs):
            report[o]["views"][v] = rec
            if new_state is not None:
                self.prev[v, o] = new_state
            else:
                self.prev.pop((v, o), None)
            if mask is not None:
                masks[o][v] = mask
        for v in frames:
            if all(v in masks[o] for o in COLORS):
                a, b = (masks[o][v] for o in COLORS)
                if np.count_nonzero(a & b) > .50 * min(a.sum(), b.sum()):
                    for o in COLORS:
                        masks[o].pop(v)
                        self.prev.pop((v, o), None)
                        report[o]["views"][v]["status"] = "ambiguous_instance_overlap"
        fingers = {arm: finger_geometry(wrist) for arm,wrist in wrists.items()}
        directory = self.folder / "sam3_masks" / f"{step:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        self.clouds = {}
        for obj, obj_masks in masks.items():
            for v, mask in obj_masks.items():
                if not cv2.imwrite(str(directory / f"{v}-{obj}.png"), mask * 255):
                    raise OSError("Failed to save SAM mask")
            cloud = visual_hull(obj_masks, cameras)
            report[obj]["support_views"] = list(obj_masks)
            report[obj]["geometry"] = None
            if cloud is None:
                continue
            tree = cKDTree(cloud)
            self.clouds[obj] = cloud
            low, high = np.percentile(cloud, [1, 99], axis=0)
            geom = {"visible_bounds_world_m": [low.round(3).tolist(), high.round(3).tolist()],
                    "hands": {arm: compare_hand(cloud, tree, fp) for arm, fp in fingers.items()}}
            report[obj]["geometry"] = geom
        self.packet = report
        self.panels = {v: annotate(frame, v, masks, cameras[v], fingers) for v, frame in frames.items()}
        self.previous_gray = grays
        self.masks = masks
        self.step = step
        with (self.folder / "sam3_observations.jsonl").open("a") as log:
            log.write(json.dumps({"step": step, "rgb_sam3": report}, allow_nan=False) + "\n")
        return self.packet, self.panels


def annotate(frame, view, masks, camera, fingers):
    # Keep the raw calibrated image on the left; only draw in the zoom.
    boxes = [cv2.boundingRect(m[view]) for m in masks.values() if view in m]
    if boxes:
        x0 = min(b[0] for b in boxes); x1 = max(b[0]+b[2] for b in boxes)
        y0 = min(b[1] for b in boxes); y1 = max(b[1]+b[3] for b in boxes)
        centre = np.array([(x0+x1)/2, (y0+y1)/2])
        side = int(np.clip(max(x1-x0,y1-y0)+60, 160, 430))
    else:
        centre, side = np.array([320., 240.]), 260
    x, y = np.clip(np.rint(centre-side/2).astype(int), [0,0], [640-side,480-side])
    scale = 384/side
    zoom = cv2.resize(frame[y:y+side,x:x+side], (384,384), interpolation=cv2.INTER_LINEAR)
    for obj, views in masks.items():
        if view in views:
            mask = cv2.resize(views[view][y:y+side,x:x+side], (384,384), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(zoom, contours, -1, COLORS[obj], 1, cv2.LINE_AA)
    for arm, (tips, _, _) in fingers.items():
        uv, z = projected(tips, camera)
        for xy, depth in zip(np.rint((uv-[x,y])*scale).astype(int), z):
            if depth > 0 and np.all((xy >= 0) & (xy < 384)):
                cv2.drawMarker(zoom, tuple(xy), (255,100,155) if arm=="right" else (110,242,110),
                               cv2.MARKER_CROSS, 8, 1)
                cv2.putText(zoom, arm[0].upper(), tuple(xy+[3,-3]), cv2.FONT_HERSHEY_SIMPLEX, .32,
                            (255,100,155) if arm=="right" else (110,242,110), 1, cv2.LINE_AA)
    panel = np.full((480,1024,3), 22, np.uint8)
    panel[:,:640] = frame
    panel[43:427,640:] = zoom
    cv2.putText(panel, f"{view}  |  RGB + SAM 3", (650,27), cv2.FONT_HERSHEY_SIMPLEX,.57,(245,245,245),1,cv2.LINE_AA)
    cv2.putText(panel, "cylinder", (650,455), cv2.FONT_HERSHEY_SIMPLEX,.48,COLORS["cylinder"],1,cv2.LINE_AA)
    cv2.putText(panel, "flask", (749,455), cv2.FONT_HERSHEY_SIMPLEX,.48,COLORS["flask"],1,cv2.LINE_AA)
    return panel
