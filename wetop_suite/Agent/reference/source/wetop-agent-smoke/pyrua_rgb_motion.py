"""One second of causal, native-resolution RGB for read-only motion inspection."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw


WINDOW_TICKS = 120
STRIDE = 5


class RGBHistory:
    def __init__(self):
        self.episode = None
        self.frames = deque()

    def append(self, episode, tick, images):
        if episode != self.episode or (self.frames and tick < self.frames[-1][0]):
            self.frames.clear()
        if self.frames:
            previous = self.frames[-1][1]
            if previous.keys() != images.keys() or any(
                previous[k].shape != np.shape(images[k]) for k in images
            ):
                self.frames.clear()
        self.episode = episode
        if self.frames and tick == self.frames[-1][0]:
            return
        # Keep the most recent off-grid readback as well as the 24 Hz camera stream.
        if self.frames and self.frames[-1][0] % STRIDE:
            self.frames.pop()
        while self.frames and self.frames[0][0] < tick - WINDOW_TICKS:
            self.frames.popleft()
        saved = {}
        for camera, rgb in images.items():
            array = np.asarray(rgb)
            if array.flags.writeable:
                array = array.copy()
                array.setflags(write=False)
            saved[camera] = array
        self.frames.append((tick, saved))

    def window(self, frame):
        if self.episode != frame.episode or not self.frames or self.frames[-1][0] != frame.tick:
            return [(frame.tick, frame.images)]
        return list(self.frames)


def checked_box(box, image):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(x) is not int for x in box):
        raise ValueError("Give a native [left, top, right, bottom] integer pixel box")
    x, y, right, bottom = box
    if not (0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        raise ValueError("The selected box is outside the current native RGB")
    return np.asarray(box, dtype=int)


def padded_box(box, shape, padding):
    x, y, right, bottom = box
    dx, dy = np.maximum(8, np.ceil(padding * (np.array([right - x, bottom - y])))).astype(int)
    return np.array([max(0, x - dx), max(0, y - dy), min(shape[1], right + dx), min(shape[0], bottom + dy)])


def transformed(matrix, points):
    return np.asarray(points) @ matrix[:2, :2].T + matrix[:2, 2]


def feature_transform(newer, older, target):
    """Estimate similarity from corners surviving a forward/backward RGB check."""
    target = np.asarray(target, dtype=int)
    height, width = newer.shape[:2]
    x0, y0, x1, y1 = padded_box(target, (height, width), 0.7)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    gray = [cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY) for a in (newer, older)]
    mask = np.zeros(gray[0].shape, np.uint8)
    x, y, right, bottom = np.clip(target - [x0, y0, x0, y0], 0, [x1 - x0, y1 - y0, x1 - x0, y1 - y0])
    mask[y:bottom, x:right] = 255
    corners = cv2.goodFeaturesToTrack(gray[0], 60, 0.012, 3, mask=mask)
    if corners is None or len(corners) < 5:
        return None
    kwargs = dict(winSize=(17, 17), maxLevel=3)
    peers, ok, _ = cv2.calcOpticalFlowPyrLK(gray[0], gray[1], corners, None, **kwargs)
    back, both, _ = cv2.calcOpticalFlowPyrLK(gray[1], gray[0], peers, None, **kwargs)
    good = (ok[:, 0] != 0) & (both[:, 0] != 0) & (np.linalg.norm((corners - back)[:, 0], axis=1) < 1.4)
    a, b = corners[good, 0] + [x0, y0], peers[good, 0] + [x0, y0]
    if len(a) < 5:
        return None
    m, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.6)
    if m is None or inliers.sum() < max(5, 0.65 * len(a)):
        return None
    if not 0.83 <= np.linalg.norm(m[:, 0]) <= 1.20:
        return None
    used = a[inliers[:, 0].astype(bool)]
    if np.linalg.norm(np.ptp(used, axis=0)) < 0.23 * np.linalg.norm([right - x, bottom - y]):
        return None
    return np.vstack([m, [0.0, 0.0, 1.0]])


def local_transform(newer, older, target):
    """Track textured targets and silhouette patches, rejecting ambiguous matches."""
    matrix = feature_transform(newer, older, target)
    if matrix is not None:
        return matrix
    return template_transform(newer, older, target)


def template_transform(newer, older, target):
    x, y, r, b = target
    x0, y0, x1, y1 = padded_box(target, newer.shape, 0.45)
    if min(r - x, b - y) < 8 or r > x1 or b > y1 or x < 0 or y < 0:
        return None
    template = cv2.cvtColor(newer[y:b, x:r], cv2.COLOR_RGB2GRAY)
    if template.std() < 3:
        return None
    search = cv2.cvtColor(older[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    if score < 0.82:
        return None
    exclusion = max(3, min(8, round(0.09 * min(r - x, b - y))))
    scores[max(0, v - exclusion) : v + exclusion + 1, max(0, u - exclusion) : u + exclusion + 1] = -1.0
    if score - float(scores.max()) < 0.045:
        return None
    return np.array([[1.0, 0.0, x0 + u - x], [0.0, 1.0, y0 + v - y], [0.0, 0.0, 1.0]])


@dataclass
class RegisteredClip:
    camera: str
    ticks: list
    crops: list
    registered: list
    coverage: list
    context: list
    reference: list
    score: float


def registered_clip(samples, camera, box, context=None):
    """Sample each earlier view into the latest target's local image coordinates."""
    last = samples[-1][1][camera]
    box = checked_box(box, last)
    context = padded_box(box, last.shape, 0.70) if context is None else checked_box(context, last)
    x, y, right, bottom = map(int, context)
    width, height = right - x, bottom - y
    # Image coordinates stay in source pixels until the contact sheet is rendered.
    origin = np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])
    corners = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    pose = np.eye(3)
    chain = True
    reference_image = last
    reference_tick = samples[-1][0]
    results = []
    for i in range(len(samples) - 1, -1, -1):
        tick, images = samples[i]
        rgb = images.get(camera)
        if rgb is None or rgb.shape != last.shape:
            break
        if i < len(samples) - 1:
            newer_tick, newer = samples[i + 1]
            target = transformed(pose, corners)
            bounds = np.r_[target.min(0), target.max(0)].round().astype(int)
            within = np.all(bounds[:2] >= 0) and bounds[2] <= last.shape[1] and bounds[3] <= last.shape[0]
            delta = None
            if within and reference_tick - tick <= WINDOW_TICKS:
                if chain and newer_tick - tick <= 2 * STRIDE:
                    delta = local_transform(newer[camera], rgb, bounds)
                else:
                    delta = template_transform(reference_image, rgb, bounds)
            chain = delta is not None
            if chain:
                pose = delta @ pose
                reference_image, reference_tick = rgb, tick
        # After a lost registration, show the fixed original crop, labelled as raw.
        warp = (pose if chain else np.eye(3)) @ origin
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        crop = cv2.warpAffine(rgb, warp[:2], (width, height), flags=flags)
        edge = transformed(warp, [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]).astype(
            np.float32
        )
        bounds_img = np.float32(
            [[0, 0], [last.shape[1], 0], [last.shape[1], last.shape[0]], [0, last.shape[0]]]
        )
        area = cv2.contourArea(edge)
        coverage = min(1.0, cv2.intersectConvexConvex(edge, bounds_img)[0] / max(1.0, area))
        results.append((tick, crop, chain, round(coverage, 3)))
    ticks, crops, registered, coverage = map(list, zip(*reversed(results)))
    sharpness = cv2.Laplacian(cv2.cvtColor(crops[-1], cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()
    score = float(np.mean(np.array(registered) * coverage)) * (0.65 + 0.35 * min(1.0, sharpness / 120.0))
    return RegisteredClip(camera, ticks, crops, registered, coverage, context.tolist(), box.tolist(), score)


def inspect_motion(history, frame, regions):
    if not isinstance(regions, dict) or not regions or set(regions) - set(frame.images):
        raise ValueError("Give native target boxes keyed by one or more available cameras")
    samples = history.window(frame)
    clips = [registered_clip(samples, camera, box) for camera, box in regions.items()]
    ordered = sorted(clips, key=lambda c: c.score, reverse=True)
    selected = ordered[:2]
    timeline = sorted(set.intersection(*(set(c.ticks) for c in selected)))
    report = dict(
        tick=frame.tick,
        start_tick=timeline[0],
        ticks=timeline,
        selected_views=[c.camera for c in selected],
        status="history_available" if len(timeline) > 1 else "current_frame_only",
        views={
            c.camera: dict(
                target_xyxy=c.reference,
                context_xyxy=c.context,
                score=round(c.score, 3),
                registered_ticks=[t for t, g in zip(c.ticks, c.registered) if g],
                raw_ticks=[t for t, g in zip(c.ticks, c.registered) if not g],
            )
            for c in ordered
        },
    )
    sheets = []
    for start in range(0, len(timeline), 5):
        group = timeline[start : start + 5]
        sheet = Image.new("RGB", (256 * len(group), 210 * len(selected)), (32, 32, 32))
        draw = ImageDraw.Draw(sheet)
        for row, clip in enumerate(selected):
            for column, tick in enumerate(group):
                j = clip.ticks.index(tick)
                im = Image.fromarray(clip.crops[j])
                scale = min(256 / im.width, 190 / im.height)
                im = im.resize(
                    (max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                    Image.Resampling.BILINEAR,
                )
                x, y = 256 * column, 210 * row
                sheet.paste(im, (x + (256 - im.width) // 2, y + 20 + (190 - im.height) // 2))
                status = "aligned" if clip.registered[j] else "raw"
                draw.text((x + 4, y + 2), f"{clip.camera}  t={tick}  {status}", fill="white")
        sheets.append(sheet)
    return report, sheets
