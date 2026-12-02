"""Small USD modeling operations shared by reconstructed lab instruments."""

import math

from pxr import Gf, UsdGeom


def rounded_outline(width, depth, radius, arc_steps=5):
    return [
        (
            sx * (width / 2 - radius) + radius * math.cos(angle),
            sy * (depth / 2 - radius) + radius * math.sin(angle),
        )
        for corner, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
        for step in range(arc_steps + 1)
        for angle in [(corner + step / arc_steps) * math.pi / 2]
    ]


def shell(lab, path, rings, color, metallic=0.0, closed=True, opacity=1.0):
    count = len(rings[0])
    faces = [
        (
            i * count + v,
            i * count + (v + 1) % count,
            (i + 1) * count + (v + 1) % count,
            (i + 1) * count + v,
        )
        for i in range(len(rings) - 1)
        for v in range(count)
    ]
    if closed:
        faces.extend(
            (
                tuple(reversed(range(count))),
                tuple(range((len(rings) - 1) * count, len(rings) * count)),
            )
        )
    return lab.mesh(
        path, [p for ring in rings for p in ring], faces, color, opacity, metallic
    )


def case(lab, path, layers, color, metallic=0.0, opacity=1.0):
    """Stack rounded rectangles sized as (width, depth, radius, center_y, height)."""
    rings = [
        [(x, y + cy, z) for x, y in rounded_outline(width, depth, radius)]
        for width, depth, radius, cy, z in layers
    ]
    return shell(lab, path, rings, color, metallic, opacity=opacity)


def rounded(lab, path, size, at, color, radius=0.006, bevel=0.0015, metallic=0.0):
    width, depth, height = size
    x, y, z = at
    bevel = min(bevel, height * 0.3, radius * 0.8)
    levels = [
        (width - 2 * bevel, depth - 2 * bevel, radius - bevel, y, z - height / 2),
        (width, depth, radius, y, z - height / 2 + bevel),
        (width, depth, radius, y, z + height / 2 - bevel),
        (width - 2 * bevel, depth - 2 * bevel, radius - bevel, y, z + height / 2),
    ]
    geom = case(lab, path, levels, color, metallic)
    if x:
        UsdGeom.XformCommonAPI(geom).SetTranslate(Gf.Vec3d(x, 0, 0))
    return geom


def frame(lab, path, outer, inner, at, color, metallic=0.0):
    """Rounded open frame with a real hole."""
    x, y, z, h = at
    rings = [
        [(x + u, y + v, z + dz) for u, v in rounded_outline(*outline)]
        for outline, dz in ((outer, 0), (outer, h), (inner, h), (inner, 0), (outer, 0))
    ]
    return shell(lab, path, rings, color, metallic, closed=False)


def plane(lab, path, at, pitch):
    xform = UsdGeom.Xform.Define(lab.stage, path)
    xf = UsdGeom.XformCommonAPI(xform)
    xf.SetTranslate(Gf.Vec3d(*at))
    xf.SetRotate(Gf.Vec3f(pitch, 0, 0))
    return path


def perforated(
    lab, path, columns, rows, pitch, at, height, color, metallic=0.0, convex_cells=False
):
    """Cells are capped by annuli and have continuous cylindrical inner walls."""
    dx, dy = pitch
    ox, oy, oz = at
    points, faces = [], []
    steps = 24
    for ix in range(columns):
        for iy, radius in enumerate(rows):
            cx = ox + (ix - (columns - 1) / 2) * dx
            cy = oy + (iy - (len(rows) - 1) / 2) * dy
            base = len(points)
            for z, outer in (
                (oz, True),
                (oz + height, True),
                (oz + height, False),
                (oz, False),
                (oz, True),
            ):
                for i in range(steps):
                    a = math.tau * i / steps
                    u, v = math.cos(a), math.sin(a)
                    if outer:
                        scale = max(abs(u), abs(v))
                        px, py = u / scale * dx / 2, v / scale * dy / 2
                    else:
                        px, py = radius * u, radius * v
                    points.append((cx + px, cy + py, z))
            if convex_cells:
                for i in range(steps):
                    j = (i + 1) % steps
                    # Two adjacent radial sections form a closed, convex prism.
                    rings = [
                        [points[base + r * steps + k] for r in (0, 1, 2, 3)]
                        for k in (i, j)
                    ]
                    prism = shell(lab, f"{path}Cells/Cell_{ix}_{iy}_{i}", rings, color)
                    UsdGeom.Imageable(prism).CreatePurposeAttr("guide")
            for ring in range(4):
                for i in range(steps):
                    j = (i + 1) % steps
                    faces.append(
                        tuple(
                            base + r * steps + k
                            for r, k in (
                                (ring, i),
                                (ring, j),
                                (ring + 1, j),
                                (ring + 1, i),
                            )
                        )
                    )
    return lab.mesh(path, points, faces, color, metallic=metallic)


PIXELS = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
    "A": ("010", "101", "111", "101", "101"),
    "B": ("110", "101", "110", "101", "110"),
    "C": ("111", "100", "100", "100", "111"),
    "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"),
    "F": ("111", "100", "110", "100", "100"),
    "G": ("111", "100", "101", "101", "111"),
    "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"),
    "L": ("100", "100", "100", "100", "111"),
    "K": ("101", "101", "110", "101", "101"),
    "M": ("101", "111", "111", "101", "101"),
    "N": ("101", "111", "111", "111", "101"),
    "O": ("111", "101", "101", "101", "111"),
    "P": ("111", "101", "111", "100", "100"),
    "R": ("111", "101", "110", "101", "101"),
    "S": ("111", "100", "111", "001", "111"),
    "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"),
    "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "111", "111", "101"),
    "Y": ("101", "101", "010", "010", "010"),
    ":": ("000", "010", "000", "010", "000"),
    "-": ("000", "000", "111", "000", "000"),
    " ": ("000",) * 5,
}


def ink(lab, path, text, unit, at, color):
    x, y, z = at
    points, faces = [], []
    start = x - (len(text) * 4 - 1) * unit / 2
    for index, char in enumerate(text):
        for r, row in enumerate(PIXELS[char]):
            for c, pixel in enumerate(row):
                if pixel == "1":
                    u, v = start + (index * 4 + c) * unit, y + (2.5 - r) * unit
                    base = len(points)
                    points.extend(
                        (
                            (u, v - unit, z),
                            (u + unit, v - unit, z),
                            (u + unit, v, z),
                            (u, v, z),
                        )
                    )
                    faces.append(tuple(range(base, base + 4)))
    return lab.mesh(path, points, faces, color)
