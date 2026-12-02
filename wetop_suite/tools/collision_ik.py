"""Track the wrist reference with bounded, mesh-tested R5a joint increments."""

import itertools

import fcl
import numpy as np
from contacts import assembly_parts, relevant
from pxr import Gf, UsdGeom
from robot import FINGER_TRAVEL, ROOT, TCP, fk, load_urdf, row_matrix
from scipy.spatial.transform import Rotation, Slerp


class Arm:
    def __init__(self, stage, chain, side, q, jaw):
        self.chain = chain
        self.previous = np.asarray(q)
        self.bounds = np.asarray([j[-2:] for j in chain]).T
        code = {"left": "fl", "right": "fr"}[side]
        root = f"{ROOT}/{code}"
        cache = UsdGeom.XformCache(0.0)

        def world(path):
            return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))

        self.base = world(root + "/base_link")
        self.inverse_base = np.linalg.inv(self.base)
        self.parent_inverse = np.linalg.inv(world(root))
        self.prims = [stage.GetPrimAtPath(root + f"/link{i}") for i in range(1, 9)]
        self.ops = [UsdGeom.Xformable(p).GetOrderedXformOps() for p in self.prims]
        initial = np.array([world(str(p.GetPath())) for p in self.prims])
        self.mounts = (
            initial[:6]
            @ self.inverse_base
            @ np.linalg.inv(np.array([row_matrix(*pose) for pose in fk(chain, q)]))
        )
        self.fingers = initial[6:] @ np.linalg.inv(initial[5])
        self.fingers[:, 3, 1] -= np.array([1, -1]) * FINGER_TRAVEL * jaw
        self.code = code

    def geometry(self, q, jaw):
        poses = fk(self.chain, q)
        tcp, rot = poses[-1]
        wrist = tcp + rot.apply(TCP)
        links = (
            self.mounts @ np.array([row_matrix(*pose) for pose in poses]) @ self.base
        )
        fingers = self.fingers.copy()
        fingers[:, 3, 1] += np.array([1, -1]) * jaw * FINGER_TRAVEL
        return np.concatenate([links, fingers @ links[-1]]), wrist, rot, poses

    def write(self, world, time):
        local = world @ self.parent_inverse
        quats = Rotation.from_matrix(local[:, :3, :3].transpose(0, 2, 1)).as_quat()
        for (translate, orient), matrix, (x, y, z, w) in zip(self.ops, local, quats):
            translate.Set(Gf.Vec3d(*matrix[3, :3]), time)
            orient.Set(Gf.Quatd(w, x, y, z), time)


class Obstacles:
    def __init__(self, stage, metadata):
        visible = assembly_parts(stage, metadata, False)
        physical = assembly_parts(stage, metadata, True)
        self.entries = visible + [
            v
            for v in physical
            if v[1] not in ("robot", "bench", "dressing")
            or v[0].name in ("Table", "Furniture")
        ]
        self.parts = [p for p, _, _ in self.entries]
        self.moving = [p for p, _, moving in self.entries if moving and not p.arm]
        self.request = fcl.CollisionRequest()
        self.arms = {}
        self.pairs = {}
        for code in ("fl", "fr"):
            self.arms[code] = [p for p in self.parts if p.arm == code and p.link]
            pairs = [
                (i, j)
                for i, j in itertools.combinations(range(len(self.parts)), 2)
                if (self.parts[i].arm == code or self.parts[j].arm == code)
                and relevant(self.entries[i], self.entries[j])
            ]
            self.pairs[code] = np.array(pairs, dtype=int).T
        self.indices = {id(p): i for i, p in enumerate(self.parts)}
        self.low = np.array([p.low for p in self.parts])
        self.high = np.array([p.high for p in self.parts])

    def at(self, time):
        cache = UsdGeom.XformCache(time)
        for p in self.moving:
            p.update(cache)
            i = self.indices[id(p)]
            self.low[i], self.high[i] = p.low, p.high

    def clear(self, arm, matrices):
        for part, matrix in zip(self.arms[arm], matrices):
            delta = part.inverse_initial @ matrix
            axes = delta[:3, :3]
            translation = part.origin @ axes + delta[3, :3]
            part.object.setTransform(fcl.Transform(axes.T.copy(), translation))
            center = part.center @ axes + translation
            extent = part.extent @ np.abs(axes)
            i = self.indices[id(part)]
            self.low[i], self.high[i] = center - extent, center + extent
        ai, bi = self.pairs[arm]
        mask = np.all(
            np.minimum(self.high[ai], self.high[bi])
            > np.maximum(self.low[ai], self.low[bi]) + 1e-8,
            axis=1,
        )
        return not any(
            fcl.collide(
                self.parts[a].object,
                self.parts[b].object,
                self.request,
                fcl.CollisionResult(),
            )
            for a, b in zip(ai[mask], bi[mask])
        )


def track(arm, field, nominal, target, orient, jaw, rng):
    previous = arm.previous
    qlo, qhi = arm.bounds
    limit = 0.16

    def bounded(q):
        return np.clip(
            q, np.maximum(previous - limit, qlo), np.minimum(previous + limit, qhi)
        )

    def candidate(q):
        matrices, p, r, _ = arm.geometry(q, jaw)
        distance = np.linalg.norm(target - p)
        angle = (orient * r.inv()).magnitude()
        return (
            distance + 0.06 * angle + 0.002 * np.linalg.norm(q - previous),
            q,
            matrices,
            distance,
        )

    # Preserve the nominal IK whenever it is reachable in this increment.
    primary = candidate(bounded(nominal))
    if np.max(np.abs(previous - nominal)) <= limit and field.clear(
        arm.code, primary[2]
    ):
        return primary

    _, p, r, poses = arm.geometry(previous, jaw)
    axes = np.array([rot.apply(j[2]) for (_, rot), j in zip(poses, arm.chain)])
    jac = np.vstack(
        [np.cross(axes, p - np.array([v for v, _ in poses])).T, 0.06 * axes.T]
    )
    inverse = jac.T @ np.linalg.inv(jac @ jac.T + 0.00005 * np.eye(6))
    error = np.r_[target - p, 0.06 * (orient * r.inv()).as_rotvec()]
    step = inverse @ error
    proposals = [primary, candidate(previous), candidate(bounded(previous + step))]
    for scale in (0.5, 0.2):
        proposals.append(candidate(bounded(previous + scale * step)))
        proposals.append(candidate(bounded(previous + scale * (nominal - previous))))
    best = None
    for entry in sorted(proposals, key=lambda x: x[0]):
        if field.clear(arm.code, entry[2]):
            best = entry
            break
    if best is None or best[0] > 0.001:
        # Search around the target and the last safe state when an elbow, pad or
        # moving fixture blocks the direct differential IK step.
        dirs = np.vstack((np.eye(6), -np.eye(6), rng.normal(size=(16, 6))))
        for radius in (0.012, 0.045, 0.12):
            center = best[1] if best is not None else previous
            trials = [candidate(bounded(center + radius * v)) for v in dirs]
            for entry in sorted(trials, key=lambda x: x[0]):
                if best is not None and entry[0] >= best[0]:
                    break
                if field.clear(arm.code, entry[2]):
                    best = entry
                    break
            if best is not None and best[0] <= 0.001:
                break
    if best is None:
        for radius in (0.07, 0.14, 0.22):
            trials = [
                candidate(np.clip(previous + rng.uniform(-radius, radius, 6), qlo, qhi))
                for _ in range(160)
            ]
            for entry in sorted(trials, key=lambda x: x[0]):
                if field.clear(arm.code, entry[2]):
                    best = entry
                    break
            if best is not None:
                break
    if best is None:
        raise ValueError(f"No collision-free joint increment for {arm.code}")
    field.clear(arm.code, best[2])
    return best


def refine(stage, urdf, assets, frames, joints, subdivisions=4):
    field = Obstacles(stage, {"assets": {k: v.kind for k, v in assets.items()}})
    arms, paths, errors, samples = {}, {}, {}, {}
    times = np.arange(len(frames))
    for side, goals in joints.items():
        arms[side] = Arm(
            stage, load_urdf(urdf), side, goals[0][1], frames[0]["arms"][side][2]
        )
        states = [f["arms"][side] for f in frames]
        xyz = np.array([v[0] for v in states])
        paths[side] = (
            np.array([q for _, q in goals]),
            xyz,
            Slerp(times, Rotation.from_quat([v[1] for v in states])),
            np.array([v[2] for v in states]),
        )
        errors[side], samples[side] = [], []
    rng = np.random.default_rng(0)
    for tick in range(subdivisions * (len(frames) - 1) + 1):
        t = tick / subdivisions
        field.at(t)
        i = int(t)
        j, f = min(i + 1, len(frames) - 1), t - i
        for side, arm in arms.items():
            qs, xyz, rotations, jaws = paths[side]
            nominal = (1 - f) * qs[i] + f * qs[j]
            target = np.r_[(1 - f) * xyz[i] + f * xyz[j], 1] @ arm.inverse_base
            orient = Rotation.from_matrix(arm.inverse_base[:3, :3].T) * rotations(t)
            try:
                _, q, matrices, error = track(
                    arm,
                    field,
                    nominal,
                    target[:3],
                    orient,
                    (1 - f) * jaws[i] + f * jaws[j],
                    rng,
                )
            except ValueError as exc:
                raise ValueError(f"{exc} at frame {t} ({frames[i]['phase']})") from exc
            arm.write(matrices, t)
            arm.previous = q
            samples[side].append((t, q.tolist()))
            errors[side].append(error)
    metrics = {
        side: {
            "max_tcp_error_m": round(max(values), 5),
            "p95_tcp_error_m": round(float(np.percentile(values, 95)), 5),
            "max_joint_sample_delta_rad": round(
                float(np.abs(np.diff([q for _, q in samples[side]], axis=0)).max()), 5
            ),
        }
        for side, values in errors.items()
    }
    return metrics, samples
