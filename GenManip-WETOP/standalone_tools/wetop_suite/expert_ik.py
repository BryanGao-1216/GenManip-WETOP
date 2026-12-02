"""Bounded Lift2 whole-body IK with a continuous posture and a parked idle arm."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robot import TCP, fk, load_urdf


def joint_plan(
    path,
    bases,
    goal_p,
    goal_q,
    home,
    reference,
    engaged,
    base_path,
    forward_limit,
    cabinet,
):
    chain = load_urdf(path)
    offsets = np.array([joint[0] for joint in chain])
    mounts = [joint[1].as_matrix() for joint in chain]
    axes = np.array([joint[2] for joint in chain])
    cross = np.array([np.cross(np.eye(3), v) for v in axes])
    square = cross @ cross
    bounds = np.array([j[-2:] for j in chain])
    bound = np.vstack(([-0.52, 0.52], [-0.16, forward_limit], bounds, bounds)).T
    pos, basis = zip(*bases)
    eye = np.eye(3)
    park_pos = []
    park_rot = []
    for a in range(2):
        end, rot = fk(chain, [0.8 if a == 0 else -0.8, 0.4, 0.5, 1.1, 0.0, 0.0])[-1]
        park_pos.append(pos[a] + basis[a] @ (end + rot.apply(TCP)))
        park_rot.append(Rotation.from_matrix(basis[a]) * rot)
    n = len(goal_p)
    result = np.empty((n, 14))
    old = np.r_[0, 0, reference[0]]
    prior = old.copy()
    smooth = np.array([0.016, 0.022] + [0.002] * 12)
    posture = np.array([0.022, 0.040] + [0.0008] * 12)
    door_axes = Rotation.from_euler("z", -55, degrees=True).as_matrix()
    for i, (targets, quats) in enumerate(zip(goal_p, goal_q)):
        if (
            i
            and np.array_equal(targets, goal_p[i - 1])
            and np.array_equal(quats, goal_q[i - 1])
        ):
            result[i] = old
            continue
        goal_r = Rotation.from_quat(quats)
        activity = np.clip(np.linalg.norm(targets - home, axis=1) / 0.10, 0, 1)
        # Park the second hand behind and above tabletop objects during base travel.
        activity = np.maximum(activity, engaged[i])
        weights = (1 - activity) * activity[::-1]
        target = targets + (np.array(park_pos) - home) * weights[:, None]
        goal_r = Rotation.concatenate(
            [
                Rotation.from_rotvec(
                    (park_rot[a] * goal_r[a].inv()).as_rotvec() * weights[a]
                )
                * goal_r[a]
                for a in range(2)
            ]
        )
        prior[2:] = reference[i]
        inserting = cabinet is not None and cabinet[1][i]
        if inserting:
            cabinet_pos = cabinet[0]
            hinge = cabinet_pos + np.array([-0.164, -0.178, 0.030])
            door_center = hinge + door_axes @ np.array([0.164, -0.007, 0.126])
            # Stage the right shoulder beyond the edge of the open door.
            fraction = np.clip((targets[1, 0] - 0.09) / 0.22, 0, 1)
            prior[0] = 0.31 * fraction
        else:
            prior[0] = 0.0
        current_posture = posture.copy()
        if inserting:
            current_posture[0] = 0.13
        seed = old
        last = None

        def evaluate(x):
            nonlocal last
            if last is not None and np.array_equal(last[0], x):
                return last[1:]
            err = np.empty(12)
            jac = np.zeros((12, 14))
            base = np.r_[x[:2], 0]
            avoid = []
            avoid_jac = []
            for a in range(2):
                idx = 2 + 6 * a
                q = x[idx : idx + 6]
                turns = (
                    eye
                    + np.sin(q)[:, None, None] * cross
                    + (1 - np.cos(q))[:, None, None] * square
                )
                turns = mounts @ turns
                p, r = pos[a].copy(), basis[a]
                centers = np.empty((6, 3))
                dirs = np.empty((6, 3))
                for j in range(6):
                    p = p + r @ offsets[j]
                    r = r @ turns[j]
                    centers[j], dirs[j] = p, r @ axes[j]
                tip = p + r @ TCP
                u = slice(6 * a, 6 * a + 3)
                v = slice(6 * a + 3, 6 * a + 6)
                err[u] = tip + activity[a] * base - target[a]
                rotation_error = (Rotation.from_matrix(r) * goal_r[a].inv()).as_rotvec()
                err[v] = 0.12 * rotation_error
                jac[u, :2] = eye[:, :2] * activity[a]
                jac[u, idx : idx + 6] = np.cross(dirs, tip - centers).T
                angle = np.linalg.norm(rotation_error)
                skew = np.cross(np.eye(3), rotation_error)
                coef = (
                    (1 - angle * 0.5 / np.tan(angle * 0.5)) / angle**2
                    if angle > 1.0e-5
                    else 1.0 / 12.0
                )
                jac[v, idx : idx + 6] = (
                    0.12 * (eye - 0.5 * skew + coef * skew @ skew) @ dirs.T
                )
                if inserting and a == 1:
                    # Approximate the upper arm, forearm and palm as swept capsules.
                    for link, part, radius in (
                        (0, 0.7, 0.050),
                        (1, 0.35, 0.055),
                        (1, 0.85, 0.050),
                        (2, 0.25, 0.048),
                        (2, 0.75, 0.046),
                        (3, 0.2, 0.045),
                        (3, 0.7, 0.042),
                        (4, 0.5, 0.041),
                        (5, 0.2, 0.036),
                        (5, 0.8, 0.031),
                    ):
                        end = centers[link + 1] if link < 5 else tip
                        sample = (1 - part) * centers[link] + part * end + base
                        local = door_axes.T @ (sample - door_center)
                        margins = (
                            np.array([0.164, 0.007, 0.116]) + radius - np.abs(local)
                        )
                        m = int(np.argmin(margins))
                        d = max(0.0, margins[m])
                        positive_side = (
                            abs(local[0]) < 0.195
                            and abs(local[2]) < 0.144
                            and targets[1, 0] > cabinet_pos[0] - 0.117
                            and targets[1, 1] > cabinet_pos[1] - 0.37
                        )
                        if positive_side:
                            m = 1
                            d = max(0.0, radius + 0.028 - local[m])
                        row = np.zeros(14)
                        if d > 0:
                            normal = -door_axes[:, m] * (
                                1.0 if positive_side or local[m] >= 0 else -1.0
                            )
                            row[:2] = normal[:2]
                            row[idx : idx + link + 1] = (
                                np.cross(
                                    dirs[: link + 1],
                                    sample - base - centers[: link + 1],
                                )
                                @ normal
                            )
                        avoid.append(2.4 * d)
                        avoid_jac.append(2.4 * row)
            residual = np.r_[
                err, (x - old) * smooth, (x - prior) * current_posture, avoid
            ]
            derivative = np.vstack(
                (
                    jac,
                    np.diag(smooth),
                    np.diag(current_posture),
                    np.array(avoid_jac).reshape(-1, 14),
                )
            )
            last = (x.copy(), residual, derivative)
            return residual, derivative

        local_bound = bound
        if base_path is not None and np.isfinite(base_path[i]).all():
            local_bound = bound.copy()
            local_bound[:, :2] = base_path[i] + np.array([[-1.0e-5], [1.0e-5]])

        def solve(x):
            return least_squares(
                lambda z: evaluate(z)[0],
                np.clip(x, *local_bound),
                bounds=local_bound,
                jac=lambda z: evaluate(z)[1],
                max_nfev=28,
                gtol=3e-6,
                ftol=1e-5,
            )

        solution = solve(seed)
        if np.linalg.norm(solution.fun[:12]) > 0.018:
            for seed in (np.r_[old[:2], reference[i]], np.zeros(14)):
                alternative = solve(seed)
                if alternative.cost < 0.72 * solution.cost:
                    solution = alternative
                if np.linalg.norm(solution.fun[:12]) < 0.007:
                    break
        old = solution.x
        result[i] = old
    return result
