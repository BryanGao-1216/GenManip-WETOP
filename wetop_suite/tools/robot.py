"""Kinematic animation of the released Lift2 arm geometry, using its R5a URDF."""

from xml.etree import ElementTree

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

TCP = np.array([0.135, 0.0, 0.0])
FINGER_TRAVEL = 0.044  # R5a joint7 and joint8 limits, metres per finger.
ROOT = "/World/Lift2/lift2/lift2"


def row_matrix(position, orientation):
    result = np.eye(4)
    result[:3, :3] = orientation.as_matrix().T
    result[3, :3] = position
    return result


def matrix_op(stage, path):
    xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    xform.ClearXformOpOrder()
    return xform.AddTransformOp(opSuffix="wetopReference")


def load_urdf(path):
    root = ElementTree.parse(path).getroot()
    chain = []
    for i in range(1, 7):
        joint = root.find(f"joint[@name='joint{i}']")
        origin = joint.find("origin")
        limit = joint.find("limit")
        chain.append(
            (
                np.fromstring(origin.get("xyz"), sep=" "),
                Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")),
                np.fromstring(joint.find("axis").get("xyz"), sep=" "),
                float(limit.get("lower")),
                float(limit.get("upper")),
            )
        )
    return chain


def fk(chain, q):
    p = np.zeros(3)
    r = Rotation.identity()
    poses = []
    for angle, (offset, mount, axis, _, _) in zip(q, chain):
        p = p + r.apply(offset)
        r = r * mount * Rotation.from_rotvec(axis * angle)
        poses.append((p, r))
    return poses


def disable_physics(stage):
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).GetJointEnabledAttr().Set(False)


def animate(
    stage,
    urdf,
    frames,
    *,
    position_retry_threshold_m=0.022,
    initial_joints=None,
    analytic_jacobian=False,
):
    per_frame = initial_joints is not None
    stride = 1 if per_frame else 3
    finger_travel = FINGER_TRAVEL if per_frame else 0.034
    regularization = 0.0004 if per_frame else 0.006
    chain = load_urdf(urdf)
    bound = np.array([entry[-2:] for entry in chain]).T
    zero = tuple(row_matrix(*pose) for pose in fk(chain, np.zeros(6)))
    cache = UsdGeom.XformCache()
    locals_ = {}
    for arm, code in (("left", "fl"), ("right", "fr")):
        group = f"{ROOT}/{code}"
        paths = {
            name: f"{group}/{name}"
            for name in ("base_link", *(f"link{i}" for i in range(1, 9)))
        }
        group_world = np.asarray(
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath(group))
        ).copy()
        rest = {
            name: np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
            @ np.linalg.inv(group_world)
            for name, path in paths.items()
        }
        group_world[3, 2] += 0.46
        parent_world = np.asarray(
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ROOT))
        )
        locals_[arm] = (group, group_world, rest, paths, parent_world)

    errors = {}
    joint_samples = {}
    for arm, (group, group_world, rest, paths, parent_world) in locals_.items():
        base = rest["base_link"]
        inv_world = np.linalg.inv(base @ group_world)
        group_op = matrix_op(stage, group)
        group_op.Set(Gf.Matrix4d((group_world @ np.linalg.inv(parent_world)).tolist()))
        ops = []
        for i in range(1, 9):
            path = paths[f"link{i}"]
            if not per_frame:
                ops.append(matrix_op(stage, path))
            else:
                # USD interpolates translate + orient as a rigid transform between frames.
                xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
                xf.ClearXformOpOrder()
                ops.append(
                    (
                        xf.AddTranslateOp(opSuffix="reference"),
                        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "reference"),
                    )
                )
        corrections = [
            rest[f"link{i + 1}"] @ np.linalg.inv(base) @ np.linalg.inv(model)
            for i, model in enumerate(zero)
        ]
        fingers = [rest[f"link{i}"] @ np.linalg.inv(rest["link6"]) for i in (7, 8)]
        neutral = np.array([0.05, -0.03, 0.0, 0.01, 0.0, 0.0])
        q = np.array(initial_joints[arm]) if per_frame else neutral.copy()
        previous_goal = None
        arm_errors = []
        solutions = []
        sampled = set(range(0, len(frames), stride)) | {len(frames) - 1}
        for i in sorted(sampled):
            tcp, quat, jaw = frames[i]["arms"][arm]
            desired = np.append(tcp, 1.0) @ inv_world
            desired_rot = Rotation.from_matrix(
                inv_world[:3, :3].T
            ) * Rotation.from_quat(quat)
            goal = (tuple(desired[:3]), tuple(quat))
            if goal != previous_goal:
                old = q.copy()

                def residual(
                    q,
                    weight=0.12,
                    *,
                    target=desired[:3],
                    orient=desired_rot,
                    previous=old,
                ):
                    p, r = fk(chain, q)[-1]
                    return np.r_[
                        p + r.apply(TCP) - target,
                        (orient.inv() * r).as_rotvec() * weight,
                        (q - previous) * regularization,
                    ]

                def jacobian(angles):
                    poses = fk(chain, angles)
                    axes = np.array(
                        [r.apply(entry[2]) for (_, r), entry in zip(poses, chain)]
                    )
                    end, orient = poses[-1]
                    tcp = end + orient.apply(TCP)
                    linear = np.cross(axes, tcp - np.array([p for p, _ in poses])).T
                    phi = (desired_rot.inv() * orient).as_rotvec()
                    theta = np.linalg.norm(phi)
                    skew = np.cross(np.eye(3), phi)
                    coef = (
                        (1 - 0.5 * theta / np.tan(0.5 * theta)) / theta**2
                        if theta > 1e-5
                        else 1 / 12
                    )
                    angular = (
                        np.eye(3) - 0.5 * skew + coef * skew @ skew
                    ) @ desired_rot.inv().apply(axes).T
                    return np.vstack(
                        [linear, angular * 0.12, np.eye(6) * regularization]
                    )

                q = least_squares(
                    residual,
                    q,
                    bounds=bound,
                    jac=jacobian if analytic_jacobian else "2-point",
                    max_nfev=40 if per_frame else 22,
                ).x
                if analytic_jacobian and np.linalg.norm(residual(q)[:6]) > 0.004:

                    def pose_cost(angles):
                        return np.linalg.norm(
                            residual(angles)[:6]
                        ) + 0.0008 * np.linalg.norm(angles - old)

                    for guess in (neutral, np.clip(0.5 * (old + neutral), *bound)):
                        alternate = least_squares(
                            residual, guess, bounds=bound, jac=jacobian, max_nfev=45
                        ).x
                        if pose_cost(alternate) < pose_cost(q):
                            q = alternate
                        if np.linalg.norm(residual(q)[:6]) < 0.001:
                            break
                if (
                    not per_frame
                    and np.linalg.norm(residual(q)[:3]) > position_retry_threshold_m
                ):
                    candidates = [q]
                    for guess in (old, neutral):
                        candidates.append(
                            least_squares(
                                lambda x: residual(x, 0.036),
                                guess,
                                bounds=bound,
                                max_nfev=40,
                            ).x
                        )
                    q = min(
                        candidates,
                        key=lambda x: (
                            np.linalg.norm(residual(x)[:3])
                            + 0.005 * np.linalg.norm(x - old)
                        ),
                    )
                previous_goal = goal
            arm_errors.append(float(np.linalg.norm(residual(q)[:3])))
            solutions.append((i, q.tolist()))
            links = [
                corrections[j] @ row_matrix(*pose) @ base
                for j, pose in enumerate(fk(chain, q))
            ]
            for sign, finger in zip((1, -1), fingers):
                opened = finger.copy()
                opened[3, 1] += sign * finger_travel * jaw
                links.append(opened @ links[5])
            for op, matrix in zip(ops, links):
                if not per_frame:
                    op.Set(Gf.Matrix4d(matrix.tolist()), i)
                else:
                    trans, orient = op
                    x, y, z, w = Rotation.from_matrix(matrix[:3, :3].T).as_quat()
                    trans.Set(Gf.Vec3d(*matrix[3, :3]), i)
                    orient.Set(Gf.Quatd(w, x, y, z), i)
        errors[arm] = {
            "p95_tcp_error_m": round(float(np.percentile(arm_errors, 95)), 4),
            "max_tcp_error_m": round(max(arm_errors), 4),
            "max_joint_sample_delta_rad": round(
                float(
                    np.max(
                        np.abs(np.diff([position for _, position in solutions], axis=0))
                    )
                ),
                4,
            ),
        }
        joint_samples[arm] = solutions
    return errors, joint_samples
