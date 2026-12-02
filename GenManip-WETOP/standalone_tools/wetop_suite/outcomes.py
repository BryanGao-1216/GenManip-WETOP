"""Score measured rigid poses and, for wet episodes, source-labelled PhysX particles."""

import math

import numpy as np
from lab_assets import HEIGHT, ROD_LENGTH
from scipy.spatial.transform import Rotation
from task14_labware import POWDER_SURFACE_Z, SPOON_BOWL_CENTER

UP = np.array([0.0, 0.0, 1.0])


def task_outcomes(
    metadata,
    actions,
    states,
    observations,
    *,
    particle_state=None,
    legacy_pose_liquid=False,
):
    kinds = metadata["assets"]
    metrics = {}
    n = len(observations)
    # Material rates use reference seconds. The probe stretches wall-clock physics
    # time to keep joint drives within their speed limits.
    dt = 1 / metadata["fps"]
    positions, rotations, tilt = {}, {}, {}
    for name in kinds:
        rows = [o["object_poses"][name] for o in observations]
        positions[name] = np.array([o["p_m"] for o in rows])
        rotations[name] = Rotation.from_quat(
            np.roll([o["q_wxyz"] for o in rows], -1, axis=1)
        )
        tilt[name] = np.rad2deg(
            np.arccos(np.clip(rotations[name].apply(UP)[:, 2], -1, 1))
        )

    def point(name, local):
        return positions[name] + rotations[name].apply(local)

    def local(name, points):
        return rotations[name].inv().apply(points - positions[name])

    def ref_offset(child, parent):
        poses = states[-1]["poses"]
        return (
            Rotation.from_quat(poses[parent][1])
            .inv()
            .apply(np.subtract(poses[child][0], poses[parent][0]))
        )

    def rim(name):
        return point(name, UP * HEIGHT[kinds[name]])

    def joint(key):
        return np.array([o["instrument_joints"][key] for o in observations])

    def in_mouth(tool, name, low, high, radius):
        coords = local(name, tool)
        return (
            (np.linalg.norm(coords[:, :2], axis=1) <= radius)
            & (coords[:, 2] >= low)
            & (coords[:, 2] <= high)
        )

    def stable(mask):
        return bool(np.all(mask[-min(n, max(1, round(metadata["fps"] * 0.3))) :]))

    volumes = dict(states[0]["ml"])
    if particle_state is None:
        particle_state = observations[-1].get("liquid")
    if (
        particle_state is None
        and not legacy_pose_liquid
        and any(a[0] in ("pour", "titrate") for a in actions)
    ):
        raise ValueError(
            "Liquid scoring requires PhysX particle observations. Re-simulate an archived trajectory with liquid_replay.py."
        )
    if particle_state is not None:
        volumes.update(particle_state["ml"])
    fractions = {}
    solids = {}
    tared = np.zeros(n, dtype=bool)
    if any(action[0] == "tare" for action in actions):
        load = "boat" if "powder" in kinds or "beaker" in kinds else "bottle"
        # The pan is fixed in the balance frame. Use its reference seating position.
        pan_state = next(state for state in states if state["phase"] == "tare/balance")
        pan_local = (
            Rotation.from_quat(pan_state["poses"]["balance"][1])
            .inv()
            .apply(
                np.subtract(
                    pan_state["poses"][load][0], pan_state["poses"]["balance"][0]
                )
            )
        )
        loaded = (
            np.linalg.norm(local("balance", positions[load]) - pan_local, axis=1)
            <= 0.015
        )
        tared = np.maximum.accumulate(loaded & (joint("balance/Tare") >= 0.00065))
        metrics["tare/balance"] = float(tared.any())
        metrics["grams/balance"] = 0.0

    for op, *args in actions:
        name = args[0]
        if op == "pour":
            dest, desired, _, via = args[1:]
            if particle_state is not None:
                counts = particle_state["particles_by_source"][name]
                total = sum(counts.values())
                fractions[name, dest] = counts[dest] / total
                metrics[f"fraction/{name}/{dest}"] = fractions[name, dest]
                metrics[f"retained/{name}/{dest}"] = (
                    counts[name] + counts[dest]
                ) / total
                continue
            receiver = via or dest
            aligned = in_mouth(
                rim(name),
                receiver,
                HEIGHT[kinds[receiver]] - 0.002,
                HEIGHT[kinds[receiver]] + 0.135,
                0.025 if not via else 0.045,
            )
            if via:
                aligned &= in_mouth(
                    positions[via], dest, 0.05, HEIGHT[kinds[dest]], 0.017
                )
            flowing = aligned & (tilt[name] >= 72)
            # Calibrate the constant local flow rate to the recipe's 1.45 s pour.
            # Spilled volume counts against retention and cannot reach the receiver.
            rate = states[0]["ml"][name] * desired / 1.45
            sent = np.minimum(np.cumsum((tilt[name] >= 72) * rate * dt), volumes[name])
            increments = np.diff(sent, prepend=0.0)
            received = float(increments[flowing].sum())
            initial = volumes[name]
            volumes[name] -= float(sent[-1])
            volumes[dest] += received
            fractions[name, dest] = received / initial
            metrics[f"fraction/{name}/{dest}"] = fractions[name, dest]
            metrics[f"retained/{name}/{dest}"] = 1 - (sent[-1] - received) / initial
        elif op in ("press", "actuate"):
            key = f"{name}/{args[1]}"
            values = joint(key)
            metrics[f"opened/{key}"] = float(np.max(np.abs(values)))
            metrics[f"joint/{key}"] = float(values[-1])
            metrics[f"joint_abs/{key}"] = abs(float(values[-1]))
        elif op == "reaction":
            bath, _, _, duration = args[1:]
            submerged = in_mouth(positions[name], bath, 0.064, 0.113, 0.049)
            metrics[f"progress/{name}"] = min(1.0, dt * submerged.sum() / duration)
        elif op == "titrate":
            dest, amount, _ = args[1:]
            if particle_state is not None:
                counts = particle_state["particles_by_source"][name]
                delivered = states[0]["ml"][name] * counts[dest] / sum(counts.values())
                metrics[f"progress/{dest}"] = max(
                    0.0, 1.0 - abs(delivered - amount) / amount
                )
                metrics[f"delivered_ml/{dest}"] = delivered
                continue
            nozzle = point(name, (0, 0, 0.216))
            aligned = in_mouth(
                nozzle,
                dest,
                HEIGHT[kinds[dest]] - 0.008,
                HEIGHT[kinds[dest]] + 0.080,
                0.018,
            )
            delivered = min(
                volumes[name],
                amount / 2.2 * dt * np.sum(aligned & (joint(f"{name}/Valve") > 30)),
            )
            volumes[dest] += delivered
            volumes[name] -= delivered
            metrics[f"progress/{dest}"] = min(1.0, delivered / amount)
        elif op == "solids":
            dest, count = args[1:3]
            offered = in_mouth(
                positions[name],
                dest,
                HEIGHT[kinds[dest]],
                HEIGHT[kinds[dest]] + 0.10,
                0.045,
            )
            solids[dest] = min(
                count, int(dt * np.sum(offered & (tilt[name] >= 45)) / 0.12)
            )
            metrics[f"solids/{dest}"] = solids[dest]
            if dest == "bottle" and tared[-1] and stable(loaded):
                metrics["grams/balance"] = solids[dest] * 0.05
        elif op == "dose":
            source, dest, _, target = args[1:5]
            bowl = point(name, SPOON_BOWL_CENTER)
            scoop = in_mouth(
                bowl, source, POWDER_SURFACE_Z - 0.018, POWDER_SURFACE_Z + 0.006, 0.021
            )
            over = in_mouth(bowl, dest, 0.031, 0.095, 0.026)
            sideways = abs(rotations[name].apply([0, 1, 0])[:, 2]) > 0.45
            carried = False
            portions = 0
            for take, tip, on_pan in zip(scoop, over & sideways, loaded & tared):
                if take:
                    carried = True
                elif carried and tip and on_pan:
                    portions += 1
                    carried = False
            if tared[-1] and stable(loaded):
                metrics["grams/balance"] = portions * target / 3
        elif op in ("dip", "mix"):
            dest = args[1]
            tip = point(name, (-ROD_LENGTH / 2, 0, 0.003615))
            inside = in_mouth(
                tip,
                dest,
                0.002,
                HEIGHT[kinds[dest]] - 0.005,
                0.022 if op == "dip" else 0.039,
            )
            if op == "mix":
                trail = np.linalg.norm(np.diff(local(dest, tip)[:, :2], axis=0), axis=1)
                metrics[f"mixed/{dest}"] = float(
                    trail[inside[:-1] & inside[1:]].sum() >= 0.075
                )
            else:
                second = in_mouth(
                    tip, args[2], 0.005, HEIGHT[kinds[args[2]]] - 0.005, 0.017
                )
                metrics[f"dipped/{name}/{dest}"] = float(
                    np.any(np.maximum.accumulate(inside) & second)
                )
        elif op == "shake":
            raised = positions[name][:, 2] > positions[name][:, 2].min() + 0.035
            motion = np.diff(positions[name][:, 0])
            metrics[f"shaken/{name}"] = float(
                abs(motion[raised[:-1] & raised[1:]]).sum() > 0.18
            )
        elif op == "appearance":
            if args[1] == "dissolved":
                ok = solids.get(name, 0) >= 5 and metrics.get(f"mixed/{name}", 0)
            else:
                ok = metrics.get("dipped/rod/indicator", 0) and all(
                    v > 0.85 for v in fractions.values()
                )
                if args[1] == "blue":
                    ok = ok and metrics.get(f"shaken/{name}", 0)
            metrics[f"seen/{name}/{args[1]}"] = float(bool(ok))

    checks = {}
    for action in actions:
        if action[0] == "titrate" and particle_state is not None:
            _, _, dest, target, _ = action
            endpoint = next(
                spec
                for spec in metadata["checks"]
                if spec["metric"] == f"progress/{dest}"
            )
            tolerance = (1 - endpoint["range"][0]) * target
            volume = metrics[f"delivered_ml/{dest}"]
            checks[f"delivered_ml/{dest}"] = {
                "value": volume,
                "range": [target - tolerance, target + tolerance],
                "passed": abs(volume - target) <= tolerance + 1e-7,
            }
    for action in actions:
        if action[0] == "press":
            instrument = f"{action[1]}/{action[2]}"
            travel = float(joint(instrument).max())
            checks[f"button_travel/{instrument}"] = {
                "value": travel,
                "range": [0.0015, 0.009],
                "passed": 0.0015 <= travel <= 0.009,
            }
    for spec in metadata["checks"]:
        key = spec["metric"]
        # Older suites stored a signed value for a door whose opening angles
        # are negative. The published closure tolerance is five degrees.
        if key == "joint/oven/Door" and spec["range"] == [0, 5]:
            key = "joint_abs/oven/Door"
        category, *names = key.split("/")
        obj = names[0] if names else None
        if category == "at":
            support = names[1]
            errors = np.linalg.norm(
                local(support, positions[obj]) - ref_offset(obj, support), axis=1
            )
            value = float(stable(errors <= 0.015))
        elif category in ("upright", "tilted"):
            value = float(tilt[obj][-1] if category == "upright" else tilt[obj].max())
        elif category == "separation":
            value = np.linalg.norm(positions[obj][-1] - positions[names[1]][-1])
        elif category == "ml":
            value = volumes[obj]
        elif category == "lid_error_from_vertical":
            value = abs(90 - metrics["opened/centrifuge/Lid"])
        elif category == "rotor_separation":
            v = [
                local("centrifuge", positions[k])[-1, :2]
                for k in ("sample", "balance_tube")
            ]
            norms = np.linalg.norm(v[0]) * np.linalg.norm(v[1])
            value = (
                math.degrees(math.acos(np.clip(np.dot(*v) / norms, -1, 1)))
                if norms > 1e-8
                else 0
            )
        else:
            value = metrics[key]
        low, high = spec["range"]
        checks[key] = {
            "value": float(value),
            "range": [low, high],
            "passed": bool(low - 1e-7 <= value <= high + 1e-7),
        }
    return checks
