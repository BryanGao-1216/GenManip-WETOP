#!/usr/bin/env python3
"""Execute Lift2 policies in Isaac/PhysX and score measured rigid-body motion."""

import argparse
import copy
import json
import traceback
from contextlib import ExitStack
from pathlib import Path

from capture import attach_rgb_cameras, preload_aws_sdk, read_rgb

ARM_JOINTS = [*range(6), *range(8, 14)]
GRIPPER_JOINTS = [6, 7, 14, 15]


def check_task_07(observed, reference, reference_timing=True):
    """Check the physical outcomes of the reconstructed centrifuge-loading task."""
    import numpy as np

    def origin(frame, name):
        return np.asarray(frame["object_poses"][name]["p_m"], dtype=float)

    def vertical(quaternion):
        w, x, y, z = np.asarray(quaternion) / np.linalg.norm(quaternion)
        return np.array(
            [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
        )

    def tilt(pose, axis):
        return float(
            np.degrees(np.arccos(np.clip(vertical(pose["q_wxyz"]) @ axis, -1, 1)))
        )

    def lid_angle(frame):
        axis = vertical(frame["object_poses"]["centrifuge"]["q_wxyz"])
        return tilt(frame["instrument_poses"]["lid"], axis)

    checks = {}

    def check(key, value, low, high):
        value = float(value)
        checks[key] = {
            "value": value,
            "range": [low, high],
            "passed": low <= value <= high,
        }

    final_time = observed[-1]["timestamp"]
    sample_period = (
        observed[1]["timestamp"] - observed[0]["timestamp"]
        if len(observed) >= 2
        else 0.0
    )
    window = max(0.9, 2.1 * sample_period)
    settled = [
        frame
        for frame in observed
        if (not reference_timing or frame["phase"] == "settle")
        and final_time - frame["timestamp"] <= window
    ]
    check(
        "verification_window_s",
        final_time - settled[0]["timestamp"] if len(settled) >= 3 else 0.0,
        0.4,
        window,
    )
    tail = settled or [observed[-1]]
    final = tail[-1]
    axis = vertical(final["object_poses"]["centrifuge"]["q_wxyz"])
    target = reference[-1]["poses"]
    positions = np.asarray([frame["joint_position"] for frame in observed])
    commands = np.asarray([frame["joint_target"] for frame in observed])
    check(
        "arm_motion_rad",
        float(np.ptp(positions[:, ARM_JOINTS], axis=0).max()),
        0.08,
        6.3,
    )
    check(
        "arm_tracking_p95_rad",
        float(
            np.percentile(
                np.abs(positions[:, ARM_JOINTS] - commands[:, ARM_JOINTS]).max(axis=1),
                95,
            )
        ),
        0.0,
        0.15,
    )
    check(
        "final_grippers_open_m", float(positions[-1, GRIPPER_JOINTS].min()), 0.035, 0.05
    )

    press = [
        frame
        for frame in observed
        if not reference_timing or frame["phase"] == "press/centrifuge"
    ]
    button_initial = observed[0]["instrument_poses"]["button"]["p_m"][1]
    travel = max(
        (
            frame["instrument_poses"]["button"]["p_m"][1] - button_initial
            for frame in press
        ),
        default=0.0,
    )
    check("button_travel_m", travel, 0.0015, 0.009)

    for name in ("sample", "balance_tube"):
        move = [
            frame
            for frame in observed
            if not reference_timing or frame["phase"] == f"move/{name}"
        ]
        initial_z = (origin(observed[0], name) - origin(observed[0], "rack"))[2]
        lift = max(
            (
                (origin(frame, name) - origin(frame, "rack"))[2] - initial_z
                for frame in move
            ),
            default=0.0,
        )
        check(f"{name}_lift_m", lift, 0.045, 0.4)
        angle_range = [
            lid_angle(frame)
            for frame in move
            if reference_timing
            or (
                np.linalg.norm((origin(frame, name) - origin(frame, "centrifuge"))[:2])
                < 0.20
                and origin(frame, name)[2] > origin(observed[0], name)[2] + 0.045
            )
        ]
        check(f"lid_open_during_{name}_deg", min(angle_range, default=0.0), 60.0, 110.0)

        slot = np.asarray(target[name][0]) - np.asarray(target["centrifuge"][0])
        relative = [origin(frame, name) - origin(frame, "centrifuge") for frame in tail]
        slot_error = max(float(np.linalg.norm(pos - slot)) for pos in relative)
        check(f"{name}_slot_error_m", slot_error, 0.0, 0.012)
        check(
            f"{name}_settled_motion_m",
            max(float(np.linalg.norm(pos - relative[-1])) for pos in relative),
            0.0,
            0.004,
        )
        check(f"{name}_tilt_deg", tilt(final["object_poses"][name], axis), 15.0, 35.0)

    center = origin(final, "centrifuge")
    a, b = [(origin(final, name) - center)[:2] for name in ("sample", "balance_tube")]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    separation = (
        float(np.degrees(np.arccos(np.clip(a @ b / norm, -1, 1))))
        if norm > 1e-8
        else 0.0
    )
    check("slot_separation_deg", separation, 172.5, 180.0)
    return checks


def simulate(
    app,
    folder,
    output,
    policy=None,
    reset_only=False,
    reference_drives=False,
    *,
    agent=None,
):
    with ExitStack() as physics_resources:
        return _simulate(
            app,
            folder,
            output,
            policy,
            reset_only,
            reference_drives,
            physics_resources,
            agent,
        )


def _simulate(
    app, folder, output, policy, reset_only, reference_drives, physics_resources, agent
):
    import numpy as np
    import omni.usd
    from omni.isaac.core import World
    from omni.isaac.core.prims import XFormPrim
    from omni.isaac.core.robots import Robot
    from omni.physx import get_physx_simulation_interface
    from outcomes import task_outcomes
    from pxr import PhysicsSchemaTools, PhysxSchema, UsdPhysics
    from scene_physics import PHYSICS_HZ, configure_physics
    from scipy.spatial.transform import Rotation

    context = omni.usd.get_context()
    context.open_stage(str(folder / "scene.usdc"))
    if not context.get_stage().GetPrimAtPath("/World/Lift2"):
        raise RuntimeError("Scene does not include the expected Lift2 articulation")
    metadata = json.loads((folder / "task.json").read_text())
    smoke = agent is not None and agent.smoke
    report_path = output / ("smoke.json" if smoke else "probe.json")
    joints = json.loads((folder / "joint_reference.json").read_text())
    if set(joints) != {"left", "right"}:
        raise ValueError(
            "Build the suite with CPU IK enabled before using the physics probe"
        )
    fps = metadata["fps"]
    if PHYSICS_HZ % fps != 0:
        raise ValueError("Reference rate must divide physics rate")
    rates = []
    for samples in joints.values():
        times = np.asarray([entry[0] for entry in samples]) / fps
        position = np.asarray([entry[1] for entry in samples])
        rates.append(
            float(np.max(np.abs(np.diff(position, axis=0) / np.diff(times)[:, None])))
        )
    # Reference motion is time-compressed for viewing. Slow it for the drives.
    time_scale = max(1, int(np.ceil(max(rates) / 2.5)))
    stride = (PHYSICS_HZ // fps) * time_scale
    states = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    frame_count = len(states)
    if frame_count != metadata["frames"]:
        raise ValueError("Frame metadata does not match the reference")
    stage = context.get_stage()
    # Session-only overrides also give older scene bundles the same solver settings.
    stage.SetEditTarget(stage.GetSessionLayer())
    from instrument_physics import LidLatch, fit_instruments

    fit_instruments(stage)
    configure_physics(stage)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
    contacts = {
        "samples": 0,
        "max_depth_mm": 0.0,
        "worst_pair": [],
        "worst_tick": None,
        "threshold_mm": 1.0,
    }
    substep = 0
    substeps = 1
    tick = -1
    paths = {}
    finger_contacts = set()
    grips = None

    def path_for(identifier):
        if identifier not in paths:
            paths[identifier] = str(PhysicsSchemaTools.intToSdfPath(identifier))
        return paths[identifier]

    def on_contacts(headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            a, b = path_for(h.collider0), path_for(h.collider1)
            # Interfaces between parts of one articulated instrument are intentional.
            if (
                a.startswith("/World/Objects/")
                and b.startswith("/World/Objects/")
                and a.split("/")[3] == b.split("/")[3]
            ):
                continue
            for finger, other in ((a, b), (b, a)):
                if other.startswith("/World/Objects/") and finger.startswith(
                    "/World/Lift2/"
                ):
                    parts = finger.split("/")
                    if parts[-2] in ("link7", "link8"):
                        finger_contacts.add(
                            (
                                parts[-3],
                                parts[-2],
                                other.split("/")[3],
                                "/".join(other.split("/")[4:6]),
                            )
                        )
                        if grips is not None:
                            actor = path_for(h.actor1 if finger == a else h.actor0)
                            grips.contact(
                                tick,
                                parts[-3],
                                parts[-2],
                                actor,
                                (
                                    data[j]
                                    for j in range(
                                        h.contact_data_offset,
                                        h.contact_data_offset + h.num_contact_data,
                                    )
                                ),
                                1 if finger == a else -1,
                            )
            for j in range(
                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
            ):
                depth = -1000 * data[j].separation
                contacts["samples"] += 1
                if depth > contacts["max_depth_mm"]:
                    contacts.update(
                        max_depth_mm=depth,
                        worst_pair=[a, b],
                        worst_tick=tick,
                        worst_substep=substep,
                        worst_time_s=(tick + (substep + 1) / substeps) / PHYSICS_HZ,
                    )

    subscription = get_physx_simulation_interface().subscribe_contact_report_events(
        on_contacts
    )
    from liquid_physics import LiveLiquid, wet

    liquid = None
    if not reset_only and wet(states[0]):
        liquid = LiveLiquid(
            stage, metadata, states[0], physics_resources, surface=agent is not None
        )
    world = World(
        physics_dt=1 / PHYSICS_HZ,
        rendering_dt=1 / PHYSICS_HZ,
        physics_prim_path="/World/Physics",
    )
    robot = world.scene.add(Robot(prim_path="/World/Lift2", name="wetop_lift2"))
    world.reset()
    objects = {name: XFormPrim(f"/World/Objects/{name}") for name in metadata["assets"]}
    instruments = {}
    axes = {
        "Lid": "x",
        "Door": "z",
        "Knob": "y",
        "Valve": "x",
        "Tare": "y",
        "Button": "y",
    }
    for name in objects:
        for part in axes:
            path = f"/World/Objects/{name}/{part}"
            if stage.GetPrimAtPath(path):
                instruments[f"{name}/{part}"] = XFormPrim(path)
    rest_poses = {key: obj.get_world_pose() for key, obj in instruments.items()}
    latch = LidLatch(stage, instruments, rest_poses)
    targets = {}
    indices = {}
    for arm, code in (("left", "fl"), ("right", "fr")):
        source = joints[arm]
        ticks = [entry[0] * stride for entry in source]
        values = np.array([entry[1] for entry in source])
        destinations = np.arange(frame_count * stride)
        joint_commands = [
            np.interp(destinations, ticks, values[:, j]) for j in range(6)
        ]
        jaw = np.interp(
            destinations,
            np.arange(frame_count) * stride,
            [s["arms"][arm][2] for s in states],
        )
        targets[arm] = np.column_stack([*joint_commands, 0.044 * jaw, 0.044 * jaw])
        indices[arm] = [robot.dof_names.index(f"{code}_joint{i}") for i in range(1, 9)]
    joint_ids = np.asarray([*indices["left"], *indices["right"]], dtype=np.int32)
    command = np.concatenate((targets["left"], targets["right"]), axis=1)
    # Set initial pose once. All subsequent motion comes from position targets
    # in the R5a joint drives, with rigid contacts handled by PhysX.
    start = np.asarray(robot.get_joint_positions()).copy()
    start[joint_ids] = command[0]
    if "joint4" in robot.dof_names:
        start[robot.dof_names.index("joint4")] = 0.46
    robot.set_joint_positions(start)
    robot.set_joint_velocities(np.zeros_like(start))
    robot._articulation_view.set_joint_position_targets(start)
    if liquid:
        liquid.start()
    for tick in range(-PHYSICS_HZ, 0):
        world.step(render=False)
        if liquid and tick >= -(PHYSICS_HZ // 2):
            liquid.advance(1 / PHYSICS_HZ)
    initial_liquid = liquid.measure(liquid.poses) if liquid else None

    cumulative_error = 0.0
    samples = 0
    observations = []

    def read_poses(prims):
        poses = {}
        for name, obj in prims.items():
            p, q = obj.get_world_pose()
            if (
                not np.isfinite(p).all()
                or not np.isfinite(q).all()
                or np.linalg.norm(q) < 1e-8
            ):
                raise RuntimeError(f"Invalid PhysX pose for {name} at tick {tick}")
            poses[name] = {"p_m": p.tolist(), "q_wxyz": q.tolist()}
        return poses

    actual = read_poses(objects)
    drift = {
        name: float(
            np.linalg.norm(np.subtract(pose["p_m"], states[0]["poses"][name][0]))
        )
        for name, pose in actual.items()
    }
    reset_passed = bool(
        contacts["samples"]
        and contacts["max_depth_mm"] <= contacts["threshold_mm"]
        and max(drift.values()) <= 0.015
    )
    if reset_only or not reset_passed:
        result = {
            "task": metadata["task"],
            "mode": "physx_reset" if reset_only else "rejected_reset",
            "settle_steps": PHYSICS_HZ,
            "contacts": contacts,
            "object_displacement_m": drift,
            "object_poses": actual,
            "execution_passed": reset_passed,
        }
        del subscription
        report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return 0 if result["execution_passed"] else 2

    actions = json.loads((folder / "actions.json").read_text())
    from grip_contact import ContactGrips

    grips = ContactGrips(metadata)
    fine_pairs = []
    for name, support, radius, reach, height in (
        ("beaker", "oven", 0.075, 0.19, 0.135),
        ("flask", "oven", 0.095, 0.19, 0.135),
        ("rod", "tray", 0.15, 0.25, 0.075),
        ("bar", "beaker", 0.022, 0.075, 0.135),
        ("sample", "rack", 0.13, 0.12, 0.16),
        ("balance_tube", "rack", 0.13, 0.12, 0.16),
        ("sample", "centrifuge", 0.13, 0.18, 0.15),
        ("balance_tube", "centrifuge", 0.13, 0.18, 0.15),
    ):
        if (
            name in objects
            and support in objects
            and (
                support != "centrifuge"
                or Rotation.from_quat(states[0]["poses"][name][1]).apply([0, 0, 1])[2]
                < 0.985
            )
        ):
            fine_pairs.append(
                (
                    grips.dc.get_rigid_body("/World/Objects/" + name),
                    grips.dc.get_rigid_body("/World/Objects/" + support)
                    if stage.GetPrimAtPath("/World/Objects/" + support).HasAPI(
                        UsdPhysics.RigidBodyAPI
                    )
                    else grips.api.INVALID_HANDLE,
                    support,
                    radius,
                    reach,
                    height,
                )
            )
    native = get_physx_simulation_interface()
    integrations = 0
    highest_substeps = 1
    elapsed = 0.0
    planner = None
    if not reference_drives and agent is None:
        from expert import Expert
        from drive_demonstration import DriveDemonstration, DemonstratedApproach

        planner = DriveDemonstration.load(robot, indices, metadata["task"], len(states))
        if planner is None or metadata["task"] == "17":
            motion = Expert(robot, indices, states, metadata, actions, folder, joints)
            planner = (
                DemonstratedApproach(
                    motion, planner, metadata["events"][0]["last_frame"]
                )
                if planner
                else motion
            )
    expert = planner if policy is None else None
    mobile_ids = [robot.dof_names.index(f"mobile_translate_{a}") for a in "yx"]
    policy_base = start[mobile_ids].copy()
    if agent is not None:
        from Agent.wire import AGENT_HZ

        if PHYSICS_HZ % AGENT_HZ:
            raise ValueError(
                "WET-OP physics rate must be divisible by the reference Agent rate"
            )
        ticks_per_action = PHYSICS_HZ // AGENT_HZ
        # Task 01 follows the reference horizon. Other tasks keep their suite duration.
        horizon = (
            3500
            if metadata["task"] == "01"
            else int(np.ceil(len(command) / ticks_per_action))
        )
        tick_count = horizon * ticks_per_action
        clock = np.arange(tick_count) * frame_count / tick_count
        sample_ticks = np.arange(frame_count) * tick_count // frame_count
        if smoke:
            horizon = 1
            clock = clock[:ticks_per_action]
    elif planner is not None:
        clock, sample_ticks = planner.timing(stride)
    else:
        clock = np.arange(len(command)) / stride
        sample_ticks = range(0, len(command), stride)
    frames_at = dict(zip(sample_ticks, range(frame_count)))
    policy_goal = command[0].copy()
    with ExitStack() as resources, (output / "observed.jsonl").open("w") as file:
        resources.callback(grips.close)
        if agent is not None:
            import omni.replicator.core as rep

            sources = attach_rgb_cameras(rep, stage, metadata, physics_resources)

            def camera_images(frame):
                if liquid:
                    from liquid_replay import live_color

                    live_color(liquid)
                return read_rgb(sources, frame, world.render)

            agent.start(
                physics_resources,
                stage,
                metadata,
                robot,
                joint_ids,
                camera_images,
                horizon,
            )

        for tick, t in enumerate(clock):
            goal = command[min(int(t * stride), len(command) - 1)]
            if not app.is_running():
                raise RuntimeError("Isaac Sim closed during the probe")
            if agent is not None and tick % ticks_per_action == 0:
                policy_goal = agent.action(tick // ticks_per_action)
            if tick in frames_at:
                frame = frames_at[tick]
                angles = robot.get_joint_positions()[joint_ids]
                if not np.isfinite(angles).all():
                    raise RuntimeError(f"Invalid robot state at frame {frame}")
                error = float(
                    np.max(
                        np.abs(
                            angles
                            - (
                                expert.command[joint_ids]
                                if expert
                                else (policy_goal if policy or agent else goal)
                            )
                        )
                    )
                )
                cumulative_error = max(cumulative_error, error)
                samples += 1
                entry = {
                    "frame": frame,
                    "timestamp": tick / PHYSICS_HZ,
                    "phase": states[frame]["phase"],
                    "object_poses": read_poses(objects),
                    "joint_target": goal.tolist(),
                    "joint_position": angles.tolist(),
                }
                entry["base_xy_m"] = robot.get_joint_positions()[mobile_ids].tolist()
                if liquid:
                    entry["liquid"] = liquid.measure(liquid.poses)
                entry["instrument_joints"] = {}
                for key, obj in instruments.items():
                    p, q = obj.get_world_pose()
                    p0, q0 = rest_poses[key]
                    part = key.split("/")[-1]
                    if part in ("Button", "Tare"):
                        value = (p - p0)[1]
                    else:
                        relative = Rotation.from_quat(
                            np.roll(q0, -1)
                        ).inv() * Rotation.from_quat(np.roll(q, -1))
                        value = np.rad2deg(
                            relative.as_rotvec()["xyz".index(axes[part])]
                        )
                    entry["instrument_joints"][key] = float(value)
                if metadata["task"] == "07":
                    entry["instrument_poses"] = read_poses(
                        {k.split("/")[1].lower(): v for k, v in instruments.items()}
                    )
                if expert is not None:
                    entry["joint_target"] = expert.command[joint_ids].tolist()
                    entry["base_target_xy_m"] = expert.command[mobile_ids].tolist()
                    entry["wrist_tracking"] = expert.details.copy()
                entry["finger_contacts"] = sorted(finger_contacts)
                finger_contacts.clear()
                observations.append(entry)
                if policy:
                    observation = {
                        key: entry[key]
                        for key in (
                            "frame",
                            "timestamp",
                            "object_poses",
                            "joint_position",
                            "instrument_joints",
                            "base_xy_m",
                        )
                    }
                    if liquid:
                        observation["liquid"] = entry["liquid"]
                    target = policy(copy.deepcopy(observation))
                    policy_goal = np.asarray(target, dtype=float)
                    if (
                        policy_goal.shape not in ((16,), (18,))
                        or not np.isfinite(policy_goal).all()
                    ):
                        raise ValueError(
                            "Policy must return 16 finite arm/finger targets, optionally followed by two base targets in metres"
                        )
                    if len(policy_goal) == 18:
                        policy_base = policy_goal[16:].copy()
                        policy_goal = policy_goal[:16]
                    entry["joint_target"] = policy_goal.tolist()
                    entry["base_target_xy_m"] = policy_base.tolist()
                if agent is not None:
                    entry["joint_target"] = policy_goal.tolist()
                    entry["base_target_xy_m"] = policy_base.tolist()
                file.write(json.dumps(entry, allow_nan=False) + "\n")
            if expert is not None:
                if tick % expert.period == 0:
                    control = expert.step(t, grips)
                    robot._articulation_view.set_joint_position_targets(control)
            else:
                control = start.copy()
                control[joint_ids] = policy_goal if policy or agent else goal
                if policy or agent:
                    control[mobile_ids] = policy_base
                robot._articulation_view.set_joint_position_targets(control)
            if tick % 3 == 0:
                actual_jaws = robot.get_joint_positions()[joint_ids][
                    GRIPPER_JOINTS
                ].reshape(2, 2)
                desired_jaws = control[joint_ids][GRIPPER_JOINTS].reshape(2, 2)
                grips.step(tick, desired_jaws, actual_jaws)
            # Thin tools can cross a thin steel or glass support within a single tick.
            # Bound travel per integration from the real linear and angular velocity.
            substeps = 1
            for moving, fixture, support, radius, reach, height in fine_pairs:
                center = np.array(grips.dc.get_rigid_body_pose(moving).p)
                surface = (
                    actual[support]["p_m"]
                    if fixture == grips.api.INVALID_HANDLE
                    else grips.dc.get_rigid_body_pose(fixture).p
                )
                offset = center - np.asarray(surface)
                if np.linalg.norm(offset[:2]) < reach and offset[2] < height:
                    speed = np.linalg.norm(
                        grips.dc.get_rigid_body_linear_velocity(moving)
                    ) + radius * np.linalg.norm(
                        grips.dc.get_rigid_body_angular_velocity(moving)
                    )
                    if (
                        support == "rack"
                        and grips.dc.get_rigid_body_linear_velocity(moving)[2] >= -0.004
                    ):
                        continue
                    if support == "oven" and speed < 0.012:
                        continue
                    minimum, maximum, travel = (
                        (1, 16, 0.00035) if support == "beaker" else (8, 24, 0.00018)
                    )
                    substeps = max(
                        substeps,
                        minimum,
                        min(maximum, int(np.ceil(speed / (travel * PHYSICS_HZ)))),
                    )
            highest_substeps = max(highest_substeps, substeps)
            for substep in range(substeps):
                grips.apply(tick)
                if substeps == 1:
                    world.step(render=False)
                else:
                    native.simulate(1.0 / (PHYSICS_HZ * substeps), elapsed)
                    native.fetch_results()
                latch.step()
                elapsed += 1.0 / (PHYSICS_HZ * substeps)
                integrations += 1
                if contacts["max_depth_mm"] > contacts["threshold_mm"]:
                    break
            if liquid:
                liquid.advance(1 / PHYSICS_HZ)
            if contacts["max_depth_mm"] > contacts["threshold_mm"]:
                break
    result = {
        "task": metadata["task"],
        "mode": "physical_contact_probe",
        "policy": (
            "calibrated_joint_drives"
            if hasattr(expert, "sample_ticks")
            else "demonstration_and_cartesian"
            if hasattr(expert, "setup")
            else "cartesian_expert"
        )
        if expert
        else (
            "astra_pyrua"
            if agent
            else "external"
            if policy
            else "reference_joint_drives"
        ),
        "physics_hz": PHYSICS_HZ,
        "simulation_seconds": elapsed,
        "integration_steps": integrations,
        "maximum_substeps_per_tick": highest_substeps,
        "samples": samples,
        "last_observed_frame": observations[-1]["frame"],
        "termination": "contact_depth"
        if contacts["max_depth_mm"] > contacts["threshold_mm"]
        else "horizon",
        "reference_time_scale": time_scale,
        "max_joint_tracking_error": cumulative_error,
        "joint_names": [robot.dof_names[i] for i in joint_ids],
    }
    del subscription
    result["grasp_events"] = grips.events
    result["contacts"] = contacts
    if liquid:
        final = liquid.measure(liquid.poses)
        total = sum(liquid.volumes.values())
        balance_error = abs(sum(final["ml"].values()) - total)
        if balance_error > 1e-6:
            raise RuntimeError(
                "Particle volume did not balance at the end of the episode"
            )
        result["liquid"] = {
            "engine": "PhysX GPU PBD",
            "coupling": "one_way_measured_rigid_poses",
            "physics_hz": liquid.hz,
            "initial_ml": {k: v for k, v in liquid.volumes.items() if v > 0},
            "ml_per_particle": liquid.weights,
            "initial_particles": {
                k: v.stop - v.start for k, v in liquid.pieces.items()
            },
            "initial_settled_ml": initial_liquid["ml"],
            "final_particles_by_source": final["particles_by_source"],
            "final_ml": final["ml"],
            "mass_balance_error_ml": balance_error,
        }
        points = liquid.points()
        np.savez_compressed(
            output / "liquid_final.npz",
            **{k: points[s] for k, s in liquid.pieces.items()},
        )
    agent_steps = (tick + ticks_per_action) // ticks_per_action if agent else 0
    if smoke:
        passed = (
            samples == 1
            and tick + 1 == ticks_per_action
            and contacts["max_depth_mm"] <= contacts["threshold_mm"]
        )
        result.update(
            mode="pyrua_smoke",
            execution_passed=passed,
            agent=agent.finish(agent_steps, passed, result["termination"]),
        )
        report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return 0 if passed else 2
    checks = task_outcomes(
        metadata,
        actions,
        states,
        observations,
        particle_state=final if liquid else None,
    )
    checks["completed_horizon"] = {
        "passed": tick + 1 == len(clock),
        "observed": samples,
        "expected": frame_count,
    }
    checks["contact_depth"] = {
        "passed": contacts["samples"] > 0
        and contacts["max_depth_mm"] <= contacts["threshold_mm"]
    }
    if metadata["task"] == "07":
        checks.update(
            check_task_07(
                observations, states, reference_timing=policy is None and agent is None
            )
        )
    result["checks"] = checks
    result["execution_passed"] = all(item["passed"] for item in checks.values())
    if agent is not None:
        result["agent"] = agent.finish(
            agent_steps, result["execution_passed"], result["termination"]
        )
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Logged {samples} physical state samples to {output}", flush=True)
    return 2 if result.get("execution_passed") is False else 0


def close_simulation(app, exit_code):
    # Kit's fast shutdown terminates the process inside close() in Isaac 4.1.
    # Set the return code before unloading the plugins.
    import omni.kit.app

    omni.kit.app.get_app().post_quit(exit_code)
    app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True, choices=range(1, 21))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference-drives",
        action="store_true",
        help="Replay the original open-loop arm drives",
    )
    args = parser.parse_args()
    folder = args.suite.resolve() / f"tasks/task_{args.task:02d}"
    if not (folder / "scene.usdc").is_file():
        parser.error(f"Task not built: {folder}")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    preload_aws_sdk()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    exit_code = 1
    try:
        output.mkdir(parents=True)
        exit_code = simulate(
            app, folder, output, reference_drives=args.reference_drives
        )
    except Exception:
        traceback.print_exc()
    finally:
        close_simulation(app, exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
