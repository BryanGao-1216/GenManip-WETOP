"""Camera names at the GenManip worker, PyRUA and OpenPI interfaces."""

CAMERAS = {view: f"{view}_camera" for view in ("overlook", "top", "left", "right")}
POLICY_CAMERAS = {"overlook": "base_0_rgb", "left": "left_wrist_0_rgb", "right": "right_wrist_0_rgb"}
NATIVE_SIZES = {"overlook_camera": (1280, 960), "top_camera": (1280, 960),
                "left_camera": (640, 480), "right_camera": (640, 480)}

# Used only when reading recordings made with the old external diagnostic rig.
LEGACY_CAMERAS = ("overlook", "front_debug", "left_debug", "right_debug")
CAMERA_LABELS = {
    "overlook_camera": ("base-mounted overview", "基座俯视"), "top_camera": ("head-mounted", "头部"),
    "left_camera": ("left wrist, moves with the left hand", "左腕"),
    "right_camera": ("right wrist, moves with the right hand", "右腕"),
    "overlook": ("external overview", "外部俯视"), "front_debug": ("external front", "外部正面"),
    "left_debug": ("external left side", "外部左侧"), "right_debug": ("external right side", "外部右侧"),
}


def recorded_camera_sources(receipt):
    """Recover the physical sensors, even when a journal saved all pixels under short aliases."""
    declared = receipt.get("camera_names")
    if declared is not None:
        return declared if isinstance(declared, dict) else {}
    observed = set(receipt.get("observed_keys", ()))
    native = {f"video.{name}_view" for name in CAMERAS.values()}
    if native <= observed:
        return dict(CAMERAS)
    # The original online PyRUA recorder used those exact worker keys but saved only sizes.
    if (receipt.get("benchmark") == "wet_op_bench_test" and
            receipt.get("cameras") == {v: list(NATIVE_SIZES[s]) for v, s in CAMERAS.items()}):
        return dict(CAMERAS)
    return {}


def camera_label(sources, view, *, chinese=False):
    sensor = (sources or {}).get(view)
    labels = CAMERA_LABELS.get(sensor, ("unverified camera mount", f"{view}（机位未核实）"))
    return labels[int(chinese)]


def camera_order(names):
    """Return the recorded camera keys, in grid order, without relabelling archived pixels."""
    keys = set(names)
    for order in (tuple(CAMERAS.values()), tuple(CAMERAS), LEGACY_CAMERAS):
        if keys == set(order):
            return order
    raise ValueError(f"Unrecognized four-camera recording: {sorted(keys)}")
