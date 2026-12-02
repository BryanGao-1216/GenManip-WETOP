"""Reconstruction recipes in the released media/data order (01–20)."""

from dataclasses import dataclass, replace

import numpy as np
from lab_assets import BLUE, ROD_LENGTH, asset_anchor
from layout import LAYOUTS, MEDIA, locate
from scipy.spatial.transform import Rotation
from task14_labware import POWDER_SURFACE_Z, SPOON_BOWL_CENTER

GREEN = (0.08, 0.57, 0.39)
ORANGE = (0.83, 0.42, 0.12)
PINK = (0.94, 0.50, 0.63)
CLEAR = (0.77, 0.89, 0.94)
RED = (0.64, 0.15, 0.08)
SILVER = (0.76, 0.82, 0.86)
WATER = (0.15, 0.60, 0.74)
WEIGHING_SPOON_ANGLE = (0, 82.4, 94.0)
# The toe sits on the 5 mm glass floor and the inclined stem leans toward the lip.
WEIGHING_SPOON_REST = np.array((0, -0.0213, 0.02336)) - Rotation.from_euler(
    "xyz", WEIGHING_SPOON_ANGLE, degrees=True
).apply(SPOON_BOWL_CENTER)
NAMES = (
    "Controlled flask-to-cylinder transfer",
    "Liquid transfer and stirring",
    "Magnetic stirring setup",
    "Funnel-assisted liquid transfer",
    "Bimanual stopper removal",
    "Centrifuge tube unloading",
    "Centrifuge tube loading",
    "Oven loading and temperature setting",
    "Whole-sample solid weighing",
    "Color-endpoint titration",
    "Oven unloading",
    "Fehling water-bath test",
    "Blue-bottle redox cycle",
    "Target-mass powder weighing",
    "Oven retrieval, transfer and shaking",
    "MOF funnel transfer and stirrer setup",
    "Copper-sulfate dissolution",
    "Silver-mirror water-bath test",
    "Held-out target-mass weighing",
    "Evaporative-crystallization setup",
)


@dataclass(frozen=True)
class Object:
    kind: str
    at: tuple
    ml: float = 0
    color: tuple = WATER
    angle: tuple = (0, 0, 0)
    scale_factor: float = 1.0


def recipe(n):
    """Return assets, ordered skill commands and numerical end checks."""
    assets, actions, checks = {}, [], []

    def obj(name, kind, at, ml=0, color=WATER, angle=(0, 0, 0), scale_factor=1.0):
        marks = LAYOUTS[f"{n:02d}"]["objects"]
        if kind == "rod":
            rack = locate(
                LAYOUTS[f"{n:02d}"]["backdrop"]["acrylic_rack"], "acrylic_rack"
            )
            at = (rack[0] + 0.003615, rack[1], 0.0175 + ROD_LENGTH / 2)
            angle = (0, -90, 0)
        elif n != 14 and name in marks:
            xy = locate(marks[name], kind, scale_factor)
            at = (*xy, at[2] if len(at) == 3 else 0)
        assets[name] = Object(
            kind, at if len(at) == 3 else (*at, 0), ml, color, angle, scale_factor
        )

    def cmd(op, *args):
        actions.append((op, *args))

    def expect(key, low, high):
        checks.append((key, low, high))

    def store(name, support, anchor, arm="auto", angle=(0, 0, 0)):
        cmd("move", name, support, anchor, arm, angle)

    def home(name, arm="auto"):
        store(name, "home", "center", arm)

    def check_on(name, support, anchor):
        expect(f"at/{name}/{support}/{anchor}", 1, 1)

    def pour(source, dest, fraction, arm="auto", through=""):
        cmd("pour", source, dest, fraction, arm, through)
        expect(f"fraction/{source}/{dest}", max(0.01, fraction - 0.02), 1)

    def stir(rod, beaker, tray):
        cmd("mix", rod, beaker, "left")
        store(rod, tray, "center", "left", (-75, 0, 0))
        expect(f"mixed/{beaker}", 1, 1)
        check_on(rod, tray, "center")

    def oven(opened=True):
        obj("oven", "oven", (0.29, 0.125))
        if opened:
            cmd("actuate", "oven", "Door", -55, "right", "handle")

    def close_oven():
        cmd("actuate", "oven", "Door", 0, "right", "handle")
        expect("joint_abs/oven/Door", 0, 5)

    def tubes(unloading):
        instrument = (0.004, 0.003)
        stand = (-0.343, -0.115)
        obj("centrifuge", "centrifuge", instrument)
        obj("rack", "rack", stand)
        for name, slot, side in (
            ("sample", "a", -1),
            ("balance_tube", "b", 1),
        ):
            kind, origin, anchor = (
                ("centrifuge", instrument, f"slot_{slot}")
                if unloading
                else ("rack", stand, slot)
            )
            origin = assets[kind].at
            x, y, z = asset_anchor(kind, anchor)
            obj(
                name,
                "centrifuge_tube",
                (origin[0] + x, origin[1] + y, z),
                color=(0.70, 0.028, 0.021),
                angle=(0, side * 24 if unloading else 0, 0),
            )
        cmd("press", "centrifuge", "Button", "right", "button")
        cmd("actuate", "centrifuge", "Lid", -78, "right", "button")
        expect("lid_error_from_vertical", 0, 30)
        for name, slot, side in (("sample", "a", -1), ("balance_tube", "b", 1)):
            target, location = (
                ("rack", slot) if unloading else ("centrifuge", f"slot_{slot}")
            )
            store(
                name,
                target,
                location,
                "left",
                (0, 0 if unloading else side * 24, 0),
            )
            check_on(name, target, location)
        if not unloading:
            expect("rotor_separation", 172.5, 187.5)

    def bath(silver=False):
        obj("rack", "rack", (-0.20, -0.02))
        obj("bath", "bath", (0.075, -0.025))
        x, y, z = asset_anchor("rack", "a")
        obj(
            "tube",
            "test_tube",
            (assets["rack"].at[0] + x, assets["rack"].at[1] + y, z),
            4,
            CLEAR if silver else BLUE,
        )
        store("tube", "bath", "center", "left")
        cmd(
            "reaction",
            "tube",
            "bath",
            "silver" if silver else "brick_red",
            SILVER if silver else RED,
            3.6,
        )
        store("tube", "rack", "a", "left")
        expect("progress/tube", 0.95, 1)
        check_on("tube", "rack", "a")

    def dose(target):
        obj("balance", "balance", (0, -0.151), scale_factor=1.10)
        obj("boat", "boat", (-0.362, -0.1775))
        obj("powder", "bottle", (0.194, -0.175))
        obj("spoon_holder", "beaker", (0.435, -0.135))
        angle, anchor = WEIGHING_SPOON_ANGLE, "spoon_rest"
        obj(
            "spoon",
            "spoon",
            tuple(WEIGHING_SPOON_REST + assets["spoon_holder"].at),
            angle=angle,
        )
        store("boat", "balance", "pan", "left")
        cmd("tare", "balance", "right")
        tool = (SPOON_BOWL_CENTER, POWDER_SURFACE_Z)
        cmd("dose", "spoon", "powder", "boat", "balance", target, "right", *tool)
        store("spoon", "spoon_holder", anchor, "right", angle)
        expect("grams/balance", target - 0.02, target + 0.02)
        expect("tare/balance", 1, 1)
        check_on("spoon", "spoon_holder", anchor)

    if n == 1:
        obj("flask", "flask", (-0.16, -0.084), 110, GREEN)
        obj("cylinder", "cylinder", (0.126, -0.067))
        cmd("nudge", "cylinder", "right", (0.025, 0, 0.045), (0, -14, 0))
        pour("flask", "cylinder", 0.36, "left")
        home("flask", "left")
        home("cylinder", "right")
        expect("tilted/cylinder", 5, 45)
        expect("retained/flask/cylinder", 0.95, 1)
        expect("upright/flask", 0, 10)
        expect("upright/cylinder", 0, 10)
    elif n == 2:
        obj("cylinder", "cylinder", (-0.15, -0.068), 72, GREEN)
        obj("beaker", "beaker", (0.095, -0.039), 28, WATER)
        obj("tray", "tray", (0.23, 0.106))
        obj("rod", "rod", (0.08, 0.17))
        pour("cylinder", "beaker", 0.96, "right" if n == 2 else "left")
        home("cylinder", "right" if n == 2 else "left")
        stir("rod", "beaker", "tray")
    elif n == 3:
        obj("stirrer", "stirrer", (0.192, 0.028))
        obj("beaker", "beaker", (0.015, -0.092), 58, GREEN)
        obj("tray", "tray", (-0.211, 0.022))
        obj("bar", "bar", (*assets["tray"].at[:2], asset_anchor("tray", "center")[2]))
        store("bar", "beaker", "inside", "left")
        store("beaker", "stirrer", "plate", "right")
        check_on("bar", "beaker", "inside")
        check_on("beaker", "stirrer", "plate")
        expect("ml/beaker", 55.1, 58)
    elif n in (4, 16):
        obj("cylinder", "cylinder", (-0.204, -0.075), 74, ORANGE if n == 16 else GREEN)
        dest_kind = "flask" if n == 16 else "bottle"
        obj("receiver", dest_kind, (0.040, -0.064))
        obj("funnel_rack", "funnel_rack", (0.255, 0.078), scale_factor=1.8)
        obj(
            "funnel",
            "funnel",
            (
                *assets["funnel_rack"].at[:2],
                assets["funnel_rack"].scale_factor
                * asset_anchor("funnel_rack", "center")[2],
            ),
        )
        store("funnel", "receiver", "neck", "right")
        pour("cylinder", "receiver", 0.94, "left", "funnel")
        home("cylinder", "left")
        if n == 16:
            obj("stirrer", "stirrer", (-0.257, 0.112))
            store("funnel", "funnel_rack", "center", "right")
            store("receiver", "stirrer", "plate", "left")
            check_on("funnel", "funnel_rack", "center")
            check_on("receiver", "stirrer", "plate")
        else:
            check_on("funnel", "receiver", "neck")
    elif n == 5:
        obj("bottle", "bottle", (-0.087, -0.073))
        obj("stopper", "stopper", (*assets["bottle"].at[:2], 0.1335))
        obj("tray", "tray", (0.172, -0.002))
        cmd("hold", "bottle", "left")
        store("stopper", "tray", "center", "right")
        cmd("release", "left")
        check_on("stopper", "tray", "center")
        expect("separation/stopper/bottle", 0.14, 0.6)
    elif n in (6, 7):
        tubes(n == 6)
    elif n == 8:
        oven()
        obj("beaker", "beaker", (-0.113, -0.105))
        obj("flask", "flask", (0.045, -0.112))
        store("beaker", "oven", "rack_left", "right")
        store("flask", "table", (-0.04, -0.20, 0), "left")
        store("flask", "oven", "rack_right", "right")
        close_oven()
        cmd("actuate", "oven", "Knob", -90, "right", "knob")
        check_on("beaker", "oven", "rack_left")
        check_on("flask", "oven", "rack_right")
        expect("opened/oven/Door", 10, 60)
        expect("joint_abs/oven/Knob", 60, 120)
    elif n == 9:
        obj("balance", "balance", (0.139, 0.031))
        obj("bottle", "weigh_bottle", (-0.103, -0.102))
        obj("boat", "boat", (-0.220, -0.026))
        obj("tray", "tray", (-0.46, 0.075))
        store("bottle", "balance", "pan", "right")
        cmd("tare", "balance", "right")
        home("bottle", "right")
        cmd("solids", "boat", "bottle", 5, "left")
        store("bottle", "balance", "pan", "right")
        expect("solids/bottle", 5, 5)
        expect("tare/balance", 1, 1)
        expect("grams/balance", 0.2, 0.3)
    elif n == 10:
        obj("burette", "burette", (0.08, 0.005), 30, CLEAR)
        obj("stirrer", "stirrer", (0.08, 0.005))
        assets["burette"] = replace(assets["burette"], at=assets["stirrer"].at)
        obj(
            "flask",
            "flask",
            (*assets["stirrer"].at[:2], asset_anchor("stirrer", "plate")[2]),
            38,
            CLEAR,
        )
        cmd("actuate", "burette", "Valve", 75, "right", "valve")
        cmd("titrate", "burette", "flask", 7.2, PINK)
        cmd("actuate", "burette", "Valve", 0, "right", "valve")
        expect("opened/burette/Valve", 60, 105)
        expect("joint_abs/burette/Valve", 0, 1)
        expect("progress/flask", 0.98, 1)
    elif n in (11, 15):
        oven()
        for name, anchor in (("beaker", "rack_left"), ("flask", "rack_right")):
            obj(
                name,
                name,
                tuple(np.asarray(assets["oven"].at) + asset_anchor("oven", anchor)),
            )
        if n == 11:
            obj("tray", "tray", (-0.174, -0.011))
        if n == 11:
            store("beaker", "table", (-0.04, -0.20, 0), "right")
            store("beaker", "tray", "left", "left")
            store("flask", "table", (-0.04, -0.20, 0), "right")
            store("flask", "tray", "right", "left")
            check_on("beaker", "tray", "left")
            check_on("flask", "tray", "right")
        else:
            store("beaker", "table", (-0.007, -0.140, 0), "right")
        close_oven()
        expect("opened/oven/Door", 10, 60)
        if n == 15:
            obj("cylinder_a", "cylinder", (-0.255, 0.02), 35, ORANGE)
            obj("cylinder_b", "cylinder", (-0.095, 0.09), 35, GREEN)
            for name in ("cylinder_a", "cylinder_b"):
                pour(name, "beaker", 0.92, "left")
                home(name, "left")
            cmd("shake", "beaker", "right")
            expect("shaken/beaker", 1, 1)
            expect("at/flask/oven/rack_right", 1, 1)
    elif n in (12, 18):
        bath(n == 18)
    elif n == 13:
        obj("cylinder_a", "cylinder", (-0.18, -0.084), 32, GREEN)
        obj("cylinder_b", "cylinder", (0.227, -0.025), 32, CLEAR)
        obj("flask", "flask", (0.035, -0.059))
        obj("tray", "tray", (-0.204, 0.11))
        obj("indicator", "weigh_bottle", (-0.043, 0.115), 7, BLUE)
        obj("rod", "rod", (0.072, 0.150))
        for name, arm in (("cylinder_a", "right"), ("cylinder_b", "right")):
            pour(name, "flask", 0.93, arm)
            home(name, arm)
        cmd("dip", "rod", "indicator", "flask", "left")
        store("rod", "tray", "center", "left", (-75, 0, 0))
        cmd("appearance", "flask", "colorless", CLEAR, 2)
        cmd("shake", "flask", "right")
        cmd("appearance", "flask", "blue", BLUE, 1)
        expect("dipped/rod/indicator", 1, 1)
        expect("seen/flask/colorless", 1, 1)
        expect("seen/flask/blue", 1, 1)
        expect("shaken/flask", 1, 1)
    elif n in (14, 19):
        dose(0.20 if n == 14 else 0.12)
    elif n == 17:
        obj("balance", "balance", (0.234, 0.039))
        x, y, z = asset_anchor("balance", "pan")
        obj(
            "boat",
            "boat",
            (assets["balance"].at[0] + x, assets["balance"].at[1] + y, z),
        )
        obj("beaker", "beaker", (0.018, -0.075))
        obj("tray", "tray", (-0.215, 0.095))
        obj("cylinder", "cylinder", (-0.207, -0.061), 55, WATER)
        obj("rod", "rod", (0.027, 0.107))
        cmd("solids", "boat", "beaker", 5, "right")
        pour("cylinder", "beaker", 0.96, "right" if n == 2 else "left")
        home("cylinder", "right" if n == 2 else "left")
        stir("rod", "beaker", "tray")
        cmd("appearance", "beaker", "dissolved", BLUE, 1.6)
        expect("solids/beaker", 5, 5)
        expect("seen/beaker/dissolved", 1, 1)
    elif n == 20:
        obj("ring_stand", "ring_stand", (0.047, 0.026))
        obj("lamp", "lamp", (-0.168, 0.024))
        obj("dish", "dish", (0.223, -0.067))
        obj("beaker", "beaker", (-0.120, -0.118), 37, PINK)
        store("lamp", "ring_stand", "wick", "right")
        store("dish", "ring_stand", "ring", "right")
        pour("beaker", "dish", 0.95, "left")
        home("beaker", "left")
        check_on("lamp", "ring_stand", "wick")
        check_on("dish", "ring_stand", "ring")
    else:
        raise ValueError(f"Unknown task {n}")
    return assets, actions, checks


def poster(n):
    return MEDIA + LAYOUTS[f"{n:02d}"]["poster"]
