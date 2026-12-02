"""Instrument surfaces reconstructed from WET-OP posters and camera views."""

import math

from pxr import Gf, UsdGeom
from surface_shapes import case, frame, ink, perforated, plane, rounded

PORCELAIN = (0.83, 0.86, 0.86)
DARK = (0.013, 0.020, 0.026)
GRAPHITE = (0.085, 0.103, 0.113)
METAL = (0.51, 0.56, 0.59)
DIAL_BLUE = (0.015, 0.50, 0.61)
LID_BLUE = (0.037, 0.26, 0.37)
PANEL_BLUE = (0.025, 0.12, 0.21)
RACK_BLUE = (0.018, 0.075, 0.52)
DISPLAY_INK = (0.004, 0.009, 0.007)
BALANCE_PANEL_AT = (0, -0.109, 0.032)
BALANCE_PANEL_PITCH = 42
# Contact plane in balance coordinates, fitted to the overhead and head views.
BALANCE_PAN = (0.0075, 0.011, 0.097)
BALANCE_PAN_RADIUS = 0.0505


def _wheel(lab, path, radius, center, color, metal=0.0):
    lab.cylinder(path, radius, 0.007, center, color, angle=(90, 0, 0), metallic=metal)


def centrifuge(lab, path):
    face = path + "/Exterior"
    case(
        lab,
        face + "/Foot",
        [
            (0.285, 0.253, 0.023, 0, 0.002),
            (0.301, 0.269, 0.018, 0, 0.014),
            (0.312, 0.276, 0.016, 0, 0.017),
            (0.311, 0.277, 0.015, 0, 0.019),
        ],
        PORCELAIN,
    )
    frame(
        lab,
        face + "/Shoulder",
        (0.315, 0.276, 0.018),
        (0.262, 0.246, 0.009),
        (0, 0, 0.037, 0.071),
        PORCELAIN,
    )
    frame(
        lab,
        face + "/Gasket",
        (0.290, 0.252, 0.011),
        (0.254, 0.235, 0.011),
        (0, 0.008, 0.102, 0.0045),
        DARK,
    )
    panel = plane(lab, face + "/Panel", (0, -0.1415, 0.045), 90)
    rounded(
        lab,
        panel + "/Bezel",
        (0.284, 0.061, 0.009),
        (0, 0, 0),
        PANEL_BLUE,
        radius=0.009,
    )
    for name, x, w, digits, title in (
        ("Speed", -0.045, 0.080, "8500", "SPEED RPM"),
        ("Time", 0.025, 0.046, "02:30", "TIME MIN"),
    ):
        rounded(
            lab,
            panel + f"/{name}Frame",
            (w, 0.029, 0.004),
            (x, 0.006, 0.006),
            METAL,
            radius=0.003,
            metallic=0.64,
        )
        rounded(
            lab,
            panel + f"/{name}Glass",
            (w - 0.006, 0.023, 0.003),
            (x, 0.006, 0.008),
            DARK,
            radius=0.002,
        )
        ink(
            lab,
            panel + f"/{name}Value",
            digits,
            0.00145,
            (x, 0.006, 0.010),
            (0.19, 0.90, 1),
        )
        ink(lab, panel + f"/{name}Label", title, 0.00047, (x, -0.014, 0.005), PORCELAIN)
    for index in range(3):
        rounded(
            lab,
            panel + f"/Key{index}",
            (0.016, 0.006, 0.003),
            (-0.119 + index * 0.020, -0.020, 0.006),
            METAL,
            radius=0.0025,
            metallic=0.55,
        )
    for name, x, color in (
        ("Run", 0.055, GRAPHITE),
        ("Stop", 0.137, (0.70, 0.028, 0.025)),
    ):
        center = (x, -0.150, 0.032)
        _wheel(lab, face + f"/{name}Rim", 0.0117, center, METAL, 0.7)
        _wheel(lab, face + f"/{name}Key", 0.0098, (x, -0.155, 0.032), color)
        ink(
            lab,
            panel + f"/{name}Icon",
            "0" if name == "Stop" else "I",
            0.00062,
            (x, -0.013, 0.018),
            PORCELAIN,
        )
    rounded(
        lab,
        panel + "/Latch",
        (0.041, 0.010, 0.005),
        (0.111, 0.011, 0.008),
        METAL,
        radius=0.0018,
        metallic=0.47,
    )
    button = path + "/Button"
    _wheel(lab, button + "/Rim", 0.0117, (0, -0.005, 0), METAL, 0.7)
    _wheel(lab, button + "/GreenKey", 0.0098, (0, -0.010, 0), (0.022, 0.63, 0.29))
    key = plane(lab, button + "/Legend", (0, -0.014, 0), 90)
    ink(lab, key + "/On", "I", 0.00065, (0, 0, 0), PORCELAIN)
    lab.lathe(
        face + "/SteelBowl",
        [
            (0.103, 0.086),
            (0.113, 0.086),
            (0.125, 0.093),
            (0.130, 0.105),
            (0.128, 0.112),
            (0.121, 0.111),
            (0.120, 0.100),
            (0.110, 0.091),
            (0.103, 0.091),
        ],
        METAL,
        sections=80,
        metallic=0.73,
    )
    lab.lathe(
        face + "/Rotor",
        [
            (0.1055, 0.088),
            (0.105, 0.087),
            (0.106, 0.092),
            (0.111, 0.100),
            (0.107, 0.105),
            (0.1055, 0.104),
            (0.1055, 0.093),
            (0.1055, 0.093),
        ],
        GRAPHITE,
        sections=80,
        metallic=0.51,
    )
    lab.lathe(
        face + "/RotorBlueTrim",
        [(0.106, 0.101), (0.108, 0.104), (0.108, 0.106), (0.106, 0.106)],
        (0.025, 0.40, 0.46),
        sections=80,
        metallic=0.35,
    )
    lab.lathe(
        face + "/Spindle",
        [
            (0, 0.097),
            (0.022, 0.097),
            (0.022, 0.105),
            (0.015, 0.111),
            (0.015, 0.119),
            (0.009, 0.124),
            (0, 0.124),
        ],
        METAL,
        metallic=0.72,
    )
    for index in range(24):
        angle = index * math.tau / 24
        ring = lab.lathe(
            face + f"/OuterSeat{index:02d}",
            [
                (0.008, 0.093),
                (0.010, 0.102),
                (0.008, 0.103),
                (0.006, 0.094),
                (0.008, 0.093),
            ],
            METAL,
            sections=20,
            metallic=0.63,
        )
        UsdGeom.XformCommonAPI(ring).SetTranslate(
            Gf.Vec3d(0.115 * math.cos(angle), 0.115 * math.sin(angle), 0)
        )
    for index in range(12):
        angle = index * math.tau / 12
        seat = lab.lathe(
            face + f"/Seat{index:02d}",
            [
                (0, -0.002),
                (0.014, -0.002),
                (0.014, 0.076),
                (0.013, 0.0780),
                (0.0091, 0.0780),
                (0.0094, 0.020),
                (0.0032, 0.0018),
                (0, 0.0018),
            ],
            METAL,
            sections=32,
            metallic=0.66,
        )
        transform = UsdGeom.XformCommonAPI(seat)
        # The tube and its bore share the same 24 degree radial axis.
        transform.SetRotate(Gf.Vec3f(0, 24, math.degrees(angle)))
        transform.SetTranslate(
            Gf.Vec3d(0.0552 * math.cos(angle), 0.0552 * math.sin(angle), 0.0220)
        )
    lid = path + "/Lid"
    rounded(
        lab,
        lid + "/Gasket",
        (0.295, 0.254, 0.006),
        (0, -0.123, 0.005),
        DARK,
        radius=0.011,
    )
    rounded(
        lab,
        lid + "/Cover",
        (0.316, 0.273, 0.017),
        (0, -0.124, 0.015),
        LID_BLUE,
        radius=0.012,
        bevel=0.004,
    )
    rounded(
        lab,
        lid + "/ObservationWindow",
        (0.111, 0.062, 0.0025),
        (0, -0.135, 0.0245),
        (0.030, 0.077, 0.099),
        radius=0.0036,
    )
    for index in range(7):
        rounded(
            lab,
            lid + f"/Vent{index}",
            (0.017, 0.0038, 0.001),
            ((index - 3) * 0.027, -0.038, 0.0238),
            DARK,
            radius=0.0018,
        )
    for index, x in enumerate((-0.119, 0.119)):
        rounded(
            lab,
            lid + f"/Hinge{index}",
            (0.027, 0.016, 0.020),
            (x, 0.007, 0.014),
            GRAPHITE,
            radius=0.0045,
        )
    rounded(
        lab,
        lid + "/Pull",
        (0.128, 0.019, 0.011),
        (0, -0.255, 0.024),
        LID_BLUE,
        radius=0.006,
    )
    grip = (0.155, -0.135, -0.008)
    rounded(lab, lid + "/SideGrip", (0.015, 0.034, 0.013), grip, LID_BLUE, radius=0.004)
    lab.box(
        lid + "/GripCollider",
        (0.014, 0.033, 0.012),
        grip,
        LID_BLUE,
        collide=True,
        invisible=True,
    )
    ink(
        lab,
        lid + "/CoverLabel",
        "LOCKED ROTOR COVER",
        0.00067,
        (0, -0.231, 0.0238),
        PORCELAIN,
    )
    # When raised, the camera can see the molded inner circular insert.
    lab.lathe(
        lid + "/InnerRotorCover",
        [(0, 0.001), (0.098, 0.001), (0.109, 0.003), (0.114, 0.006), (0.119, 0.006)],
        PANEL_BLUE,
        sections=80,
    )
    UsdGeom.XformCommonAPI(
        lab.stage.GetPrimAtPath(lid + "/InnerRotorCover")
    ).SetTranslate(Gf.Vec3d(0, -0.119, 0))


def tube_rack(lab, path):
    color = RACK_BLUE
    path += "/Exterior"
    rounded(
        lab,
        path + "/Base",
        (0.165, 0.097, 0.005),
        (0, 0.011, 0.004),
        color,
        radius=0.004,
    )
    # Four rows of decreasing diameter. The front row retains the task's a/b anchors.
    perforated(
        lab,
        path + "/FrontRow",
        4,
        (0.0130,),
        (0.032, 0.028),
        (0, -0.024, 0.045),
        0.006,
        color,
    )
    perforated(
        lab,
        path + "/Deck",
        6,
        (0.0084, 0.0066, 0.0045),
        (0.022, 0.024),
        (0, 0.024, 0.045),
        0.006,
        color,
    )
    frame(
        lab,
        path + "/Rim",
        (0.166, 0.100, 0.005),
        (0.130, 0.094, 0.004),
        (0, 0.011, 0.045, 0.006),
        color,
    )
    # Use separate border rails for PhysX. Cooking the single thin rim mesh
    # can create contacts across the adjacent front-row apertures.
    for side, sign in enumerate((-1, 1)):
        lab.box(
            path + f"/BorderX{side}",
            (0.018, 0.094, 0.006),
            (sign * 0.074, 0.011, 0.048),
            color,
            collide=True,
            invisible=True,
        )
        lab.box(
            path + f"/BorderY{side}",
            (0.166, 0.003, 0.006),
            (0, 0.011 + sign * 0.0485, 0.048),
            color,
            collide=True,
            invisible=True,
        )
    for i, x in enumerate((-0.077, 0.077)):
        rounded(
            lab,
            path + f"/Side{i}",
            (0.008, 0.091, 0.047),
            (x, 0.002, 0.026),
            color,
            radius=0.003,
        )
        for rib, y in enumerate((-0.026, 0.008, 0.034)):
            rounded(
                lab,
                path + f"/Rib{i}_{rib}",
                (0.009, 0.005, 0.043),
                (x, y, 0.026),
                color,
                radius=0.002,
            )


def hotplate(lab, path, bath=False):
    face = path + "/Exterior"
    case(
        lab,
        face + "/Housing",
        [
            (0.152, 0.145, 0.007, 0.0, 0.002),
            (0.166, 0.153, 0.006, 0, 0.008),
            (0.166, 0.150, 0.004, 0.001, 0.021),
            (0.156, 0.115, 0.004, 0.018, 0.040),
        ],
        PORCELAIN,
    )
    panel = plane(lab, face + "/Panel", (0, -0.067, 0.024), 43)
    rounded(
        lab, panel + "/Face", (0.145, 0.026, 0.003), (0, 0, 0), GRAPHITE, radius=0.0025
    )
    for i, x in enumerate((-0.050, 0.053)):
        lab.cylinder(
            panel + f"/KnobBase{i}",
            0.013,
            0.004,
            (x, 0, 0.003),
            (0.031, 0.28, 0.36) if i == 0 else (0.73, 0.30, 0.072),
        )
        lab.lathe(
            panel + f"/Dial{i}",
            [
                (0, 0.003),
                (0.010, 0.003),
                (0.0118, 0.006),
                (0.0118, 0.013),
                (0.010, 0.015),
                (0, 0.015),
            ],
            DIAL_BLUE,
        )
        UsdGeom.XformCommonAPI(
            lab.stage.GetPrimAtPath(panel + f"/Dial{i}")
        ).SetTranslate(Gf.Vec3d(x, 0, 0))
        lab.box(
            panel + f"/Index{i}",
            (0.001, 0.004, 0.0005),
            (x, 0.005, 0.015),
            (0.73, 0.88, 0.85),
        )
    rounded(
        lab,
        panel + "/ScreenRim",
        (0.035, 0.014, 0.002),
        (0, 0.003, 0.0027),
        METAL,
        radius=0.0014,
    )
    rounded(
        lab,
        panel + "/Screen",
        (0.032, 0.011, 0.002),
        (0, 0.003, 0.0034),
        DARK,
        radius=0.0014,
    )
    ink(lab, panel + "/Off", "OFF", 0.00086, (0, 0.003, 0.0046), (0.66, 0.06, 0.027))
    for i, color in enumerate(((0.055, 0.64, 0.22), (0.67, 0.060, 0.015))):
        lab.cylinder(
            panel + f"/Indicator{i}",
            0.0018,
            0.0014,
            (-0.009 + 0.018 * i, -0.012, 0.002),
            color,
        )
    lab.lathe(
        face + "/Hotplate",
        [
            (0, 0.039),
            (0.060, 0.039),
            (0.065, 0.043),
            (0.067, 0.046),
            (0.066, 0.053),
            (0.062, 0.056),
            (0, 0.056),
        ],
        GRAPHITE,
        sections=80,
        metallic=0.25,
    )
    for i, radius in enumerate((0.019, 0.038, 0.052, 0.060)):
        lab.lathe(
            face + f"/PlateRing{i}",
            [(radius, 0.0562), (radius + 0.00065, 0.0562)],
            (0.29, 0.32, 0.33),
            sections=80,
        )
    for side, x in enumerate((-0.0833, 0.0833)):
        for i in range(4):
            lab.box(
                face + f"/SideVent{side}_{i}",
                (0.001, 0.003, 0.011),
                (x, 0.010 + i * 0.008, 0.016),
                DARK,
            )
    if bath:
        lab.lathe(
            face + "/GlassBath",
            [
                (0, 0.056),
                (0.042, 0.056),
                (0.050, 0.063),
                (0.062, 0.123),
                (0.063, 0.127),
                (0.061, 0.128),
                (0.059, 0.124),
                (0.047, 0.065),
                (0, 0.062),
            ],
            (0.80, 0.89, 0.94),
            0.14,
            80,
        )
        lab.cylinder(
            face + "/BathWater",
            0.053,
            0.035,
            (0, 0, 0.084),
            (0.53, 0.65, 0.71),
            opacity=0.30,
        )
        for i in range(5):
            lab.box(
                face + f"/BathTick{i}",
                (0.011 if i % 2 == 0 else 0.006, 0.0007, 0.001),
                (0, -0.052 - i * 0.0021, 0.076 + i * 0.0105),
                PORCELAIN,
            )


def balance(lab, path):
    face = path + "/Exterior"
    case(
        lab,
        face + "/Housing",
        [
            (0.186, 0.218, 0.009, -0.005, 0),
            (0.205, 0.231, 0.009, 0, 0.008),
            (0.206, 0.231, 0.009, 0, 0.015),
            (0.198, 0.172, 0.010, 0.023, 0.065),
            (0.193, 0.171, 0.010, 0.023, 0.069),
        ],
        PORCELAIN,
    )
    rounded(
        lab,
        face + "/DeckRim",
        (0.195, 0.174, 0.007),
        (0, 0.024, 0.068),
        METAL,
        radius=0.007,
        metallic=0.52,
    )
    rounded(
        lab,
        face + "/Deck",
        (0.176, 0.157, 0.0035),
        (0, 0.024, 0.0725),
        (0.077, 0.096, 0.109),
        radius=0.0055,
    )
    # The wrist view shows five recessed side vents below the deck's overhang.
    for name, side in (("Left", -1), ("Right", 1)):
        bank = UsdGeom.Xform.Define(lab.stage, face + f"/{name}Vents")
        transform = UsdGeom.XformCommonAPI(bank)
        transform.SetTranslate(Gf.Vec3d(side * 0.102, 0.002, 0.034))
        transform.SetRotate(Gf.Vec3f(90, 0, side * 90))
        for i in range(5):
            rounded(
                lab,
                str(bank.GetPath()) + f"/Slot{i}",
                (0.012, 0.0038, 0.0015),
                ((i - 2) * 0.0155, 0, 0),
                DARK,
                radius=0.0016,
            )

    pan = plane(lab, face + "/Pan", BALANCE_PAN, 0)
    UsdGeom.XformCommonAPI(lab.stage.GetPrimAtPath(pan)).SetRotate(Gf.Vec3f(0, 0, 8))
    lab.cylinder(pan + "/Foot", 0.022, 0.0175, (0, 0, -0.014), METAL, metallic=0.53)
    # Separate the steel bevel and satin top so the ten broad flats read overhead.
    lab.lathe(
        pan + "/Rim",
        [
            (0, -0.007),
            (0.044, -0.007),
            (BALANCE_PAN_RADIUS, -0.005),
            (BALANCE_PAN_RADIUS, -0.002),
            (0.046, 0),
        ],
        METAL,
        sections=10,
        metallic=0.65,
    )
    lab.lathe(
        pan + "/Top",
        [(0.046, 0), (0, 0)],
        (0.27, 0.30, 0.32),
        sections=10,
        metallic=0.29,
    )
    panel = plane(lab, face + "/Panel", BALANCE_PANEL_AT, BALANCE_PANEL_PITCH)
    rounded(
        lab, panel + "/Border", (0.192, 0.069, 0.002), (0, 0, 0), DARK, radius=0.009
    )
    rounded(
        lab,
        panel + "/Face",
        (0.189, 0.066, 0.002),
        (0, 0, 0.0014),
        (0.55, 0.60, 0.58),
        radius=0.008,
    )
    rounded(
        lab,
        panel + "/LCDFrame",
        (0.104, 0.030, 0.002),
        (0.011, 0.011, 0.0028),
        DARK,
        radius=0.0049,
    )
    rounded(
        lab,
        panel + "/LCD",
        (0.098, 0.025, 0.002),
        (0.011, 0.011, 0.0033),
        (0.48, 0.52, 0.42),
        radius=0.0035,
    )
    ink(lab, panel + "/Caption", "PRECISION", 0.00049, (0.040, 0.029, 0.0026), GRAPHITE)
    ink(lab, panel + "/Unit", "G", 0.00069, (0.055, 0.005, 0.0045), DISPLAY_INK)
    for i, name in enumerate(("PWR", "CAL", "CF", "MENU", "ENTER", "PRINT")):
        x = (-0.075, -0.035, -0.015, 0.005, 0.025, 0.045)[i]
        rounded(
            lab,
            panel + f"/KeyRim{i}",
            (0.019, 0.011, 0.002),
            (x, -0.019, 0.0028),
            DARK,
            radius=0.0045,
        )
        rounded(
            lab,
            panel + f"/Key{i}",
            (0.017, 0.009, 0.002),
            (x, -0.019, 0.0036),
            (0.11, 0.075, 0.38) if i == 0 else (0.33, 0.37, 0.36),
            radius=0.004,
        )
        ink(lab, panel + f"/KeyLabel{i}", name, 0.00055, (x, -0.019, 0.0048), PORCELAIN)
    for i in range(3):
        lab.cylinder(
            panel + f"/Indicator{i}",
            0.0016,
            0.001,
            (-0.082 + i * 0.006, 0.023, 0.003),
            (0.08, 0.41, 0.22) if i == 0 else DARK,
        )
    for i in range(9):
        lab.cylinder(
            panel + f"/Contact{i}",
            0.0007,
            0.001,
            (0.066 + (i % 3) * 0.0026, 0.026 - (i // 3) * 0.0024, 0.003),
            (0.71, 0.57, 0.10),
            metallic=0.3,
        )
    tare = plane(lab, path + "/Tare/Keypad", (0.024, 0.018, 0.019), BALANCE_PANEL_PITCH)
    rounded(
        lab, tare + "/Border", (0.023, 0.014, 0.003), (0, 0, 0), DARK, radius=0.0056
    )
    rounded(
        lab,
        tare + "/YellowKey",
        (0.020, 0.011, 0.0024),
        (0, 0, 0.0016),
        (0.90, 0.65, 0.012),
        radius=0.0050,
    )
    ink(lab, tare + "/Name", "TARE", 0.00066, (0, 0, 0.003), DARK)


def oven(lab, path):
    face = path + "/Exterior"
    silver = (0.59, 0.63, 0.65)
    steel = (0.37, 0.42, 0.45)
    rounded(
        lab,
        face + "/BaseTrim",
        (0.346, 0.351, 0.016),
        (0, 0, 0.010),
        GRAPHITE,
        radius=0.0055,
    )
    rounded(
        lab,
        face + "/Bottom",
        (0.341, 0.343, 0.025),
        (0, 0, 0.023),
        silver,
        radius=0.0055,
        metallic=0.42,
    )
    for i, x in enumerate((-0.157, 0.157)):
        rounded(
            lab,
            face + f"/Side{i}",
            (0.028, 0.343, 0.314),
            (x, 0, 0.1715),
            silver,
            radius=0.005,
            metallic=0.40,
        )
        for j, z in enumerate((0.086, 0.139, 0.194, 0.247)):
            rounded(
                lab,
                face + f"/ShelfRail{i}_{j}",
                (0.021, 0.270, 0.004),
                (x * 0.87, -0.014, z - 0.005),
                steel,
                radius=0.0018,
                metallic=0.67,
            )
    rounded(
        lab,
        face + "/Top",
        (0.342, 0.348, 0.025),
        (0, 0, 0.337),
        (0.87, 0.87, 0.85),
        radius=0.006,
        metallic=0.27,
    )
    rounded(
        lab,
        face + "/Back",
        (0.333, 0.022, 0.312),
        (0, 0.169, 0.172),
        steel,
        radius=0.004,
        metallic=0.53,
    )
    for row in range(3):
        for col in range(10):
            rounded(
                lab,
                face + f"/RearVent{row}_{col}",
                (0.018, 0.001, 0.003),
                (-0.110 + col * 0.024, 0.1578, 0.166 + row * 0.013),
                GRAPHITE,
                radius=0.00047,
            )
    panel = plane(lab, face + "/Header", (0, -0.1775, 0.298), 90)
    rounded(
        lab,
        panel + "/Metal",
        (0.341, 0.065, 0.020),
        (0, 0, 0),
        silver,
        radius=0.0055,
        metallic=0.36,
    )
    rounded(
        lab,
        panel + "/SwitchMount",
        (0.040, 0.028, 0.007),
        (-0.102, 0, 0.012),
        GRAPHITE,
        radius=0.003,
    )
    rounded(
        lab,
        panel + "/Rocker",
        (0.018, 0.016, 0.005),
        (-0.102, 0, 0.017),
        DARK,
        radius=0.0025,
    )
    rounded(
        lab,
        panel + "/Controller",
        (0.088, 0.034, 0.009),
        (0.006, 0, 0.014),
        GRAPHITE,
        radius=0.002,
    )
    rounded(
        lab,
        panel + "/Readout",
        (0.053, 0.017, 0.003),
        (0.000, 0.003, 0.020),
        DARK,
        radius=0.0018,
    )
    ink(
        lab,
        panel + "/Temperature",
        "80",
        0.0015,
        (0, 0.003, 0.022),
        (0.83, 0.066, 0.025),
    )
    for i in range(3):
        lab.box(
            panel + f"/Adjust{i}",
            (0.006, 0.003, 0.002),
            (-0.014 + i * 0.015, -0.010, 0.020),
            silver,
        )
    knob = path + "/Knob"
    _wheel(lab, knob + "/Mount", 0.020, (0, 0, 0), GRAPHITE)
    _wheel(lab, knob + "/Control", 0.016, (0, -0.012, 0), DARK)
    lab.box(knob + "/Marker", (0.002, 0.001, 0.008), (0, -0.016, 0.008), PORCELAIN)
    for i in range(23):
        x = -0.1375 + i * 0.0125
        lab.cylinder(
            face + f"/RackWire{i:02d}",
            0.0015,
            0.269,
            (x, -0.012, 0.084),
            METAL,
            angle=(90, 0, 0),
            metallic=0.69,
        )
    for i, y in enumerate((-0.145, -0.083, -0.015, 0.055, 0.122)):
        lab.cylinder(
            face + f"/SupportWire{i}",
            0.0021,
            0.282,
            (0, y, 0.081),
            steel,
            angle=(0, 90, 0),
            metallic=0.7,
        )
    door = plane(lab, path + "/Door/Appearance", (0.163, -0.004, 0.130), 90)
    frame(
        lab,
        door + "/Gasket",
        (0.329, 0.255, 0.006),
        (0.274, 0.199, 0.005),
        (0, 0, -0.004, 0.005),
        DARK,
    )
    frame(
        lab,
        door + "/OuterFrame",
        (0.331, 0.257, 0.006),
        (0.269, 0.195, 0.005),
        (0, 0, 0.001, 0.012),
        GRAPHITE,
    )
    case(
        lab,
        door + "/Glass",
        [(0.272, 0.198, 0.005, 0, 0.005), (0.272, 0.198, 0.005, 0, 0.009)],
        (0.48, 0.58, 0.61),
        opacity=0.18,
    )
    for i, z in enumerate((-0.047, 0.059)):
        rounded(
            lab,
            door + f"/HandleMount{i}",
            (0.018, 0.017, 0.034),
            (0.123, z, 0.029),
            DARK,
            radius=0.003,
        )
    rounded(
        lab,
        door + "/PullHandle",
        (0.014, 0.129, 0.014),
        (0.123, 0.006, 0.045),
        DARK,
        radius=0.004,
    )


def oven_cart(lab, path, at):
    x, y, z = at
    rounded(
        lab,
        path + "/Deck",
        (0.406, 0.402, 0.018),
        (x, y, z - 0.009),
        (0.42, 0.44, 0.45),
        radius=0.008,
        metallic=0.36,
    )
    for i, dx in enumerate((-0.179, 0.179)):
        for j, dy in enumerate((-0.168, 0.168)):
            lab.box(
                path + f"/Leg{i}_{j}",
                (0.031, 0.031, z - 0.073),
                (x + dx, y + dy, (z + 0.038) / 2),
                (0.37, 0.40, 0.41),
            )
            lab.cylinder(
                path + f"/Wheel{i}_{j}",
                0.022,
                0.015,
                (x + dx, y + dy, 0.024),
                DARK,
                angle=(0, 90, 0),
            )
        lab.box(
            path + f"/Brace{i}",
            (0.026, 0.332, 0.026),
            (x + dx, y, 0.103),
            (0.40, 0.43, 0.43),
        )
