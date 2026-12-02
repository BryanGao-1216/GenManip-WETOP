"""Transfer render geometry from the public WET-OP validation scene."""

import os
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from lab_assets import ROD_LENGTH, ROD_RADIUS

DATASET = "https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Validation"
SCENE = (
    "saved/assets/scene_usds/scientific_experiments/"
    "task_01_pour_flask_to_cylinder/public_validation/scene.usda"
)
DEPENDENCIES = "saved/assets/_dependencies/public_validation"
SOURCE_PRIMS = {
    "flask": "obj_conical_flask",
    "cylinder": "obj_graduated_cylinder",
    "rod": "obj_glass_rod",
    "tip_box": "obj_r9_tip_box",
    "amber_bottle": "obj_r9_amber_bottle",
    "clear_bottle": "obj_r9_clear_bottle",
    "wash_bottle": "obj_r9_wash_bottle",
    "pipette_carousel": "obj_r9_pipette_carousel",
    "acrylic_rack": "obj_acrylic_rod_rack",
    "bench": "table",
    "rear_cabinet": "Room/Asset/East_Wall_Side_Lab_Bench_with_Sink",
}
PLACEMENT_FIT = {"rod": {"length_m": ROD_LENGTH, "lay_flat_pitch_deg": 90}}


def _rotate(degrees, vector):
    return Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*vector), degrees))


def _fit(kind, to_world):
    transform = Gf.Matrix4d().SetTranslate(-to_world.ExtractTranslation())
    if kind == "rod":
        transform *= _rotate(PLACEMENT_FIT[kind]["lay_flat_pitch_deg"], (0, 1, 0))
        transform *= Gf.Matrix4d().SetTranslate(
            Gf.Vec3d(-ROD_LENGTH / 2, 0, ROD_RADIUS)
        )
    return transform


def _remap_material(source, stage, old, new, library, dependencies):
    Sdf.CopySpec(source, old, stage.GetRootLayer(), new)
    material = UsdShade.Material.Get(stage, new)
    if old.name == "Material1_plastic_dark_blue":
        # This source shader lives on Nucleus. Use the authored diffuse color offline.
        for shader in material.GetPrim().GetChildren():
            stage.RemovePrim(shader.GetPath())
        for output in material.GetOutputs():
            material.GetPrim().RemoveProperty(output.GetFullName())
    for prim in Usd.PrimRange(material.GetPrim()):
        for prop in prim.GetProperties():
            if isinstance(prop, Usd.Attribute):
                value = prop.Get()
                if isinstance(value, Sdf.AssetPath) and value.path:
                    file = Path(value.path)
                    if file.is_relative_to(dependencies):
                        local = (
                            library
                            / "public_dependencies"
                            / file.relative_to(dependencies)
                        )
                        if not local.exists():
                            local.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(file, local)
                        prop.Set(Sdf.AssetPath(os.path.relpath(local, library)))
                connections = prop.GetConnections()
                if connections:
                    prop.SetConnections(
                        [path.ReplacePrefix(old, new) for path in connections]
                    )

    if not material.GetSurfaceOutput().HasConnectedSource():
        # Storm has no MDL support. Keep the original MDL output for RTX.
        values = {
            "OmniSurface_Glass": ((0.87, 0.95, 0.98), 0.14, 0.05, 0.0),
            "WebStandardClearBorosilicate": ((0.84, 0.93, 0.97), 0.14, 0.04, 0.0),
            "USD_Dark_Blue_Print_002": ((0.008, 0.055, 0.20), 1.0, 0.38, 0.0),
            "Material5_black": ((0.14, 0.14, 0.14), 1.0, 0.40, 0.45),
            "Material1_plastic_dark_blue": (
                (0.01688, 0.01688, 0.01688),
                1.0,
                0.48,
                0.0,
            ),
        }
        color, opacity, roughness, metallic = values[old.name]
        shader = UsdShade.Shader.Define(stage, new.AppendChild("PortablePreview"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*color)
        )
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.47)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )


class PublicLooks:
    def __init__(self, validation, library):
        self.dependencies = validation / DEPENDENCIES
        self.library = library
        self.stage = Usd.Stage.Open(str(validation / SCENE))
        self.flat = self.stage.Flatten(addSourceFileComment=False)
        self.transforms = UsdGeom.XformCache()
        shutil.copytree(
            self.dependencies / "materials", library / "public_dependencies/materials"
        )
        shutil.copy2(validation / "LICENSE", library / "LICENSE.public")

    def add(self, stage, kind):
        root = self.stage.GetPrimAtPath(f"/World/_scene/{SOURCE_PRIMS[kind]}")
        visual = UsdGeom.Xform.Define(stage, "/Asset/Official")
        visual.GetPrim().SetCustomDataByKey("source", f"{DATASET}/blob/main/{SCENE}")
        visual.GetPrim().SetCustomDataByKey("sourcePrim", str(root.GetPath()))
        UsdGeom.Scope.Define(stage, "/Asset/Official/Looks")
        layer = stage.GetRootLayer()
        fit = _fit(kind, self.transforms.GetLocalToWorldTransform(root))
        materials = {}
        for prim in Usd.PrimRange(root):
            image = UsdGeom.Imageable(prim)
            if not prim.IsA(UsdGeom.Mesh) or image.ComputeVisibility() == "invisible":
                continue
            if image.ComputePurpose() in {"guide", "proxy"}:
                continue
            binding, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if not binding:
                continue
            dest = visual.GetPath().AppendChild(prim.GetName())
            Sdf.CopySpec(self.flat, prim.GetPath(), layer, dest)
            mesh = stage.GetPrimAtPath(dest)
            for prop in mesh.GetProperties():
                if prop.GetName().startswith(
                    ("xformOp", "physics:", "physx", "material:binding")
                ):
                    mesh.RemoveProperty(prop.GetName())
            mesh.SetMetadata(
                "apiSchemas", Sdf.TokenListOp.CreateExplicit(["MaterialBindingAPI"])
            )
            UsdGeom.Xformable(mesh).AddTransformOp().Set(
                self.transforms.GetLocalToWorldTransform(prim) * fit
            )
            source_material = binding.GetPath()
            if source_material not in materials:
                mat = visual.GetPath().AppendPath(f"Looks/M{len(materials):02d}")
                _remap_material(
                    self.flat,
                    stage,
                    source_material,
                    mat,
                    self.library,
                    self.dependencies,
                )
                materials[source_material] = mat
            UsdShade.MaterialBindingAPI(mesh).Bind(
                UsdShade.Material.Get(stage, materials[source_material])
            )
        if not materials:
            raise ValueError(f"No render meshes extracted from {root.GetPath()}")
