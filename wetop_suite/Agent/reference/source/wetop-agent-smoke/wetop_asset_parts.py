"""Read-only lookup of authored CAD parts, shared by WET-OP tasks."""
import json
import re
from functools import cache
from pathlib import Path


CATALOG = Path(__file__).with_name("wetop-asset-parts.json")
PAGE = 8
FRAME = ("Metres in native CAD XYZ axes, origin at the centre of the template's visual-mesh bounds. "
         "Part center_m is its bounding-box centre. A rigid_body path of '.' designates the shared asset root. "
         "Authored design fields retain their original units and frame.")
ASSET_TOOL = {
    "type": "function", "name": "lookup_asset_parts", "strict": False,
    "description": ("Look up a static CAD template and its named parts, materials, design fields or joints. "
                    "Use an instrument name in English or Chinese, then an exact template ID if ambiguous. "
                    "Part accepts English keywords or a USD name. Compare with the current RGB before acting."),
    "parameters": {
        "type": "object", "required": ["asset"], "additionalProperties": False,
        "properties": {
            "asset": {"type": "string", "description": "Object or robot name, or returned template ID."},
            "part": {"type": "string", "description": "Optional part name or terms. Omit to browse the assembly."},
            "offset": {"type": "integer", "minimum": 0, "description": "Use next_offset to see the next page."},
        },
    },
}


@cache
def _catalog():
    try:
        data = json.loads(CATALOG.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("The static CAD catalog could not be loaded") from exc
    if data.get("version") != 1:
        raise ValueError("Unsupported asset catalog version")
    return data["assets"]


# Query aliases only. Results always carry the names and fields from the source.
PART_ALIASES = {"启动按钮": "start button", "按钮": "button", "旋钮": "knob", "把手": "handle",
                "铰链": "hinge", "转子": "rotor", "称量盘": "weighing pan", "孔径": "hole diameter",
                "孔距": "hole pitch", "孔板": "perforated shelf", "喷嘴": "nozzle", "筒口": "rim",
                "瓶口": "rim", "刻度": "grad", "底座": "base", "加热区": "heating zone"}


def tokens(text):
    text = re.sub(r"m[lL]\b", "ml", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[a-z]+|\d+|[\u3400-\u9fff]+", text.lower())
    common = {"erlenmeyer": "conical", "holes": "hole", "slots": "slot", "joints": "joint",
              "buttons": "button", "knobs": "knob", "pipettes": "pipette", "graduations": "grad"}
    return {str(int(word)) if word.isdecimal() else common.get(word, word) for word in words}


def matches(query, fields):
    have = tokens(fields)
    # The inventory supplies Chinese object names as phrases rather than tokenized words.
    return all(word in have or (re.search(r"[\u3400-\u9fff]", word) and word in fields)
               for word in query)


def part_text(part):
    design = part.get("design", {})
    return " ".join([part["name"], part["path"], *part.get("materials", []),
                     *(f"{k} {v}" for k, v in design.items()), part.get("joint_type", ""),
                     part.get("type", ""), part.get("body0", ""), part.get("body1", "")])


def matching_models(asset):
    models = _catalog()
    exact = [m for m in models if asset.strip().lower() == m["id"]]
    query = tokens(asset)
    if exact or not query:
        return exact
    candidates = []
    for model in models:
        labels = model.get("authored", {})
        fields = " ".join([model["id"], model["name_zh"], labels.get("category", ""),
                           labels.get("asset:description", "")])
        if matches(query, fields):
            candidates.append(model)
    return candidates


def lookup_asset_parts(asset, part="", offset=0):
    if not isinstance(asset, str) or not asset.strip() or len(asset) > 160:
        raise ValueError("Supply a short asset name or an exact template ID")
    if not isinstance(part, str) or len(part) > 160 or type(offset) is not int or offset < 0:
        raise ValueError("Part must be a short string and offset a nonnegative integer")
    query = tokens(asset)
    part = part.strip()
    terms = tokens(PART_ALIASES.get(part, part))
    if not query or (part and not terms):
        raise ValueError("Use a name or part keyword containing letters or digits")
    candidates = matching_models(asset)
    if not candidates:
        return {"status": "asset_not_found", "matching_templates": 0}
    found = [(m, [p for p in m["parts"] if not terms or matches(terms, part_text(p))]) for m in candidates]
    if not any(parts for _, parts in found):
        ids = [m["id"] for m in candidates]
        return {"status": "part_not_found", "matching_parts": 0, "template_ids": ids[offset:offset + PAGE],
                "next_offset": offset + PAGE if len(ids) > offset + PAGE else None}
    if len(found) > 1:
        # A better-labelled prop of the same class may have different geometry.
        # Keep even the variants with no authored match so the caller can distinguish them in RGB.
        found.sort(key=lambda pair: not pair[1])
        rows = [{"id": m["id"], "name_zh": m["name_zh"], "source_role": m["source_role"],
                 "matching_parts": len(parts), "sample_names": [p["name"] for p in parts[:3]]}
                for m, parts in found[offset:offset + PAGE]]
        return {"status": "choose_template", "matching_templates": len(found), "templates": rows,
                "next_offset": offset + PAGE if len(found) > offset + PAGE else None}
    model, parts = found[0]
    result = {"status": "ok", "template": {k: v for k, v in model.items() if k != "parts"},
              "total_parts": len(model["parts"]), "matching_parts": len(parts),
              "parts": parts[offset:offset + PAGE],
              "next_offset": offset + PAGE if len(parts) > offset + PAGE else None}
    if "size_m" in model:
        result["frame"] = FRAME
    return result
