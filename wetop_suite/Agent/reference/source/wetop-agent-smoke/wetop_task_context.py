"""Resolve the assigned WET-OP episode to its published task card."""
from pathlib import Path
import re


CARDS = Path(__file__).resolve().parents[1] / "wetop-task-rubric" / "references"
BODY = CARDS.parents[1] / "wetop-lift2-body" / "SKILL.md"
FLASK_TRANSFER = "task_01_pour_flask_to_cylinder"
TASK_NAME = re.compile(r"task_(?:[0-9]{2}|z[0-9]+)_[a-z0-9_]+")
SKILL_TOOL = {
    "type": "function", "name": "use_skill", "strict": False,
    "description": ("Read a skill on demand. wetop-task-rubric gives the assigned task's scoring criteria. "
                    "wetop-lift2-body describes the fingers, grasp approach and load verification. "
                    "Advances zero physics steps."),
    "parameters": {"type": "object", "required": ["name"], "additionalProperties": False,
                   "properties": {"name": {"type": "string", "enum": ["wetop-task-rubric", "wetop-lift2-body"]}}},
}


def task_reference(episode, *, local_validation=False):
    """Return the task ID and public reference text for an actual reset path."""
    parts = (episode or "").strip("/").split("/")
    names = {part for part in parts if TASK_NAME.fullmatch(part)}
    if len(names) != 1:
        return None, ""
    name = names.pop()
    card = CARDS / f"{name}.md"
    if not card.is_file():
        return None, ""
    text = card.read_text(encoding="utf-8").strip()
    if local_validation and parts[-3:] == [FLASK_TRANSFER, "validation_mixed_1", "000"]:
        extra = CARDS / "validation" / "task_01_seed000.md"
        text += "\n\n" + extra.read_text(encoding="utf-8").strip()
    return name, text


def use_skill(name, *, episode, local_validation=False, available_methods=None):
    if name == "wetop-lift2-body":
        instructions = BODY.read_text(encoding="utf-8").strip()
        if available_methods is not None:
            optional = {"robo.approach_grasp": "approach_grasp", "`move_to`": "move_to"}
            instructions = "\n\n".join(p for p in instructions.split("\n\n")
                if all(token not in p or method in available_methods for token, method in optional.items()))
        return {"skill": name, "instructions": instructions}
    if name != "wetop-task-rubric":
        raise ValueError("Unknown skill")
    task, reference = task_reference(episode, local_validation=local_validation)
    return {"skill": name, "instructions": (CARDS.parent / "SKILL.md").read_text(encoding="utf-8").strip(),
            "task_id": task, "task_reference": reference}
