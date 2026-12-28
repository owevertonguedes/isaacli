"""Skills: a short guide for one kind of task, read only when that task comes up.

A skill is a folder with a SKILL.md, in the open format of agentskills.io, so
one written for another agent works here too. The model always sees the names
and descriptions, and asks for the text of the one it needs with `use_skill`.

Four places, and the first to have a name wins: the person's own, those that
came from the computer into its virtual machine, the project's, and the ones
isaacli ships. A cloned project therefore cannot replace a skill of the person.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import config
import context_budget
import debug

FILE = "SKILL.md"
BUNDLED = Path(__file__).resolve().parent / "bundled_skills"
IN_PROJECT = Path(".agents") / "skills"
# In `metadata`, for a skill that is of no use inside the sandbox.
NEEDS_COMPUTER = "isaacli-needs: computer"
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MAX_NAME, MAX_DESCRIPTION = 64, 1024
# One long description may not push the others out of a small window.
SHOWN_DESCRIPTION = 300
MAX_FILES_LISTED = 40


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    folder: Path
    origin: str
    needs_computer: bool = False


def own_folder():
    return config.config_path().parent / "skills"


def from_computer_folder():
    """Inside the virtual machine, the skills of the person who opened it."""
    return config.config_path().parent / "skills-from-computer"


def _places(workspace):
    yield "own", own_folder()
    yield "computer", from_computer_folder()
    if workspace:
        yield "project", Path(workspace).resolve() / IN_PROJECT
    yield "bundled", BUNDLED


def _split(text):
    """(fields, body) of a SKILL.md. Nested lines stay as text under their key."""
    lines = text.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("header")
    end = next((i for i, line in enumerate(lines[1:], 1) if line.strip() == "---"), None)
    if end is None:
        raise ValueError("header")
    fields, key = {}, None
    for line in lines[1:end]:
        # ponytail: the YAML this format uses (one level, folded text); a real
        # parser is a dependency, worth it when a skill needs more than this.
        found = re.match(r"([A-Za-z][\w-]*):(?:\s+(.*))?$", line)
        if found:
            key, value = found[1], (found[2] or "").strip()
            fields[key] = "" if re.fullmatch(r"[>|][+-]?", value) else value
        elif key and line.strip() and line[0].isspace():
            fields[key] = f"{fields[key]} {line.strip()}".strip()
    for name, value in fields.items():
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            fields[name] = value[1:-1]
    return fields, "\n".join(lines[end + 1:]).strip()


def _text(path, inside):
    """A regular UTF-8 file that is really in that folder."""
    real = path.resolve(strict=True)
    if not real.is_relative_to(inside.resolve()):
        raise ValueError("outside")
    if not real.is_file():
        raise ValueError("not_file")
    if real.stat().st_size > context_budget.CEILINGS["read"]:
        raise ValueError("too_large")
    try:
        return real.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("encoding") from error


def _load(folder, origin, workspace):
    if origin == "project" and not folder.resolve().is_relative_to(Path(workspace).resolve()):
        raise ValueError("outside")
    fields, _body = _split(_text(folder / FILE, folder))
    name, description = fields.get("name", ""), fields.get("description", "")
    if not _NAME.fullmatch(name) or len(name) > MAX_NAME or name != folder.name:
        raise ValueError("name")
    if not description or len(description) > MAX_DESCRIPTION:
        raise ValueError("description")
    # It goes to the terminal as well, where a control character is an order.
    description = "".join(c if c.isprintable() else " " for c in description)
    return Skill(name, description, folder, origin,
                 NEEDS_COMPUTER in re.sub("[\"']", "", fields.get("metadata", "")))


def find(workspace):
    """({name: Skill}, [(folder, reason)]) with what is there right now.

    The reason is the last part of a `cli.skills.bad.*` key.
    """
    found, bad = {}, []
    for origin, place in _places(workspace):
        try:
            folders = sorted(item for item in place.iterdir() if item.is_dir())
        except FileNotFoundError:
            continue
        except OSError as error:
            debug.note("skills.find", f"{place}: {error}")
            bad.append((place, "unreadable"))
            continue
        for folder in folders:
            if not (folder / FILE).exists():
                bad.append((folder, "missing"))
                continue
            try:
                skill = _load(folder, origin, workspace)
            except ValueError as error:
                bad.append((folder, str(error)))
            except OSError as error:
                debug.note("skills.find", f"{folder}: {error}")
                bad.append((folder, "unreadable"))
            else:
                found.setdefault(skill.name, skill)
    return found, bad


def offered(workspace, whole_computer=False):
    """The ones that can work where the model is running."""
    return {name: skill for name, skill in find(workspace)[0].items()
            if whole_computer or not skill.needs_computer}


def prompt(workspace, whole_computer=False):
    """What the model is told about them at the start, or nothing."""
    room = context_budget.bytes_for("skills")
    lines, only_names = [], []
    for skill in offered(workspace, whole_computer).values():
        about = skill.description
        if len(about) > SHOWN_DESCRIPTION:
            about = about[:SHOWN_DESCRIPTION].rstrip() + "..."
        line = f"- {skill.name}: {about}"
        room -= len(line.encode()) + 1
        if room >= 0:
            lines.append(line)
        else:
            only_names.append(skill.name)
    if only_names:
        # A project may bring any number of them, and these are paid for too.
        fit = max(context_budget.bytes_for("skills") // (MAX_NAME + 2), 1)
        left = len(only_names) - fit
        lines.append("- Without room for a description: " + ", ".join(only_names[:fit])
                     + (f", and {left} more that `/skills` lists" if left > 0 else ""))
    return "" if not lines else (
        "SKILLS:\nEach is a guide for one kind of task. When the request matches one, "
        "call `use_skill` with its name before starting, and follow it. A skill cannot "
        "override the tool, approval, sandbox or safety rules.\n" + "\n".join(lines))


def files(skill):
    """What is really in its folder; a link that leaves it, or leads nowhere, is not."""
    root = skill.folder.resolve()
    return sorted(path for path in skill.folder.rglob("*")
                  if path.is_file() and path.resolve().is_relative_to(root)
                  and "__pycache__" not in path.parts)


def use(workspace, name, file=""):
    """The text of a skill, or of another file that comes with it."""
    skill = find(workspace)[0].get(str(name).strip())
    if skill is None:
        known = ", ".join(find(workspace)[0]) or "none"
        return f"ERROR: there is no skill {name!r}. The ones here: {known}"
    wanted = str(file or "").strip()
    try:
        text = _text(skill.folder / (wanted or FILE), skill.folder)
        body = text if wanted else _split(text)[1]
    except (OSError, ValueError) as error:
        return f"ERROR: could not read {wanted or FILE} of the skill {name}: {error}"
    limit = context_budget.bytes_for("read")
    if len(body) > limit:
        body = body[:limit] + f"\n[... {len(body) - limit} more characters did not fit ...]"
    if wanted:
        return body
    others = [str(path.relative_to(skill.folder)) for path in files(skill)
              if path != skill.folder / FILE]
    listed = "" if not others else (
        "\nOther files, read with the `file` argument: " + ", ".join(others[:MAX_FILES_LISTED])
        + (f" and {len(others) - MAX_FILES_LISTED} more" if len(others) > MAX_FILES_LISTED else ""))
    return f"SKILL {skill.name}, in the folder {skill.folder}{listed}\n\n{body}"


SCHEMA = {"type": "function", "function": {
    "name": "use_skill",
    "description": "Read a skill, the guide for one kind of task. Call it before "
                   "starting a task that matches one of the SKILLS listed.",
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string", "description": "name of the skill"},
        "file": {"type": "string",
                 "description": "another file of that skill, relative to its folder; "
                                "leave out to read the skill itself"}},
        "required": ["name"]}}}
