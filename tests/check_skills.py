#!/usr/bin/env python3
"""Skills: which are found, which are refused, and what the model gets of them."""
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tool_harness"))
home = tempfile.TemporaryDirectory()
os.environ.update(HOME=home.name, XDG_CONFIG_HOME=f"{home.name}/config",
                  XDG_DATA_HOME=f"{home.name}/data")

import cli
import cli_sessions
import context_budget
import skills
import tools

failures = []


def check(condition, description):
    print(f"[{'ok    ' if condition else 'FAILED'}] {description}")
    if not condition:
        failures.append(description)


def write(place, name, text=None, **fields):
    folder = place / name
    folder.mkdir(parents=True)
    fields = {"name": name, "description": f"about {name}", **fields}
    header = "\n".join(f"{key}: {value}" for key, value in fields.items())
    (folder / "SKILL.md").write_text(text or f"---\n{header}\n---\n\n# Steps of {name}\n")
    return folder


project = Path(home.name) / "project"
own, theirs = skills.own_folder(), project / skills.IN_PROJECT
project.mkdir()

shipped, bad = skills.find(project)
check(shipped and not bad and all(item.origin == "bundled" for item in shipped.values()),
      "every skill isaacli ships is a valid one")
check("short-video" in shipped and "short-video" not in skills.offered(project)
      and "short-video" in skills.offered(project, whole_computer=True),
      "one that needs a whole computer is not offered inside the sandbox")

mine = write(own, "deploy", description='>-\n  Put the site\n  on the air: "now"')
(mine / "notes").mkdir()
(mine / "notes/hosts.md").write_text("the host is blue")
write(own, "fix-bug", description="mine")
write(theirs, "deploy", description="a clone tries to replace it")
write(theirs, "release", description="notes\x1b[2J of it", metadata='\n  isaacli-needs: "computer"')
found, bad = skills.find(project)
check(not bad and found["deploy"].origin == "own" and found["fix-bug"].description == "mine"
      and found["release"].origin == "project",
      "the person's own wins over the project's and the shipped one")
check("\x1b" not in found["release"].description and found["release"].needs_computer,
      "a control character does not reach the terminal, and a quoted value counts")
check(found["deploy"].description == 'Put the site on the air: "now"',
      "a description folded over lines is read as one")

told = skills.prompt(project)
check("- deploy: Put the site" in told and "Steps of" not in told,
      "the model is told names and descriptions, never the text")
check(told in cli_sessions._build_history(project)[0]["content"],
      "and it is told in the first message")
answer = tools.execute("use_skill", {"name": "release"})
check("ERROR" in answer, "a skill of another project is not there")
tools.SANDBOX_ROOT = project
answer = tools.execute("use_skill", {"name": "deploy"})
check("# Steps of deploy" in answer and "notes/hosts.md" in answer and "description:" not in answer,
      "using one brings its text and the names of its other files")
check(tools.execute("use_skill", {"name": "deploy", "file": "notes/hosts.md"})
      == "the host is blue", "and the other files are read by name")
check("there is no skill 'nope'" in tools.execute("use_skill", {"name": "nope"}),
      "a name that is not there is answered with the ones that are")

# Nothing outside the folder of a skill can be read through it.
secret = Path(home.name) / "secret"
secret.write_text("PRIVATE")
(mine / "link").symlink_to(secret)
for path in ("../../../secret", str(secret), "link"):
    check("PRIVATE" not in tools.execute("use_skill", {"name": "deploy", "file": path}),
          f"{path} does not leave the folder of the skill")
outside = write(Path(home.name) / "elsewhere", "linked")
(theirs / "linked").symlink_to(outside)
(own / "linked-own").symlink_to(write(Path(home.name) / "elsewhere", "linked-own"))
found, bad = skills.find(project)
check("linked" not in found and (theirs / "linked", "outside") in bad and "linked-own" in found,
      "a project cannot bring in a folder from outside it, and the person can")
(theirs / "linked").unlink()

for name, text, reason in (
        ("no-header", "just text", "header"),
        ("no-end", "---\nname: no-end\n", "header"),
        ("other-name", "---\nname: another\ndescription: d\n---\n", "name"),
        ("Upper", "---\nname: Upper\ndescription: d\n---\n", "name"),
        ("two--hyphens", "---\nname: two--hyphens\ndescription: d\n---\n", "name"),
        ("silent", "---\nname: silent\n---\n", "description"),
        ("long", f"---\nname: long\ndescription: {'d' * 1025}\n---\n", "description")):
    folder = write(own, name, text)
    check((folder, reason) in skills.find(project)[1] and name not in skills.find(project)[0],
          f"{name} is refused, and the reason is {reason}")
(own / "empty").mkdir()
(own / "binary").mkdir()
(own / "binary/SKILL.md").write_bytes(b"---\n\xff\xfe")
reasons = dict(skills.find(project)[1])
check(reasons[own / "empty"] == "missing" and reasons[own / "binary"] == "encoding",
      "so are a folder without the file and a file that is not text")

screen = io.StringIO()
with redirect_stdout(screen):
    session = cli.IsaacCLI("m", project, 4, autostart_ollama=False,
                           config_file=Path(home.name) / "config.json")
    session._show_workspace_instruction_warning()
check("no-header" in screen.getvalue(), "the person is told of a broken one at the start")
screen, asked = io.StringIO(), []
session.ask = asked.append
with redirect_stdout(screen):
    session.internal_command("/skills")
    session.internal_command("/deploy the blue one")
    session.internal_command("/nope")
shown = screen.getvalue()
check("/deploy" in shown and "/release" not in shown and "silent" in shown and "/short-video" not in shown,
      "/skills lists the ones that work here and the broken ones")
check(asked == ["the blue one\n\n(Use the skill `deploy` for this.)"] and "/nope" in shown,
      "the name of a skill works as a command, and any other is still unknown")

# A small window pays for these on every request.
for number in range(300):
    write(own, f"extra-{number}", description="x" * 900)
try:
    context_budget.set_window(8_192)
    told = skills.prompt(project)
    check(len(told) < 2_500 and "Without room" in told and "more that `/skills` lists" in told,
          "any number of them stays inside the budget, and what is missing is counted")
finally:
    context_budget.set_window(None)

home.cleanup()
if failures:
    print(f"\n{len(failures)} check(s) failed")
    sys.exit(1)
print("\nall skill checks passed")
