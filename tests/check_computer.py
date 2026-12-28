#!/usr/bin/env python3
"""Offline checks for `isaacli agent` and the virtual machine it works in.

The tools are unconfined by design, so the first thing proved is where they
refuse to exist. No model is ever reached from here, and the only commands the
shell tool is given are echo, sleep and head. The machine itself is libvirt's
and is not started.
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import types
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tool_harness"))

import agent
import cli
import cli_vm
import computer
import config
import context_budget
import tools

failures = []


def check(condition, description):
    print(f"[{'ok    ' if condition else 'FAILED'}] {description}")
    if not condition:
        failures.append(description)


def offered():
    return {item["function"]["name"] for item in tools.SCHEMA}


root = Path(tempfile.mkdtemp(prefix="isaacli-computer-"))
tools.SANDBOX_ROOT = root

# --- where it refuses to exist -------------------------------------------------

computer.MARKER = root / "marker"
before = offered()
try:
    computer.enable(True)
    refused = False
except PermissionError:
    refused = True
check(refused and offered() == before and "shell" not in tools.IMPLS,
      "without the machine's marker no unconfined tool is registered")

# If the refusal ever broke, this stops the run before any session exists.
real_cli, cli.IsaacCLI = cli.IsaacCLI, None
with redirect_stdout(io.StringIO()) as screen:
    try:
        code = cli.main(["agent", "hello"])
    except TypeError:
        code = "went on"
cli.IsaacCLI = real_cli
check(code == 1 and "isaacli vm create" in screen.getvalue(),
      f"`isaacli agent` outside the machine stops and says how to build it ({code})")

computer.MARKER.write_text("x")
real_run = subprocess.run
subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 1)
marker_only = computer.refusal()
subprocess.run = real_run
check(marker_only is not None, "the marker alone is not enough: it must be a virtual machine")

# --- what the model is offered inside it ----------------------------------------

computer.refusal = lambda: None
computer.enable(True)
check({"shell", "screenshot", "mouse", "keyboard", "browser_open"} <= offered()
      and not {"run_command", "fetch_url"} & offered(),
      "inside it the shell, the screen and the browser replace the confined command")
check(all(name in tools.IMPLS for name in offered()), "every tool offered can be called")
computer.enable(False)
check("shell" in offered() and not {"screenshot", "mouse", "keyboard"} & offered(),
      "a model that cannot see is not offered the screen")
check("mouse" not in tools.IMPLS,
      "and a call to it from the older conversation is refused")
computer.enable(True)
check(len(offered()) == len(tools.SCHEMA), "enabling twice offers each tool once")

# --- the shell --------------------------------------------------------------------

result = tools.execute("shell", json.dumps({"cmd": "echo a | tr a b; exit 3"}))
check("\nb\n" in result and result.endswith("(exit code: 3)"),
      "a pipe runs and the exit code comes back")
check(not cli._changing_tool_succeeded("shell", "", result), "a non-zero exit is a failure")
result = computer.shell("echo FIRST; timeout 0.5 python3 -u -c 'for i in range(10**7): "
                        "print(i)' & sleep 0.15; echo STARTED")
check("\nFIRST\n" in result,
      "a program printing in the background does not write over what came before it")
started = time.monotonic()
result = computer.shell("sleep 8 &")
check(time.monotonic() - started < 5 and "(exit code: 0)" in result,
      "a program left in the background does not hold the answer")
started = time.monotonic()
result = computer.shell("sleep 9.73 | cat", timeout=1)
alive = subprocess.run(["pgrep", "-fx", "sleep 9.73"], stdout=subprocess.DEVNULL,
                       check=False).returncode == 0
check("TIMED OUT" in result and time.monotonic() - started < 5 and not alive,
      "a command past its time ends with everything it started")

# A loop that only grows, as a model once wrote it. The ceiling is lowered so
# the test proves the kill without filling the machine that runs it.
real_ceiling = computer._memory_ceiling
check(0 < real_ceiling() < os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
      "the ceiling is read from the memory of this machine")
if computer._can_cap_memory():
    computer._memory_ceiling = lambda: 200 << 20
    started = time.time()
    result = computer.shell(
        "sleep 30 & echo pid=$!; python3 -c 'x = []\nwhile True: x.append(bytearray(b\"x\") * (1 << 20))'", timeout=60)
    computer._memory_ceiling = real_ceiling
    left = int(result.split("pid=")[-1].split()[0])
    alive = Path(f"/proc/{left}").exists()
    if alive:
        os.kill(left, 15)
    check("was killed" in result and "200 MiB" in result and time.time() - started < 50,
          f"a command that never stops allocating is killed at the ceiling, and says so ({result[-160:]!r})")
    check(alive, "a program the same command left running survives that")
else:
    check("no memory ceiling" in computer.shell("true"),
          "a machine that cannot cap memory says so with the command")

result = computer.shell("head -c 3000000 /dev/zero | tr '\\0' x; echo END")
check(len(result) < 60_000 and "END" in result and "left out" in result,
      f"three megabytes of output reach the model cut, with the end kept ({len(result)})")
left_out = int(result.split("[... ")[1].split()[0])
check(left_out == 3_000_004 - computer.context_budget.CEILINGS["command_output"],
      f"the note counts every byte that was cut, once ({left_out})")

# --- pictures ---------------------------------------------------------------------

messages = [{"role": "user", "content": "hi"}] + [
    {"role": "tool", "tool_call_id": str(n), "content": f"s{n}",
     "_image": f"data:image/jpeg;base64,{n}"} for n in range(5)]
sent = agent._messages_for_openai(messages)
shown = [m["content"][1]["image_url"]["url"][-1] for m in sent
         if isinstance(m["content"], list)]
check(shown == ["2", "3", "4"], f"only the last screens are sent ({shown})")
check(all(not key.startswith("_") for m in sent for key in m), "no private key is sent")
check(agent.estimate_tokens(messages) >= 5 * agent.IMAGE_TOKENS,
      "a picture counts against the window")

answers = [{"role": "assistant", "content": "", "tool_calls": [
    {"id": "1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}]},
    {"role": "assistant", "content": "done"}]
seen = []


def fake_api(model, msgs, **keywords):
    seen.append(agent._messages_for_openai(msgs))
    return dict(answers[len(seen) - 1])


def fake_screenshot():
    computer._images[:] = ["data:image/jpeg;base64,AAAA"]
    return "OK: the screen"


tools.IMPLS["screenshot"] = fake_screenshot
real_api, agent.call_api = agent.call_api, fake_api
agent.run("look", "m", verbose=False, provider={"provider": "openai_compatible"}, history=[])
agent.call_api = real_api
last = seen[-1][-1]
check(isinstance(last["content"], list) and last["content"][1]["type"] == "image_url"
      and last["content"][0]["text"].startswith("OK: the screen"),
      "the picture a tool took reaches the model with that tool's answer")
check(computer.take_image() is None, "and it is attached once")

try:
    from PIL import Image
except ImportError:
    # Pillow is only installed inside the machine. A stand-in with the same
    # three members keeps the arithmetic checked everywhere.
    class Image:
        def __init__(self, size):
            self.size, (self.width, self.height) = size, size

        def new(_mode, size):
            return Image(size)

        def resize(self, size):
            return Image(size)

        def convert(self, _mode):
            return self

        def save(self, *_arguments, **_keywords):
            pass
computer._keep(Image.new("RGB", (2560, 1440)))
check(computer.take_image().startswith("data:image/jpeg;base64,"), "the screen leaves as a picture")
clicked = []
computer.SETTLE_SECONDS = 0
computer.screenshot = lambda: "OK: the screen"
real_x, computer._x = computer._x, lambda *a: clicked.append(a) or "1920 1080"
computer.mouse("click", 38, 125)
corner = computer.mouse("move", 1000, 1000)
moves = [call[-2:] for call in clicked if call[1] == "mousemove"]
before = len(clicked)
off = computer.mouse("click", 1200, 5)
computer._x = real_x
check(moves == [("73", "135"), ("1919", "1079")],
      f"a point from 0 to 1000 lands on the real pixel ({moves})")
check(off.startswith("ERROR") and len(clicked) == before,
      "a point off the screen is refused and nothing is clicked")

# --- the machine --------------------------------------------------------------------

remote = {"base_url": "https://x.modal.direct/v1", "credential": "modal"}
local = {"base_url": "http://127.0.0.1:8081/v1", "autostart": {}}
data = {"default_profile": "local", "profiles": {
    "local": local, "blind": remote, "seeing": {**remote, "vision": True}}}
check(cli_vm.pick_profile(data) == "seeing",
      "the machine gets a model it can reach, one that sees first")
for wanted, stored in (("local", data), (None, {"profiles": {"local": local}})):
    try:
        cli_vm.pick_profile(stored, wanted)
        stopped = False
    except RuntimeError:
        stopped = True
    check(stopped, f"a model on this computer is refused ({wanted or 'the only one'})")

handed = []
real = (config.load, config.load_secret, cli_vm._ssh, cli_vm._checkout, cli_vm._holds_a_card)
config.load = lambda *a: data
config.load_secret = lambda name, *a: f"secret of {name}"
cli_vm._ssh = lambda *command: ["true"]
cli_vm._checkout, cli_vm._holds_a_card = lambda: b"", lambda: False
subprocess.run = lambda command, **k: (
    handed.append(k.get("input")) or subprocess.CompletedProcess(command, 0, "", ""))
with redirect_stdout(io.StringIO()):
    cli_vm.update("seeing")
subprocess.run = real_run
(config.load, config.load_secret, cli_vm._ssh, cli_vm._checkout,
 cli_vm._holds_a_card) = real
taken = next(json.loads(item) for item in handed if item and b"config.json" in str(item).encode())
check(list(taken["config.json"][1]["profiles"]) == ["seeing"]
      and taken["secrets.json"][1] == {"modal": "secret of modal"},
      "only the chosen profile and its own key go into the machine")

# The model used here goes in with its server and its weights, by the real commands.
with tempfile.TemporaryDirectory() as folder:
    pc, inside = Path(folder, "pc"), Path(folder, "inside")
    ours = pc / ".local/share/isaacli"
    for name in ("engine/server", "engine/lib/x.so", "models/a[1]-00001-of-00002.gguf",
                 "models/a[1]-00002-of-00002.gguf", "vm/key", "cli_sessions/private.jsonl"):
        (ours / name).parent.mkdir(parents=True, exist_ok=True)
        (ours / name).write_text(name)
    inside.mkdir()
    weights = str(ours / "models/a[1]-00001-of-00002.gguf")
    here = {"default_profile": "mine", "language": "pt-BR", "profiles": {"mine": {
        "base_url": "http://127.0.0.1:1/v1", "weights": weights, "autostart": {
            "cmd": [str(ours / "engine/server"), "-m", weights, "-dev", "Vulkan1"]}}}}

    def bringing(card=True):
        screen = io.StringIO()
        shell = {"cwd": inside, "env": {**os.environ, "HOME": str(inside)}, "check": False}
        with patch.object(config, "load", lambda *a: here), \
                patch.object(cli_vm.Path, "home", lambda: pc), \
                patch.object(cli_vm.local_models, "data_dir", lambda *a: ours), \
                patch.object(cli_vm, "_holds_a_card", lambda: card), \
                patch.object(cli_vm, "_network_card", lambda: "aa"), \
                patch.object(cli_vm, "_run"), \
                patch.object(cli_vm, "_ssh", lambda c: [
                    "env", f"HOME={inside}", "bash", "-c", c]), \
                patch.object(cli_vm, "_guest", lambda c, **k: subprocess.run(
                    ["bash", "-c", c], capture_output=True, text=True,
                    **{**shell, **k})), redirect_stdout(screen):
            return cli_vm._sync_model(), screen.getvalue()

    changed, _said = bringing()
    there = inside / ".local/share/isaacli"
    came = sorted(str(p.relative_to(there)) for p in there.rglob("*") if p.is_file())
    check(changed and len(came) == 4 and not (there / "vm").exists()
          and not (there / "cli_sessions").exists(),
          f"the server and every part of the weights go in, and nothing else: {came}")
    stored = inside / ".config/isaacli/config.json"
    copied = json.loads(stored.read_text())
    command = copied["profiles"]["mine"]["autostart"]["cmd"]
    check(copied["default_profile"] == "mine" and "-dev" not in command
          and command[0] == "/home/isaac/.local/share/isaacli/engine/server"
          and str(pc) not in stored.read_text(),
          "the profile points at the machine's own folders and card")
    check(bringing() == (False, ""), "the same model is not copied twice")
    (ours / "engine/server").write_text("SERVER newer")
    copied["profiles"]["theirs"] = {"model": "x"}
    copied["default_profile"] = "theirs"
    stored.write_text(json.dumps(copied))
    check(bringing()[0] and "theirs" in json.loads(stored.read_text())["profiles"]
          and json.loads(stored.read_text())["default_profile"] == "mine"
          and (there / "engine/server").read_text() == "SERVER newer",
          "the model used here wins, and what was configured inside is kept")
    before = stored.read_text()
    changed, said = bringing(card=False)
    check(not changed and "mine" in said and stored.read_text() == before,
          "without a card the machine keeps its model, and the person is told")

asked = []
real_in, computer._in_browser = computer._in_browser, lambda work: asked.append(work)
opened = []


class Tab:
    def bring_to_front(self):
        pass

    def goto(self, url, **_keywords):
        opened.append(url)


for address in ("example.com/?next=http://other.org", "localhost:8000/x", "about:blank",
                "http://a.b", "data:text/html,hi", "127.0.0.1:3000"):
    computer.browser_open(address)
    asked.pop()(Tab())
computer._in_browser = real_in
check(opened == ["https://example.com/?next=http://other.org", "http://localhost:8000/x",
                 "about:blank", "http://a.b", "data:text/html,hi", "http://127.0.0.1:3000"],
      f"an address gets the scheme it is missing, and only then ({opened})")



# What the browser says of a page: all of it once, then only what changed. The
# frame stands for the script that runs in Chrome.
class Frame:
    known, items, text = None, [], ""

    def evaluate(self, script, arguments=None):
        if script is computer.READ_PAGE:
            self.known = arguments[1]
            return {"items": self.items, "text": self.text, "next": len(self.items) + 1}
        return self.known


frame = Frame()
page = types.SimpleNamespace(frames=[frame], main_frame=frame, url="http://shop",
                             title=lambda: "Shop", context=types.SimpleNamespace(pages=[1]))
frame.items = [[n, f'[{n}] button "Add {n}"'] for n in range(1, 201)]
frame.text = "\n".join(f"Item {n} costs {n}" for n in range(1, 1001)) + "\nCart: 0"
context_budget.set_window(32_768)
first = computer._describe(page)
check('[150] button' in first and '[151] button' not in first and "part=2" in first
      and "Cart: 0" not in first, "a long page comes in parts, and says how to go on")
last = computer._describe(page, part=2)
check('[151] button "Add 151"' in last and "Cart: 0" in last and "part=3" not in last,
      "and its last part has what the first left out")
check(computer._describe(page, part=9).startswith("ERROR"), "a part that is not there is refused")
found = computer._describe(page, find="costs 900")
check("Item 899" in found and "Item 900" in found and "Item 1 " not in found,
      "searching reaches past what fits, and brings only that")
check("Nothing on this page" in computer._describe(page, find="zebra"),
      "words that are not there are said not to be there")
frame.items[3] = [4, '[4] button "Added"']
del frame.items[7]
frame.text = frame.text.replace("Cart: 0", "Cart: 1")
told = computer._describe(page, acted=True)
check(all(part in told for part in ('[4] button "Added"', "Gone: 8", "-Cart: 0", "+Cart: 1"))
      and "[5]" not in told and len(told) * 10 < len(first),
      "after an action only what changed is told")
check("Nothing on the page changed" in computer._describe(page, acted=True),
      "an action that did nothing is told as that")
for mark in (None, "", "from a page visited before"):
    frame.known = mark
    check("Item 1 costs 1" in computer._describe(page, acted=True),
          f"a document this reading did not mark is read whole ({mark!r})")
other = types.SimpleNamespace(**{**vars(page), "url": "http://other"})
check("Item 1 costs 1" in computer._describe(other, acted=True),
      "so is another tab, whose numbers are its own")
context_budget.set_window(None)

# The instructions name the tools, so they follow a model that stops seeing.
computer.enable(True)
session = cli.IsaacCLI("m", root, 4, autostart_ollama=False,
                       config_file=root / "session-config.json")
session.history[0]["content"] += "old"
session.provider = {**session.provider, "vision": False}
session.ensure_ollama = lambda *_a, **_k: True
real_agent_run, cli.agent.run = cli.agent.run, lambda *_a, **_k: {"final": "ok"}
with redirect_stdout(io.StringIO()):
    session.ask("hello")
cli.agent.run = real_agent_run
check(computer.BLIND_KNOWLEDGE in session.history[0]["content"]
      and "screenshot" not in session.history[0]["content"],
      "a model that cannot see is told so, even in a conversation already open")

with tarfile.open(fileobj=io.BytesIO(cli_vm._checkout())) as archive:
    inside = archive.getnames()
tracked = subprocess.run(["git", "-C", str(HERE.parent), "ls-files"], check=True,
                         capture_output=True, text=True).stdout.splitlines()
check("tool_harness/computer.py" in inside and set(inside) <= set(tracked),
      f"the copy of the program carries tracked files only ({len(inside)})")

real_run_vm, cli_vm._run = cli_vm._run, lambda *a, **k: subprocess.CompletedProcess(
    a, 0, "ipv4 192.168.122.90/24\nipv4 192.168.122.91/24\n", "")
real_connect = cli_vm.socket.create_connection


def only_the_second(address, timeout=None):
    if address[0].endswith(".90"):
        raise OSError("No route to host")
    return io.BytesIO()


cli_vm.socket.create_connection = only_the_second
found = cli_vm._address()
cli_vm.socket.create_connection, cli_vm._run = real_connect, real_run_vm
check(found == "192.168.122.91", f"of two addresses the one that answers is used ({found})")

commands = []


def off_until_started(*command, **keywords):
    commands.append(command[:2])
    on = ("virsh", "start") in commands
    return subprocess.CompletedProcess(command, 0, "running\n" if on else "shut off\n", "")


real_guest, cli_vm._guest = cli_vm._guest, lambda *a, **k: subprocess.CompletedProcess(a, 0)
cli_vm._run = off_until_started
answered = cli_vm._answers()() and cli_vm._answers()()
cli_vm._run, cli_vm._guest = real_run_vm, real_guest
check(answered and commands.count(("virsh", "start")) == 1,
      "a machine left off by its own reboot is turned on again, once")

# With a fixed amount it froze a busy computer and wasted a large one, so what is
# measured here is what libvirt is told for several computers.
def turning_on(total, free, card=False, states=()):
    told, states = [], list(states)

    def libvirt(*command, **_keywords):
        told.append(" ".join(command[1:]))
        text = ("<hostdev mode='subsystem'>" if card else "<domain>"
                ) if command[1] == "dumpxml" else (states.pop(0) if states else "shut off\n")
        return subprocess.CompletedProcess(command, 0, text, "")

    screen = io.StringIO()
    with patch.object(cli_vm, "_run", libvirt), \
            patch.object(cli_vm, "_wait", lambda condition, *_rest: condition()), \
            patch.object(cli_vm, "_guest", lambda *a, **k: subprocess.CompletedProcess(a, 0)), \
            patch.object(cli_vm, "exists", lambda: True), \
            patch.object(cli_vm.hardware, "ram_mb", lambda: total), \
            patch.object(cli_vm.hardware, "ram_available_mb", lambda: free), \
            redirect_stdout(screen):
        try:
            cli_vm.start()
        except RuntimeError as error:
            return str(error), told
    before, after = told[:told.index("start isaacli")], told[told.index("start isaacli"):]
    check("setmaxmem isaacli 2560M --config" in after,
          "turned on from another program, the machine takes the least")
    return int(next(line for line in before if "setmaxmem" in line).split()[2][:-1]), \
        screen.getvalue()


for total, free, card, expected in (
        (7800, 6000, False, 3840), (15810, 11159, True, 8960), (15810, 14500, True, 11776),
        (15810, 14500, False, 7680), (64000, 60000, False, 32000)):
    given, said = turning_on(total, free, card)
    check(given == expected and free - given >= total // 8 and f"{given / 1024:.1f}" in said,
          f"with {free} of {total} MiB free{' and a card' if card else ''} it gets {given}")
check(turning_on(15810, 14500, True, ["in shutdown\n", "shut off\n", "shut off\n"])[0] == 11776,
      "one still shutting down comes back with its full memory, not the least")
for total, free in ((15810, 3000), (3900, 3000)):
    refused, told = turning_on(total, free)
    check("2.9 GB" in str(refused) and "start isaacli" not in told,
          f"with {free} of {total} MiB free it is not turned on")


# The command that brings the program in runs here for real, in a home of its own.
def syncing(home, code, just_started=False):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as archive:
        for name, text in {"isaacli": (HERE.parent / "isaacli").read_text(),
                           "tool_harness/cli.py": code}.items():
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(text.encode()), 0o755
            archive.addfile(entry, io.BytesIO(text.encode()))
    sent, screen = [], io.StringIO()

    def guest(command, **_keywords):
        sent.append(command)
        if "lightdm" in command:
            return None
        # Only what runs from this home: another isaacli may be open here.
        command = command.replace("[t]ool_harness/cli.py", f"{home}/.*[t]ool_harness/cli.py")
        return subprocess.run(["bash", "-c", command], cwd=home, capture_output=True,
                              text=True, env={**os.environ, "HOME": str(home)}, check=False)

    with patch.object(cli_vm, "_guest", guest), \
            patch.object(cli_vm, "_ssh", lambda c: ["bash", "-c", f"cd {home}\n{c}"]), \
            patch.object(cli_vm, "_checkout", packed.getvalue), redirect_stdout(screen):
        cli_vm._sync_code(just_started)
    return any("lightdm" in command for command in sent), screen.getvalue()


OPEN = "import sys, time\nprint({!r}, flush=True)\ntime.sleep(60)\n"
with tempfile.TemporaryDirectory() as folder:
    home = Path(folder).resolve()
    # What the versions before this one left: a plain folder.
    (home / "isaacli").mkdir()
    (home / "isaacli" / "leftover.py").touch()
    versions = home / ".local/lib/isaacli"

    def opened():
        process = subprocess.Popen([home / "isaacli/isaacli"], stdout=subprocess.PIPE, text=True)
        return process, process.stdout.readline().strip()

    check(syncing(home, OPEN.format("one"), True)[0]
          and not (home / "isaacli/leftover.py").exists(),
          "a machine just turned on gets this version and opens it again")
    check(syncing(home, OPEN.format("one"), True) == (False, ""),
          "a machine with this very version is left alone")
    old, said_old = opened()
    try:
        again, said = syncing(home, OPEN.format("two"))
        new, said_new = opened()
        new.kill()
        new.communicate()
        check((said_old, said_new, again) == ("one", "two", False),
              "with one open in there, the next one opened is this version")
        check(old.poll() is None and len(list(versions.iterdir())) == 2
              and len(said.strip().splitlines()) > 1,
              "the one open keeps its own files, and the person is told")
        check(syncing(home, OPEN.format("one"))[1] and "one" in (home / "isaacli/tool_harness/cli.py").read_text(),
              "going back to a version still open does not touch its files")
    finally:
        old.kill()
        old.communicate()
    syncing(home, OPEN.format("three"))
    check(len(list(versions.iterdir())) == 1, "versions nobody uses are deleted")

# The person's skills go in for real too, and the ones written inside stay.
with tempfile.TemporaryDirectory() as folder:
    home = Path(folder)
    ours, inside = home / "here", home / "there/.config/isaacli"
    (ours / "isaacli/skills/mine/scripts").mkdir(parents=True)
    (ours / "isaacli/skills/mine/SKILL.md").write_text(
        "---\nname: mine\ndescription: d\n---\nbody")
    (ours / "isaacli/skills/mine/scripts/a.py").touch()
    (ours / "isaacli/skills/mine/broken").symlink_to("nowhere")
    (ours / "secret").touch()
    (ours / "isaacli/skills/mine/leaves").symlink_to(ours / "secret")
    (inside / "skills/written-inside").mkdir(parents=True)
    (inside / "skills-from-computer/deleted-here").mkdir(parents=True)
    with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(ours)}), \
            patch.object(cli_vm, "_ssh", lambda c: ["bash", "-c", f"cd {home}/there\n{c}"]):
        cli_vm._sync_skills()
    check([item.name for item in (inside / "skills-from-computer").iterdir()] == ["mine"]
          and (inside / "skills-from-computer/mine/scripts/a.py").exists()
          and not (inside / "skills-from-computer/mine/leaves").exists()
          and (inside / "skills/written-inside").exists(),
          "the machine gets the skills of here, and keeps the ones written in it")

seed = cli_vm.cloud_init("ssh-ed25519 AAAA isaacli-vm\n")
check(seed.startswith("#cloud-config\n")
      and not any(mark in seed for mark in ("@KEY@", "@LOCALE@", "@KEYBOARD@", "@TIMEZONE@")),
      "the installation file has no placeholder left")
check("/etc/isaacli-vm" in seed, "the machine is built with the marker the agent looks for")

if failures:
    print(f"\n{len(failures)} check(s) failed")
    sys.exit(1)
print("\nall agent checks passed")
