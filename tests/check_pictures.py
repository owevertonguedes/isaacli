#!/usr/bin/env python3
"""Pictures in the request: what a drag or a paste becomes, and what is sent."""
import base64
import http.server
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import zlib
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tool_harness"))
home = tempfile.TemporaryDirectory()
os.environ.update(HOME=home.name, XDG_CONFIG_HOME=f"{home.name}/config",
                  XDG_DATA_HOME=f"{home.name}/data")

import agent
import cli
import cli_sessions
import pictures

failures = []


def check(condition, description):
    print(f"[{'ok    ' if condition else 'FAILED'}] {description}")
    if not condition:
        failures.append(description)


def png(width=4):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, 4, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + b"\x80" * width for _ in range(4))))
            + chunk(b"IEND", b""))


root = Path(home.name)
project, away = root / "project", root / "My pictures"
project.mkdir()
away.mkdir()
shot, logo = away / "Screen shot (1).png", project / "logo.png"
shot.write_bytes(png())
logo.write_bytes(png())
(project / "notes.txt").write_text("text")

escaped = str(shot).replace(" ", r"\ ").replace("(", r"\(").replace(")", r"\)")
for written, how in ((f"'{shot}' ", "quoted"), (escaped, "escaped"),
                     (shot.as_uri(), "a file:// address"), (str(shot), "with bare spaces")):
    found = pictures.named(written, project)
    check([path for _written, path in found] == [shot], f"a dragged picture is found: {how}")
found = pictures.named(f"compare logo.png, with '{shot}'. And logo.png again", project)
check([path for _written, path in found] == [logo, shot],
      "several in one sentence are found once each")
check(not pictures.named("make missing.png, notes.txt and /etc/passwd", project),
      "a name that is not an existing picture stays text")

requests = []


class Server(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ({"delta": {"content": "seen"}}, {"delta": {}, "finish_reason": "stop"}):
            self.wfile.write(b"data: " + json.dumps({"choices": [piece]}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args):
        pass


server = http.server.HTTPServer(("127.0.0.1", 0), Server)
threading.Thread(target=server.serve_forever, daemon=True).start()


def ask(session, text):
    requests.clear()
    with redirect_stdout(io.StringIO()) as screen:
        code = session.ask(text)
    sent = [message for request in requests for message in request["messages"]
            if message["role"] == "user"]
    return code, screen.getvalue(), sent


def urls(message):
    parts = message["content"] if isinstance(message["content"], list) else []
    return [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]


provider = {"provider": "openai_compatible", "provider_name": "test", "api_key": None,
            "base_url": f"http://127.0.0.1:{server.server_port}/v1", "vision": True}
session = cli.IsaacCLI("model", project, 4, autostart_ollama=False, provider=provider)
session.ensure_ollama = lambda warn=False: True
try:
    code, screen, sent = ask(session, f"what does '{shot}' say?")
    check(code == 0 and len(urls(sent[0])) == 1
          and base64.b64decode(urls(sent[0])[0].split(",")[1]) == shot.read_bytes(),
          "the server receives the picture itself")
    check("Screen shot (1).png" in screen and str(away) not in sent[0]["content"][0]["text"],
          "the screen names it, and the model is not given a path it cannot open")

    history = cli_sessions._load_session(session.session_id)["history"]
    check(any(agent._images(message) for message in history),
          "a resumed session still holds the picture")

    for _ in range(4):
        code, screen, sent = ask(session, "and logo.png?")
    check(sum(len(urls(message)) for message in sent) == agent.IMAGES_KEPT
          and urls(sent[-1]) and "logo.png" in sent[-1]["content"][0]["text"],
          "only the last few pictures travel, the newest among them")

    (away / "broken.png").write_bytes(b"\x89PNG not really")
    code, screen, sent = ask(session, str(away / "broken.png"))
    try:
        import PIL  # noqa: F401
        check(code == 1 and not sent and "broken.png" in screen,
              "a picture that cannot be read is said, and nothing is sent")
        wide = away / "wide.png"
        wide.write_bytes(png(4000))
        sent = pictures.data_url(wide)
        check(sent.startswith("data:image/jpeg") and "4000" not in sent[:40],
              "a wide picture is made smaller before it travels")
    except ImportError:
        print("[ok    ] Pillow is not installed: a picture goes in its own size")

    session.provider = {**provider, "vision": False}
    code, screen, sent = ask(session, f"'{shot}'")
    check(code == 1 and not requests and "model" in screen,
          "a model that cannot see is not sent a request about a picture")
    code, screen, sent = ask(session, "rename logo.png to brand.png")
    check(code == 0 and sent and not any(urls(message) for message in sent),
          "a project file named to a blind model is still an ordinary request")
finally:
    server.shutdown()

took = []
session.ask = took.append
typed = iter([str(shot), "/tools", EOFError()])


def read(_unfold):
    value = next(typed)
    if isinstance(value, Exception):
        raise value
    return value


with patch.object(cli, "_read_input", read), \
        patch.object(cli.IsaacCLI, "_initialize_repl", lambda self: None), \
        redirect_stdout(io.StringIO()):
    session._repl_screen()
check(took == [str(shot)], "a dragged path is a request, and /tools is still a command")


def clipboard(kinds, data):
    def run(command, **_how):
        listing = "--list-types" in command
        return subprocess.CompletedProcess(command, 0, kinds if listing else data)
    return run


def only_wayland(name):
    return name if name == "wl-paste" else None


path = pictures.from_clipboard(root, clipboard(b"text/html\nimage/png\n", png()), only_wayland)
check(path and path.read_bytes() == png() and pictures.named(f"'{path}' ", project),
      "a pasted picture becomes a file the request can name")
check(pictures.from_clipboard(root, clipboard(b"text/plain\n", b""), only_wayland) is None,
      "a clipboard holding text is not a picture")
try:
    pictures.from_clipboard(root, which=lambda name: None)
    told = ""
except LookupError as error:
    told = str(error)
check("wl-clipboard" in told, "with nothing to read the clipboard, the package is named")

home.cleanup()
if failures:
    print(f"\n{len(failures)} FAILURE(S):", *failures, sep="\n  - ")
    sys.exit(1)
print("\nPICTURES OK")
