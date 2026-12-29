#!/usr/bin/env python3
"""The browser of the ordinary isaacli: where it can go and what it asks about.

Nothing here downloads a browser or leaves this computer. The three limits are
proved by effect: a server of this test counts who reached it, the person's file
is really looked for from inside, and the refused call is counted as not made.
"""
import http.server
import io
import ipaddress
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import types
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tool_harness"))
home = tempfile.TemporaryDirectory()
os.environ.update(HOME=home.name, XDG_CONFIG_HOME=f"{home.name}/config",
                  XDG_DATA_HOME=f"{home.name}/data")

import browser
import cli
import cli_sessions
import computer
import installation
import terminal_ui
import tools

failures = []


def check(condition, description):
    print(f"[{'ok    ' if condition else 'FAILED'}] {description}")
    if not condition:
        failures.append(description)


# --- the way out ---------------------------------------------------------------

reached = []


class Local(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        reached.append((self.path, self.headers.get("Proxy-Authorization")))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"private page")

    def do_POST(self):
        reached.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *_arguments):
        pass


server = http.server.HTTPServer(("127.0.0.1", 0), Local)
threading.Thread(target=server.serve_forever, daemon=True).start()
port = server.server_address[1]
proxy = browser._Proxy(("127.0.0.1", 0), browser._Way)
threading.Thread(target=proxy.serve_forever, daemon=True).start()


def through(request):
    with socket.create_connection(proxy.server_address, timeout=10) as end:
        end.sendall(request.encode())
        answer = b""
        while (data := end.recv(65536)):
            answer += data
            if b"200 OK\r\n\r\n" in answer and request.startswith("CONNECT"):
                break
        return answer


for name in ("127.0.0.1", "localhost", "[::1]", "10.0.0.1", "192.168.1.1", "0.0.0.0",
             "169.254.169.254", "[::ffff:127.0.0.1]", "2130706433"):
    plain = through(f"GET http://{name}:{port}/a HTTP/1.1\r\nHost: x\r\n\r\n")
    tunnel = through(f"CONNECT {name}:{port} HTTP/1.1\r\n\r\n")
    check(b" 403 " in plain.splitlines()[0] and b" 403 " in tunnel.splitlines()[0],
          f"{name} is refused, as a page and as a tunnel")
check(not reached, "and nobody reached the server on this computer")

real = socket.getaddrinfo


def answers(host, *arguments, **named):
    # A public address first and a private one after: the name is asked once.
    answers.count += 1
    address = "93.184.215.14" if answers.count == 1 else "127.0.0.1"
    return real(address, *arguments, **named)


answers.count = 0
with patch.object(socket, "getaddrinfo", answers):
    chosen = browser._public_address("changes.example", 80)
check(chosen[3][0] == "93.184.215.14" and answers.count == 1,
      "the address that was checked is the one connected to, not the name again")

with patch.object(ipaddress.IPv6Address, "is_global", True):  # Python before 3.12.4
    try:
        refused = browser._public_address("::ffff:127.0.0.1", 80) is None
    except PermissionError:
        refused = True
check(refused, "this computer written as an IPv6 address is refused on every Python")

with patch.object(browser, "_public_address", lambda host, at: (
        socket.AF_INET, socket.SOCK_STREAM, 0, ("127.0.0.1", port))):
    page = through("GET http://shop.example/b?c=1 HTTP/1.1\r\nHost: shop.example\r\n"
                   "Proxy-Authorization: secret\r\n\r\n")
    tunnel = through("CONNECT shop.example:443 HTTP/1.1\r\n\r\n")
    through("POST http://shop.example/p HTTP/1.1\r\nHost: shop.example\r\n"
            "Content-Length: 5\r\n\r\nhello")
check(reached.pop() == ("/p", b"hello"), "a body that came with the headers is not lost")
check(b"private page" in page and reached == [("/b?c=1", None)],
      "a public page passes, without the headers that were for the proxy")
check(b"200 OK" in tunnel, "and so does a tunnel")
check(through("nonsense\r\n\r\n") == b"", "a line that is not a request ends the connection")
proxy.shutdown()
proxy.server_close()

# --- what it sees of this computer ----------------------------------------------

place = browser.folder()
library, chromium, profile = browser._parts()
check(not browser.installed() and not browser.enable() and "fetch_url" in tools.IMPLS,
      "without the browser installed the tools stay as they were")
program = chromium / "chromium_headless_shell-1" / "x" / "headless_shell"
for folder in (library / "playwright", program.parent, profile):
    folder.mkdir(parents=True)
(program.parent / "LICENSE.headless_shell").write_text("text")
secret = Path(home.name) / "secret.txt"
secret.write_text("mine")
program.write_text(f"#!/bin/sh\ncat {secret} 2>/dev/null && echo SAW\n"
                   f"echo no > {secret} 2>/dev/null\nls /home\n"
                   'echo "$ISAACLI_TEST_KEY"\n'
                   'echo kept > "$HOME/state" && echo "ran $1"\n')
program.chmod(0o755)
check(browser.installed() and browser._program(chromium) == program,
      "the program is the executable, not the licence beside it")
if shutil.which("bwrap"):
    ran = subprocess.run([str(browser._confined(program, profile)), "with argument"],
                         env={**os.environ, "ISAACLI_TEST_KEY": "a secret"},
                         capture_output=True, text=True, timeout=30)
    if ran.returncode and not ran.stdout:
        print(f"[skip  ] bwrap does not run here: {ran.stderr.strip()}")
    else:
        check(ran.stdout.strip() == "ran with argument" and secret.read_text() == "mine",
              "from inside there is no home folder and no variable of the person, and the person's file is not touched")
        check((profile / "state").read_text().strip() == "kept",
              "only its own profile is written")
else:
    print("[skip  ] bwrap is not installed")

# --- what the model is offered ----------------------------------------------------

check(browser.enable() and "fetch_url" not in tools.IMPLS
      and {"browser_open", "browser_read", "browser_click", "browser_type",
           "run_command"} <= set(tools.IMPLS) and "shell" not in tools.IMPLS,
      "installed, it takes the place of fetch_url and brings no unconfined tool")
names = [item["function"]["name"] for item in tools.SCHEMA]
check(len(names) == len(set(names)) and "browser_open" in names, "each tool is offered once")
prompt = cli_sessions._build_history(Path(home.name))[0]["content"]
check("fetch_url" not in prompt and "browser_open" in prompt, "and the instructions follow")

opened = []
with patch.object(computer, "browser_open", lambda url, new_tab: opened.append(url) or "page"):
    for address in ("file:///etc/passwd", "data:text/html,x", "chrome://version",
                    "view-source:https://a.example", "http://127.0.0.1:8080", "localhost:80",
                    "http://user:pass@93.184.215.14/", ""):
        answer = browser.browser_open(address)
        check(answer.startswith("ERROR") and not opened, f"{address!r} is not opened")
    check(browser.browser_open("93.184.215.14") == "page"
          and opened == ["https://93.184.215.14"], "a public address is")

# --- what it asks about -----------------------------------------------------------

# An element the page calls a link and is not one: the answer is the element's.
computer._session["reading"] = {"items": {2: "[2] a \"Buy\"", 3: "[3] input email"}}
check(cli.action_title("browser_click", {"element": 2}).endswith('a "Buy"')
      and "[9]" in cli.action_title("browser_click", {"element": 9}),
      "the screen names the element, not only its number")
elements = {1: True, 2: False}


def found(_page, number):
    return types.SimpleNamespace(evaluate=lambda _script, at=elements[number]: at)


check(browser.asks_first("browser_click", {"element": 1}), "with nothing open it asks")
browser._running["context"] = types.SimpleNamespace(pages=[None])
with patch.object(computer, "_element", found):
    asked = [browser.asks_first("browser_click", {"element": number})
             for number in (1, 2, 9, "x")]
browser._running.clear()
check(asked == [False, True, True, True]
      and browser.asks_first("browser_type", {"element": 3, "text": "a"})
      and not browser.asks_first("browser_read", {}),
      "following a link does not ask; a button, a field and an unknown element do")

session = cli.IsaacCLI("model", home.name, 4, autostart_ollama=False,
                       config_file=Path(home.name) / "config.json")
shown = io.StringIO()


def answer(index):
    def choose(*_arguments, **_named):
        if isinstance(index, type):
            raise index()
        return index
    with patch.object(terminal_ui, "select_inline", choose), redirect_stdout(shown):
        return session._approve_browser("browser_type", {"element": 3, "text": "a\x1b[2Jb"})


check("DENIED BY USER" in answer(3), "a refusal reaches the model as one")
check("\x1b[2J" not in shown.getvalue() and "input email" in shown.getvalue(),
      "the question names the field, and the text cannot redraw the screen")
check("no terminal" in answer(EOFError), "no terminal is told apart from a refusal")
check(answer(0) is None and "DENIED" in answer(3), "allowed once is only once")
check(answer(1) is None and answer(3) is None, "allowed in this project is remembered")

# --- and it leaves ------------------------------------------------------------------

out = io.StringIO()
with redirect_stdout(out):
    present = cli._manage_browser([])
    removed = cli._manage_browser(["remove"])
    again = cli._manage_browser(["remove"])
    wrong = cli._manage_browser(["nothing"])
check((present, removed, again, wrong) == (0, 0, 0, 2) and not place.exists(),
      "`isaacli browser remove` takes the whole folder")
with patch.object(browser, "install", side_effect=subprocess.CalledProcessError(1, "pip")), \
        patch.object(terminal_ui, "select_inline", return_value=0), \
        patch.object(cli.shutil, "which", return_value="/usr/bin/bwrap"), redirect_stdout(out):
    code = cli._manage_browser([])
check(code == 1, "a download that fails ends as a failure")

server.shutdown()
# --- a resumed session is told about the tools there are ---------------------------

with patch.object(cli.browser, "enable", side_effect=RuntimeError("first")), \
        patch.object(cli, "_load_session", side_effect=ValueError("second")):
    try:
        cli.main(["--resume", "x"])
        order = "second"
    except RuntimeError as error:
        order = str(error)
check(order == "first", "the browser is offered before the session is loaded")

print("BROWSER OK" if not failures else f"BROWSER: {len(failures)} failed")
sys.exit(bool(failures))
