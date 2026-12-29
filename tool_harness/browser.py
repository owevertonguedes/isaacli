"""A browser for the ordinary isaacli: its own copy, its own profile, no logins.

The pages are read and acted on by the same code `isaacli agent` uses. What is
different is where they open. There the virtual machine is the limit; here there
are three, and none of them is the model's good behaviour:

- Chromium runs inside bwrap with an empty home folder, so a page that broke out
  of it would find no file of the person's.
- Every connection goes through a proxy in this process that refuses any address
  that is not on the public internet, whatever name or redirect led to it.
- Sending is asked about: typing, and clicking anything that is not a link.

It is installed on request, into one folder, and leaves with it.
"""
import ipaddress
import os
import select
import shlex
import shutil
import socket
import socketserver
import subprocess
import sys
import threading

import computer
import debug
import local_models
import tools

PLAYWRIGHT = computer.PLAYWRIGHT
TIMEOUT = 30
_running = {}


def folder(home_dir=None):
    return local_models.data_dir(home_dir) / "browser"


def _parts():
    place = folder()
    return place / "python", place / "chromium", place / "profile"


def installed():
    library, chromium, _profile = _parts()
    return (library / "playwright").is_dir() and _program(chromium) is not None


def _program(chromium):
    found = sorted(chromium.glob("chromium_headless_shell-*/*/*headless*shell"))
    return next((path for path in found if os.access(path, os.X_OK)), None)


def install(run_fn=subprocess.run):
    """Download the driver and the browser. Raises CalledProcessError or OSError."""
    library, chromium, _profile = _parts()
    run_fn([sys.executable, "-m", "pip", "install", "--quiet", "--no-input",
            "--disable-pip-version-check", "--upgrade", "--target", str(library),
            PLAYWRIGHT], check=True)
    run_fn([sys.executable, "-m", "playwright", "install", "--only-shell", "chromium"],
           check=True, env={**os.environ, "PYTHONPATH": str(library),
                            "PLAYWRIGHT_BROWSERS_PATH": str(chromium)})


def remove():
    close()
    shutil.rmtree(folder())


# --- the only way out ----------------------------------------------------------

def _public_address(host, port):
    """The address to connect to, or PermissionError.

    Resolved here and connected to as a number: resolving twice would let a name
    answer with a public address first and a private one after.
    """
    for family, kind, protocol, _name, address in socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM):
        number = ipaddress.ip_address(address[0].partition("%")[0])
        # ::ffff:127.0.0.1 is this computer, and Python before 3.12.4 calls it public.
        if not (getattr(number, "ipv4_mapped", None) or number).is_global:
            raise PermissionError(f"{host} is not on the public internet")
        return family, kind, protocol, address
    raise PermissionError(f"{host} has no address")


class _Way(socketserver.StreamRequestHandler):
    """One connection of the browser: a CONNECT, or a plain http request."""

    def handle(self):
        try:
            line = self.rfile.readline(65536).decode("latin-1").split()
            headers = []
            while (header := self.rfile.readline(65536)) not in (b"\r\n", b"\n", b""):
                headers.append(header)
            method, target, version = line
        except (OSError, ValueError):
            return
        try:
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                first = b""
            else:
                rest = target.partition("://")[2]
                where, _, path = rest.partition("/")
                host, _, port = where.partition(":") if not where.startswith("[") else (
                    where.partition("]")[0] + "]", "", where.partition("]:")[2])
                keep = [header for header in headers
                        if not header.lower().startswith((b"proxy-", b"connection:"))]
                first = (f"{method} /{path} {version}\r\n".encode("latin-1")
                         + b"".join(keep) + b"Connection: close\r\n\r\n")
            family, kind, protocol, address = _public_address(
                host.strip("[]"), int(port or 80))
            out = socket.socket(family, kind, protocol)
            out.settimeout(TIMEOUT)
            out.connect(address)
        except PermissionError as error:
            debug.note("browser._Way", str(error))
            self._answer("403 Forbidden", "isaacli: this browser only reaches the public internet")
            return
        except (OSError, ValueError) as error:
            debug.note("browser._Way", f"{target}: {error}")
            self._answer("502 Bad Gateway", "isaacli: the address did not answer")
            return
        with out:
            if first:
                out.sendall(first)
            else:
                self.wfile.write(b"HTTP/1.1 200 OK\r\n\r\n")
            self._carry(out)

    def _answer(self, status, text):
        body = text.encode()
        self.wfile.write(f"HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: "
                         f"{len(body)}\r\nConnection: close\r\n\r\n".encode() + body)

    def _carry(self, out):
        # A body that came together with the headers is already in this buffer,
        # where select does not see it. Not blocking, peek answers with nothing.
        ends = {self.connection: out, out: self.connection}
        try:
            self.connection.setblocking(False)
            early = self.rfile.peek()
            self.connection.setblocking(True)
            if early:
                out.sendall(self.rfile.read(len(early)))
            while True:
                ready, _, _ = select.select(list(ends), [], [], 300)
                if not ready:
                    return
                for end in ready:
                    data = end.recv(65536)
                    if not data:
                        return
                    ends[end].sendall(data)
        except OSError as error:
            debug.note("browser._carry", str(error))


class _Proxy(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def _confined(program, profile):
    """A command line for Chromium that sees the system, its profile and no home."""
    wrapper = folder() / "confined.sh"
    # Where a person's files are: the homes, and the disks they plug in.
    hidden = [place for place in ("/tmp", "/run", "/var/tmp", "/home", "/root", "/mnt",
                                  "/media") if os.path.isdir(place)
              and not os.path.islink(place)] + [os.path.realpath(os.path.expanduser("~"))]
    lines = ["#!/bin/sh", "exec bwrap --clearenv --ro-bind / / --dev /dev --proc /proc "
             + " ".join(_quoted("--tmpfs", place) for place in hidden) + " "
             + _quoted("--ro-bind", program.parent, program.parent) + " "
             + _quoted("--bind", profile, profile)
             + " --unshare-pid --unshare-ipc --unshare-uts --die-with-parent --chdir / "
             + _quoted("--setenv", "HOME", profile, "--setenv", "PATH", "/usr/bin:/bin",
                       "--setenv", "LANG", os.environ.get("LANG", "C.UTF-8"), program) + ' "$@"', ""]
    wrapper.write_text("\n".join(lines))
    wrapper.chmod(0o700)
    return wrapper


def _quoted(*words):
    return shlex.join(str(word) for word in words)


def page():
    """The tab in front of our browser, opening it when needed."""
    context = _running.get("context")
    if context is not None:
        try:
            pages = [tab for tab in context.pages if not tab.is_closed()]
            return pages[-1] if pages else context.new_page()
        except Exception as error:  # the browser died; a new one takes its place
            debug.note("browser.page", str(error)[:200])
            _shut()
    library, chromium, profile = _parts()
    if str(library) not in sys.path:
        sys.path.insert(0, str(library))
    from playwright.sync_api import sync_playwright

    if not shutil.which("bwrap"):
        raise RuntimeError("bwrap is missing, and this browser does not open without it")
    profile.mkdir(parents=True, exist_ok=True, mode=0o700)
    proxy = _Proxy(("127.0.0.1", 0), _Way)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    _running["proxy"] = proxy
    try:
        if "driver" not in _running:
            _running["driver"] = sync_playwright().start()
        context = _running["driver"].chromium.launch_persistent_context(
            str(profile), executable_path=str(_confined(_program(chromium), profile)),
            headless=True, accept_downloads=False, chromium_sandbox=True,
            viewport={"width": 1280, "height": 900},
            # <-loopback>: without it Chromium goes straight to this computer.
            proxy={"server": f"http://127.0.0.1:{proxy.server_address[1]}",
                   "bypass": "<-loopback>"},
            args=["--disable-quic",
                  "--force-webrtc-ip-handling-policy=disable_non_proxied_udp"])
    except Exception:
        _shut()
        raise
    _running["context"] = context
    return context.pages[0] if context.pages else context.new_page()


def _shut():
    context, proxy = _running.pop("context", None), _running.pop("proxy", None)
    try:
        if context:
            context.close()
    except Exception as error:
        debug.note("browser._shut", str(error)[:200])
    if proxy:
        proxy.shutdown()
        proxy.server_close()


def close():
    """End the browser this session opened, from the thread that owns it."""
    def end():
        _shut()
        driver = _running.pop("driver", None)
        if driver:
            driver.stop()
    if _running:
        computer._worker.submit(end).result(timeout=20)


# --- what the model is offered -------------------------------------------------

def browser_open(url, new_tab=False):
    url = str(url or "").strip()
    if "://" not in url:
        url = f"https://{url}"
    try:
        tools._normalize_web_url(url)  # its refusals; its GitHub address is for fetch_url
        tools._validate_web_target(url)
    except ValueError as error:
        return f"ERROR: {error}"
    return computer.browser_open(url, new_tab)


def asks_first(name, data):
    """Whether this call sends something, so that a person has to allow it."""
    if name == "browser_type":
        return True
    if name != "browser_click":
        return False
    try:
        return not computer._worker.submit(_is_link, data.get("element")).result(timeout=20)
    except Exception as error:  # nothing open, or an element that is gone
        debug.note("browser.asks_first", str(error)[:200])
        return True


def _is_link(number):
    """Asked of the element that will be clicked, not of how the page calls it.

    One that runs a script or points at nothing is a button drawn as a link.
    """
    context = _running["context"]
    return computer._element(context.pages[-1], number).evaluate(
        "e => e.tagName === 'A' && !e.hasAttribute('role') && /^https?:$/.test(e.protocol)"
        " && e.hasAttribute('href') && !['', '#'].includes(e.getAttribute('href').trim())")


def subject(data):
    """The element a call is about, as the page describes it."""
    items = (computer._session.get("reading") or {}).get("items") or {}
    try:
        return items.get(int(data.get("element")), "").partition("] ")[2]
    except (TypeError, ValueError):
        return ""


def enable():
    """Offer the browser in the place of fetch_url, when it is installed."""
    if not installed():
        return False
    offered = computer.BROWSER
    names = {item["function"]["name"] for item in offered}
    tools.SCHEMA[:] = [item for item in tools.SCHEMA if item["function"]["name"]
                       not in names | {"fetch_url"}] + offered
    tools.IMPLS.pop("fetch_url", None)
    tools.IMPLS.update({name: getattr(computer, name) for name in names})
    tools.IMPLS["browser_open"] = browser_open
    computer.open_page = page
    return True
