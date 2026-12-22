"""The Python library the input line needs, kept where isaacli can find it.

The command menu that opens on `/` is drawn by prompt_toolkit. Installed with
`pip install --user` it belongs to one Python version, so a distribution upgrade
that moves from 3.14 to 3.15 takes it away, and the menu used to vanish without a
word. The copy here lives in isaacli's own data directory instead. It is pure
Python, so it keeps working when the interpreter changes, and `uninstall --purge`
removes it with everything else isaacli put on the machine.
"""
import os
import subprocess
import sys

import debug
import local_models

# Pinned, so what gets installed is the version that was tested.
PACKAGES = ("prompt_toolkit==3.0.53", "wcwidth==0.9.2")
INSTALL_TIMEOUT = 90
# Set across the restart. If the import still fails after a good install, the
# program goes on with the plain prompt instead of restarting forever.
RESTARTED = "ISAACLI_PYDEPS_RESTARTED"


def directory(home_dir=None):
    return local_models.data_dir(home_dir) / "python"


def activate():
    """Make our copy importable, after any copy the user installed."""
    path = str(directory())
    if path not in sys.path:
        sys.path.append(path)


def install(run_fn=subprocess.run):
    """Return None when the library was installed, or the reason it was not."""
    try:
        result = run_fn(
            [sys.executable, "-m", "pip", "install", "--quiet",
             "--disable-pip-version-check", "--no-input", "--retries", "1",
             "--timeout", "10", "--upgrade", "--target", str(directory()),
             *PACKAGES],
            check=False, capture_output=True, text=True, timeout=INSTALL_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        debug.swallowed("pydeps.install")
        return str(error)
    if result.returncode != 0:
        lines = (result.stderr or "").strip().splitlines()
        return lines[-1] if lines else f"pip: exit {result.returncode}"
    return None


def restart():
    """Start this same command again, now with the library in place."""
    os.environ[RESTARTED] = "1"
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
