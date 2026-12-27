"""What the `isaacli` command runs when pip, pipx or uv installed the program.

A clone starts through the shell launcher at its root. An installed package has
to use the Python it was installed for, where its library is, except inside a
Flatpak terminal, where that launcher knows how to reach the host.
"""
import os
import shutil
import sys
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    if os.environ.get("FLATPAK_ID") and shutil.which("flatpak-spawn"):
        command = ["/bin/sh", str(here.parent / "isaacli")]
    else:
        command = [sys.executable, str(here / "cli.py")]
    os.execv(command[0], [*command, *sys.argv[1:]])
