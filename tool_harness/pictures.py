"""Pictures in the request: dragged into the terminal, pasted, or named.

A terminal turns a dragged file into its path, so a path is the one shape all
three take: Ctrl+V saves what the clipboard holds and writes the path of it.
Only what the person typed is looked at. The model gains no way to open a file
outside the workspace from this.
"""
import base64
import io
import re
import shutil
import subprocess
import urllib.parse
import uuid
from pathlib import Path

import debug
import local_models

_SUFFIX = r"\.(?:png|jpe?g|webp|gif|bmp)"
# The three ways terminals write a dragged path: quoted, with its spaces
# escaped, and as a file:// address.
_NAMED = re.compile(
    rf"'([^'\n]+?{_SUFFIX})'|\"([^\"\n]+?{_SUFFIX})\""
    rf"|((?:\\.|[^\s\\'\"])+?{_SUFFIX})(?![\w/-])", re.IGNORECASE)
# What a server decodes by itself, told by the first bytes and not by the name.
_KINDS = ((b"\x89PNG", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
          (b"GIF8", "image/gif"), (b"RIFF", "image/webp"))
# A picture is read in slices of its size: past this width it costs more time
# and window, and the text in it was already readable.
WIDTH = 1280
MAX_FILE = 20 * 1024 * 1024
MAX_IN_ONE_REQUEST = 3


def named(text, workspace):
    """Every picture this text names that exists, as (what was written, path)."""
    whole = text.strip()
    found = []
    for match in _NAMED.finditer(text):
        written = next(group for group in match.groups() if group)
        found.append((match.group(0), written if match.group(3) is None
                      else re.sub(r"\\(.)", r"\1", written)))
    if re.fullmatch(rf"[~/][^\n]*{_SUFFIX}", whole, re.IGNORECASE):
        found.insert(0, (whole, whole))  # a path with spaces and nothing around it
    pictures = []
    for written, name in found:
        if name.lower().startswith("file://"):
            name = urllib.parse.unquote(urllib.parse.urlsplit(name).path)
        try:
            path = (Path(workspace) / Path(name).expanduser()).resolve()
            exists = path.is_file()
        except (OSError, RuntimeError, ValueError):
            continue
        if exists and path not in [other for _written, other in pictures]:
            pictures.append((written, path))
    return pictures


def data_url(path):
    """The picture as the request carries it. ValueError says why it cannot."""
    size = path.stat().st_size
    if size > MAX_FILE:
        raise ValueError(f"{size >> 20} MB > {MAX_FILE >> 20} MB")
    data = path.read_bytes()
    kind = next((kind for head, kind in _KINDS if data.startswith(head)), None)
    try:
        from PIL import Image
    except ImportError:
        debug.note("pictures.data_url", "Pillow is missing: the picture goes in its own size")
    else:
        try:
            with Image.open(io.BytesIO(data)) as picture:
                if picture.width > WIDTH or kind not in ("image/png", "image/jpeg"):
                    picture = picture.convert("RGB")
                    picture.thumbnail((WIDTH, WIDTH * 4))
                    smaller = io.BytesIO()
                    picture.save(smaller, "JPEG", quality=90)
                    data, kind = smaller.getvalue(), "image/jpeg"
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(str(error)) from error
    if not kind:
        raise ValueError("PNG, JPEG, GIF, WebP")
    return f"data:{kind};base64," + base64.b64encode(data).decode()


def folder(home_dir=None):
    return local_models.data_dir(home_dir) / "pictures"


CLIPBOARDS = (
    ("wl-paste", ["--list-types"], ["--type", "image/png"]),
    ("xclip", ["-selection", "clipboard", "-t", "TARGETS", "-o"],
     ["-selection", "clipboard", "-t", "image/png", "-o"]),
)


def from_clipboard(home_dir=None, run_fn=subprocess.run, which=shutil.which):
    """Save the picture in the clipboard and return its path.

    None when it holds no picture. LookupError when nothing here can read it.
    """
    readers = [item for item in CLIPBOARDS if which(item[0])]
    if not readers:
        raise LookupError("wl-clipboard, xclip")
    for program, kinds, take in readers:
        try:
            held = run_fn([program, *kinds], capture_output=True, timeout=5, check=False)
            if held.returncode != 0 or b"image/png" not in held.stdout:
                continue
            data = run_fn([program, *take], capture_output=True, timeout=20, check=False).stdout
        except (OSError, subprocess.TimeoutExpired) as error:
            debug.note("pictures.from_clipboard", f"{program}: {error}")
            continue
        if data.startswith(b"\x89PNG"):
            place = folder(home_dir)
            place.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = place / f"{uuid.uuid4().hex[:12]}.png"
            path.write_bytes(data)
            return path
    return None
