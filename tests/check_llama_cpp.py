#!/usr/bin/env python3
"""Offline checks for the llama.cpp install, recognition and removal lifecycle.

Nothing here reaches the network and nothing here touches the real
~/.local/share or the developer's own llama.cpp. The release listing is served
from a fixture, the archive is built by this check, and every path is inside a
temporary directory, because a removal check that runs against a real home
directory is a removal check that removes somebody's real files once.
"""
import http.client
import io
import json
import os
import stat
import sys
import tarfile
import tempfile
import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tool_harness"))

import config
import hardware
import llama_cpp
import model_discovery


failures = []


def check(condition, description):
    print(f"[{'ok    ' if condition else 'FAILED'}] {description}")
    if not condition:
        failures.append(description)


root = Path(tempfile.mkdtemp(prefix="isaacli-llamacpp-"))
home = root / "home"
home.mkdir()
os.environ.pop("XDG_DATA_HOME", None)

# --- reading upstream's asset names -----------------------------------------

check(llama_cpp.parse_asset("llama-b10595-bin-ubuntu-vulkan-x64.tar.gz") == {
    "build": "b10595", "system": "ubuntu", "backend": "vulkan",
    "arch": "x64", "extension": "tar.gz"},
    "a backend build is read out of its name")
check(llama_cpp.parse_asset("llama-b10595-bin-ubuntu-x64.tar.gz")["backend"] == "cpu",
      "a name with no backend section is the CPU build, not an unparsable one")
check(llama_cpp.parse_asset(
    "llama-b10595-bin-ubuntu-rocm-7.14-x64.tar.gz")["backend"] == "rocm-7.14",
    "a versioned backend keeps its version instead of being cut in half")
check(llama_cpp.parse_asset("cudart-llama-bin-win-cuda-12.4-x64.zip") is None,
      "the CUDA runtime archive is not mistaken for a llama.cpp build")
check(llama_cpp.parse_asset("llama-b10595-xcframework.zip") is None,
      "an asset that is not a platform build is skipped")

check(llama_cpp._target("linux", "x86_64") == ("ubuntu", "x64")
      and llama_cpp._target("darwin", "arm64") == ("macos", "arm64"),
      "this platform is named the way upstream names its assets")

# --- choosing a backend for the hardware that is here ------------------------

drm = root / "drm"
for index, vendor in enumerate(["0x8086", "0x10de"]):
    device = drm / f"card{index}" / "device"
    device.mkdir(parents=True)
    (device / "vendor").write_text(vendor + "\n", encoding="utf-8")
check(llama_cpp.gpu_vendors(drm) == ["intel", "nvidia"],
      "every GPU vendor on the machine is read from the kernel, not only NVIDIA")
check(llama_cpp.gpu_vendors(root / "nothing-here") == [],
      "a machine with no drm directory reports no vendors instead of failing")

order = llama_cpp.backend_order(drm_root=drm, system="linux")
check(order[-1] == "cpu" and "vulkan" in order,
      f"the CPU build is always the last resort and never absent (got {order})")
check(llama_cpp.backend_order(vendors=[], system="linux") == ["cpu"],
      "a machine with no GPU is offered the CPU build and nothing else")
check(llama_cpp.backend_order(vendors=["nvidia"], system="darwin") == ["cpu"],
      "macOS is not offered a backend menu it does not have")
mac_build = llama_cpp.parse_asset("llama-b10595-bin-macos-arm64.tar.gz")
check(llama_cpp.choose_asset({mac_build["backend"]: mac_build},
                             llama_cpp.backend_order(system="darwin")) == (mac_build, []),
      "a Mac is given the one build upstream publishes for it")

# With no asset under the plain name "cuda", which is every Linux release so
# far, an NVIDIA machine lands on the build that can address the card.
nvidia_assets = {"vulkan": {"backend": "vulkan"}, "cpu": {"backend": "cpu"}}
chosen, skipped = llama_cpp.choose_asset(
    nvidia_assets, llama_cpp.backend_order(vendors=["nvidia"], system="linux"))
check(chosen["backend"] == "vulkan" and skipped == ["cuda"],
      "an NVIDIA machine gets the Vulkan build, and the missing CUDA build is named")
check(llama_cpp.choose_asset({}, ["vulkan", "cpu"]) == (None, ["vulkan", "cpu"]),
      "a platform with no published build says so instead of choosing nothing quietly")

# --- the release listing -----------------------------------------------------

def release_payload(build="b10595"):
    def asset(name, digest="sha256:" + "0" * 64):
        return {"name": name, "browser_download_url": f"https://example/{name}",
                "size": 1, "digest": digest}
    return [
        # The newest tag upstream publishes carries no binaries at all, which is
        # why asking the API for "the latest release" answers the wrong thing.
        {"tag_name": "v0.2.0", "assets": [asset("nightly-tag.txt")]},
        {"tag_name": build, "assets": [
            asset(f"llama-{build}-bin-ubuntu-vulkan-x64.tar.gz"),
            asset(f"llama-{build}-bin-ubuntu-x64.tar.gz"),
            asset(f"llama-{build}-bin-win-cuda-13.3-x64.zip"),
            asset(f"llama-{build}-bin-macos-arm64.tar.gz"),
        ]},
    ]


class FakeResponse(io.BytesIO):
    """A real stream, because a fake one hid a real defect.

    An earlier version of this file answered read() with the whole payload
    however many bytes were asked for and never signalled the end. The download
    loop did what it was told and wrote until this machine's /tmp, which is RAM,
    was full. Deriving from BytesIO means read() cannot lie about its size or
    its end, so what this exercises is the code and not the stub.
    """

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class EndlessResponse:
    """A server that keeps answering, to prove the download stops anyway."""

    def __init__(self, block):
        self.block = block

    def read(self, size=-1):
        return self.block[:size] if size and size > 0 else self.block

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def listing_urlopen(_request, timeout=None):
    return FakeResponse(json.dumps(release_payload()).encode())


tag, assets = llama_cpp.available_builds(
    urlopen_fn=listing_urlopen, system="linux", machine="x86_64")
check(tag == "b10595" and sorted(assets) == ["cpu", "vulkan"],
      f"the newest tag that actually has binaries is the one used (got {tag}, {sorted(assets)})")
check("cuda" not in assets,
      "a build for another operating system is not offered to this one")

_tag, mac_assets = llama_cpp.available_builds(
    urlopen_fn=listing_urlopen, system="darwin", machine="arm64")
check(sorted(mac_assets) == ["cpu"],
      "macOS gets its single build, which is the one with Metal inside it")

_tag, none_assets = llama_cpp.available_builds(
    urlopen_fn=listing_urlopen, system="linux", machine="s390x")
check(none_assets == {},
      "a platform upstream did not build for comes back empty, not wrong")

# --- downloading, and refusing bytes that are not the published ones ---------

def build_archive(path, server_body="#!/bin/sh\n", nested=True, include_server=True):
    """A release archive shaped the way upstream ships one."""
    staging = Path(tempfile.mkdtemp(dir=root))
    inner = staging / "build" / "bin" if nested else staging
    inner.mkdir(parents=True, exist_ok=True)
    if include_server:
        server = inner / "llama-server"
        server.write_text(server_body, encoding="utf-8")
        server.chmod(0o755)
    (inner / "libggml.so").write_text("library", encoding="utf-8")
    with tarfile.open(path, "w:gz") as bundle:
        bundle.add(staging, arcname=".")
    return Path(path)


archive = build_archive(root / "release.tar.gz")
digest = "sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest()
archive_size = archive.stat().st_size


def download_urlopen(_request, timeout=None):
    return FakeResponse(archive.read_bytes())


def endless_urlopen(_request, timeout=None):
    return EndlessResponse(archive.read_bytes())


def published(**overrides):
    entry = {"url": "https://example/x.tar.gz", "digest": digest,
             "size": archive_size}
    entry.update(overrides)
    return entry


def refuses_download(asset, name, description, urlopen_fn=download_urlopen,
                     expect=None):
    try:
        llama_cpp.download(asset, root / name, urlopen_fn=urlopen_fn)
    except llama_cpp.InstallError as error:
        check(expect is None or expect in str(error), description)
    else:
        check(False, f"{description} (it accepted the file instead)")


fetched = llama_cpp.download(published(), root / "fetched.tar.gz",
                             urlopen_fn=download_urlopen)
check(fetched.read_bytes() == archive.read_bytes(),
      "a download that matches its published digest is accepted")

refuses_download(
    published(digest="sha256:" + "ff" * 32), "bad.tar.gz",
    "bytes that do not match the published digest are refused, with the reason",
    expect="digest")
refuses_download(
    published(digest=None), "nodigest.tar.gz",
    "a release that published no digest is refused rather than trusted")

# A connection that never ends must not decide how much of somebody's disk gets
# written. This is the defect that filled this machine's RAM while this check
# was being written, so it is a check and not a comment.
refuses_download(
    published(), "endless.tar.gz",
    "a server that keeps answering is cut off at the size the release declared",
    urlopen_fn=endless_urlopen, expect="exceeded")
check((root / "endless.tar.gz").stat().st_size <= archive_size,
      "and nothing beyond that declared size ever reached the disk")

refuses_download(
    published(size=archive_size * 2), "short.tar.gz",
    "a download that ends early is refused instead of unpacked half-written",
    expect="ended at")

# --- unpacking, including an archive built to escape ------------------------

target = root / "unpacked"
server = llama_cpp.extract(archive, target)
check(server.exists() and (target / "libggml.so").exists(),
      "the binary and the libraries it loads land in one directory")
check(os.access(server, os.X_OK),
      "the extracted server is executable, whatever the archive recorded")

escaping = root / "escaping.tar.gz"
victim = root / "victim.txt"
victim.write_text("original", encoding="utf-8")
with tarfile.open(escaping, "w:gz") as bundle:
    info = tarfile.TarInfo("../victim.txt")
    payload = b"overwritten"
    info.size = len(payload)
    bundle.addfile(info, io.BytesIO(payload))
def refuses_extract(path, target, description, expect=None):
    """Report how the refusal came out instead of letting it abort the run.

    A bare `except InstallError` here turned a wrong exception type into a
    traceback that ended the whole check, so the run said nothing at all about
    the other twenty assertions. A check has to report its result, including
    when the result is that the code failed in an unexpected way.
    """
    try:
        llama_cpp.extract(path, target)
    except llama_cpp.InstallError as error:
        check(expect is None or expect in str(error), description)
    except Exception as error:  # noqa: BLE001 - the type is exactly the point
        check(False, f"{description} (raised {type(error).__name__} instead)")
    else:
        check(False, f"{description} (it unpacked the archive instead)")


refuses_extract(escaping, root / "escape-target",
                "an archive naming a path outside the target is refused")
check(victim.read_text(encoding="utf-8") == "original",
      "and the file it aimed at is untouched")

no_server = build_archive(root / "no-server.tar.gz", include_server=False)
refuses_extract(no_server, root / "no-server-target",
                "an archive without llama-server is refused by name, not installed empty",
                expect="llama-server")

# --- proving the build runs before claiming it -------------------------------

DEVICE_OUTPUT = (
    "Available devices:\n"
    "  Vulkan0: Intel(R) UHD Graphics 630 (CFL GT2) (11859 MiB, 6735 MiB free)\n"
    "  Vulkan1: NVIDIA GeForce GTX 1650 (4342 MiB, 1547 MiB free)\n"
)


class FakeResult:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def working_run(command, **kwargs):
    return FakeResult(stdout=DEVICE_OUTPUT)


def failing_run(command, **kwargs):
    return FakeResult(returncode=1, stderr="vulkan: no usable devices found")


check("VK_LOADER_DRIVERS_DISABLE" not in llama_cpp.compute_environment(
          {"VK_LOADER_DRIVERS_DISABLE": "*nvidia*", "PATH": "/bin"})
      and llama_cpp._environment("/x", {"VK_LOADER_DRIVERS_DISABLE": "*nvidia*"})
      == {"LD_LIBRARY_PATH": "/x"},
      "a desktop that hides the card from its programs does not hide it here")
devices = llama_cpp.list_devices(server, run_fn=working_run)
check([d["id"] for d in devices] == ["Vulkan0", "Vulkan1"]
      and devices[1]["free_mb"] == 1547,
      "every device the build can see is read, with its free memory")

# Reported size ranks these the wrong way round: the integrated GPU advertises
# 11859 MiB of shared system RAM against the discrete card's 4342 MiB.
preferred = llama_cpp.preferred_device(
    devices, gpus=[{"name": "NVIDIA GeForce GTX 1650", "vram_mb": 4096}])
check(preferred["id"] == "Vulkan1",
      "the discrete card is preferred over the larger-looking integrated one")
check(llama_cpp.preferred_device(devices, gpus=[])["id"] == "Vulkan0",
      "with no second source to confirm a card, the first device is offered, not a guess")
check(llama_cpp.preferred_device([], gpus=[]) is None,
      "no devices at all is None, not an index error")

try:
    llama_cpp.list_devices(server, run_fn=failing_run)
except llama_cpp.InstallError as error:
    check("no usable devices" in str(error),
          "a backend that finds no hardware fails with what it printed")
else:
    check(False, "a backend that finds no hardware fails with what it printed")

# --- the whole install, and what it records ----------------------------------

record_path = root / "llamacpp-install.json"
install_home = root / "install-home"
install_home.mkdir()
asset = published(name="llama-b10595-bin-ubuntu-vulkan-x64.tar.gz",
                  backend="vulkan", build="b10595")

result = llama_cpp.install(
    asset, record_path=record_path, home_dir=install_home,
    urlopen_fn=download_urlopen, run_fn=working_run, cache_dir=root / "cache")
check(result["executable"].exists() and result["devices"],
      "a finished install leaves a server that answered --list-devices")
recorded = json.loads(record_path.read_text(encoding="utf-8"))
check(recorded["installed_by"] == "isaacli" and recorded["backend"] == "vulkan",
      "the record says we installed it, and which build, at the moment it happened")
check(stat.S_IMODE(record_path.stat().st_mode) == 0o600,
      "the ownership record is written for this user only")
check(not (root / "cache" / asset["name"]).exists(),
      "the downloaded archive is not left behind after it has been unpacked")
check(not (root / "cache").exists(),
      "and neither is the empty directory it was staged in")

# A failure must not leave a claim of ownership behind.
failed_record = root / "failed-install.json"
failed_home = root / "failed-home"
failed_home.mkdir()
try:
    llama_cpp.install(asset, record_path=failed_record, home_dir=failed_home,
                      urlopen_fn=download_urlopen, run_fn=failing_run,
                      cache_dir=root / "cache")
except llama_cpp.InstallError:
    check(not failed_record.exists()
          and not llama_cpp.install_root(failed_home).exists(),
          "an install that could not prove itself records nothing and leaves nothing")
else:
    check(False, "an install that could not prove itself records nothing and leaves nothing")

# Ctrl+C in the middle, into a directory that was there and empty: files with no
# record would make every later install refuse the directory.
stopped_home = root / "stopped-home"
llama_cpp.install_root(stopped_home).mkdir(parents=True)


def interrupted_run(*_args, **_kwargs):
    raise KeyboardInterrupt


try:
    llama_cpp.install(asset, record_path=root / "stopped-install.json",
                      home_dir=stopped_home, urlopen_fn=download_urlopen,
                      run_fn=interrupted_run, cache_dir=root / "cache")
except KeyboardInterrupt:
    pass
check(not llama_cpp.install_root(stopped_home).exists(),
      "an install stopped by hand leaves nothing for the next one to trip over")


class CutShort(io.BytesIO):
    """A connection that closes before the bytes it promised."""
    headers = {}

    def read(self, *_args):
        raise http.client.IncompleteRead(b"{", 100)


for what, attempt in (
        ("release listing", lambda: llama_cpp.available_builds(
            urlopen_fn=lambda *_a, **_k: CutShort())),
        ("download", lambda: llama_cpp.download(
            asset, root / "cut.tar.gz", urlopen_fn=lambda *_a, **_k: CutShort()))):
    try:
        attempt()
        cut = None
    except Exception as error:  # noqa: BLE001 - the type is what is being checked
        cut = error
    check(isinstance(cut, llama_cpp.InstallError),
          f"a {what} cut short is an install error and not a traceback ({cut!r})")

# A directory with files nobody recorded is refused, and nothing in it is touched.
foreign_home = root / "foreign-home"
foreign_file = llama_cpp.install_root(foreign_home) / "mine.txt"
foreign_file.parent.mkdir(parents=True)
foreign_file.write_text("not isaacli's", encoding="utf-8")
try:
    llama_cpp.install(asset, record_path=root / "foreign-install.json",
                      home_dir=foreign_home, urlopen_fn=download_urlopen,
                      run_fn=working_run, cache_dir=root / "cache")
except llama_cpp.InstallError as error:
    check("already has files" in str(error)
          and foreign_file.read_text(encoding="utf-8") == "not isaacli's"
          and not (root / "foreign-install.json").exists(),
          "a directory with somebody else's files is refused and left as it was")
else:
    check(False, "a directory with somebody else's files is refused and left as it was")

# --- recognising whose llama-server this is ----------------------------------

found, owner = llama_cpp.find_server(record_path=record_path)
check(owner == "isaacli" and found == result["executable"],
      "the build this program installed is recognised as ours")
found, owner = llama_cpp.find_server(
    record_path=root / "absent.json",
    which_fn=lambda name: "/usr/bin/llama-server")
check(owner == "user" and str(found) == "/usr/bin/llama-server",
      "a llama-server the user already had is used, and never claimed as ours")
found, owner = llama_cpp.find_server(
    record_path=root / "absent.json",
    which_fn=lambda name: None)
check((found, owner) == (None, None),
      "no llama-server anywhere is an answer, not a failure")

# A build somebody compiled themselves is not on PATH: the developer's own is
# launched by a wrapper script sitting beside it. PATH alone reported "nothing
# here" on a machine that had been serving GGUF files all week, and /model then
# offered to install a second copy of the server it was talking to.
hand_built = root / "hand-built"
hand_built.mkdir()
(hand_built / "llama-server").write_text("#!/bin/sh\n", encoding="utf-8")
(hand_built / "llama-server").chmod(0o755)
(hand_built / "start-llama-server.sh").write_text("#!/bin/sh\n", encoding="utf-8")
(hand_built / "start-llama-server.sh").chmod(0o755)
by_script = llama_cpp.profile_servers({"profiles": {
    "hand-made": {"autostart": {"cmd": [str(hand_built / "start-llama-server.sh")]}},
}})
check([str(item) for item in by_script] == [str(hand_built / "llama-server")],
      "the server beside a profile's wrapper script is found")
by_binary = llama_cpp.profile_servers({"profiles": {
    "ours": {"autostart": {"cmd": [str(hand_built / "llama-server"), "-m", "x.gguf"]}},
}})
check([str(item) for item in by_binary] == [str(hand_built / "llama-server")],
      "and so is one the profile launches directly")
check(llama_cpp.profile_servers({"profiles": {
          "remote": {"base_url": "https://api.example/v1"},
          "gone": {"autostart": {"cmd": [str(root / "absent" / "llama-server")]}},
      }}) == [],
      "a profile with no autostart, or one naming a path that is gone, offers nothing")
found, owner = llama_cpp.find_server(
    record_path=root / "absent.json", which_fn=lambda name: None,
    candidates=by_script)
check(owner == "user" and found == hand_built / "llama-server",
      "and find_server uses it, off PATH, without ever claiming it as ours")

# --- removal, and every refusal it owes the user -----------------------------

code, key, _values = llama_cpp.uninstall(
    record_path=root / "absent.json", home_dir=install_home,
    package_owned_fn=lambda path: False)
check(code == 1 and key.endswith("not_managed"),
      "removal refuses what it has no record of installing")

code, key, _values = llama_cpp.uninstall(
    record_path=record_path, home_dir=install_home,
    package_owned_fn=lambda path: True)
check(code == 1 and key.endswith("package_owned")
      and llama_cpp.install_root(install_home).exists(),
      "removal refuses an executable the package manager owns, and removes nothing")

elsewhere = root / "elsewhere.json"
elsewhere.write_text(json.dumps({
    "root": "/usr/local/lib/llama.cpp",
    "executable": str(result["executable"]),
}), encoding="utf-8")
code, key, _values = llama_cpp.uninstall(
    record_path=elsewhere, home_dir=install_home,
    package_owned_fn=lambda path: False)
check(code == 1 and key.endswith("unsafe_path"),
      "a record pointing outside this program's own directory is refused")

code, key, _values = llama_cpp.uninstall(
    record_path=record_path, home_dir=install_home,
    package_owned_fn=lambda path: False)
check(code == 0 and not llama_cpp.install_root(install_home).exists()
      and not record_path.exists(),
      "removal takes away the directory it installed and the record with it")

code, key, _values = llama_cpp.uninstall(
    record_path=record_path, home_dir=install_home,
    package_owned_fn=lambda path: False)
check(code == 1 and key.endswith("not_managed"),
      "repeating a completed removal says so instead of failing differently")

# --- the context this program decides, instead of a script freezing one ------

# Grouped-query attention is what decides whether memory binds at all: this is
# the same weight file with eight KV heads instead of two, and the cache it
# needs is four times larger for every token of context.
model = {"model_bytes": 2_007_400_000, "n_layers": 36, "n_kv_heads": 8,
         "head_dim": 128, "context_length": 32768}
ceiling, reason = llama_cpp.context_ceiling(model, vram_mb=4096)
check(reason == "memory" and 0 < ceiling < 32768,
      f"on a 4 GB card the memory decides the context, not the training ({ceiling}, {reason})")
check(hardware.fits(model["model_bytes"],
                    hardware.kv_cache_bytes(36, 8, 128, ceiling), 4096),
      "the context this returns is one that actually fits, checked by the same arithmetic")
check(not hardware.fits(model["model_bytes"],
                        hardware.kv_cache_bytes(36, 8, 128, ceiling + 1), 4096),
      "and it is the largest one that does, not a cautious fraction of it")

# q8_0 stores 32 values plus one f16 scale, not one byte per value. These are
# the exact file sizes and geometries behind the two numbers that exposed the
# bug. The old one-byte estimate returned 13,460 and 15,225 tokens.
qwen3_4b = {"model_bytes": 2_497_281_120, "n_layers": 36,
            "n_kv_heads": 8, "head_dim": 128, "context_length": 32768}
phi4_mini = {"model_bytes": 2_491_874_272, "n_layers": 32,
             "n_kv_heads": 8, "head_dim": 128, "context_length": 131072}
qwen_f16 = llama_cpp.context_ceiling(
    qwen3_4b, vram_mb=4096, cache_type="f16")[0]
qwen_q8 = llama_cpp.context_ceiling(
    qwen3_4b, vram_mb=4096, cache_type="q8_0")[0]
phi_f16 = llama_cpp.context_ceiling(
    phi4_mini, vram_mb=4096, cache_type="f16")[0]
phi_q8 = llama_cpp.context_ceiling(
    phi4_mini, vram_mb=4096, cache_type="q8_0")[0]
check((qwen_f16, qwen_q8) == (6730, 12668),
      f"Qwen3-4B recalculates from 6,730 f16 to 12,668 q8_0 tokens "
      f"({qwen_f16}, {qwen_q8})")
check((phi_f16, phi_q8) == (7612, 14329),
      f"Phi-4-mini recalculates from 7,612 f16 to 14,329 q8_0 tokens "
      f"({phi_f16}, {phi_q8})")

ceiling, reason = llama_cpp.context_ceiling(model, vram_mb=24576)
check((ceiling, reason) == (32768, "trained"),
      "a card with room stops at what the model was trained for, and says so")

# The model and the card this project actually measures on, with the geometry
# read from the real file: qwen2.5-coder-3b Q4_K_M on a GTX 1650. The launch
# script outside the repository froze -c 8192 into place, and that frozen value
# falsified two measurements. What the card can hold is several times that, and
# this is the check that says so in numbers rather than in a comment.
this_machine = {"model_bytes": 2_104_932_800, "n_layers": 36, "n_kv_heads": 2,
                "head_dim": 128, "context_length": 32768}
ceiling, reason = llama_cpp.context_ceiling(this_machine, vram_mb=4096)
check(ceiling >= 32768 and reason == "trained",
      f"the 3B this project measures on holds its whole trained context on a 4 GB "
      f"card, not the 8192 a hand-written script froze in (got {ceiling}, {reason})")

ceiling, reason = llama_cpp.context_ceiling(
    {"model_bytes": 40_000_000_000, "n_layers": 36, "n_kv_heads": 2,
     "head_dim": 128, "context_length": 32768}, vram_mb=4096)
check((ceiling, reason) == (0, "does_not_fit"),
      "weights that do not fit at all report that, rather than a context of zero with no reason")

# Ornith-1.5-9B Q4_K_M on the GTX 1650, geometry read from the real file. The
# weights are larger than the card, and setup used to hand this to the context
# menu as "no limit" and save -ngl 99 -c 65536, which died out of VRAM. With RAM
# known it is a partial offload with a real ceiling.
ornith_9b = {"model_bytes": 5_780_090_816, "n_layers": 33, "n_kv_heads": 4,
             "head_dim": 256, "context_length": 262144}
check(llama_cpp.context_ceiling(ornith_9b, vram_mb=4096) == (0, "does_not_fit"),
      "weights larger than the card, with no RAM figure, still do not fit")
ceiling, reason = llama_cpp.context_ceiling(ornith_9b, vram_mb=4096, ram_mb=8000)
check(reason == "partial" and 32768 <= ceiling < 262144,
      f"with RAM beside the card the 9B is a partial offload with a finite ceiling ({ceiling}, {reason})")
check(llama_cpp.context_ceiling(ornith_9b, vram_mb=4096, ram_mb=1000) == (0, "does_not_fit"),
      "RAM too small for the spill is still does_not_fit, not a partial with no room")
check("-ngl" not in llama_cpp.server_command(
          "/bin/llama-server", "/m.gguf", 32768, gpu_layers=None),
      "a partial offload leaves -ngl out, so llama.cpp fits the layers itself")

ceiling, reason = llama_cpp.context_ceiling(
    {"model_bytes": 1, "context_length": 8192}, vram_mb=4096)
check((ceiling, reason) == (8192, "unknown_geometry"),
      "a model whose geometry could not be read falls back to what it was trained for, and names why")

# Free memory beats total: the desktop session already spent some of the card.
tight, _reason = llama_cpp.context_ceiling(model, vram_mb=4096, device_free_mb=1547)
check(tight < llama_cpp.context_ceiling(model, vram_mb=4096)[0],
      "the context is decided against memory that is actually free, when that is known")

command = llama_cpp.server_command(
    "/bin/llama-server", "/models/x.gguf", 16384, device="Vulkan1", alias="x",
    cache_type_k="q8_0", cache_type_v="q8_0")
check(command[:3] == ["/bin/llama-server", "-m", "/models/x.gguf"]
      and "--jinja" in command and "-c" in command
      and command[command.index("-c") + 1] == "16384"
      and command[command.index("-dev") + 1] == "Vulkan1",
      "the launch command carries the chosen context, the chosen device and --jinja")
check(command[command.index("--cache-type-k") + 1] == "q8_0"
      and command[command.index("--cache-type-v") + 1] == "q8_0",
      "the launch command carries the cache type used for its context ceiling")

# Keeping read prompts on disk is a choice: off unless asked for, refused to a
# build that lacks it, and the folder comes back when somebody deleted it.
check("--cache-disk" not in command, "read prompts stay off the disk unless asked for")
_cache_home = os.environ.get("XDG_CACHE_HOME")
os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp()
try:
    kept = llama_cpp.server_command("/bin/llama-server", "/m.gguf", 16384,
                                    prompt_cache_mb=2048)
    folder = Path(kept[kept.index("--cache-disk") + 1])
    check(kept[kept.index("--cache-disk-max-size") + 1] == "2048"
          and folder.is_relative_to(config.cache_path()),
          "the size limit is always sent, and purge covers the folder")
    llama_cpp.ensure_prompt_cache(command)
    check(not folder.exists(), "a command without the option creates nothing")
    llama_cpp.ensure_prompt_cache(kept)
    llama_cpp.ensure_prompt_cache(kept)
    check(folder.is_dir() and folder.stat().st_mode & 0o077 == 0,
          "the folder is created for this user only, and an existing one is fine")
    check(llama_cpp.prompt_cache_limit_mb() > 0, "the limit comes from the free disk")
finally:
    if _cache_home is None:
        del os.environ["XDG_CACHE_HOME"]
    else:
        os.environ["XDG_CACHE_HOME"] = _cache_home
_help = lambda text: lambda *_a, **_k: type("R", (), {"stdout": text, "stderr": ""})()
def _broken(*_a, **_k):
    raise OSError("no such file")
check(llama_cpp.supports_prompt_cache("x", _help("--cache-disk-max-size N"))
      and not llama_cpp.supports_prompt_cache("x", _help("--cache-ram N"))
      and not llama_cpp.supports_prompt_cache("x", _broken),
      "a build without the option, or one that does not run, is never offered it")

# --- what the server may hoard, against the RAM the weights need -------------

# Two old conversations and a long one took 2.8 GB of a 12 GB machine, the
# kernel dropped the mapped weights to make room, and every token read them
# back from disk: 8 tokens per second became 0.25.
import gguf
from gguf_fixture import write_gguf, dense_keys, tensor_directory

_MIB = 2**20
_shard_dir = Path(tempfile.mkdtemp(prefix="isaacli-shards-"))
_first = write_gguf(_shard_dir / "m-00001-of-00002.gguf", dense_keys(), tensor_count=2,
                    body=tensor_directory([("token_embd.weight", 0),
                                           ("blk.0.ffn_up_exps.weight", 4096)]))
_second = write_gguf(_shard_dir / "m-00002-of-00002.gguf", {}, tensor_count=1,
                     body=tensor_directory([("per_layer_token_embd.weight", 0)]))
for _file, _size in ((_first, 5 * _MIB), (_second, 9 * _MIB)):
    os.truncate(_file, _size)
_tensors, _shape = gguf.whole_model(_first)
check(set(_tensors) == {"token_embd.weight", "blk.0.ffn_up_exps.weight",
                        "per_layer_token_embd.weight"}
      and _tensors["per_layer_token_embd.weight"] > 8 * _MIB
      and _shape["n_layers"] == 28,
      f"a split model is weighed whole, and described by its first file ({_tensors})")

_moe = {"token_embd.weight": 200 * _MIB, "output.weight": 800 * _MIB,
        "blk.0.ffn_up_exps.weight": 4000 * _MIB, "blk.1.ffn_up_exps.weight": 4000 * _MIB,
        "per_layer_token_embd.weight": 11000 * _MIB}
_flags = "--cache-ram N  --ctx-checkpoints N"
_card = "  Vulkan0: NVIDIA GeForce GTX 1650 (4096 MiB, 3900 MiB free)\n"


def _bounded(*extra, ram=10_000, state_mb=252, help_text=_flags, devices=_card,
             command=("/bin/llama-server", "-m", "/m.gguf"), whole=None):
    def run(arguments, **_kwargs):
        text = help_text if "--help" in arguments else devices
        return type("R", (), {"stdout": text, "stderr": "", "returncode": 0})()
    original = gguf.whole_model
    gguf.whole_model = whole or (
        lambda _path: (_moe, {"recurrent_bytes": state_mb * _MIB}))
    try:
        command = [*command, *extra]
        result = llama_cpp.bounded_memory(
            command, run_fn=run, available_mb=ram,
            gpus=[{"name": "NVIDIA GeForce GTX 1650"}])
    finally:
        gguf.whole_model = original
    check(result[:len(command)] == command, f"the command itself is kept ({extra})")
    added = result[len(command):]
    return {name: int(value) for name, value in zip(added[::2], added[1::2])}


_split = ("-ngl", "99", "--n-cpu-moe", "2")
_tight = _bounded(*_split, ram=9_400)
check(_tight["--ctx-checkpoints"] == llama_cpp.MIN_CHECKPOINTS
      and 0 < _tight["--cache-ram"] < 500,
      f"with the experts filling the RAM, almost nothing is hoarded ({_tight})")
check(_bounded(*_split, ram=8_300)["--cache-ram"] == 0,
      "with nothing to spare, old conversations are not kept at all")
_roomy = _bounded(*_split, ram=20_000)
check(_roomy["--cache-ram"] > _tight["--cache-ram"]
      and _roomy["--cache-ram"] + 63 * _roomy.get("--ctx-checkpoints", 32)
      <= 20_000 - 8_200, f"more RAM keeps more, and still inside what is left ({_roomy})")
check(_bounded(*_split, ram=64_000) == {}, "a machine with room to spare is left alone")
check(_bounded("-ngl", "99", "--n-cpu-moe", "1", ram=9_400)["--cache-ram"] > _tight["--cache-ram"],
      "only the experts that stay in RAM are counted")
check(_bounded("-ngl", "99")["--cache-ram"] > _bounded()["--cache-ram"]
      > _bounded(devices="  Vulkan0: Intel UHD 630 (11859 MiB, 9000 MiB free)\n")["--cache-ram"],
      "whole on the card, split by llama.cpp, and a card that borrows this RAM "
      "each leave a different amount")
check(_bounded("-ngl", "0") == _bounded(devices="") != _bounded("-ngl", "99"),
      "a command that puts no layer on the card leaves them all in RAM")
_blocks = {"token_embd.weight": 100 * _MIB, "output.weight": 100 * _MIB,
           **{f"blk.{n}.ffn_up.weight": 1000 * _MIB for n in range(4)}}
_devices = [
    {"id": "Vulkan0", "name": "NVIDIA GeForce GTX 1650", "total_mb": 4096, "free_mb": 3900}]


def _in_ram(layers):
    return llama_cpp._weights_in_ram_mb(
        ["/bin/llama-server", "-ngl", layers], _blocks, _devices,
        [{"name": "NVIDIA GeForce GTX 1650"}])


check([_in_ram(n) for n in ("0", "1", "2", "3", "99")] == [4200, 4100, 3100, 2100, 0],
      f"-ngl N leaves in RAM the blocks it did not name ({[_in_ram(n) for n in '0123']})")
_disk = ("--cache-disk", "/tmp/p", "--cache-disk-max-size", "2048")


def _keeps_disk(ram):
    original = gguf.whole_model
    gguf.whole_model = lambda _path: (_moe, {"recurrent_bytes": 252 * _MIB})
    try:
        result = llama_cpp.bounded_memory(
            ["/bin/llama-server", "-m", "/m.gguf", *_split, *_disk], available_mb=ram,
            run_fn=lambda arguments, **_k: type("R", (), {
                "stdout": _flags if "--help" in arguments else _card,
                "stderr": "", "returncode": 0})(),
            gpus=[{"name": "NVIDIA GeForce GTX 1650"}])
    finally:
        gguf.whole_model = original
    return [word in result for word in _disk]


check(_keeps_disk(9_400) == [False] * 4 and _keeps_disk(12_000) == [True] * 4,
      "prompts on disk are given up only where not even one would fit in the memory "
      "they pass through")
check(set(_bounded(*_split, state_mb=0)) == {"--cache-ram"},
      "a model without recurrent state makes no checkpoints to limit")
check(_bounded(*_split, "--cache-ram", "77", "-ctxcp", "9") == {},
      "a limit already in the command is not overruled")
check(_bounded(*_split, help_text="--something-else") == {},
      "a build without the options is not given them")
check(_bounded(command=("/opt/serve.sh", "-m", "/m.gguf")) == {},
      "a script of the user's own is run as written")


def _unreadable(_path):
    raise gguf.GGUFError("not a GGUF")


check(_bounded(*_split, whole=_unreadable) == {},
      "a model that cannot be weighed still starts, as it did before")

# --- the table the choice is actually made on -------------------------------

import setup_llamacpp
from i18n import Translator

tr = Translator("en")
pt = Translator("pt-BR")
check("half" not in tr.t("llamacpp.cache.option.q8_0", context="12.7K").casefold()
      and "double" not in tr.t("llamacpp.cache.explain").casefold(),
      "the cache screen promises only a smaller cache and more context")
check("metade" not in pt.t("llamacpp.cache.option.q8_0", context="12,7K").casefold()
      and "dobro" not in pt.t("llamacpp.cache.explain").casefold(),
      "the Portuguese cache screen makes the same bounded promise")
GTX1650, OVERHEAD = 4096, 768
# The rows read available RAM to tell "part on CPU" from "does not fit". Fixed
# here to this machine's measured figure, so the rows do not change with the
# machine running the check.
hardware.ram_available_mb = lambda: 8000
gtx = model_discovery.machine(vram_mb=GTX1650, gpu_count=1,
                              bandwidth_gbs=128.0, name="NVIDIA GeForce GTX 1650")


def fixture(**overrides):
    return dict({"name": "fixture", "model_bytes": 2_007_400_000, "n_layers": 36,
                 "n_kv_heads": 8, "head_dim": 128, "context_length": 32768,
                 "quantization": "Q4_K_M", "origin": "local"}, **overrides)


def cells_for(**overrides):
    item = fixture(**overrides)
    return item, setup_llamacpp._row(item, tr, GTX1650, OVERHEAD, 1, gtx)


def table_for(items, **kwargs):
    """Through the same call the screen makes, never through a parallel path.

    Task 055 names this trap by name: a check that entered through an orphan
    function proved a list no screen draws, twice.
    """
    rows = [setup_llamacpp._row(item, tr, GTX1650, OVERHEAD, 1, gtx)
            for item in items]
    return model_discovery.model_table(rows, gtx, translate=tr.t, **kwargs)


# A yes/no computed at one fixed context produced rows reading "does not fit"
# directly above a screen offering that same model seven thousand tokens.
item, row = cells_for()
check(row["fit"] == "9K ctx" and item["context_ceiling"] == 10052,
      f"the fit cell states the context this card holds, and the launch command carries it ({row['fit']})")
check(row["tps"].isdigit() and int(row["tps"]) > 0,
      f"the throughput cell is a bare number, with no word inside it ({row['tps']})")
check(row["name"] == "fixture Q4_K_M",
      "the precision is written once, not repeated out of the file name")

_item, tight = cells_for(model_bytes=3_400_000_000)
check("tight" in tight["fit"] and "0K" not in tight["fit"],
      f"a scrap of context is marked as tight and never rounded down to nothing ({tight['fit']})")
_item, huge = cells_for(model_bytes=40_000_000_000)
check(huge["fit"].lower().startswith("does not fit"),
      f"a model with no room at all still appears, saying it does not fit ({huge['fit']})")
# The estimate is bytes per token over the bus of the card that holds the
# weights, so it says nothing about a model this card does not hold. A row
# reading "does not fit" beside a confident throughput was on screen.
check(huge["tps"] == model_discovery.EMPTY_CELL,
      f"and it claims no throughput on a card that cannot hold it ({huge['tps']})")
spill_item, spill = cells_for(model_bytes=5_780_090_816, n_layers=33,
                              n_kv_heads=4, head_dim=256, context_length=262144)
check(spill["fit"].endswith("part on CPU") and spill_item["context_ceiling"]
      and spill["tps"] == model_discovery.EMPTY_CELL,
      f"weights bigger than the card but not than card plus RAM read part on CPU, with no GPU throughput ({spill['fit']}, {spill['tps']})")
_item, blind = cells_for(geometry_missing=["n_layers"])
check(blind["fit"] == tr.t("model.fit.unknown"),
      "a model whose geometry could not be read claims no context it cannot compute")

check(model_discovery._row_name({"name": "Q4_K_M", "quantization": "Q4_K_M"})
      == "Q4_K_M",
      "a file named only after its precision keeps a name at all")

# --- the header, drawn by the piece that draws the rows ----------------------

table = table_for([fixture(name="granite-4.1-3b"),
                   fixture(name="Hermes-3-Llama-3.2-3B", model_bytes=1_900_000_000),
                   fixture(name="LFM2.5-2.6B", model_bytes=700_000_000)],
                  state_header="WHERE")
lines = [table["header"], *table["rows"]]
check("GTX 1650" in table["header"] and "NVIDIA" not in table["header"],
      f"the card names the column once, trimmed to the part that names the part ({table['header']})")
check(all(len(line) <= 80 for line in lines),
      f"every line fits in 80 columns (widest was {max(len(line) for line in lines)})")

# Alignment is the point of a table, and it has to come from the whole list.
positions = [line.index("GiB") for line in table["rows"]]
check(len(set(positions)) == 1,
      f"the columns line up because the width came from the whole list, not from each row ({positions})")
tps_column = table["header"].index("TOK/S")
check(all(row[tps_column:].split()[0].isdigit() for row in table["rows"]),
      "and the header sits over the column it names, drawn from the same widths")

# A column whose every row says the same thing is a word repeated down the page.
check("WHERE" not in table["header"] and "your folder" in table["legend"],
      f"a column identical on every row is said once above the table instead ({table['header']})")

mixed = table_for([fixture(name="a"), fixture(name="b", origin="ollama")],
                  state_header="WHERE")
check("WHERE" in mixed["header"],
      "and it comes back as a column as soon as the rows differ")

# --- where the throughput comes from, said once and never in the cell --------

check("estimated" in table["legend"] and "GTX 1650" in table["legend"],
      f"the legend says the numbers are estimates and from which card ({table['legend']})")

no_bandwidth = model_discovery.machine(vram_mb=4096, gpu_count=1,
                                       bandwidth_gbs=None, name="Some GPU")
dark = model_discovery.model_table(
    [model_discovery.model_row(fixture(), no_bandwidth, translate=tr.t)],
    no_bandwidth, translate=tr.t)
check("-" in dark["rows"][0] and "no memory bandwidth is published" in dark["legend"],
      "a card with no published bandwidth gets dashes and a reason, never a guessed number")

benched = model_discovery.model_row(
    fixture(name="m", measured_here={"tokens_per_second": 36.2, "humaneval": "17/20"}),
    no_bandwidth, translate=tr.t)
check(benched["tps"] == "36" and benched["measured"] is True
      and "17/20" in benched["rankings"],
      f"a measurement of this exact file outranks any estimate ({benched})")
measured_table = model_discovery.model_table(
    [benched, model_discovery.model_row(fixture(name="other"), gtx, translate=tr.t)],
    gtx, translate=tr.t)
check("m" in measured_table["legend"] and "measured here" in measured_table["legend"],
      f"and the legend names which model was measured ({measured_table['legend']})")

# --- the weights a profile is already serving --------------------------------
#
# The screen that lists what this computer can run opened with nothing on it,
# on a machine that was serving a model at that very moment. It scanned only the
# folder this program downloads into, the Ollama store, and folders the user had
# registered by hand, so a weight in anybody's own directory was invisible even
# while it was answering requests.


sys.path.insert(0, str(HERE))
from gguf_fixture import write_gguf, dense_keys

served_root = root / "served"
served_root.mkdir()
weight = write_gguf(served_root / "a-model-Q4_K_M.gguf", dense_keys())
sibling = write_gguf(served_root / "another-model-Q4_K_M.gguf", dense_keys())

check(setup_llamacpp._served_weight({"weights": str(weight)}) == weight,
      "the weights field a saved profile carries names the file being served")
check(setup_llamacpp._served_weight(
          {"autostart": {"cmd": ["llama-server", "-m", str(weight), "-c", "8192"]}})
      == weight,
      "and so does the -m of a launch command this program can read")
check(setup_llamacpp._served_weight({"weights": str(served_root / "gone.gguf")}) is None,
      "a recorded weight that is no longer on disk names nothing")


class FakeProps:
    """The /props answer of a llama-server, which is the only thing that knows
    the file when the launch command is a wrapper script."""

    def __init__(self, payload):
        self.payload = payload
        self.asked = []

    def __call__(self, url, timeout=None):
        self.asked.append(url)
        return self

    def __enter__(self):
        return io.BytesIO(json.dumps(self.payload).encode())

    def __exit__(self, *_exception):
        return False


props = FakeProps({"model_path": str(weight)})
wrapper = {"base_url": "http://127.0.0.1:8080/v1",
           "autostart": {"cmd": [str(served_root / "start-llama-server.sh")]}}
check(setup_llamacpp._served_weight(wrapper, props) == weight
      and props.asked == ["http://127.0.0.1:8080/props"],
      f"and a wrapper script is resolved by asking the running server ({props.asked})")

remote = FakeProps({"model_path": str(weight)})
check(setup_llamacpp._served_weight(
          {"base_url": "https://api.example.invalid/v1"}, remote) is None
      and remote.asked == [],
      "somebody else's endpoint is never asked: its file is on somebody else's disk")


def refuses(_url, timeout=None):
    raise OSError("connection refused")


check(setup_llamacpp._served_weight(wrapper, refuses) is None,
      "a server that is not answering costs the screen nothing and raises nothing")

served_config = root / "served-config.json"
config.save(dict(config.empty_config(), profiles={"served": wrapper}), served_config)
folders = setup_llamacpp.served_weight_dirs(served_config, props)
check(folders == [served_root],
      f"the folder is what is scanned, not the one file, so the models kept "
      f"beside it are offered too ({folders})")
import local_models

# The real machine's HOME has no business in this list: the developer's own
# downloaded weight showed up in it and failed three checks that had nothing
# to do with it. Everything read here is what this check built.
listed, _problems = local_models.available(
    home_dir=root, environ={}, extra_dirs=folders)
check({item["path"] for item in listed} == {str(weight), str(sibling)},
      "and both of them reach the list the choice is made on")

# The collection with subfolders, which is what a collection looks like after a
# while, and the sequence that emptied it on the developer's machine: the screen
# lists ten because the served weight sits at the root, he picks the one inside
# a subfolder, and from then on the folder derived from the new profile is that
# subfolder and the other nine are gone. The folder searched is remembered when
# a model is taken out of it, so the second opening still sees the collection.
deep = served_root / "qwen3-4b"
deep.mkdir()
deep_weight = write_gguf(deep / "deep-model-Q4_K_M.gguf", dense_keys())
collection = {str(weight), str(sibling), str(deep_weight)}

before, _problems = local_models.available(
    home_dir=root, environ={},
    extra_dirs=setup_llamacpp.search_dirs(served_config, props))
check({item["path"] for item in before} == collection,
      f"a collection kept in subfolders is listed whole while the root is the "
      f"folder being served ({len(before)} rows)")

chosen = next(item for item in before if item["path"] == str(deep_weight))
served_data = config.load(served_config)
remembered = setup_llamacpp.remember_folder(served_data, chosen)
# The profile now serves the weight inside the subfolder, which is what saving
# it does, so deriving alone would answer with the subfolder from here on.
served_data["profiles"]["served"] = {"weights": str(deep_weight)}
config.save(served_data, served_config)
after, _problems = local_models.available(
    home_dir=root, environ={},
    extra_dirs=setup_llamacpp.search_dirs(served_config, props))
check(remembered and config.load(served_config)["model_dirs"] == [str(served_root)],
      f"choosing one out of it writes down the folder that was searched, not "
      f"the subfolder the file sits in ({config.load(served_config).get('model_dirs')})")
check({item["path"] for item in after} == collection,
      f"so picking the model in the subfolder does not take the other models "
      f"off the screen ({sorted(Path(item['path']).name for item in after)})")

# Written down once. A second choice out of the same collection must not grow
# the configuration a line at a time, and a subfolder of a folder already
# listed is already searched.
again = setup_llamacpp.remember_folder(
    config.load(served_config),
    # From the full list, so that a screen which lost its rows fails on the
    # line that says so instead of on a lookup here, taking the rest with it.
    next(item for item in before if item["path"] == str(weight)))
deeper = setup_llamacpp.remember_folder(config.load(served_config), chosen)
check(not again and not deeper,
      "and a folder already covered by one that is listed is not listed again")

# --- the download screen ----------------------------------------------------
#
# It used to be a bare prompt asking for a "model reference", which is a
# question only somebody who already knows the answer can answer. What Hugging
# Face answers to "what is popular in GGUF" is also not an answer to "what can I
# run here": measured live on 2026-08-24 it was a page of 27B models, one of
# which survived resolution and did not fit the card asking. So the reviewed
# catalogue leads the list.
import setup_ollama

hub_screens = []
reviewed = dict(fixture(name="Reviewed-3B"), repo="org/Reviewed-3B-GGUF",
                file="reviewed-Q4_K_M.gguf", curated=True)
live_find = dict(fixture(name="Found-27B", model_bytes=15 * 1024 ** 3),
                 repo="org/Found-27B-GGUF", file="found-Q4_K_M.gguf")
original_curated = setup_ollama.curated_gguf_models
original_discover = model_discovery.discover_models
original_quantization = setup_ollama._choose_quantization
original_select = setup_llamacpp.terminal_ui.select
try:
    setup_ollama.curated_gguf_models = lambda *_a, **_k: [reviewed]
    model_discovery.discover_models = lambda *_a, **_k: ([live_find, reviewed], [])
    setup_ollama._choose_quantization = lambda model, *_a, **_k: model
    setup_llamacpp.terminal_ui.select = lambda title, options, **kwargs: (
        hub_screens.append((title, options)) or 0)
    picked = setup_llamacpp._choose_from_hub(tr, lambda _prompt="": "")
finally:
    setup_ollama.curated_gguf_models = original_curated
    model_discovery.discover_models = original_discover
    setup_ollama._choose_quantization = original_quantization
    setup_llamacpp.terminal_ui.select = original_select

_hub_title, hub_options = hub_screens[-1]
check(len(hub_options) == 4 and "Reviewed-3B" in hub_options[0],
      f"the download screen offers models, with the reviewed one first, "
      f"instead of an empty prompt ({hub_options})")
check("Found-27B" in hub_options[1]
      and (picked or {}).get("repo") == reviewed["repo"]
      and (picked or {}).get("file") == reviewed["file"],
      f"a live find is listed after it, once, and choosing a row returns the "
      f"file that row names ({(picked or {}).get('file')})")

# --- the device row, and when the card is measured ---------------------------
#
# Free without total made a 4 GB card read as a 1.5 GB one, next to an
# integrated GPU claiming 7.4 GiB of borrowed system RAM: by the numbers on the
# rows, the discrete card was the smaller device.
integrated = {"id": "Vulkan0", "name": "Intel(R) UHD Graphics 630 (CFL GT2)",
              "total_mb": 11859, "free_mb": 7602}
discrete = {"id": "Vulkan1", "name": "NVIDIA GeForce GTX 1650",
            "total_mb": 4342, "free_mb": 1561}
cards = [{"name": "NVIDIA GeForce GTX 1650", "vram_mb": 4096}]
check(llama_cpp.dedicated_devices([integrated, discrete], cards) == {"Vulkan1"},
      "a second source, not the bigger number, says which device has memory of "
      "its own")
check(llama_cpp.preferred_device([integrated, discrete], cards) is discrete,
      "and that is the one the cursor starts on")

device_screens = []
original_device_select = setup_llamacpp.terminal_ui.select
original_list_devices = llama_cpp.list_devices
original_gpus = hardware.gpus
real_gpu_queries = []
try:
    llama_cpp.list_devices = lambda _executable: [integrated, discrete]
    hardware.gpus = lambda: real_gpu_queries.append(True) or []
    setup_llamacpp.terminal_ui.select = lambda title, options, **kwargs: (
        device_screens.append(options) or 0)
    setup_llamacpp.choose_device(
        tr, lambda _prompt="": "", "llama-server", gpus=cards)
finally:
    llama_cpp.list_devices = original_list_devices
    hardware.gpus = original_gpus
    setup_llamacpp.terminal_ui.select = original_device_select
rows = device_screens[-1]
check(not real_gpu_queries,
      f"the offline device check never queries the machine's real GPU ({real_gpu_queries})")
check("1.5 of 4.2 GiB free" in rows[1],
      f"the row states free and total, so a card is never reported as smaller "
      f"than it is ({rows[1]})")
check("system RAM" in rows[0],
      f"and borrowed system memory is named on the row that borrows it ({rows[0]})")
check("system RAM" not in rows[1],
      f"and dedicated memory is not mislabeled as borrowed ({rows[1]})")

# Everything on those screens is read off the card, and the server this session
# started for the outgoing model is still holding it. Measured around it, this
# machine reported 1.5 GiB free of a 4 GiB card, the ceiling came out at 6730
# tokens for a model whose real ceiling there is 32768, and the context screen
# then had no value it would accept.
released_before = []
measured_after = []
original_ensure = setup_llamacpp.ensure_server
original_choose_model = setup_llamacpp.choose_model
original_choose_device = setup_llamacpp.choose_device
original_choose_context = setup_llamacpp.choose_context
try:
    setup_llamacpp.ensure_server = lambda *_a, **_k: ("llama-server", "user")
    setup_llamacpp.choose_model = lambda *_a, **_k: None
    setup_llamacpp.choose_device = lambda *_a, **_k: measured_after.append(
        "measured") or "Vulkan1"
    setup_llamacpp.run("en", lambda _prompt="": "", None, tr,
                       release_fn=lambda: released_before.append(len(measured_after)))
    # choose_model returning None leaves before any measurement, so the release
    # must not have happened yet either: stopping somebody's server for a screen
    # they backed out of is a reload they did not ask for.
    check(released_before == [] and measured_after == [],
          f"backing out before a model is chosen releases nothing "
          f"({released_before})")
    setup_llamacpp.choose_model = lambda *_a, **_k: fixture(path="/tmp/x.gguf")
    setup_llamacpp.choose_context = lambda *_a, **_k: None
    setup_llamacpp.run("en", lambda _prompt="": "", None, tr,
                       release_fn=lambda: released_before.append(len(measured_after)))
finally:
    setup_llamacpp.ensure_server = original_ensure
    setup_llamacpp.choose_model = original_choose_model
    setup_llamacpp.choose_device = original_choose_device
    setup_llamacpp.choose_context = original_choose_context
check(released_before == [0] and measured_after == ["measured"],
      f"and once a model is chosen the outgoing server is released before the "
      f"card is measured, not after ({released_before}, {measured_after})")

# From the context screen to the saved command: weights larger than the card
# reach the profile without -ngl and with the context the menu was capped at,
# not the "no limit" menu that let 65536 through.
import setup_ollama
offered = []
originals = (hardware.ram_available_mb, model_discovery.local_vram,
             setup_ollama._choose_context, setup_llamacpp._choose_cache_type)
try:
    hardware.ram_available_mb = lambda: 8000
    model_discovery.local_vram = lambda: (4096, 1)
    setup_ollama._choose_context = (
        lambda limit, _input, _tr: offered.append(limit) or limit)
    setup_llamacpp._choose_cache_type = lambda *_a: "f16"
    chosen = original_choose_context(
        tr, lambda _prompt="": "", dict(ornith_9b, name="Ornith-1.5-9B"))
finally:
    (hardware.ram_available_mb, model_discovery.local_vram,
     setup_ollama._choose_context, setup_llamacpp._choose_cache_type) = originals
check(chosen is not None and chosen[2] is True and offered and offered[0]
      and chosen[0] == offered[0] < 262144,
      f"the context menu for a model larger than the card is capped, and marked partial ({offered}, {chosen})")
# An integrated GPU reports this same RAM as its own. Adding the two offered a
# context for memory the machine does not have.
offered.clear()
listed = llama_cpp.list_devices
asked_of_run = []
try:
    hardware.ram_available_mb = lambda: 8000
    model_discovery.local_vram = lambda: (0, 0)
    setup_ollama._choose_context = (
        lambda limit, _input, _tr: offered.append(limit) or limit)
    setup_llamacpp._choose_cache_type = lambda *_a: "f16"
    for shares, ram in ((False, 8000), (True, 8000), (False, 4000), (True, 3000)):
        hardware.ram_available_mb = lambda _ram=ram: _ram
        original_choose_context(
            tr, lambda _prompt="": "", dict(ornith_9b, name="Ornith-1.5-9B"),
            device_free_mb=4000, may_share_ram=shares)
    setup_llamacpp.ensure_server = lambda *_a, **_k: ("/bin/llama-server", "user")
    setup_llamacpp.choose_model = lambda *_a, **_k: {"name": "m"}
    setup_llamacpp.choose_context = lambda *_a, **k: asked_of_run.append(k["may_share_ram"])
    for name in ("Intel UHD 630", "NVIDIA GeForce GTX 1650"):
        llama_cpp.list_devices = lambda *_a, _name=name, **_k: [
            {"id": "Vulkan0", "name": _name, "total_mb": 4096, "free_mb": 4000}]
        setup_llamacpp.choose_device = lambda *_a, **_k: "Vulkan0"
        hardware_gpus, hardware.gpus = hardware.gpus, lambda: [
            {"name": "NVIDIA GeForce GTX 1650"}]
        try:
            setup_llamacpp.run("en", lambda _p="": "", Path(tempfile.mkdtemp()) / "c.json", tr)
        finally:
            hardware.gpus = hardware_gpus
finally:
    (hardware.ram_available_mb, model_discovery.local_vram,
     setup_ollama._choose_context, setup_llamacpp._choose_cache_type) = originals
    llama_cpp.list_devices = listed
    setup_llamacpp.ensure_server = original_ensure
    setup_llamacpp.choose_model = original_choose_model
    setup_llamacpp.choose_device = original_choose_device
    setup_llamacpp.choose_context = original_choose_context
check(offered[0] > offered[1] == offered[2] > 0 and not offered[3]
      and asked_of_run == [True, False],
      f"memory an integrated GPU borrows is counted once ({offered}, {asked_of_run})")
asked_prompts = []
original_support = llama_cpp.supports_prompt_cache
original_select = setup_llamacpp._select
try:
    setup_llamacpp._select = lambda _tr, title, options, *_a, **_k: (
        asked_prompts.append(options) or 1)
    llama_cpp.supports_prompt_cache = lambda _exe: False
    off = setup_llamacpp.choose_prompt_cache(tr, None, "x")
    llama_cpp.supports_prompt_cache = lambda _exe: True
    on = setup_llamacpp.choose_prompt_cache(tr, None, "x")
finally:
    llama_cpp.supports_prompt_cache = original_support
    setup_llamacpp._select = original_select
check(off == 0 and on > 0 and len(asked_prompts) == 1
      and asked_prompts[0][0].startswith("No"),
      "the question is only asked when the build can, and the first answer is no")
partial_profile = {}
setup_llamacpp.save_profile(
    partial_profile, dict(ornith_9b, name="Ornith-1.5-9B", path="/m.gguf"),
    "/bin/llama-server", chosen[0] if chosen else 32768, "Vulkan1", 8080,
    partial=True)
full_profile = {}
setup_llamacpp.save_profile(
    full_profile, dict(ornith_9b, name="Ornith-1.5-9B", path="/m.gguf"),
    "/bin/llama-server", 32768, "Vulkan1", 8080)
saved = lambda data: next(iter(data["profiles"].values()))["autostart"]["cmd"]
check("-ngl" not in saved(partial_profile) and "-ngl" in saved(full_profile),
      "the saved command drops -ngl for a partial offload and keeps it otherwise")

# Whether a build loads an architecture, asked before a download rather than
# answered by a server that dies loading it.
check(llama_cpp.build_number("b12611") == 12611
      and llama_cpp.build_number("version: 0.4.0-dev (build 10955, commit 2f5)") == 10955
      and llama_cpp.build_number("0.4.0-dev") is None
      and llama_cpp.build_number("build 10955") == 10955
      and llama_cpp.build_number(None) is None,
      "a build number is read from a tag or a --version line")
check(llama_cpp.loads_architecture("inkling2_loop", 12610) is False
      and llama_cpp.loads_architecture("inkling2_loop", 12611) is True
      and llama_cpp.loads_architecture("llama", 100) is None
      and llama_cpp.loads_architecture("inkling2_loop", None) is None,
      "an architecture newer than the build is refused, an unknown one is not judged")
version_dir = Path(tempfile.mkdtemp())
version_server = version_dir / "llama-server"
version_server.write_text("#!/bin/sh\n")
version_server.chmod(0o755)
asked = []
original_find = llama_cpp.find_server
try:
    llama_cpp.find_server = lambda *_a, **_k: (version_server, "user")
    seen_build = llama_cpp.local_build(
        record_path=version_dir / "absent.json",
        run_fn=lambda command, **_k: asked.append(command) or type("R", (), {
            "stdout": "", "stderr": "version: 0.4.0-dev (build 13171, commit abc)\n"})())
    broken_build = llama_cpp.local_build(
        record_path=version_dir / "absent.json",
        run_fn=lambda *_a, **_k: (_ for _ in ()).throw(OSError("exec format error")))
finally:
    llama_cpp.find_server = original_find
check(seen_build == 13171 and asked and asked[-1][-1] == "--version",
      f"the build of a user's own server comes from --version ({seen_build})")
check(broken_build is None,
      "a server that cannot run answers no build, not an exception")

print()
if failures:
    print(f"{len(failures)} FAILURE(S):")
    for failure in failures:
        print(f"  - {failure}")
    raise SystemExit(1)
print("ISAAC LLAMA.CPP OK: backend choice, verified install, refusals and removal")
