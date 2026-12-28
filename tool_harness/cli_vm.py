"""`isaacli vm`: the virtual machine `isaacli agent` works in.

Its own desktop and its own Chrome, with no way to this computer's files or to
the home network. isaacli runs inside it, in a terminal on that desktop, and
the window is Virtual Machine Manager's, so whoever opens it can take over the
keyboard and the mouse at any time.

Everything created here has one name, and `remove` takes all of it away.
"""
import glob
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

import config
import debug
import hardware
import local_models
import skills
import units
from cli_i18n import t
from cli_presentation import say, wrap_text

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "contrib" / "vm"
NAME = "isaacli"
GUEST_HOME = "/home/isaac"
DISK = f"{NAME}.qcow2"
FILTER = "isaacli-no-lan"
SNAPSHOT = "clean"
URI = "qemu:///system"
IMAGE = "resolute-server-cloudimg-amd64.img"
IMAGE_URL = "https://cloud-images.ubuntu.com/resolute/current"
PROGRAMS = ("virsh", "virt-install", "virt-manager", "xorriso", "ssh", "ssh-keygen")
DISK_GIB = 60
# The least its desktop, Chrome and the agent work in. How much it really gets
# is worked out from this computer at every start.
MIN_MEMORY_MIB = 2560
# KiB/s. Building it downloads about 2 GB, and the rest of the house is online.
DOWNLOAD_LIMIT = "4000,6000,4000"
INSTALL_SECONDS = 60 * 60
# The installation ends with a reboot, and until then the machine can go away in
# the middle of what comes next: the mark has to be older than this boot.
INSTALLED = ('test "$(stat -c %Y /var/lib/isaacli-ready)" -lt '
             '"$(date -d "$(uptime -s)" +%s)"')


def state_dir(home_dir=None):
    return local_models.data_dir(home_dir) / "vm"


def cache_dir():
    return config.cache_path() / "vm"


def _run(*command, check=True, **keywords):
    if "input" not in keywords:
        # ssh reads whatever it inherits, and a probe would eat what was piped
        # to the command that comes after it.
        keywords.setdefault("stdin", subprocess.DEVNULL)
    result = subprocess.run(
        [str(part) for part in command], capture_output=True, text=True, check=False,
        env={**os.environ, "LIBVIRT_DEFAULT_URI": URI, "LC_ALL": "C"}, **keywords)
    if check and result.returncode != 0:
        lines = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(t("cli.vm.command_failed", command=command[0],
                             reason=lines[-1] if lines else result.returncode))
    return result


def exists():
    return shutil.which("virsh") is not None and _run(
        "virsh", "dominfo", NAME, check=False).returncode == 0


def running():
    """On in any way: one still shutting down holds its memory and its card."""
    return _run("virsh", "domstate", NAME, check=False).stdout.strip() not in (
        "", "shut off")


def _address():
    """The address that answers. A machine that booted twice holds two leases,
    one of them dead, and libvirt lists both."""
    listed = _run("virsh", "domifaddr", NAME).stdout
    for found in re.finditer(r"(\d+\.){3}\d+", listed):
        try:
            socket.create_connection((found.group(0), 22), timeout=1).close()
        except OSError as error:
            debug.note("cli_vm._address", f"{found.group(0)}: {error}")
        else:
            return found.group(0)
    raise RuntimeError(t("cli.vm.no_address"))


def _network_card():
    return re.search(r"([0-9a-f]{2}:){5}[0-9a-f]{2}", _run(
        "virsh", "domiflist", NAME).stdout).group(0)


def _ssh(*command):
    address = _address()
    folder = state_dir()
    return ["ssh", "-i", str(folder / "key"), "-o", "IdentitiesOnly=yes",
            "-o", f"UserKnownHostsFile={folder / 'known_hosts'}",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=5",
            "-o", "LogLevel=ERROR", f"isaac@{address}", *command]


def _guest(command, **keywords):
    return _run(*_ssh(command), **keywords)


def _wait(condition, seconds, key):
    limit = time.monotonic() + seconds
    while True:
        try:
            if condition():
                return
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            debug.note("cli_vm._wait", str(error))
        if time.monotonic() > limit:
            raise RuntimeError(t(key))
        time.sleep(3)


def _answers(command="true"):
    """virt-install leaves the machine off at its first reboot, which is how
    the installation ends, so one found off is turned on again."""
    def condition():
        if not running():
            _run("virsh", "start", NAME)
        return _guest(command, timeout=20).returncode == 0
    return condition


def _holds_a_card():
    return "<hostdev" in _run(
        "virsh", "dumpxml", NAME, "--inactive", check=False).stdout


def _memory_now():
    """What the machine takes at this start, and the most it could, in MiB.

    A fixed amount is wrong on every computer but one: too much for a small or
    busy one, which froze, and too little for a large one.
    """
    total, free = hardware.ram_mb(), hardware.ram_available_mb()
    # With a graphics card passed to it the machine takes the whole amount at
    # once, and what it has the card for is a model, which needs the room.
    # Without one the amount is only how far it may grow as it works.
    most = max(MIN_MEMORY_MIB, total * 3 // 4 if _holds_a_card() else total // 2)
    # Kept for what is open here to grow into. Without it the desktop stops
    # answering before the kernel gets to end anything.
    keep = max(1536, total // 8)
    given = min(most, free - keep) // 256 * 256
    if given < MIN_MEMORY_MIB:
        raise RuntimeError(t("cli.vm.no_memory", free=f"{free / 1024:.1f}",
                             needed=f"{(MIN_MEMORY_MIB + keep) / 1024:.1f}"))
    return given, most // 256 * 256


def _set_memory(mebibytes):
    """For the next start only: a machine already on keeps what it has."""
    for action in ("setmaxmem", "setmem"):
        _run("virsh", action, NAME, f"{mebibytes}M", "--config")


def start():
    """Turn it on if it is off. True when it was this call that did it."""
    if not exists():
        raise RuntimeError(t("cli.vm.missing"))
    if running():
        # One that was shutting down ends off, and turning it on again goes
        # through the memory below like any other start.
        _wait(lambda: not running() or _guest("true", timeout=20).returncode == 0,
              120, "cli.vm.no_answer")
        if running():
            return False
    given, most = _memory_now()
    try:
        _set_memory(given)
        _run("virsh", "start", NAME)
    finally:
        # Turned on from another program, nobody measures: it gets the least.
        _set_memory(MIN_MEMORY_MIB)
    say(t("cli.vm.memory" if given == most else "cli.vm.memory_short",
          given=f"{given / 1024:.1f}", most=f"{most / 1024:.1f}"))
    _wait(lambda: _guest("true", timeout=20).returncode == 0, 120, "cli.vm.no_answer")
    return True


def stop():
    if not running():
        return
    # From inside, because the power button only opens a question on its desktop.
    try:
        _guest("sudo systemctl poweroff", check=False, timeout=20)
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        debug.note("cli_vm.stop", str(error))
        _run("virsh", "shutdown", NAME)
    _wait(lambda: not running(), 90, "cli.vm.no_shutdown")


def open_window():
    update(just_started=start())
    subprocess.Popen(
        ["virt-manager", "--connect", URI, "--show-domain-console", NAME],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True)
    say(t("cli.vm.opened"))


def _checkout():
    """The tracked files as they are on disk, so nothing private goes in."""
    if config.packaged():
        # Installed from a published package: everything in it is public already.
        listed = [str(path.relative_to(ROOT)) for path in ROOT.rglob("*")
                  if path.is_file() and path.suffix != ".pyc"]
    else:
        listed = _run("git", "-C", ROOT, "ls-files", "-z").stdout.split("\0")
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as archive:
        for name in listed:
            if name and (ROOT / name).exists():
                archive.add(ROOT / name, name, recursive=False)
    return packed.getvalue()


def pick_profile(data, wanted=None):
    """The model the machine will use: one it can reach over the internet."""
    profiles = data.get("profiles") or {}
    reachable = [name for name, item in profiles.items()
                 if str(item.get("base_url") or "").startswith("https://")
                 and not item.get("autostart")]
    if wanted:
        if wanted not in reachable:
            raise RuntimeError(t("cli.vm.bad_profile", name=wanted,
                                 names=", ".join(reachable) or "-"))
        return wanted
    seeing = [name for name in reachable if profiles[name].get("vision")]
    for group in (seeing, reachable):
        if group:
            default = data.get("default_profile")
            return default if default in group else group[0]
    raise RuntimeError(t("cli.vm.no_profile"))


def _files_of(item):
    """Every file a local model needs, or None when one of them is not ours.

    Only what isaacli keeps in its own folder is carried: a server installed by
    the system belongs to this computer and would not run in another one.
    """
    ours, files = local_models.data_dir(), set()
    command = item["autostart"].get("cmd") or [""]
    for word in {*command, item.get("weights") or ""}:
        path = Path(word)
        if not (path.is_absolute() and path.is_file()):
            continue
        if not path.is_relative_to(ours):
            return None
        split = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.gguf", path.name)
        if split:
            files.update(path.parent.glob(f"{glob.escape(split[1])}-*-of-{split[2]}.gguf"))
        elif word == command[0] and path.parent != ours:
            # The server comes with the libraries beside it.
            files.update(found for found in path.parent.rglob("*") if found.is_file())
        else:
            files.add(path)
    return files or None


def _send_files(files):
    """Put these in the same place inside, leaving out the ones already there."""
    ours = local_models.data_dir()
    listed = {}
    for path in files:
        status = path.stat()
        listed[str(path.relative_to(ours))] = [status.st_size, int(status.st_mtime)]
    missing = json.loads(_guest(
        "mkdir -p ~/.local/share/isaacli; cd ~/.local/share/isaacli; python3 -c '"
        "import json, os, sys\n"
        "def seen(name):\n"
        "    found = os.stat(name) if os.path.exists(name) else None\n"
        "    return found and [found.st_size, int(found.st_mtime)]\n"
        "print(json.dumps([n for n, s in json.load(sys.stdin).items() if seen(n) != s]))'",
        input=json.dumps(listed)).stdout)
    if not missing:
        return
    say(t("cli.vm.copying", size=units.gib(sum(listed[name][0] for name in missing))))
    card = _network_card()
    # The limit is for the internet, and this does not leave the computer.
    _run("virsh", "domiftune", NAME, card, "--inbound", "0", "--live")
    try:
        with subprocess.Popen(_ssh("tar -xf - -C ~/.local/share/isaacli"),
                              stdin=subprocess.PIPE) as inside:
            with tarfile.open(fileobj=inside.stdin, mode="w|", dereference=True) as archive:
                for name in sorted(missing):
                    archive.add(ours / name, name)
        if inside.returncode:
            raise RuntimeError(t("cli.vm.command_failed", command="tar",
                                 reason=inside.returncode))
    finally:
        _run("virsh", "domiftune", NAME, card, "--inbound", DOWNLOAD_LIMIT, "--live")


def _as_inside(item):
    """The profile with this computer's folders read as the machine's."""
    text = json.dumps(item)
    for here, there in ((local_models.data_dir(), ".local/share/isaacli"),
                        (config.cache_path(), ".cache/isaacli"), (Path.home(), "")):
        text = text.replace(json.dumps(str(here))[1:-1] + "/",
                            str(Path(GUEST_HOME, there)) + "/")
    item = json.loads(text)
    command = (item.get("autostart") or {}).get("cmd") or []
    for flag in ("-dev", "--device"):
        if flag in command:
            # The number a card has here. In there it is the only one.
            at = command.index(flag)
            del command[at:at + 2]
    return item


def _sync_model(wanted=None):
    """Make the model in there the one this computer uses. True if it changed.

    Goes in: that profile, its key if it has one, and for a local model the
    server and the weights. The other keys and the login of any cloud account
    stay out here, and what was configured inside stays as it was.
    """
    data = config.load()
    name = wanted or data.get("default_profile")
    item = (data.get("profiles") or {}).get(name) or {}
    files = _files_of(item) if item.get("autostart") and _holds_a_card() else None
    if files:
        _send_files(files)
    elif item.get("autostart") or not str(item.get("base_url") or "").startswith("https://"):
        if wanted is None and _guest("test -s ~/.config/isaacli/config.json",
                                     check=False).returncode == 0:
            say(t("cli.vm.model_kept", profile=name or "-"))
            return False
        name = pick_profile(data, wanted)
        item = data["profiles"][name]
    key = item.get("credential")
    fresh = {
        "config.json": (config.empty_config(), {
            "language": data.get("language"), "default_profile": name,
            "profiles": {name: _as_inside(item)}}),
        "secrets.json": ({}, {key: config.load_secret(key)} if key else {}),
    }
    answer = _guest(
        "umask 077; mkdir -p ~/.config/isaacli; cd ~/.config/isaacli; python3 -c '"
        "import json, os, sys\n"
        "changed = False\n"
        "for name, (empty, fresh) in json.load(sys.stdin).items():\n"
        "    old = json.load(open(name)) if os.path.exists(name) else empty\n"
        "    new = {**old, **fresh}\n"
        "    if \"profiles\" in fresh:\n"
        "        new[\"profiles\"] = {**old.get(\"profiles\", {}), **fresh[\"profiles\"]}\n"
        "    if new != old:\n"
        "        json.dump(new, open(name + \".new\", \"w\"), indent=2)\n"
        "        os.replace(name + \".new\", name)\n"
        "        changed = True\n"
        "print(changed)'", input=json.dumps(fresh)).stdout
    if answer.strip() != "True":
        return False
    say(t("cli.vm.updated", profile=name))
    return True


def _sync_code(just_started=False, new_model=False):
    """Make the isaacli inside the machine the very one that opened it.

    Copied and not shared: a shared folder would show the agent this checkout,
    with whatever is in it that is not part of the program. Every version has a
    folder of its own and `~/isaacli` points at the current one, so a program
    already open never finds files of another version under it.
    """
    packed = _checkout()
    version = hashlib.sha256(packed).hexdigest()[:16]
    current = _guest("readlink ~/isaacli", check=False).stdout.strip()
    changed = not current.endswith(version)
    if changed:
        subprocess.run(_ssh(f"""set -e
            all=.local/lib/isaacli; new=$all/{version}
            mkdir -p $all
            if [ ! -d $new ]; then
                rm -rf $all/partial; mkdir $all/partial
                tar -xf - -C $all/partial
                mv $all/partial $new
            fi
            [ -L isaacli ] || rm -rf isaacli
            ln -sfn $new isaacli
            for old in $all/*; do
                [ $old = $new ] || pgrep -f "$old/[t]ool_harness/" >/dev/null || rm -rf $old
            done"""), input=packed, check=True)
        say(t("cli.vm.synced"))
    if just_started:
        if changed or new_model:
            # The desktop opens isaacli by itself and may have been faster than
            # the copy. Nothing else is open yet, so it logs in again.
            _guest("sudo systemctl restart lightdm")
    # The brackets keep the search from finding the shell that runs it.
    elif _guest("pgrep -af '[t]ool_harness/cli.py' | grep -q"
                + (" ." if new_model else f"v {version}"),
                check=False).returncode == 0:
        say(t("cli.vm.older_open"))


def _sync_skills():
    """Take in the person's own skills, in the place of the ones taken before.

    They have a folder of their own in there, so one written inside is neither
    replaced nor deleted by this.
    """
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w", dereference=True) as archive:
        for skill in skills.find(None)[0].values():
            if skill.origin != "own":
                continue
            for path in skills.files(skill):
                archive.add(path, Path(skill.name) / path.relative_to(skill.folder))
    subprocess.run(_ssh("""set -e
        new=.config/isaacli/skills-from-computer
        rm -rf $new.new; mkdir -p $new.new
        tar -xf - -C $new.new
        rm -rf $new; mv $new.new $new"""), input=packed.getvalue(), check=True)


def update(wanted=None, just_started=False):
    """This isaacli, its skills and the model it uses, so both sides are the same."""
    _sync_skills()
    _sync_code(just_started, _sync_model(wanted))


def _matches(path, digest):
    if not path.exists():
        return False
    with open(path, "rb") as image:
        return hashlib.file_digest(image, "sha256").hexdigest() == digest


def _fetch_image():
    with urllib.request.urlopen(f"{IMAGE_URL}/SHA256SUMS", timeout=30) as response:
        sums = response.read().decode()
    found = re.search(rf"^([0-9a-f]{{64}}) [ *]{re.escape(IMAGE)}$", sums, re.M)
    if not found:
        raise RuntimeError(t("cli.vm.no_checksum"))
    path = cache_dir() / IMAGE
    if _matches(path, found.group(1)):
        return path
    say(t("cli.vm.downloading"))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(f"{IMAGE_URL}/{IMAGE}", timeout=60) as response, \
            open(partial, "wb") as target:
        shutil.copyfileobj(response, target, 1 << 20)
    if not _matches(partial, found.group(1)):
        partial.unlink()
        raise RuntimeError(t("cli.vm.bad_checksum"))
    partial.rename(path)
    return path


def _host_setting(pattern, *command):
    found = re.search(pattern, _run(*command, check=False).stdout)
    return found.group(1) if found else None


def cloud_init(public_key):
    """The template with this computer's language, keyboard and time zone."""
    values = {
        "@KEY@": public_key.strip(),
        "@LOCALE@": os.environ.get("LANG") or "en_US.UTF-8",
        "@KEYBOARD@": _host_setting(r"X11 Layout: *([a-z]+)", "localectl", "status") or "us",
        "@TIMEZONE@": _host_setting(r"Timezone=(\S+)", "timedatectl", "show") or "Etc/UTC",
    }
    text = (TEMPLATES / "cloud-init.yaml").read_text(encoding="utf-8")
    for marker, value in values.items():
        text = text.replace(marker, value)
    return text


def create(wanted=None):
    missing = [name for name in PROGRAMS if not shutil.which(name)]
    if missing:
        raise RuntimeError(t("cli.vm.programs", names=", ".join(missing)))
    if exists():
        raise RuntimeError(t("cli.vm.already"))
    # Asked before half an hour of work and not after it.
    pick_profile(config.load(), wanted)
    memory, _most = _memory_now()
    if "default" not in _run("virsh", "net-list", "--name").stdout.split():
        _run("virsh", "net-start", "default")
    gateway = re.search(r"ip address='([^']+)", _run(
        "virsh", "net-dumpxml", "default").stdout)
    if not gateway:
        raise RuntimeError(t("cli.vm.no_network"))
    image = _fetch_image()

    folder = state_dir()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not (folder / "key").exists():
        _run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "isaacli-vm",
             "-f", folder / "key")
    (folder / "known_hosts").unlink(missing_ok=True)
    seed = folder / "user-data"
    seed.write_text(cloud_init((folder / "key.pub").read_text()), encoding="utf-8")
    rules = folder / "no-lan.xml"
    rules.write_text((TEMPLATES / "no-lan.xml").read_text(encoding="utf-8").replace(
        "@GATEWAY@", gateway.group(1)), encoding="utf-8")

    _run("virsh", "nwfilter-define", rules)
    # Left by a build that stopped before the machine existed: nothing uses it.
    _run("virsh", "vol-delete", DISK, "--pool", "default", check=False)
    _run("virsh", "vol-create-as", "default", DISK, f"{DISK_GIB}G", "--format", "qcow2")
    _run("virsh", "vol-upload", DISK, image, "--pool", "default")
    _run("virsh", "vol-resize", DISK, f"{DISK_GIB}G", "--pool", "default")
    _run("virt-install", "--name", NAME, "--osinfo", "name=linux2024",
         "--memory", memory, "--vcpus", max(2, (os.cpu_count() or 4) // 2),
         "--cpu", "host-passthrough",
         "--import", "--disk", f"vol=default/{DISK},bus=virtio,discard=unmap",
         "--network", f"network=default,model=virtio,filterref.filter={FILTER}",
         "--graphics", "spice,listen=none",
         "--video", "virtio",
         "--xml", "./devices/video/model/resolution/@x=1920",
         "--xml", "./devices/video/model/resolution/@y=1080",
         "--channel", "spicevmc", "--sound", "none",
         "--memballoon", "model=virtio,freePageReporting=on",
         "--cloud-init", f"user-data={seed}", "--noautoconsole")
    _run("virsh", "domiftune", NAME, _network_card(), "--inbound", DOWNLOAD_LIMIT,
         "--config", "--live")

    say(t("cli.vm.installing"))
    _wait(_answers(), 180, "cli.vm.no_answer")
    _wait(_answers(INSTALLED), INSTALL_SECONDS,
          "cli.vm.install_failed")
    _wait(_answers("pgrep -x xfce4-session"), 180, "cli.vm.no_desktop")
    update(wanted)
    _guest("python3 ~/isaacli/tool_harness/computer.py --install")
    stop()
    _run("virsh", "snapshot-create-as", NAME, SNAPSHOT)
    say(t("cli.vm.ready"))


def _confirmed(key, **values):
    try:
        answer = input(wrap_text(t(key, **values)))
    except EOFError:
        answer = ""
    if answer.strip().lower() == t("cli.uninstall.confirm_yes"):
        return True
    say(t("cli.vm.cancelled"))
    return False


def reset():
    if not exists():
        raise RuntimeError(t("cli.vm.missing"))
    if not _confirmed("cli.vm.reset_confirm"):
        return 130
    _run("virsh", "snapshot-revert", NAME, SNAPSHOT)
    say(t("cli.vm.was_reset"))
    return 0


def remove():
    if not exists():
        raise RuntimeError(t("cli.vm.missing"))
    if not _confirmed("cli.vm.remove_confirm"):
        return 130
    if running():
        _run("virsh", "destroy", NAME)
    _run("virsh", "undefine", NAME, "--snapshots-metadata", "--managed-save", "--nvram")
    _run("virsh", "vol-delete", DISK, "--pool", "default")
    _run("virsh", "nwfilter-undefine", FILTER)
    for folder in (state_dir(), cache_dir()):
        shutil.rmtree(folder, ignore_errors=True)
    say(t("cli.vm.removed"))
    return 0


def run(arguments):
    action, rest = (arguments or [""])[0], arguments[1:]
    try:
        if action == "create" and len(rest) <= 1:
            return create(*rest) or 0
        if action == "update" and len(rest) <= 1:
            return update(*rest, just_started=start()) or 0
        if action == "shell":
            start()
            return subprocess.run(_ssh(*rest), check=False).returncode
        if not rest and action in ("", "open"):
            return open_window() or 0
        if not rest and action == "stop":
            return stop() or 0
        if not rest and action == "reset":
            return reset()
        if not rest and action == "remove":
            return remove()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        say(t("cli.vm.failed", error=error))
        return 1
    say(t("cli.vm.usage"))
    return 2
