"""isaacli's local configuration, outside the workspace and free of secrets."""
import json
import os
import tempfile
import time
import urllib.parse
from pathlib import Path

import debug


CONFIG_VERSION = 1

# A server the user runs on their own machine (llama-server, Ollama's own
# compatible endpoint, anything else) normally has no authentication to
# demand. Requiring a key there would block the local-first path this project
# exists for. It stays required for anything reachable over the network.
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"}


def is_local_endpoint(base_url) -> bool:
    host = urllib.parse.urlsplit(str(base_url or "")).hostname
    return (host or "").lower() in {h.strip("[]") for h in LOCAL_HOSTS}


def packaged():
    """Whether pip, pipx or uv installed this copy, which makes the command theirs."""
    return Path(__file__).resolve().parents[2].name in ("site-packages", "dist-packages")


def config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".config"
    return root / "isaacli" / "config.json"


def cache_path() -> Path:
    """Where large rebuildable downloads go, which is never RAM and never config.

    tempfile's default is /tmp, and on a normal Fedora desktop /tmp is a tmpfs:
    a 15 GiB model weight staged there is written into memory and fails at the
    size of RAM instead of the size of the disk.
    """
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".cache"
    return root / "isaacli"


def secrets_path() -> Path:
    return config_path().with_name("secrets.json")


def save_secret(name, value, path=None):
    target = Path(path) if path else secrets_path()
    data = {}
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"expected an object, found {type(data).__name__}")
        except (OSError, ValueError) as error:
            # Whatever is in there may still hold keys typed by hand: it is set
            # aside, never written over.
            aside = target.with_name(f"{target.name}.unreadable-{time.time_ns()}")
            target.rename(aside)
            debug.note("config.save_secret", f"{error}; the old file is now {aside}")
            data = {}
    data[name] = value
    save(data, target)


def load_secret(name, path=None):
    target = Path(path) if path else secrets_path()
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8")).get(name)
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def delete_secret(name, path=None):
    """Remove one secret, so forgetting an account really forgets its credential."""
    target = Path(path) if path else secrets_path()
    if not target.exists():
        return False
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict) or name not in data:
        return False
    data.pop(name)
    save(data, target)
    return True


def empty_config():
    return {
        "version": CONFIG_VERSION,
        "language": None,
        "default_profile": None,
        "profiles": {},
        "permissions": {"global": [], "workspaces": {}},
    }


def load(path=None):
    target = Path(path) if path else config_path()
    if not target.exists():
        return empty_config()
    try:
        data = json.loads(target.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"invalid configuration in {target}: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("profiles", {}), dict):
        raise ValueError(f"invalid configuration in {target}: unexpected format")
    data.setdefault("version", CONFIG_VERSION)
    data.setdefault("language", None)
    data.setdefault("default_profile", None)
    data.setdefault("profiles", {})
    for name, item in data["profiles"].items():
        if not isinstance(item, dict):
            raise ValueError(
                f"invalid configuration in {target}: profile {name!r} is "
                f"{item!r}, which must be an object")
        if "num_ctx" in item:
            item["num_ctx"] = _window(item["num_ctx"], name, target)
    permissions = data.setdefault("permissions", {})
    if not isinstance(permissions, dict):
        permissions = data["permissions"] = {}
    permissions.setdefault("global", [])
    permissions.setdefault("workspaces", {})
    # A word where a list belongs was read letter by letter: "rm" granted
    # nothing and said nothing.
    if not isinstance(permissions["workspaces"], dict) or not all(
            isinstance(rules, list) for rules in
            (permissions["global"], *permissions["workspaces"].values())):
        raise ValueError(f"invalid configuration in {target}: every entry of "
                         "permissions must be a list of rules")
    return data


def _window(value, name, target):
    """A profile's context size, or an error that says where the bad one is.

    Only a file edited by hand holds a bad one. Let through, a negative size
    became a negative read limit, and a word stopped the program with a
    message that named neither the profile nor the file.
    """
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if value is None or (type(value) is int and value >= 0):
        return value
    raise ValueError(
        f"invalid configuration in {target}: profile {name!r} has num_ctx = "
        f"{value!r}, which must be a whole number of tokens")


def permission_rules(data, workspace):
    permissions = data.get("permissions") or {}
    global_rules = set(permissions.get("global") or [])
    local_rules = set(
        (permissions.get("workspaces") or {}).get(str(Path(workspace).resolve()), []))
    return global_rules | local_rules


def add_permission(data, rule, workspace=None):
    permissions = data.setdefault("permissions", {"global": [], "workspaces": {}})
    if workspace is None:
        target = permissions.setdefault("global", [])
    else:
        key = str(Path(workspace).resolve())
        target = permissions.setdefault("workspaces", {}).setdefault(key, [])
    if rule not in target:
        target.append(rule)


def save(data, path=None):
    # Through a link and not over it: a config kept in a dotfiles repository
    # stayed there with the old rules while a plain file took its place here.
    target = (Path(path) if path else config_path()).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, temporary = tempfile.mkstemp(prefix="config-", suffix=".tmp", dir=target.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as file:
            file.write(payload)
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return target


def profile(data, name=None):
    chosen = name or data.get("default_profile")
    item = (data.get("profiles") or {}).get(chosen)
    return chosen, item


def profile_for_model(data, model):
    """The saved profile for a model: the default one when several share it."""
    default = profile(data)
    if default[1] and default[1].get("model") == model:
        return default
    for name, item in (data.get("profiles") or {}).items():
        if item.get("model") == model:
            return name, item
    return None, None
