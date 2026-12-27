"""A model on a Modal GPU, billed by the second and gone when nobody asks.

Three facts decide the shape of this module, and each one is the opposite of
Kaggle. The address of a deployed app never changes, so a saved profile stays
good. The machine ends itself after IDLE_SECONDS without a request, so there is
no session to hold. And the machine is started by the request itself,
which `agent._urlopen_api` waits for.

Only GPU time is covered by the monthly credit of Modal's free plan. Its Model
APIs, billed per token, are not, which is why this deploys a server of ours
instead of pointing at one of those.
"""
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cli_kaggle
import config
import debug
import local_models
import model_discovery
import units
from cli_i18n import t
from cli_presentation import say, wrap_text

APP_FILE = Path(__file__).resolve().parent.parent / "contrib" / "modal" / "gpu_server.py"
# Everything this program creates in the account starts with this, and nothing
# else there is ever stopped or deleted.
APP_PREFIX = "isaacli-"
VOLUME = "isaacli-weights"
TOKEN_NAME = "isaacli"
ENVIRONMENT = "main"
SECRET = "modal-proxy-token"
# Two minutes, because coming back is cheap: 25 s from nothing to answering,
# measured 2026-12-25 with a 26 GB weight on an L40S.
IDLE_SECONDS = 120
READY_TIMEOUT_SECONDS = 15 * 60
# A token takes a few seconds to be known at the proxy after it is created.
TOKEN_TIMEOUT_SECONDS = 120
POLL_SECONDS = 2
COMMAND_TIMEOUT_SECONDS = 60 * 60
GPUS = ("A10", "L40S", "A100-80GB")
# What the free plan gives each month, modal.com/pricing on 2026-12-25.
MONTHLY_CREDIT_USD = 30
URL_PATTERN = re.compile(r"https://[a-z0-9.-]+\.modal\.direct")
SHARD_PATTERN = re.compile(r"-00001-of-(\d{5})\.gguf$")


def cli_environment_dir(home_dir=None):
    return local_models.data_dir(home_dir) / "modal-cli"


def install_cli(input_fn, run_fn=subprocess.run, which_fn=shutil.which, home_dir=None):
    """The Modal CLI: the user's own, or one in a venv only isaacli uses.

    The folder is the record of ownership. Nothing is linked into PATH, so
    removing the folder removes all of it.
    """
    found = which_fn("modal")
    if found:
        return Path(found)
    folder = cli_environment_dir(home_dir)
    executable = folder / "bin" / "modal"
    if executable.exists():
        return executable
    say(t("cli.modal.install.plan", path=folder))
    if not _confirmed(input_fn):
        return None
    for command in ([sys.executable, "-m", "venv", str(folder)],
                    [str(folder / "bin" / "python"), "-m", "pip", "install",
                     "--quiet", "--disable-pip-version-check", "modal"]):
        result = run_fn(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            shutil.rmtree(folder, ignore_errors=True)
            raise RuntimeError(_last_line(result))
    return executable


def _confirmed(input_fn, key="cli.kaggle.confirm"):
    return input_fn(wrap_text(t(key))).strip().lower() == t("cli.kaggle.confirm_yes")


def _last_line(result):
    lines = [line.strip() for line in
             f"{result.stdout or ''}\n{result.stderr or ''}".splitlines() if line.strip()]
    return lines[-1] if lines else f"exit {result.returncode}"


def _run(executable, *arguments, run_fn=subprocess.run, spec=None):
    """One Modal command, its output kept off the screen and its failure raised."""
    # COLUMNS because the CLI folds its output at 80 even into a pipe, which cut
    # a server's address in two and made it unreadable (2026-12-25).
    environment = dict(os.environ, MODAL_ENVIRONMENT=ENVIRONMENT, COLUMNS="500")
    if spec is not None:
        environment["ISAACLI_SPEC"] = json.dumps(spec)
    try:
        result = run_fn([str(executable), *arguments], check=False,
                        capture_output=True, text=True, env=environment,
                        stdin=subprocess.DEVNULL, timeout=COMMAND_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(str(error)) from error
    if result.returncode != 0:
        debug.note(f"cli_modal {arguments[:3]}", result.stdout + result.stderr)
        raise RuntimeError(_last_line(result))
    return result.stdout


def _run_json(executable, *arguments, run_fn=subprocess.run):
    output = _run(executable, *arguments, "--json", run_fn=run_fn)
    try:
        return json.loads(output)
    except json.JSONDecodeError as error:
        raise RuntimeError(t("cli.modal.unreadable", command=" ".join(arguments))) from error


def sign_in(executable, input_fn, run_fn=subprocess.run, config_file=None):
    """Use the account already signed in, or let Modal's own page sign one in.

    Asked first: the command opens a browser and then waits for a person.
    Returns whether there is an account to go on with.
    """
    def signed_in():
        return run_fn([str(executable), "token", "info"], check=False,
                      capture_output=True, text=True).returncode == 0

    if signed_in():
        return True
    say(t("cli.modal.login"))
    if not _confirmed(input_fn):
        return False
    credential = Path.home() / ".modal.toml"
    existed = credential.exists()
    # Inherits the terminal: it prints the address and the code to type there.
    run_fn([str(executable), "token", "new"], check=False)
    if not signed_in():
        raise RuntimeError(t("cli.modal.login.failed"))
    if not existed:
        data = config.load(config_file)
        data.setdefault("modal", {})["created_credential"] = True
        config.save(data, config_file)
    return True


def proxy_token(executable, run_fn=subprocess.run, config_file=None):
    """The key every request carries. Created once, and one for every model."""
    secret_path = cli_kaggle._secret_path(config_file)
    known = config.load_secret(SECRET, secret_path)
    if known:
        listed = _run_json(executable, "workspace", "proxy-tokens", "list", run_fn=run_fn)
        if known.split(".")[0] in json.dumps(listed):
            return known
    created = _run_json(executable, "workspace", "proxy-tokens", "create",
                        "--name", TOKEN_NAME, run_fn=run_fn)
    try:
        identifier, secret = created["Modal-Key"], created["Modal-Secret"]
    except (KeyError, TypeError) as error:
        raise RuntimeError(t("cli.modal.unreadable",
                             command="proxy-tokens create")) from error
    value = f"{identifier}.{secret}"
    # Without this the proxy answers "Webhook token not found" to a token that
    # exists, measured 2026-12-25. Before saving, so a key that was never
    # allowed is not taken for a good one next time.
    _run(executable, "workspace", "proxy-tokens", "allow", identifier, ENVIRONMENT,
         run_fn=run_fn)
    config.save_secret(SECRET, value, secret_path)
    return value


def weight_files(model):
    """Every file the server needs, the one it is started with first."""
    first = model["file"]
    shards = SHARD_PATTERN.search(first)
    files = [first]
    if shards:
        prefix = first[:shards.start()]
        files = [f"{prefix}-{part:05d}-of-{shards.group(1)}.gguf"
                 for part in range(1, int(shards.group(1)) + 1)]
    return files + [model[key] for key in ("draft_file", "vision_file")
                    if model.get(key)]


def vision_file(repo, urlopen_fn=urllib.request.urlopen):
    """The projector that lets this model see, or None when it has none.

    Q8 first: it is the smallest one nobody has to second-guess.
    """
    url = f"{model_discovery.HF_API}/{urllib.parse.quote(repo, safe='/')}"
    try:
        with urlopen_fn(urllib.request.Request(url), timeout=30) as response:
            listed = json.load(response).get("siblings") or []
    except (OSError, ValueError, http.client.HTTPException) as error:
        debug.note("cli_modal.vision_file", str(error))
        say(t("cli.modal.vision_unknown", reason=error))
        return None
    names = [name for item in listed
             if (name := str(item.get("rfilename", ""))).endswith(".gguf")
             and name.rsplit("/", 1)[-1].lower().startswith("mmproj")]
    ranks = ("q8_0", "bf16", "f16")
    return min(names, default=None, key=lambda name: next(
        (at for at, mark in enumerate(ranks) if mark in name.lower()), len(ranks)))


def served_name(model):
    """The weight's own file name, which is short and says the precision.

    A discovered model's alias repeats the repository in front of it and runs
    past the 64 characters Modal allows an app name.
    """
    stem = re.sub(r"(-00001-of-\d{5})?\.gguf(_file)?$", "",
                  model["file"].rsplit("/", 1)[-1])
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")


def _short(alias, limit=40):
    """Cut for Modal's 64 characters, without two models becoming one app."""
    if len(alias) <= limit:
        return alias
    digest = hashlib.sha256(alias.encode()).hexdigest()[:6]
    return f"{alias[:limit - 7]}-{digest}"


def build_spec(model):
    """What contrib/modal/gpu_server.py reads, checked before it leaves here."""
    for marker, key in (("__MODEL_REPO__", "repo"), ("__MODEL_FILE__", "file"),
                        ("__MODEL_ALIAS__", "alias"), ("__DRAFT_FILE__", "draft_file"),
                        ("__DRAFT_FILE__", "vision_file")):
        cli_kaggle._kernel_value(marker, model.get(key))
    gpu = cli_kaggle.ACCELERATORS[model["machine_shape"]]["column"]
    alias = served_name(model)
    flags = cli_kaggle._sampling_flags(model).split()
    if model.get("cpu_tensors"):
        flags += ["-ot", f"{model['cpu_tensors']}=CPU",
                  "--load-mode", "mmap", "--lazy-mode", "on"]
    return {
        "app": f"{APP_PREFIX}{_short(alias)}-{gpu.lower()}",
        "volume": VOLUME, "gpu": gpu, "repo": model["repo"],
        "files": weight_files(model), "draft_file": model.get("draft_file"),
        "vision_file": model.get("vision_file"),
        "alias": alias, "context": cli_kaggle._kernel_context(model),
        "idle_seconds": IDLE_SECONDS, "flags": flags,
        "llama_build": cli_kaggle.LLAMA_CPP_BUILD,
        "llama_sha256": cli_kaggle.LLAMA_CPP_SHA256,
        "cudart_sha256": cli_kaggle.CUDART_SHA256,
    }


def deploy(executable, spec, run_fn=subprocess.run):
    """Store the weight from a machine without GPU, then publish the server."""
    say(t("cli.modal.fetching"))
    _run(executable, "run", f"{APP_FILE}::fetch", run_fn=run_fn, spec=spec)
    say(t("cli.modal.deploying"))
    output = _run(executable, "deploy", str(APP_FILE), run_fn=run_fn, spec=spec)
    found = URL_PATTERN.search(output)
    if not found:
        raise RuntimeError(t("cli.modal.no_url"))
    return found.group(0)


def wait_until_ready(url, token, urlopen_fn=urllib.request.urlopen,
                     clock=time.monotonic, sleep=time.sleep):
    """Seconds until the server answered. The first poll is what starts it."""
    started = clock()
    reason = ""
    while clock() - started < READY_TIMEOUT_SECONDS:
        try:
            with urlopen_fn(urllib.request.Request(
                    f"{url}/health", headers={"Authorization": f"Bearer {token}"}),
                    timeout=30):
                return clock() - started
        except urllib.error.HTTPError as error:
            reason = f"HTTP {error.code}"
            refused = error.code in (401, 403)
            if (refused and clock() - started > TOKEN_TIMEOUT_SECONDS) or (
                    not refused and error.code != 503):
                break
        except (OSError, urllib.error.URLError) as error:
            reason = str(error)
        debug.note("cli_modal.wait_until_ready", reason)
        sleep(POLL_SECONDS)
    raise RuntimeError(t("cli.modal.not_ready", reason=reason))


def save_profile(url, model, spec, config_file=None):
    data = config.load(config_file)
    name = f"modal-{spec['app'][len(APP_PREFIX):]}"
    data.setdefault("profiles", {})[name] = {
        "provider": "openai_compatible", "provider_name": "Modal",
        "base_url": f"{url}/v1", "model": spec["alias"], "credential": SECRET,
        "num_ctx": spec["context"], "thinking": model.get("thinking", False),
        **({"vision": True} if model.get("vision_file") else {}),
        **({"temperature": model["temperature"]}
           if model.get("temperature") is not None else {}),
    }
    data["default_profile"] = name
    config.save(data, config_file)
    return name


def choose_gpu(input_fn):
    """Which card, with what an hour of it costs beside it."""
    shapes = [f"Modal-{gpu}" for gpu in GPUS]
    cards = [cli_kaggle.ACCELERATORS[shape] for shape in shapes]
    options = [t("cli.modal.gpu.option", gpu=card["label"],
                 price=f"{card['usd_per_hour']:.2f}",
                 hours=int(MONTHLY_CREDIT_USD / card["usd_per_hour"]))
               for card in cards]
    index = cli_kaggle._choose(
        f"{t('cli.modal.gpu.title')}\n\n"
        + t("cli.modal.gpu.explain", seconds=IDLE_SECONDS),
        [*options, t("navigation.back")], input_fn, initial=GPUS.index("L40S"))
    return shapes[index] if index < len(shapes) else None


def run_modal(select_model, input_fn=None, config_file=None, run_fn=subprocess.run,
              which_fn=shutil.which, urlopen_fn=urllib.request.urlopen, home_dir=None):
    """Card, model, context, consent, deploy, and the profile that uses it."""
    input_fn = input if input_fn is None else input_fn
    try:
        executable = install_cli(input_fn, run_fn, which_fn, home_dir)
        if executable is None or not sign_in(
                executable, input_fn, run_fn, config_file):
            say(t("cli.kaggle.cancelled"))
            return 130
        shape = choose_gpu(input_fn)
        if shape is None:
            say(t("cli.kaggle.cancelled"))
            return 130
        model = select_model(shape)
        context = cli_kaggle._choose_kernel_context(model, input_fn)
        if context is None:
            say(t("cli.kaggle.cancelled"))
            return 130
        model = dict(model, context=context, vision_file=vision_file(
            model["repo"], urlopen_fn))
        spec = build_spec(model)
        card = cli_kaggle.ACCELERATORS[shape]
        say(t("cli.modal.plan", size=units.gib(model["model_bytes"]),
              gpu=card["label"], price=f"{card['usd_per_hour']:.2f}"))
        if not _confirmed(input_fn):
            say(t("cli.kaggle.cancelled"))
            return 130
        token = proxy_token(executable, run_fn, config_file)
        url = deploy(executable, spec, run_fn)
        say(t("cli.modal.starting"))
        seconds = wait_until_ready(url, token, urlopen_fn)
    except KeyboardInterrupt:
        say("\n" + t("cli.kaggle.cancelled"))
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        say(t("cli.modal.failed", error=error))
        return 1
    name = save_profile(url, model, spec, config_file)
    say(t("cli.modal.ready", profile=name, seconds=f"{seconds:.0f}",
          idle=IDLE_SECONDS))
    return 0


def _executable(which_fn=shutil.which, home_dir=None):
    found = which_fn("modal")
    if found:
        return Path(found)
    own = cli_environment_dir(home_dir) / "bin" / "modal"
    return own if own.exists() else None


def _published(executable, run_fn):
    return [item for item in _run_json(executable, "app", "list", run_fn=run_fn)
            if str(item.get("description", "")).startswith(APP_PREFIX)
            # "stopping..." for a few seconds, then "stopped".
            and not str(item.get("state", "")).startswith("stop")]


def _forget_profiles(config_file=None):
    """Drop the profiles whose address stopped existing with the apps."""
    data = config.load(config_file)
    profiles = data.get("profiles") or {}
    gone = [name for name, item in profiles.items()
            if item.get("credential") == SECRET]
    for name in gone:
        profiles.pop(name)
    if data.get("default_profile") in gone:
        data["default_profile"] = next(iter(profiles), None)
    config.save(data, config_file)


def run_stop(config_file=None, run_fn=subprocess.run, which_fn=shutil.which,
             home_dir=None):
    """Take the servers down for good, and forget the profiles that used them.

    Stopping only the machine does not hold: Modal starts a replacement at once
    for the demand it still remembers, measured 2026-12-25. The weight stays in
    the volume, so publishing again skips the download.
    """
    executable = _executable(which_fn, home_dir)
    if executable is None:
        say(t("cli.modal.no_cli"))
        return 1
    try:
        apps = _published(executable, run_fn)
        for item in apps:
            _run(executable, "app", "stop", "-y", item["app_id"], run_fn=run_fn)
            say(t("cli.modal.stopped", app=item["description"]))
    except (OSError, RuntimeError, ValueError) as error:
        say(t("cli.modal.failed", error=error))
        return 1
    if not apps:
        say(t("cli.modal.nothing_running"))
    _forget_profiles(config_file)
    return 0


def _delete_remote(executable, apps, volumes, known, run_fn):
    for item in apps:
        _run(executable, "app", "stop", "-y", item["app_id"], run_fn=run_fn)
    if volumes:
        _run(executable, "volume", "delete", "-y", VOLUME, run_fn=run_fn)
    if known:
        _run(executable, "workspace", "proxy-tokens", "delete", "-y",
             known.split(".")[0], run_fn=run_fn)


def uninstall(input_fn=input, config_file=None, run_fn=subprocess.run,
              which_fn=shutil.which, home_dir=None):
    """Offer to delete what isaacli left in the account, then remove its CLI.

    The account is a third party's, so what is there goes on screen and the
    answer is typed. Refusing does not stop the local cleanup: an app nobody
    calls costs nothing, and modal.com deletes it as well.
    """
    executable = _executable(which_fn, home_dir)
    if executable is not None:
        try:
            apps = _published(executable, run_fn)
            volumes = [item for item in _run_json(executable, "volume", "list",
                                                  run_fn=run_fn)
                       if VOLUME in item.values()]
            known = config.load_secret(SECRET, cli_kaggle._secret_path(config_file))
            if apps or volumes or known:
                say(t("cli.modal.uninstall.found"))
                for item in apps:
                    print(f"  {item['description']}")
                if volumes:
                    print(f"  {VOLUME}")
                if _confirmed(input_fn, "cli.modal.uninstall.confirm"):
                    _delete_remote(executable, apps, volumes, known, run_fn)
                else:
                    say(t("cli.modal.uninstall.kept"))
        except (OSError, RuntimeError) as error:
            say(t("cli.modal.failed", error=error))
            return 1
    folder = cli_environment_dir(home_dir)
    if folder.exists():
        shutil.rmtree(folder)
    state = config.load(config_file).get("modal") or {}
    if state.get("created_credential"):
        (Path(home_dir or Path.home()) / ".modal.toml").unlink(missing_ok=True)
    say(t("cli.modal.uninstall.done"))
    return 0
