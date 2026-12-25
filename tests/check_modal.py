#!/usr/bin/env python3
"""Offline checks for the Modal engine, against a CLI that only records.

Nothing here reaches Modal. Every command goes to `Modal` below, which answers
the way CLI 1.7.1 did on 2026-12-25 and keeps what it was asked, so what is
asserted is what the account would have received.
"""
import io
import json
import sys
import tempfile
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tool_harness"))

import agent
import cli_kaggle
import cli_modal
import config

failures = []


def check(condition, description):
    print(f"[{'ok    ' if condition else 'FAILED'}] {description}")
    if not condition:
        failures.append(description)


def outcome(function, *arguments, **keywords):
    """The value or the RuntimeError, so a failure reports instead of escaping."""
    try:
        with redirect_stdout(io.StringIO()) as screen:
            return function(*arguments, **keywords), screen.getvalue()
    except Exception as error:
        return error, ""


root = Path(tempfile.mkdtemp(prefix="isaacli-modal-"))
URL = "https://someone--isaacli-x-l40s-server.eu-west.modal.direct"


class Modal:
    def __init__(self, fail=None):
        self.calls, self.specs, self.widths = [], [], []
        self.fail = fail
        self.tokens = []

    def __call__(self, command, **keywords):
        arguments = [str(part) for part in command[1:]]
        self.calls.append(arguments)
        environment = keywords.get("env") or {}
        if "ISAACLI_SPEC" in environment:
            self.specs.append(json.loads(environment["ISAACLI_SPEC"]))
            self.widths.append(int(environment.get("COLUMNS", 80)))
        joined = " ".join(arguments)
        if self.fail and self.fail in joined:
            return SimpleNamespace(returncode=1, stdout="", stderr="noise\nno card on file\n")
        answer = ""
        if joined.startswith("workspace proxy-tokens create"):
            self.tokens.append("wk-new")
            answer = json.dumps({"Modal-Key": "wk-new", "Modal-Secret": "ws-new"})
        elif joined.startswith("workspace proxy-tokens list"):
            answer = json.dumps([{"token_id": item} for item in self.tokens])
        elif joined.startswith("deploy"):
            answer = f"Created Server\n    {URL} key\n"
        elif joined.startswith("app list"):
            answer = json.dumps([
                {"app_id": "ap-ours", "description": "isaacli-x", "state": "deployed"},
                {"app_id": "ap-old", "description": "isaacli-y", "state": "stopped"},
                {"app_id": "ap-going", "description": "isaacli-z", "state": "stopping..."},
                {"app_id": "ap-theirs", "description": "shop", "state": "deployed"}])
        elif joined.startswith("volume list"):
            answer = json.dumps([{"name": "isaacli-weights"}, {"name": "photos"}])
        return SimpleNamespace(returncode=0, stdout=answer, stderr="")


def http(code):
    return urllib.error.HTTPError("https://x", code, "x", {}, io.BytesIO(b"{}"))


class Answers:
    """An urlopen that raises or answers what it is given, in order."""

    def __init__(self, *items):
        self.items, self.asked = list(items), 0

    def __call__(self, *_arguments, **_keywords):
        self.asked += 1
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return io.BytesIO(item)


model = {"repo": "unsloth/M-GGUF", "file": "Q4/M-1.5-30B-UD-Q6_K_XL-00001-of-00003.gguf",
         "alias": "unsloth-m-gguf-" + "m" * 80, "machine_shape": "Modal-L40S",
         "model_bytes": 26 * 10 ** 9, "context": 65536, "draft_file": "draft.gguf",
         "thinking": "low", "temperature": 1.0, "sampling": {"top_k": 64}}

# --- what is sent ------------------------------------------------------------

spec, _ = outcome(cli_modal.build_spec, model)
spec = spec if isinstance(spec, dict) else {}
check(spec.get("files") == [f"Q4/M-1.5-30B-UD-Q6_K_XL-0000{part}-of-00003.gguf"
                            for part in (1, 2, 3)] + ["draft.gguf"],
      f"every part of a split weight is stored, and the draft with it ({spec.get('files')})")
check(spec.get("alias") == "m-1-5-30b-ud-q6-k-xl"
      and len(spec.get("app", "x" * 99)) <= 64 and spec["app"].endswith("-l40s"),
      f"the app name fits Modal's limit and still ends in its card ({spec.get('app')})")
check(spec.get("flags") == ["--top-k", "64"], "the catalogue's sampling reaches the server")
listing = lambda *names: lambda request, timeout: io.BytesIO(json.dumps(
    {"siblings": [{"rfilename": name} for name in names]}).encode())
projector = outcome(cli_modal.vision_file, "a/b", listing(
    "x.gguf", "mmproj-M-BF16.gguf", "mmproj-M-Q4_K_M.gguf", "mmproj-M-Q8_0.gguf"))[0]
check(projector == "mmproj-M-Q8_0.gguf", f"the Q8 projector is the one chosen ({projector})")
check(outcome(cli_modal.vision_file, "a/b", listing("x.gguf"))[0] is None,
      "a model without a projector is served for text")


def unreachable(request, timeout):
    raise urllib.error.URLError("offline")


blind, said = outcome(cli_modal.vision_file, "a/b", unreachable)
check(blind is None and "offline" in said,
      "a listing that cannot be read is said, not taken for a model without eyes")
seeing = outcome(cli_modal.build_spec, {**model, "vision_file": projector})[0]
check(isinstance(seeing, dict) and seeing["vision_file"] == projector
      and projector in seeing["files"], "the projector is stored with the weight")
long_named = outcome(cli_modal.build_spec, {
    **model, "file": "a" * 90 + ".gguf", "machine_shape": "Modal-A100-80GB"})[0]
check(isinstance(long_named, dict) and len(long_named["app"]) <= 64
      and long_named["app"].endswith("-a100-80gb"),
      "a long file name is cut before the card, never through it")
twins = [outcome(cli_modal.build_spec, {**model, "file": "b" * 60 + end})[0]
         for end in ("-q4.gguf", "-q6.gguf")]
check(all(isinstance(item, dict) for item in twins)
      and twins[0]["app"] != twins[1]["app"],
      "two long names that differ at the end stay two apps")
refused = outcome(cli_modal.build_spec, {**model, "file": "../../x.gguf"})[0]
check(isinstance(refused, RuntimeError), f"a file name that climbs is refused ({refused!r})")
for gpu in cli_modal.GPUS:
    card = cli_kaggle.ACCELERATORS.get(f"Modal-{gpu}", {})
    check(card.get("column") == gpu and card.get("usd_per_hour", 0) > 0,
          f"{gpu} is a card the fit arithmetic knows, with a price")

# --- the whole flow ----------------------------------------------------------


def flow(folder, modal, answers, urlopen=None):
    config_file = root / folder / "config.json"
    original = cli_kaggle.terminal_ui.select
    cli_kaggle.terminal_ui.select = lambda _title, _options, **_k: 1
    context = cli_kaggle._choose_kernel_context
    cli_kaggle._choose_kernel_context = lambda _model, _input: 65536
    replies = list(answers)
    try:
        code = outcome(
            cli_modal.run_modal, lambda shape: {**model, "machine_shape": shape},
            input_fn=lambda _prompt: replies.pop(0) if replies else "",
            config_file=config_file, run_fn=modal, which_fn=lambda _n: "/bin/modal",
            urlopen_fn=urlopen or Answers(b"{}"))
    finally:
        cli_kaggle.terminal_ui.select = original
        cli_kaggle._choose_kernel_context = context
    return code, config_file


yes = cli_modal.t("cli.kaggle.confirm_yes")
modal = Modal()
(code, screen), config_file = flow("ok", modal, [yes])
data = config.load(config_file)
profile = data["profiles"].get(data["default_profile"] or "", {})
verbs = [" ".join(call[:3]) for call in modal.calls]
check(code == 0, f"the flow ends well ({code!r} {screen[-200:]})")
check(profile.get("base_url") == URL + "/v1" and profile.get("model") == spec.get("alias")
      and profile.get("num_ctx") == 65536 and profile.get("thinking") == "low",
      f"the profile names the address, the served model and its context ({profile})")
check(config.load_secret(cli_modal.SECRET, config_file.with_name("secrets.json"))
      == "wk-new.ws-new" and "ws-new" not in config_file.read_text() + screen,
      "the key is in the secret store, and neither in the config nor on screen")
check(["workspace", "proxy-tokens", "allow", "wk-new", "main"] in modal.calls,
      "a new key is allowed in the environment, or every request answers 401")
fetches = [i for i, call in enumerate(modal.calls) if call[0] == "run"]
deploys = [i for i, call in enumerate(modal.calls) if call[0] == "deploy"]
check(fetches and deploys and fetches[0] < deploys[0],
      f"the weight is stored without a GPU before the server exists ({verbs})")
check(modal.widths and min(modal.widths) >= 200,
      "the CLI is told to use a wide line, or it folds the address in two")
again = Modal()
again.tokens = ["wk-new"]
again_token = outcome(cli_modal.proxy_token, "/bin/modal", again, config_file)[0]
check(again_token == "wk-new.ws-new"
      and not any("create" in call for call in again.calls),
      "a key the account still has is reused")
lost_token = Modal()
outcome(cli_modal.proxy_token, "/bin/modal", lost_token, config_file)
check(any("create" in call for call in lost_token.calls),
      "a key deleted from the account is replaced")

unallowed = root / "unallowed" / "config.json"
outcome(cli_modal.proxy_token, "/bin/modal", Modal(fail="allow"), unallowed)
check(config.load_secret(cli_modal.SECRET, unallowed.with_name("secrets.json")) is None,
      "a key that could not be allowed is not kept as a good one")

modal = Modal()
(code, _), config_file = flow("no", modal, ["n"])
check(code == 130 and not [call for call in modal.calls
                           if call[0] in ("run", "deploy", "workspace")],
      f"without consent nothing is created ({modal.calls})")
modal = Modal(fail="token info")
(code, _), _file = flow("signed-out", modal, ["n"])
check(code == 130 and ["token", "new"] not in modal.calls,
      f"signing in, which opens a browser and waits, is asked first ({modal.calls})")
modal = Modal(fail="deploy")
(code, screen), config_file = flow("broken", modal, [yes])
check(code == 1 and "no card on file" in screen
      and not config.load(config_file)["profiles"],
      f"a refused deploy says Modal's own reason and saves no profile ({screen[-120:]})")

# --- waiting for the machine -------------------------------------------------


class Clock:
    now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


for title, answers, good in (
        ("503 while loading and 401 while the key spreads are waited out",
         Answers(http(401), http(503), http(503), b"{}"), True),
        ("a key refused for good ends the wait", Answers(http(401)), False),
        ("a server that breaks ends the wait", Answers(http(500)), False),
        ("a machine that never comes ends the wait", Answers(http(503)), False)):
    clock = Clock()
    result = outcome(cli_modal.wait_until_ready, URL, "k", answers, clock.time, clock.sleep)[0]
    check(isinstance(result, float) if good else isinstance(result, RuntimeError),
          f"{title} ({result!r})")

original = (agent.urllib.request.urlopen, agent.time.sleep, agent.COLD_START_NOTICE,
            agent.COLD_START_MAX_WAIT)
notices = []
try:
    agent.time.sleep = lambda _seconds: None
    agent.COLD_START_NOTICE = notices.append
    payload = {"model": "m", "messages": []}
    agent.urllib.request.urlopen = Answers(http(503), http(503), b"{}")
    came = outcome(agent._urlopen_api, payload, "k", URL + "/v1")[0]
    check(not isinstance(came, Exception) and len(notices) == 2,
          f"a question to a machine that is off waits for it ({came!r})")
    other = Answers(http(503), b"{}")
    agent.urllib.request.urlopen = other
    came = outcome(agent._urlopen_api, payload, "k", "https://api.example.com/v1")[0]
    check(isinstance(came, urllib.error.HTTPError) and other.asked == 1,
          "a 503 from any other provider is still an error at once")
    agent.COLD_START_MAX_WAIT = 0
    agent.urllib.request.urlopen = Answers(http(503))
    came = outcome(agent._urlopen_api, payload, "k", URL + "/v1")[0]
    check(isinstance(came, urllib.error.HTTPError), "and the wait has an end")
finally:
    (agent.urllib.request.urlopen, agent.time.sleep, agent.COLD_START_NOTICE,
     agent.COLD_START_MAX_WAIT) = original

# --- taking it away ----------------------------------------------------------


def saved(folder):
    path = root / folder / "config.json"
    data = config.empty_config()
    data["profiles"] = {
        "modal-x": {"credential": cli_modal.SECRET, "provider_name": "Modal"},
        "theirs": {"credential": "api", "provider_name": "Modal"}}
    data["default_profile"] = "modal-x"
    config.save(data, path)
    config.save_secret(cli_modal.SECRET, "wk-a.ws-b", path.with_name("secrets.json"))
    return path


config_file = saved("stop")
modal = Modal()
code = outcome(cli_modal.run_stop, config_file, modal, lambda _n: "/bin/modal")[0]
stopped = [call[3] for call in modal.calls if call[:2] == ["app", "stop"]]
data = config.load(config_file)
check(code == 0 and stopped == ["ap-ours"],
      f"only a published app of ours is taken down ({stopped})")
check(list(data["profiles"]) == ["theirs"] and data["default_profile"] == "theirs",
      f"the profiles that lost their address go, and no other ({data['profiles']})")

for reply, deleted in (("n", False), (yes, True)):
    home = root / f"home-{deleted}"
    folder = cli_modal.cli_environment_dir(home)
    (folder / "bin").mkdir(parents=True)
    (folder / "bin" / "modal").write_text("")
    (home / ".modal.toml").write_text("theirs")
    modal = Modal()
    code, screen = outcome(cli_modal.uninstall, lambda _prompt: reply, saved(f"un-{deleted}"),
                           modal, lambda _n: None, home)
    changed = [call for call in modal.calls if "stop" in call or "delete" in call]
    check(code == 0 and bool(changed) == deleted and not folder.exists(),
          f"answering {reply!r} {'deletes' if deleted else 'keeps'} what is in the "
          f"account, and the local CLI goes ({changed})")
    check("photos" not in json.dumps(changed) and "ap-theirs" not in json.dumps(changed),
          "nothing in the account that is not ours is touched")
    check((home / ".modal.toml").exists(),
          "a sign-in isaacli did not create stays")

if failures:
    print(f"\n{len(failures)} check(s) failed")
    sys.exit(1)
print("\nall Modal checks passed")
