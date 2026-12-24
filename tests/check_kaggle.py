#!/usr/bin/env python3
"""Kaggle lifecycle checks with isolated local state and no network."""
import io
import ast
import builtins
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import socket
import threading
import time
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tool_harness"))
root = Path(tempfile.mkdtemp())
os.environ["HOME"] = str(root / "home")
os.environ["XDG_CONFIG_HOME"] = str(root / "config")
# A signed-in shell is the case that matters. Asserting these are absent from a
# process that never had them proves nothing, and pointing KAGGLE_CONFIG_DIR at
# a fresh folder is not on its own enough to change account: the CLI answered
# from a cached token and reported another account's quota.
os.environ["KAGGLE_USERNAME"] = "ambient-account"
os.environ["KAGGLE_KEY"] = "ambient-key"

import cli_kaggle
BUILD = cli_kaggle.LLAMA_CPP_BUILD
RUNTIME75 = cli_kaggle.runtime_name("75")
import cli
import cli_i18n
import config
import debug
import setup_ollama
import units


failures = []


def check(condition, description):
    print(f"[{'ok    ' if condition else 'FAILED'}] {description}")
    if not condition:
        failures.append(description)


def add_account(path, username="tester", key="key"):
    config.save({"language": "en", "profiles": {}, "default_profile": None}, path)
    cli_kaggle.register_account(username, {"key": key}, path)


home = Path(os.environ["HOME"])
record = root / "managed.json"
commands = []


def install_run(command, check=False, **kwargs):
    commands.append(command)
    if command[1:3] == ["-m", "venv"]:
        env = Path(command[-1])
        (env / "bin").mkdir(parents=True)
        for name in ("python", "kaggle"):
            (env / "bin" / name).write_text("executable", encoding="utf-8")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    executable = cli_kaggle.install_kaggle_cli(
        input_fn=lambda _prompt: "y", run_fn=install_run,
        which_fn=lambda _name: None, home_dir=home, record_path=record,
    )
managed = json.loads(record.read_text(encoding="utf-8"))
check(executable is not None and managed["installed_by"] == "isaacli",
      "install records that isaacli owns the isolated Kaggle CLI")
check(not any("sudo" in part for command in commands for part in command),
      "the Kaggle install path never invokes sudo")
pip_commands = [command for command in commands if "pip" in command]
check(len(pip_commands) == 1 and {"kaggle", "six"} <= set(pip_commands[0]),
      f"the venv gets six with the CLI, which imports it undeclared ({pip_commands})")

record_without_ownership = root / "missing-record.json"
managed_link = home / ".local" / "bin" / "kaggle"
with redirect_stdout(io.StringIO()):
    refused_without_record = cli_kaggle.uninstall_managed_kaggle(
        remove_credentials=True, home_dir=home, record_path=record_without_ownership,
    )
check(refused_without_record == 1 and managed_link.is_symlink(),
      "Kaggle removal has no effect without an isaacli ownership record")

with redirect_stdout(io.StringIO()):
    refused_package = cli_kaggle.uninstall_managed_kaggle(
        remove_credentials=True, home_dir=home, record_path=record,
        package_owned_fn=lambda _path: True,
    )
check(refused_package == 1 and managed_link.is_symlink(),
      "package-manager ownership refuses removal and leaves the executable")

credential = home / ".kaggle" / "credentials.json"
credential.parent.mkdir(parents=True)
credential.write_text("private", encoding="utf-8")
with redirect_stdout(io.StringIO()):
    refused_credentials = cli_kaggle.uninstall_managed_kaggle(
        remove_credentials=False, home_dir=home, record_path=record,
        package_owned_fn=lambda _path: False,
    )
check(refused_credentials == 1 and credential.exists() and managed_link.is_symlink(),
      "authentication data without an explicit warning blocks every deletion")

with redirect_stdout(io.StringIO()):
    removed = cli_kaggle.uninstall_managed_kaggle(
        remove_credentials=True, home_dir=home, record_path=record,
        package_owned_fn=lambda _path: False,
    )
check(removed == 0 and not managed_link.exists() and not managed_link.is_symlink()
      and not credential.exists() and not record.exists(),
      "an explicitly confirmed managed removal deletes the CLI and credential")


live_commands = []


def live_run(command, check=False, capture_output=False, text=False, **kwargs):
    live_commands.append(command)
    joined = " ".join(map(str, command))
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout="GPU quota: 30 hours", stderr="")
    if "kernels list" in joined:
        return SimpleNamespace(returncode=0, stdout="ref,title\nuser/running,Running\n", stderr="")
    if "kernels status" in joined:
        return SimpleNamespace(returncode=0, stdout="KernelWorkerStatus.RUNNING", stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: user\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


second_file = root / "second.json"
add_account(second_file)
with redirect_stdout(io.StringIO()):
    second_code = cli_kaggle.run_kaggle(
        input_fn=lambda _prompt: "1",
        run_fn=live_run, which_fn=lambda _name: "/fake/kaggle",
        config_file=second_file, home_dir=home,
    )
check(second_code == 1 and not any("kernels push" in " ".join(map(str, c))
                                   for c in live_commands),
      "a visible live kernel refuses a second push by effect")

# There is no way to stop a kernel through the API, so an unattended one spends
# quota until Kaggle's own maximum. Every push has to carry its own ceiling.
push_commands = []


def push_run(command, check=False, capture_output=False, text=False, **kwargs):
    push_commands.append([str(part) for part in command])
    joined = " ".join(str(part) for part in command)
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout="GPU quota: 30 hours", stderr="")
    if "kernels list" in joined:
        return SimpleNamespace(returncode=0, stdout="ref,title\n", stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: tester\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


timeout_file = root / "timeout.json"
add_account(timeout_file)
# account, model, context, prepare assets?, ceiling, push?
answers = iter(["1", "1", "1", "n", "2", "y"])
timeout_output = io.StringIO()
with redirect_stdout(timeout_output):
    cli_kaggle.run_kaggle(
        input_fn=lambda _prompt: next(answers), run_fn=push_run,
        popen_fn=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no discovery")),
        which_fn=lambda _name: "/fake/kaggle",
        config_file=timeout_file, home_dir=home,
    )
pushes = [c for c in push_commands if "push" in c]
check(bool(pushes) and all(
    "-t" in c and c[c.index("-t") + 1].isdigit() and int(c[c.index("-t") + 1]) > 0
    for c in pushes),
      "every push carries a session ceiling so an unattended kernel cannot run on")
# And it carries the number that was chosen on the screen, not the largest one
# this program can ask for. The chosen answer above is the second rung.
check(all(int(c[c.index("-t") + 1])
          == cli_kaggle.SESSION_CEILING_HOURS[1] * 3600 for c in pushes)
      and cli_kaggle.SESSION_CEILING_HOURS[1] * 3600
      != cli_kaggle.SESSION_TIMEOUT_SECONDS,
      "the ceiling Kaggle is given is the one the user picked, not the maximum")
# Nothing is prepared in this scenario, so both costs apply and both are named.
# The 34 minute figure belongs to compiling, and quoting it at an account that
# already owns the compiled runtime would overstate what it is consenting to.
check("34 minutes" in timeout_output.getvalue()
      and "GiB inside the GPU kernel" in timeout_output.getvalue()
      and "produced inside this GPU kernel" in timeout_output.getvalue(),
      "an unprepared account is told both costs before the self-contained push")

profile_file = root / "profile" / "config.json"
model = {"alias": "test-model"}
profile_name = cli_kaggle.save_kaggle_profile(
    "https://public.trycloudflare.com", "user/kernel", model, "secret", profile_file,
)
profile_data = config.load(profile_file)
profile = profile_data["profiles"][profile_name]
agent_source = (HERE.parent / "tool_harness" / "agent.py").read_text(encoding="utf-8").lower()
check(profile["provider"] == "openai_compatible"
      and profile["base_url"] == "https://public.trycloudflare.com/v1",
      "the discovered URL is saved in an openai_compatible profile")
check("kaggle" not in agent_source,
      "the request adapter remains unaware of Kaggle")
module_source = (HERE.parent / "tool_harness" / "cli_kaggle.py").read_text(encoding="utf-8")
check('"sudo"' not in module_source and "'sudo'" not in module_source,
      "no Kaggle orchestration command can invoke sudo")

# How long the launch may wait for the URL is not a calibration, because there
# is no rate to calibrate against: the same push-to-URL step measured 3 minutes
# for a 17.28 GiB weight and over 30 for a 22.53 GiB one. A calibrated 30 minutes
# cut off a dense launch on 2026-08-22 that was still loading, twice, and left
# the kernel spending quota with no URL. What does bound the wait is the kernel's
# own life: it cannot publish a URL after the ceiling its own push carries, and
# it kills itself before that if the server never answers.
import inspect

discovery_default = inspect.signature(
    cli_kaggle.discover_tunnel_url).parameters["timeout"].default
check(discovery_default == cli_kaggle.SESSION_TIMEOUT_SECONDS,
      "the wait for the URL is bounded by the kernel's own life, not by a calibration")

gpu_dir = root / "gpu-render"
gpu_t4_dir = root / "gpu-t4-render"
self_contained_dir = root / "gpu-self-contained-render"
cpu_dir = root / "cpu-render"
gpu_dir.mkdir()
gpu_t4_dir.mkdir()
self_contained_dir.mkdir()
cpu_dir.mkdir()
recommended = cli_kaggle.recommended_models()
t4_model = next(
    model for model in cli_kaggle.prepared_models()
    if model["machine_shape"] == "NvidiaTeslaT4"
    and model["alias"] not in {
        item["alias"] for item in cli_kaggle.models_for_accelerator("NvidiaTeslaP100")
    })
user_assets = list(cli_kaggle._asset_refs("account-one", t4_model).values())
other_assets = list(cli_kaggle._asset_refs("account-two", t4_model).values())
cli_kaggle._render_kernel(
    gpu_dir, "account-one/gpu", t4_model, "key", False, user_assets)
cli_kaggle._render_kernel(
    gpu_t4_dir, "account-two/gpu-t4", t4_model, "key", False, other_assets)
cli_kaggle._render_kernel(
    self_contained_dir, "account-one/self-contained", t4_model, "key", False, [])
cli_kaggle._render_kernel(
    cpu_dir, "user/cpu", {"repo": "", "file": "", "alias": "probe"}, "key", True,
)
gpu_metadata = json.loads((gpu_dir / "kernel-metadata.json").read_text())
t4_metadata = json.loads((gpu_t4_dir / "kernel-metadata.json").read_text())
cpu_metadata = json.loads((cpu_dir / "kernel-metadata.json").read_text())
self_contained_metadata = json.loads(
    (self_contained_dir / "kernel-metadata.json").read_text())
check(gpu_metadata["enable_gpu"] is True and cpu_metadata["enable_gpu"] is False,
      "the normal template always requests GPU and only flow validation requests CPU")
check(gpu_metadata["machine_shape"] == "NvidiaTeslaT4"
      and t4_metadata["machine_shape"] == "NvidiaTeslaT4",
      "kernel metadata requests the accelerator derived from the selected model")
check(gpu_metadata["dataset_sources"] == user_assets
      and t4_metadata["dataset_sources"] == other_assets
      and user_assets != other_assets,
      "the authenticated owner determines every attached dataset")
check(self_contained_metadata["dataset_sources"] == [],
      "a user without prepared assets gets a self-contained kernel")

# ------------------------------------------------- llama-server's log level
#
# Level 4 is where `load_tensors: offloaded N/N layers to GPU` lives, and it is
# also 36.9 extra lines per request into the stdout the tunnel URL is read from.
# So it is a parameter, and the risk of it being a parameter is that the default
# moves without anybody meaning to. What is checked first, therefore, is that
# the default changes nothing at all.


def rendered_server_command(folder):
    """The server command the rendered kernel would actually build.

    Not a paraphrase of it: the guard is lifted out of the rendered file and
    executed, so rewriting the guard in the template rewrites what is tested
    here rather than leaving this passing on a copy of the old rule.
    """
    source = (folder / f"{folder.name}.py").read_text(encoding="utf-8")
    verbosity = int(re.search(r"^SERVER_VERBOSITY = (\d+)$", source,
                              re.M).group(1))
    guard = re.search(
        r"^if SERVER_VERBOSITY != \d+:\n(?:[ \t]+.*\n)+", source, re.M).group(0)
    scope = {"SERVER_VERBOSITY": verbosity,
             "server_command": ["llama-server", "-c", "16384"]}
    exec(guard, scope)  # noqa: S102 - the template's own line, under test
    return verbosity, scope["server_command"]


verbosity_dir = root / "gpu-verbosity-default"
verbosity_dir.mkdir()
cli_kaggle._render_kernel(
    verbosity_dir, f"account-one/{verbosity_dir.name}", t4_model, "key", False, [])
default_level, default_command = rendered_server_command(verbosity_dir)
check(default_level == cli_kaggle.DEFAULT_SERVER_VERBOSITY == 3,
      f"the rendered default is 3, which is the level llama-server picks for "
      f"itself ({default_level})")
check("-lv" not in default_command,
      f"and it adds nothing to the command line, so no existing session changes "
      f"verbosity: {' '.join(default_command)}")

loud_dir = root / "gpu-verbosity-4"
loud_dir.mkdir()
os.environ[cli_kaggle.SERVER_VERBOSITY_ENV] = "4"
try:
    cli_kaggle._render_kernel(
        loud_dir, f"account-one/{loud_dir.name}", t4_model, "key", False, [])
finally:
    del os.environ[cli_kaggle.SERVER_VERBOSITY_ENV]
loud_level, loud_command = rendered_server_command(loud_dir)
check(loud_level == 4 and loud_command[-2:] == ["-lv", "4"],
      f"asking for 4 puts -lv 4 on the command line: {' '.join(loud_command)}")

check(cli_kaggle._server_verbosity({}) == 3
      and cli_kaggle._server_verbosity({cli_kaggle.SERVER_VERBOSITY_ENV: ""}) == 3
      and cli_kaggle._server_verbosity(
          {cli_kaggle.SERVER_VERBOSITY_ENV: "loud"}) == 3
      and cli_kaggle._server_verbosity(
          {cli_kaggle.SERVER_VERBOSITY_ENV: "-1"}) == 3,
      "an absent, empty or unreadable level falls back to 3 rather than failing "
      "a launch over a log level")
check(cli_kaggle._server_verbosity({cli_kaggle.SERVER_VERBOSITY_ENV: " 4 "}) == 4,
      "and a level that reads as a number is used, whitespace and all")


def rendered_sources_for_account(username):
    account_file = root / f"authenticated-{username}" / "config.json"
    add_account(account_file, username, f"key-{username}")
    rendered = []

    def authenticated_run(command, check=False, capture_output=False, text=False,
                          env=None, **kwargs):
        joined = " ".join(map(str, command))
        credential = json.loads(
            (Path(env["KAGGLE_CONFIG_DIR"]) / "kaggle.json").read_text())
        if " quota" in joined:
            return SimpleNamespace(returncode=0, stdout="GPU 30h remaining", stderr="")
        if "config view" in joined:
            return SimpleNamespace(
                returncode=0,
                stdout=f"username: {credential['username']}\n", stderr="")
        if "kernels list" in joined:
            return SimpleNamespace(returncode=0, stdout="ref,title\n", stderr="")
        if "datasets list" in joined:
            model = cli_kaggle.prepared_models()[0]
            refs = cli_kaggle._asset_refs(credential["username"], model)
            rows = "\n".join(f"{ref},asset" for ref in refs.values())
            return SimpleNamespace(returncode=0, stdout=f"ref,title\n{rows}\n", stderr="")
        if "datasets files" in joined:
            model = cli_kaggle.prepared_models()[0]
            ref = list(map(str, command))[3]
            if ref.endswith(cli_kaggle._asset_refs(credential["username"], model)["model"].split("/", 1)[1]):
                return SimpleNamespace(
                    returncode=0,
                    stdout=f"name,size\n{model['file']},{model['model_bytes']}\n", stderr="")
            archive = ref.split("/", 1)[-1].removeprefix("isaacli-") + ".tar.gz"
            return SimpleNamespace(returncode=0, stdout=f"name,size\n{archive},1\n", stderr="")
        if "kernels push" in joined:
            folder = Path(command[command.index("-p") + 1])
            rendered.append(json.loads((folder / "kernel-metadata.json").read_text()))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    answers = iter(["1", "1", "1", "1", "y"])
    with redirect_stdout(io.StringIO()):
        cli_kaggle.run_kaggle(
            input_fn=lambda _prompt: next(answers), run_fn=authenticated_run,
            popen_fn=lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("stop after render")),
            which_fn=lambda _name: "/fake/kaggle", config_file=account_file,
            home_dir=home,
        )
    return rendered[0]["dataset_sources"]


authenticated_first = rendered_sources_for_account("authenticated-one")
authenticated_second = rendered_sources_for_account("authenticated-two")
check(authenticated_first != authenticated_second
      and all(ref.startswith("authenticated-one/") for ref in authenticated_first)
      and all(ref.startswith("authenticated-two/") for ref in authenticated_second),
      "changing kaggle config view changes the datasets in rendered kernel metadata")

# The model screen is the one the user reaches last and complained about first:
# three printed lines per candidate turned six models into a wall. What is
# pinned is the effect, not a string. The selector is replaced by a recorder, so
# a screen that goes back to print plus input never reaches it and this stays
# empty. Each option also has to be a single line, because that is what the
# selector draws and what its capacity arithmetic assumes.
drawn = []
original_select = cli_kaggle.terminal_ui.select
try:
    cli_kaggle.terminal_ui.select = lambda title, options, **kwargs: (
        drawn.append((title, options)) or 0)
    with redirect_stdout(io.StringIO()) as chosen_output:
        chosen_model = cli_kaggle._select_model(lambda _prompt: "1")
finally:
    cli_kaggle.terminal_ui.select = original_select
import hardware
import model_discovery
from cli_i18n import t

check(len(drawn) == 1 and len(drawn[0][1]) == len(cli_kaggle.prepared_models())
      and all("\n" not in option for option in drawn[0][1])
      and "Q4_K_M" not in drawn[0][1][0],
      "the Kaggle model screen is drawn by the shared selector, one line per model")

# The card a row is drawn against is the kernel's, never this machine's:
# quoting a GTX 1650's throughput on a screen choosing what will run on a T4 is
# worse than quoting nothing. Entered through the same call the screen makes.
kaggle_table = cli_kaggle.model_table(cli_kaggle.prepared_models())
kaggle_cells = cli_kaggle.model_rows(cli_kaggle.prepared_models())
check(drawn[0][1] == kaggle_table["rows"],
      "and the rows it drew are the ones the shared table produced")
check(t("model.table.size") not in kaggle_table["header"]
      and t("model.table.tps") not in kaggle_table["header"]
      and all(cell["fit"] in {"P100", "T4 x2"} for cell in kaggle_cells),
      "the model screen does not show numbers that belong to a quantization")
for model, cell in zip(cli_kaggle.prepared_models(), kaggle_cells):
    accelerator = cli_kaggle.ACCELERATORS[model["machine_shape"]]
    # bytes_per_token also bills a looped model's repeated passes, which
    # bytes_read_per_token alone left out for Inkling-2-Mini.
    expected = hardware.estimate_tokens_per_second(
        model_discovery.bytes_per_token(model), accelerator["bandwidth_gbs"])
    check(cell["tps"] == f"{expected:.0f}",
          f"{cell['name']} states the throughput of the {accelerator['column']} "
          f"it will run on, not of the card under this desk ({cell['tps']})")
    check(not cell["tps"].strip("0123456789"),
          f"and the cell is a bare number ({cell['tps']})")
check(all(cell["rankings"] == model_discovery.EMPTY_CELL
          or any(character.isdigit() for character in cell["rankings"])
          and cell["rankings"].strip("0123456789. ")
          for cell in kaggle_cells),
      "no ranking appears without the ruler that owns it")
check(chosen_model["benchmark_source"] in chosen_output.getvalue()
      and chosen_model["source"] in chosen_output.getvalue(),
      "the evidence behind the chosen model is still shown, without the wall")

# The prepared runtime is found by name, and the name carries both the compute
# architecture and the llama.cpp build. A P100 launch used to extract
# llama-cuda-sm60-b10502 and then look for the server inside a directory named
# sm75, which is a crash after the archive was already attached. And if any of
# the four places that spell the build tag drifts from the others, the GPU
# kernel silently stops finding what was prepared and recompiles for half an
# hour instead, which is the failure the prepared asset exists to remove.
p100_dir = root / "p100-render"
p100_dir.mkdir()
p100_model = next(item for item in cli_kaggle.recommended_models()
                  if item["cuda_arch"] == "60")
cli_kaggle._render_kernel(p100_dir, "account/p100", p100_model, "key", False, [])
p100_source = next(path for path in p100_dir.iterdir()
                   if path.suffix == ".py").read_text(encoding="utf-8")
check("sm75" not in p100_source and 'CUDA_ARCH = "60"' in p100_source,
      "a kernel rendered for one architecture never names another one")

# A prepared runtime is copied out of the dataset into a directory that is not
# the one it was compiled in, so the RPATH inside the binary points at nothing
# and every directory holding a shared object has to be on the search path.
# Measured on Kaggle: naming lib/ alone left llama-server unable to open
# libllama-server-impl.so, which lives in bin/, after the weights had already
# been downloaded. The function is lifted out of the rendered kernel and run
# against a tree shaped like the published dataset, so this exercises the code
# that ships rather than a copy of it.
runtime_fixture = root / "runtime-fixture" / "llama-cuda-prepared"
for relative in ("bin/llama-server", "bin/libllama-server-impl.so",
                 "bin/libggml-cuda.so.0", "lib/libcudart.so.12",
                 "cloudflared-linux-amd64"):
    target = runtime_fixture / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"binary")
rendered_tree = ast.parse(p100_source)
library_path_node = next(
    node for node in rendered_tree.body
    if isinstance(node, ast.FunctionDef) and node.name == "library_path")
library_namespace = {"os": os}
exec(compile(ast.Module(body=[library_path_node], type_ignores=[]),
             "<rendered kernel>", "exec"), library_namespace)
searched = library_namespace["library_path"](runtime_fixture).split(os.pathsep)
check(str(runtime_fixture / "bin") in searched
      and str(runtime_fixture / "lib") in searched,
      "the rendered kernel searches every directory of the runtime that holds a library")

templates = {
    path.name: path.read_text(encoding="utf-8")
    for path in (HERE.parent / "contrib" / "kaggle").glob("*.tmpl")
}
# The build is one constant now, rendered into each template. What drifts is a
# build written into code as a literal, so a quoted tag anywhere but the
# constant fails, and so does a template that builds a runtime without the
# marker. Comments may still name the build a measurement was taken on.
build_literals = {
    name: set(re.findall(r"[\"']b(\d{5,})", source))
    for name, source in templates.items()
}
build_literals["cli_kaggle"] = set(re.findall(
    r"[\"']b(\d{5,})", inspect.getsource(cli_kaggle)))
runtime_templates = [name for name, source in templates.items()
                     if "llama-cuda-sm" in source]
check(build_literals["cli_kaggle"] == {BUILD[1:]}
      and not any(tags for name, tags in build_literals.items()
                  if name != "cli_kaggle")
      and len(runtime_templates) >= 2
      and all('LLAMA_BUILD = "__LLAMA_BUILD__"' in templates[name]
              for name in runtime_templates)
      and f'LLAMA_BUILD = "{BUILD}"' in p100_source,
      f"the llama.cpp build is named once and rendered everywhere ({build_literals})")

# A mainline twin lives under a folder and ends in `.gguf_file`. The kernel
# downloads it by its Hugging Face path and must save and look for it as a
# plain `.gguf`, both in the GPU kernel and in the one that prepares the
# weight; the rendered lines are run to prove it.
twin_model = dict(p100_model, file="Mainline_Support/Twin-UD-Q4_K_M.gguf_file",
                  model_bytes=5, file_url=cli_kaggle.MODEL_FILE_URL_PREFIX
                  + "x/y/resolve/main/Mainline_Support/Twin-UD-Q4_K_M.gguf_file")
twin_names = {}
for label, render in (
        ("gpu", lambda folder: cli_kaggle._render_kernel(
            folder, "account/twin", twin_model, "key", False, [])),
        ("weight", lambda folder: cli_kaggle._render_preparation_kernel(
            folder, "account/twin-weight", "75", twin_model, "account/twin-data"))):
    twin_dir = root / f"twin-{label}"
    twin_dir.mkdir()
    render(twin_dir)
    rendered = next(path for path in twin_dir.iterdir()
                    if path.suffix == ".py").read_text(encoding="utf-8")
    namespace = {}
    try:
        block = rendered[rendered.index("MODEL_FILE = "):]
        block = block[:block.index("\n", block.index('MODEL_NAME[:-len("_file")]')) + 1]
        exec(compile("\n".join(line for line in block.splitlines()
                               if line.startswith(("MODEL_", "if ", "    MODEL_NAME"))),
                     f"<{label} kernel>", "exec"), namespace)
    except Exception as error:  # reported, not raised
        namespace = {"MODEL_NAME": f"{type(error).__name__}: {error}"}
    twin_names[label] = namespace.get("MODEL_NAME")
    twin_names[label + "_uses"] = ("Path(SCRATCH) / MODEL_NAME" in rendered
                                   or "folder / MODEL_NAME" in rendered)
check(twin_names.get("gpu") == twin_names.get("weight") == "Twin-UD-Q4_K_M.gguf"
      and twin_names.get("gpu_uses") and twin_names.get("weight_uses"),
      f"a `.gguf_file` twin is saved and looked for as a plain `.gguf` ({twin_names})")
twin_listing = lambda *_a, **_k: SimpleNamespace(
    returncode=0, stdout="name,size\nTwin-UD-Q4_K_M.gguf,5\n", stderr="")
twin_verified = None
try:
    cli_kaggle._verify_asset_dataset(
        "/fake/kaggle", "owner/isaacli-model-twin", "model", twin_model,
        twin_listing, {})
except RuntimeError as error:
    twin_verified = str(error)
check(twin_verified is None,
      f"a prepared twin is found in its dataset under the name the kernel saved ({twin_verified})")

# A weight in two files that somebody else already published. Nothing about it
# is on this account, so the launch has to attach their dataset, and stop before
# spending anything when either file is not the one the catalogue reviewed.
split_model = next(
    model for model in cli_kaggle.models_for_accelerator("NvidiaTeslaT4")
    if model.get("companion_files"))
split_files = {
    cli_kaggle.dataset_file_name(name): size
    for name, size in {split_model["file"]: split_model["model_bytes"],
                       **split_model["companion_files"]}.items()}


def split_listing(files):
    def listing(command, **_kwargs):
        rows = ("".join(f"{name},{size}\n" for name, size in files.items())
                if "files" in command else "")
        head = "name,size\n" if "files" in command else "ref,title\n"
        return SimpleNamespace(returncode=0, stdout=head + rows, stderr="")
    return listing


split_available = cli_kaggle._available_asset_refs(
    "/fake/kaggle", "owner", split_model, split_listing(split_files), {})
check(split_available == {"model": split_model["dataset_ref"]},
      f"a public dataset outside the account is attached ({split_available})")


def nagging_listing(command, **kwargs):
    answer = split_listing(split_files)(command, **kwargs)
    answer.stdout = ("Warning: Looks like you're using an outdated `kaggle` "
                     "version (installed: 2.2.5)\n" + answer.stdout)
    return answer


check(cli_kaggle._dataset_files("/fake/kaggle", "a/b", nagging_listing, {})
      == split_files,
      "the CLI's notice about its own version is not read as the table header")
check("delete" not in cli_kaggle._asset_line(split_model, split_model["dataset_ref"])
      and "delete" in cli_kaggle._asset_line(split_model, "owner/runtime"),
      "nobody is told to delete a dataset that is not theirs")
split_refused = []
for broken in (dict(list(split_files.items())[:1]),
               {**split_files, list(split_files)[1]: 1}, {}):
    try:
        cli_kaggle._available_asset_refs(
            "/fake/kaggle", "owner", split_model, split_listing(broken), {})
    except RuntimeError:
        split_refused.append(True)
check(len(split_refused) == 3,
      "a missing or altered second file stops the launch before the push")
for label, model in (("split", split_model), ("plain", t4_model)):
    split_dir = root / f"gpu-tensors-{label}"
    split_dir.mkdir()
    cli_kaggle._render_kernel(
        split_dir, f"account-one/{split_dir.name}", model, "key", False, [])
    split_source = (split_dir / f"{split_dir.name}.py").read_text(encoding="utf-8")
    split_scope = {"server_command": [], "CPU_TENSORS": re.search(
        r'^CPU_TENSORS = "(.*)"$', split_source, re.M).group(1)}
    exec(re.search(r"^if CPU_TENSORS:\n    server_command.*\n(?:[ \t]+.*\n)+",  # noqa: S102
                   split_source, re.M).group(0), split_scope)
    expected = (["-ot", "per_layer_token_embd=CPU", "--load-mode", "mmap",
                 "--lazy-mode", "on"] if label == "split" else [])
    check(split_scope["server_command"] == expected,
          f"the {label} weight gets its own placement: {split_scope['server_command']}")
split_input, split_near = root / "split-input", root / "split-near"
split_input.mkdir()
for name in ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "other.gguf"):
    (split_input / name).write_text(name)
split_scope = {"shutil": shutil}
exec(re.search(r"^def bring_table_close.*?(?=^if CPU_TENSORS)",  # noqa: S102
               split_source, re.M | re.S).group(0), split_scope)
split_first = split_scope["bring_table_close"](
    split_input / "m-00001-of-00002.gguf", split_near)
check(split_first.is_symlink() and split_first.read_text() == split_first.name
      and not (split_near / "m-00002-of-00002.gguf").is_symlink()
      and sorted(item.name for item in split_near.iterdir())
      == ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"],
      "the on-demand part is copied beside a link to the first one")
check(cli_kaggle._replayable_model(split_model) is None
      and cli_kaggle._replayable_model(
          {**split_model, "cpu_tensors": 'x"]; import os'}) == "cpu_tensors"
      and cli_kaggle._replayable_model(
          {**split_model, "dataset_ref": "a/b c"}) == "dataset_ref"
      and cli_kaggle._replayable_model(
          {**split_model, "companion_files": ["x"]}) == "companion_files",
      "a remembered split weight is replayed, and an edited one is not")
split_config = root / "split-profile" / "config.json"
split_profile = cli_kaggle.save_kaggle_profile(
    "https://x.trycloudflare.com", "owner/isaacli-gpu-split", split_model, "key",
    split_config)
split_saved = config.load(split_config)["profiles"][split_profile]
check(split_saved["thinking"] == "low" and split_saved["temperature"] == 1.0,
      "the profile carries the thinking level and temperature of the catalogue")

p100_models = cli_kaggle.models_for_accelerator("NvidiaTeslaP100")
t4_models = cli_kaggle.models_for_accelerator("NvidiaTeslaT4")
p100_aliases = {model["alias"] for model in p100_models}
t4_aliases = {model["alias"] for model in t4_models}
check(t4_model["alias"] not in p100_aliases,
      "a model that does not fit the selected accelerator is not offered")
check(len({model["repo"].casefold() for model in t4_models}) == len(t4_models),
      "each Hugging Face model appears once before quantization is chosen")
check(len(recommended) > 2 and p100_aliases != t4_aliases
      and p100_aliases < t4_aliases,
      "the catalog is larger than two and changing accelerator changes the fit list")

# Whether a model fits a card is one question, and the borrowed GPU has to get
# the same answer as the card under the desk. This used to be computed twice,
# so a correction to the fit arithmetic would have reached one screen and not
# the other. Entering through the function the screen runs, against the real
# catalog: every candidate offered is one the shared report says fits, every
# candidate withheld is one it says does not, and the cache size carried into
# the launch is the one that decided it.
import model_discovery  # noqa: E402  (after the path insert above)

agreed = []
for shape in ("NvidiaTeslaP100", "NvidiaTeslaT4"):
    accelerator = cli_kaggle.ACCELERATORS[shape]
    offered = {model["alias"]: model
               for model in cli_kaggle.models_for_accelerator(shape)}
    for candidate in cli_kaggle._load_model_candidates(
            cli_kaggle.MODEL_CATALOG_PATH):
        report = model_discovery.fit_report(
            candidate, accelerator["vram_mb"],
            overhead_mb=accelerator["overhead_mb"],
            context=cli_kaggle.MODEL_CONTEXT)
        chosen = offered.get(candidate["alias"])
        agreed.append(bool(chosen) == report["fits"]
                      and (chosen is None
                           or chosen["kv_bytes"] == report["kv_bytes"]))
check(len(agreed) >= 6 and all(agreed),
      "the Kaggle list asks the same fit question the local screens ask, "
      f"and agrees on all {len(agreed)} card-and-model pairs")

# The real catalog has no candidate near a boundary, so agreement on it alone
# would also hold for two calculations that disagree. These two straddle the
# T4 ceiling by a mebibyte each: any divergence in the reserve, the context or
# the cache formula moves one of them across and this check says so.
_shape = "NvidiaTeslaT4"
_card = cli_kaggle.ACCELERATORS[_shape]
_geometry = {"n_layers": 48, "n_kv_heads": 4, "head_dim": 128}
_cache = model_discovery.hardware.kv_cache_bytes(
    _geometry["n_layers"], _geometry["n_kv_heads"], _geometry["head_dim"],
    cli_kaggle.MODEL_CONTEXT)
_ceiling = (_card["vram_mb"] - _card["overhead_mb"]) * 1024 * 1024 - _cache
_edge = tempfile.mkdtemp(prefix="isaacli-check-fit-")
_edge_path = Path(_edge) / "model_catalog.json"
_edge_path.write_text(json.dumps({"kaggle": [
    {"name": name, "repo": "o/r", "file": "m.gguf", "alias": name,
     "source": "test", "model_bytes": _ceiling + offset, "benchmark": "none",
     "benchmark_source": "none", "scores": {}, "active_ratio": 1.0,
     **_geometry}
    for name, offset in (("just-fits", -1024 * 1024),
                         ("just-over", 1024 * 1024))]}), encoding="utf-8")
_offered = {model["alias"]
            for model in cli_kaggle.models_for_accelerator(_shape, _edge_path)}
check(_offered == {"just-fits"},
      "a model a mebibyte under the T4 ceiling is offered and one a mebibyte "
      f"over it is not (offered: {sorted(_offered) or 'nothing'})")
shutil.rmtree(_edge, ignore_errors=True)

# `TUNNEL_URL=` is what isaacli turns into a ready profile, so the GPU template
# must not print it until the server answers. cloudflared publishes its URL in
# seconds while loading tens of gigabytes takes minutes, and announcing the
# tunnel first hands the user a profile whose first request fails. This path
# cannot be exercised without spending GPU quota, so what is pinned here is the
# order in the rendered file, not a live run.
gpu_code = next(path for path in gpu_dir.iterdir() if path.suffix == ".py")
gpu_source = gpu_code.read_text(encoding="utf-8")
t4_code = next(path for path in gpu_t4_dir.iterdir() if path.suffix == ".py")
t4_source = t4_code.read_text(encoding="utf-8")
check('CUDA_ARCH = "75"' in gpu_source and 'MACHINE_SHAPE = "NvidiaTeslaT4"' in gpu_source
      and 'CUDA_ARCH = "75"' in t4_source
      and 'MACHINE_SHAPE = "NvidiaTeslaT4"' in t4_source,
      "the rendered CUDA architecture matches each requested machine shape")
check('"git", "clone"' in gpu_source and '"curl"' in gpu_source
      and "huggingface.co" in gpu_source
      and "optional_input(MODEL_NAME)" in gpu_source
      and 'optional_input("llama-server")' in gpu_source,
      "the rendered GPU kernel retains the announced self-contained path")
check("/v1/models" in gpu_source
      and gpu_source.index("/v1/models") < gpu_source.index('"TUNNEL_URL="'),
      "the GPU template probes the server before publishing the tunnel URL")
check(compile(gpu_source, str(gpu_code), "exec") is not None,
      "the rendered GPU kernel is valid Python before it ever reaches Kaggle")

# What cloudflared says after publishing the URL is the only account of what the
# transport did, and it used to be drained into nothing. A session measured 39 s
# to first byte while the server behind it answered in 0.874 s, and the reason
# would have been in this file. Kept under /kaggle/working so `kernels output`
# returns it, and never printed: the screen somebody is watching is for the URL.
# The model load is the first thing llama-server prints and the first thing
# Kaggle's retention drops, and it carries the one line that says how many
# layers reached the cards. Inferring that from nvidia-smi is what the last
# measurement had to do, because the log no longer held it.
check("/kaggle/working/llama-server.log" in gpu_source,
      "the GPU kernel keeps the whole server log, including the model load")

check("/kaggle/working/cloudflared.log" in gpu_source
      and "list(tunnel.stdout)" not in gpu_source,
      "the GPU kernel keeps what cloudflared says instead of discarding it")
# Bounded with find() rather than index(): with an older shape planted back,
# the function is not there and index() raises, which would end this file and
# take every check below it along. A missing function fails this check by
# reporting, which is the same verdict without the collateral.
_keeper = gpu_source.find("def read_tunnel_log")
_after = gpu_source.find("threading.Thread(target=read_tunnel_log")
check(_keeper != -1 and _after > _keeper
      and "print" not in gpu_source[_keeper:_after],
      "the tunnel log never reaches the screen the user is watching for a URL")
# The one wait in this script that no brake could end: reading the URL straight
# out of the pipe in the main line blocks until cloudflared writes or exits, so
# a tunnel that came up and never published billed the whole session without
# the ceiling or the silence switch ever being polled once.
check("for line in tunnel.stdout" not in gpu_source,
      "the main line never blocks on cloudflared's pipe, where no brake reaches")

# The drain, proved by effect rather than by the shape of the source: a log that
# cannot be opened must still leave the pipe empty, because losing the log costs
# diagnosis and losing the drain costs the session.
_reader_source = gpu_source[_keeper:_after]


class _UnwritableLog:
    """A /kaggle/working that refuses, which is the case worth testing."""

    @property
    def parent(self):
        return self

    def mkdir(self, **_kwargs):
        raise OSError("read-only")

    def open(self, *_args, **_kwargs):
        raise OSError("read-only")


def run_tunnel_reader(lines, path):
    scope = {"re": re, "tunnel_url": [None]}
    exec(compile(_reader_source, "gpu-server-tunnel", "exec"), scope)
    stream = iter(lines)
    screen = io.StringIO()
    with redirect_stdout(screen):
        scope["read_tunnel_log"](stream, path)
    return next(stream, None), scope["tunnel_url"][0], screen.getvalue()


_tunnel_lines = ["starting\n",
                 "|  https://probe.trycloudflare.com  |\n",
                 "connection registered\n"]
_left, _found, _printed = run_tunnel_reader(_tunnel_lines, _UnwritableLog())
check(_left is None and _found == "https://probe.trycloudflare.com"
      and _printed == "",
      "the pipe is still drained even if the log cannot be written, because "
      "losing the drain costs the session and losing the log costs diagnosis")
_written_log = root / "tunnel" / "cloudflared.log"
_left, _found, _printed = run_tunnel_reader(_tunnel_lines, _written_log)
check(_left is None and _found == "https://probe.trycloudflare.com"
      and _written_log.read_text(encoding="utf-8") == "".join(_tunnel_lines),
      "every cloudflared line is kept, including the ones before the URL")
check(compile(t4_source, str(t4_code), "exec") is not None,
      "the rendered T4 kernel is valid Python before it ever reaches Kaggle")

# A kernel recorded by isaacli is reused only after its authenticated endpoint
# answers. This is pinned by the absence of a push, not by presentation text.
reuse_file = root / "reuse" / "config.json"
reuse_profile = "kaggle-existing"
reuse_slug = "user/existing"
config.save({
    "language": "en", "default_profile": "other",
    "profiles": {
        reuse_profile: {
            "provider": "openai_compatible", "provider_name": "Kaggle",
            "base_url": "https://live.trycloudflare.com/v1",
            "model": "qwen38-27b", "credential": "reuse-key",
        },
    },
    "kaggle": {"kernels": [{
        "slug": reuse_slug, "url": "https://live.trycloudflare.com",
        "model": "qwen38-27b",
    }]},
}, reuse_file)
config.save_secret("reuse-key", "secret", reuse_file.with_name("secrets.json"))
cli_kaggle.register_account("user", {"key": "account-key"}, reuse_file)
reuse_commands = []


def reuse_run(command, check=False, capture_output=False, text=False, **kwargs):
    reuse_commands.append([str(part) for part in command])
    joined = " ".join(map(str, command))
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout="GPU quota", stderr="")
    if "kernels list" in joined:
        return SimpleNamespace(returncode=0, stdout=f"ref,title\n{reuse_slug},Existing\n", stderr="")
    if "kernels status" in joined:
        return SimpleNamespace(returncode=0, stdout="KernelWorkerStatus.RUNNING", stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: user\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


class HealthyAnswer:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


with redirect_stdout(io.StringIO()):
    reuse_code = cli_kaggle.run_kaggle(
        input_fn=lambda _prompt: "1",
        run_fn=reuse_run, which_fn=lambda _name: "/fake/kaggle",
        config_file=reuse_file, home_dir=home,
        urlopen_fn=lambda _request, timeout=0: HealthyAnswer(),
    )
check(reuse_code == 0 and config.load(reuse_file)["default_profile"] == reuse_profile
      and not any("kernels push" in " ".join(command) for command in reuse_commands),
      "a live responsive isaacli kernel reactivates its profile without a push")

dead_file = root / "dead" / "config.json"
config.save({
    "language": "en", "default_profile": "other",
    "profiles": {"other": {"model": "local"}, reuse_profile: {
        "provider": "openai_compatible", "provider_name": "Kaggle",
        "base_url": "https://dead.trycloudflare.com/v1",
        "model": "qwen38-27b", "credential": "dead-key",
    }},
    "kaggle": {"kernels": [{
        "slug": "user/dead", "url": "https://dead.trycloudflare.com",
        "profile": reuse_profile, "model": "qwen38-27b",
    }]},
}, dead_file)
cli_kaggle.register_account("user", {"key": "account-key"}, dead_file)
dead_commands = []


def dead_run(command, check=False, capture_output=False, text=False, **kwargs):
    dead_commands.append([str(part) for part in command])
    joined = " ".join(map(str, command))
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout=REAL_QUOTA_TABLE, stderr="")
    if "kernels list" in joined:
        return SimpleNamespace(returncode=0, stdout="ref,title\n", stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: user\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


REAL_QUOTA_TABLE = (
    "resource  used    remaining  total   refreshAt            \n"
    "--------  ------  ---------  ------  -------------------  \n"
    "GPU       17.82h  12.18h     30.00h  2026-08-22T00:00:00  \n"
    "TPU       0.00h   20.00h     20.00h  2026-08-22T00:00:00"
)

# Kaggle already writes the unit onto every figure in that table. Appending
# another one produced "12.18h h restantes de 30.00h h" on the real account,
# which is what the person actually reads before deciding whether to spend the
# hours. Pinning the exact rendering is what catches a unit being added back.
summary = cli_kaggle._quota_summary(REAL_QUOTA_TABLE)
check(summary == "GPU 12.18h left of 30.00h",
      "the quota summary carries Kaggle's own figures with one unit each")

dead_answers = iter(["1", "1", "1", "n", "1", "n"])
dead_output = io.StringIO()
with redirect_stdout(dead_output):
    dead_code = cli_kaggle.run_kaggle(
        input_fn=lambda _prompt: next(dead_answers), run_fn=dead_run,
        which_fn=lambda _name: "/fake/kaggle", config_file=dead_file, home_dir=home,
    )
check(dead_code == 130 and config.load(dead_file)["default_profile"] == "other"
      and "user/dead" in dead_output.getvalue()
      and not any("kernels push" in " ".join(command) for command in dead_commands),
      "a dead kernel is reported and its broken profile is not reactivated")
check("12.18h" in dead_output.getvalue()
      and "refreshAt" not in dead_output.getvalue()
      and "--------" not in dead_output.getvalue(),
      "the run shows the hours left, not the raw quota table a second time")

dead_state = config.load(dead_file)
check(not (dead_state.get("kaggle") or {}).get("kernels")
      and reuse_profile not in dead_state["profiles"]
      and "other" in dead_state["profiles"],
      "a kernel Kaggle no longer runs is forgotten, with the profile it created")

# Pruning has to be decided by Kaggle and bounded by ownership. A record that is
# still running, one belonging to another account, and one whose profile no
# longer holds that dead URL are three different reasons to keep something, and
# each of them has been a way to delete somebody's working configuration.
keep_file = root / "keep" / "config.json"
config.save({
    "language": "en", "default_profile": "kept-live",
    "profiles": {
        "kept-live": {"provider": "openai_compatible",
                       "base_url": "https://live.trycloudflare.com/v1"},
        "kept-edited": {"provider": "openai_compatible",
                         "base_url": "https://elsewhere.example/v1"},
    },
    "kaggle": {"kernels": [
        {"slug": "owner/live", "url": "https://live.trycloudflare.com",
         "profile": "kept-live", "account": "owner"},
        {"slug": "other/over", "url": "https://gone.trycloudflare.com",
         "profile": "kept-edited", "account": "other"},
        {"slug": "owner/over", "url": "https://gone2.trycloudflare.com",
         "profile": "kept-edited", "account": "owner"},
    ]},
}, keep_file)
pruned = cli_kaggle._prune_dead_kernels(
    [("owner/live", "KernelWorkerStatus.RUNNING")], keep_file, "owner", "owner")
kept_state = config.load(keep_file)
kept_slugs = [item["slug"] for item in kept_state["kaggle"]["kernels"]]
check([record["slug"] for record in pruned] == ["owner/over"]
      and kept_slugs == ["owner/live", "other/over"]
      and set(kept_state["profiles"]) == {"kept-live", "kept-edited"}
      and kept_state["default_profile"] == "kept-live",
      "pruning removes only this account's finished kernels, and no repointed profile")

accounts_file = root / "accounts" / "config.json"
add_account(accounts_file, "first-account", "first-key")
cli_kaggle.register_account("second-account", {"key": "second-key"}, accounts_file)
account_calls = []


def account_run(command, check=False, capture_output=False, text=False, env=None,
                answers_as=None, **kwargs):
    # The stand-in answers from the credential it can reach through the
    # environment it was handed, which is the same thing the real CLI does and
    # the only reason this proves anything about isolation.
    credential = json.loads(
        (Path(env["KAGGLE_CONFIG_DIR"]) / "kaggle.json").read_text())
    parts = list(map(str, command))
    account_calls.append((parts, credential, dict(env)))
    if parts[1:3] == ["config", "view"]:
        return SimpleNamespace(
            returncode=0, stdout=f"- username: {credential['username']}\n", stderr="")
    if parts[2:4] == ["list", "--mine"]:
        # Kaggle prefixes what it owns with the real owner, which is the part a
        # local config file cannot fake.
        owner = answers_as or credential["username"]
        return SimpleNamespace(
            returncode=0, stdout=f"ref,title\n{owner}/thing,Thing\n", stderr="")
    # The real `kaggle quota` answers with a four line table. Standing in with
    # a friendly sentence would have this check pass against a parser that
    # cannot read what Kaggle actually sends.
    hours = "1.00" if credential["username"] == "first-account" else "5.00"
    remaining = "29.00" if credential["username"] == "first-account" else "25.00"
    return SimpleNamespace(
        returncode=0,
        stdout=(
            "resource  used    remaining  total   refreshAt\n"
            "--------  ------  ---------  ------  -------------------\n"
            f"GPU       {hours}h  {remaining}h    30.00h  2026-08-22T00:00:00\n"
            "TPU       0.00h   20.00h     20.00h  2026-08-22T00:00:00\n"
        ),
        stderr="",
    )


accounts_output = io.StringIO()
with redirect_stdout(accounts_output):
    selected_account, selected_env = cli_kaggle._select_account(
        Path("/fake/kaggle"), lambda _prompt: "2", account_run, accounts_file)
selected_credential = json.loads(
    (Path(selected_env["KAGGLE_CONFIG_DIR"]) / "kaggle.json").read_text())
check(selected_account == "second-account"
      and selected_credential == {"username": "second-account", "key": "second-key"}
      and account_calls[-1][1]["username"] == "second-account"
      and "KAGGLE_USERNAME" not in selected_env
      and "KAGGLE_KEY" not in selected_env
      and "29.00" in accounts_output.getvalue()
      and "25.00" in accounts_output.getvalue()
      and "refreshAt" not in accounts_output.getvalue(),
      "every account shows its own hours left, not the raw table mashed onto one line")

# Read from the CLI 2.2.4 source and then confirmed by running it: the access
# token and the OAuth credentials come from `~/.kaggle/`, through `expanduser`,
# which KAGGLE_CONFIG_DIR does not redirect. An account folder holding a
# deliberately invalid credential still answered with the ambient account's real
# quota on this machine. Only HOME moves those two files.
check(selected_env["HOME"] == str(
          cli_kaggle._account_dir("second-account", accounts_file))
      and selected_env["KAGGLE_CONFIG_DIR"].startswith(selected_env["HOME"])
      and "KAGGLE_API_TOKEN" not in selected_env,
      "the account folder becomes the home the CLI sees, which is what moves its token")
check(selected_env.get("PYTHONUSERBASE"),
      "moving HOME keeps a pip --user CLI able to import itself")

# Isolation is an argument about environment variables, and an argument is not
# evidence. What makes the selection real is asking the CLI who it is.
mismatch_error = None
try:
    with redirect_stdout(io.StringIO()):
        cli_kaggle._select_account(
            Path("/fake/kaggle"), lambda _prompt: "2",
            lambda *a, **k: account_run(*a, answers_as="someone-else", **k),
            accounts_file)
except RuntimeError as error:
    mismatch_error = str(error)
check(mismatch_error and "someone-else" in mismatch_error
      and "second-account" in mismatch_error,
      "an account that answers as somebody else is refused, not quietly used")


def empty_account_run(command, check=False, capture_output=False, text=False,
                      env=None, **kwargs):
    parts = list(map(str, command))
    if parts[2:4] == ["list", "--mine"]:
        return SimpleNamespace(returncode=0, stdout="ref,title\n", stderr="")
    return account_run(command, check, capture_output, text, env, **kwargs)


# A brand new account owns nothing, so the server has nothing to attribute and
# the identity cannot be confirmed. A layer that cannot run has to say so.
fresh_output = io.StringIO()
with redirect_stdout(fresh_output):
    fresh_account, _fresh_env = cli_kaggle._select_account(
        Path("/fake/kaggle"), lambda _prompt: "2", empty_account_run, accounts_file)
check(fresh_account == "second-account" and "NOTE:" in fresh_output.getvalue(),
      "an account Kaggle cannot attribute anything to is announced, not confirmed")

private_dir = root / "private-dataset"
private_dir.mkdir()
(private_dir / "asset.bin").write_bytes(b"asset")
private_commands = []


def private_run(command, **kwargs):
    private_commands.append(list(map(str, command)))
    return SimpleNamespace(returncode=0, stdout="", stderr="")


cli_kaggle._publish_private_dataset(
    Path("/fake/kaggle"), private_dir, "owner/private-asset",
    "private asset", private_run, {})
private_metadata = json.loads((private_dir / "dataset-metadata.json").read_text())
check(private_metadata["isPrivate"] is True
      and all("-u" not in command for command in private_commands),
      "asset preparation publishes a private dataset and never requests public access")

preparation_dir = root / "preparation-render"
preparation_dir.mkdir()
cli_kaggle._render_preparation_kernel(
    preparation_dir, "owner/prepare", "75")
preparation_metadata = json.loads(
    (preparation_dir / "kernel-metadata.json").read_text())
check(preparation_metadata["enable_gpu"] is False
      and preparation_metadata["is_private"] is True,
      "asset compilation runs in a private CPU kernel")

weight_render = root / "weight-render"
weight_render.mkdir()
weight_model = cli_kaggle.prepared_models()[0]
weight_ref = cli_kaggle._asset_refs("owner", weight_model)["model"]
cli_kaggle._render_preparation_kernel(
    weight_render, "owner/prepare-weight", weight_model["cuda_arch"],
    weight_model, weight_ref)
weight_metadata = json.loads((weight_render / "kernel-metadata.json").read_text())
weight_code = next(weight_render.glob("*.py")).read_text()
check(weight_metadata["enable_gpu"] is False
      and weight_metadata["is_private"] is True
      and "kagglehub.dataset_upload" in weight_code
      and weight_model["file"] in weight_code
      and str(weight_model["model_bytes"]) in weight_code
      and "KAGGLE_API_TOKEN" not in weight_code
      and "KAGGLE_KEY" not in weight_code,
      "the rendered CPU notebook downloads, validates and publishes without embedded credentials")

# Dataset publication is asynchronous. Prove the gate against an independent
# file listing, including delay, timeout, a wrong file and a zero-exit push
# whose own output says Kaggle refused the source.
materialization_answers = iter([
    SimpleNamespace(returncode=1, stdout="", stderr="403 Forbidden"),
    SimpleNamespace(returncode=0, stdout="name,size\nasset.bin,5\n", stderr=""),
])


def materialization_run(_command, **_kwargs):
    return next(materialization_answers)


original_monotonic = cli_kaggle.time.monotonic
original_sleep = cli_kaggle.time.sleep
clock = [0.0]
try:
    cli_kaggle.time.monotonic = lambda: clock[0]
    cli_kaggle.time.sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    delayed = cli_kaggle._wait_for_dataset(
        "/fake/kaggle", "owner/asset", "asset.bin", 5,
        materialization_run, {}, timeout=5, poll=1)
    timed_out = ""
    try:
        cli_kaggle._wait_for_dataset(
            "/fake/kaggle", "owner/missing", "asset.bin", 5,
            lambda *_a, **_k: SimpleNamespace(
                returncode=1, stdout="", stderr="404 Not Found"),
            {}, timeout=2, poll=1)
    except RuntimeError as error:
        timed_out = str(error)
finally:
    cli_kaggle.time.monotonic = original_monotonic
    cli_kaggle.time.sleep = original_sleep
check(delayed == {"asset.bin": 5},
      "materialization waits through a refusal instead of failing on the first one")
check("owner/missing" in timed_out and "404 Not Found" not in timed_out
      and "{" not in timed_out,
      "the timeout names the asset and keeps the raw last state off the screen")

# The defect this covers: a listing that was complete, coherent and stable was
# treated as silence, so the wait asked the identical question sixty times and
# then blamed Kaggle for an asset that was published and correct. The listing
# below can never contain the expected name, and the wait has to say so rather
# than spend its clock.
settled = "name,size\nrunner/bin/llama-server,17896\nrunner/other,3\n"
settled_error = ""
settled_polls = [0]


def settled_run(_command, **_kwargs):
    settled_polls[0] += 1
    return SimpleNamespace(returncode=0, stdout=settled, stderr="")


debug_capture = io.StringIO()
original_monotonic = cli_kaggle.time.monotonic
original_sleep = cli_kaggle.time.sleep
clock = [0.0]
try:
    cli_kaggle.time.monotonic = lambda: clock[0]
    cli_kaggle.time.sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    debug.enable(True)
    with redirect_stdout(io.StringIO()), redirect_stderr(debug_capture):
        try:
            cli_kaggle._wait_for_dataset(
                "/fake/kaggle", "owner/asset", "runner.tar.gz", 900,
                settled_run, {}, timeout=600, poll=10, stable_polls=6)
        except RuntimeError as error:
            settled_error = str(error)
finally:
    debug.enable(False)
    cli_kaggle.time.monotonic = original_monotonic
    cli_kaggle.time.sleep = original_sleep

check("runner.tar.gz" in settled_error and "owner/asset" in settled_error
      and settled_polls[0] <= 8 and clock[0] < 600,
      "a settled listing that cannot hold the target ends the wait instead of the clock")
check("{" not in settled_error and "llama-server" not in settled_error,
      "the settled listing itself never reaches the user's screen")
check("llama-server" in debug_capture.getvalue(),
      "the listing that explains the failure is there under --debug")

# The inverse, and it is the expensive direction: a tree that is still arriving
# must not be accepted, and must not be cut short either. Each poll answers
# differently, so nothing is settled and the wait keeps its clock.
growing_polls = [0]


def growing_run(_command, **_kwargs):
    # One more part every poll, so no two answers are alike and the listing is
    # never at rest. This is the publication that is genuinely still arriving,
    # and cutting it short would turn normal slowness into an error.
    growing_polls[0] += 1
    rows = "".join(f"runner/part-{index},{index + 1}\n"
                   for index in range(growing_polls[0]))
    return SimpleNamespace(returncode=0, stdout="name,size\n" + rows, stderr="")


growing_error = ""
original_monotonic = cli_kaggle.time.monotonic
original_sleep = cli_kaggle.time.sleep
clock = [0.0]
try:
    cli_kaggle.time.monotonic = lambda: clock[0]
    cli_kaggle.time.sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    with redirect_stdout(io.StringIO()):
        try:
            cli_kaggle._wait_for_dataset(
                "/fake/kaggle", "owner/asset", "runner.tar.gz", 900,
                growing_run, {}, timeout=100, poll=10, stable_polls=6,
                accept=lambda files: cli_kaggle._runtime_tree_present(
                    files, "runner"))
        except RuntimeError as error:
            growing_error = str(error)
finally:
    cli_kaggle.time.monotonic = original_monotonic
    cli_kaggle.time.sleep = original_sleep

check(growing_error and "owner/asset" in growing_error and clock[0] >= 100
      and growing_polls[0] >= 6,
      "a listing still arriving is never cut short, and it is still refused at the end")
check("{" not in growing_error and "runner/part-" not in growing_error,
      "a timeout that did see a listing still keeps it off the screen")

# And the completion it is waiting for is still accepted through the open tree,
# which is the shape Kaggle actually exposes after it extracts the archive.
complete_tree = ("name,size\nrunner/bin/llama-server,17896\n"
                 "runner/cloudflared-linux-amd64,39763452\n"
                 "runner/bin/libggml-cuda.so,42\n"
                 "runner/lib/libcudart.so.12,7\n"
                 "runner/lib/libcublas.so.12,7\n"
                 "runner/lib/libcublasLt.so.12,7\n")
with redirect_stdout(io.StringIO()):
    accepted_tree = cli_kaggle._wait_for_dataset(
        "/fake/kaggle", "owner/asset", "runner.tar.gz", 900,
        lambda *_a, **_k: SimpleNamespace(
            returncode=0, stdout=complete_tree, stderr=""),
        {}, timeout=100, poll=10,
        accept=lambda files: cli_kaggle._runtime_tree_present(files, "runner"))
check(accepted_tree.get("runner/bin/llama-server") == 17896,
      "the open tree Kaggle leaves behind is still accepted as ready")

# Every asset each of the four components can be missing from, one at a time.
# This is the direction that costs GPU quota when it is wrong, so it is checked
# component by component rather than once.
required = {
    "runner/bin/llama-server": 17896,
    "runner/cloudflared-linux-amd64": 39763452,
    "runner/bin/libggml-cuda.so": 42,
    "runner/lib/libcudart.so.12": 7,
    "runner/lib/libcublas.so.12": 7,
    "runner/lib/libcublasLt.so.12": 7,
}
refused_each = []
for absent in required:
    partial = {name: size for name, size in required.items() if name != absent}
    refused_each.append(not cli_kaggle._runtime_tree_present(partial, "runner"))
    emptied = dict(required)
    emptied[absent] = 0
    refused_each.append(not cli_kaggle._runtime_tree_present(emptied, "runner"))
check(all(refused_each) and cli_kaggle._runtime_tree_present(required, "runner"),
      "a runtime missing or emptying any one of its six parts is still refused")

# The runtime of 2026-12-16 was exactly this tree minus cuBLAS: it listed as
# complete, was attached, and llama-server died loading with
# `libcublas.so.12: cannot open shared object file`. The name carries the
# packaging revision, so that asset is never the one looked for again.
cudart_only = {name: size for name, size in required.items()
               if "libcublas" not in name}
check(not cli_kaggle._runtime_tree_present(cudart_only, "runner")
      and RUNTIME75.endswith(f"{BUILD}-{cli_kaggle.RUNTIME_PACKAGE_REVISION}")
      and cli_kaggle.RUNTIME_PACKAGE_REVISION != "r1"
      and cli_kaggle.BINARY_DATASET_SLUGS["75"] != f"isaacli-llama-cuda-sm75-{BUILD}",
      "a runtime carrying libcudart without cuBLAS is refused, and the broken name is not reused")

# The preparation kernel copies what the build links, read from `ldd`. The
# function is lifted out of the rendered template and run, so this exercises
# the code that ships: a real listing is carried under its SONAME, and a build
# that does not link cuBLAS from the toolkit stops the preparation with the
# reason instead of publishing a runtime that dies on the card.
carry_dir = root / "carry-render"
carry_dir.mkdir()
cli_kaggle._render_preparation_kernel(carry_dir, "account/prepare", "75")
carry_source = next(path for path in carry_dir.iterdir()
                    if path.suffix == ".py").read_text(encoding="utf-8")
carry_tree = ast.parse(carry_source)
carry_nodes = [
    node for node in carry_tree.body
    if (isinstance(node, ast.FunctionDef) and node.name == "carry_cuda_libraries")
    or (isinstance(node, ast.Assign)
        and any(getattr(target, "id", "") == "REQUIRED_CUDA_LIBRARIES"
                for target in node.targets))]
carry_namespace = {"shutil": shutil, "Path": Path}
exec(compile(ast.Module(body=carry_nodes, type_ignores=[]),
             "<rendered preparation>", "exec"), carry_namespace)
toolkit = root / "toolkit" / "lib64"
toolkit.mkdir(parents=True)
for name in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"):
    (toolkit / name).write_bytes(name.encode())
carried_to = root / "carried"
carried_to.mkdir()
ldd_listing = (
    f"\tlinux-vdso.so.1 (0x00007ffd)\n"
    f"\tlibcudart.so.12 => {toolkit}/libcudart.so.12 (0x1)\n"
    f"\tlibcublas.so.12 => {toolkit}/libcublas.so.12 (0x2)\n"
    f"\tlibcublasLt.so.12 => {toolkit}/libcublasLt.so.12 (0x3)\n"
    f"\tlibcuda.so.1 => not found\n"
    f"\tlibstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6 (0x4)\n")
carried = carry_namespace["carry_cuda_libraries"](
    ldd_listing, root / "toolkit", carried_to)
check(sorted(carried) == ["libcublas.so.12", "libcublasLt.so.12", "libcudart.so.12"]
      and sorted(path.name for path in carried_to.iterdir()) == sorted(carried),
      "the preparation carries every toolkit library the build links, and nothing from the system")
uncarried = ""
try:
    carry_namespace["carry_cuda_libraries"](
        "\n".join(line for line in ldd_listing.splitlines() if "cublas" not in line),
        root / "toolkit", root / "carried")
except RuntimeError as error:
    uncarried = str(error)
check("libcublas.so" in uncarried and "libcublasLt.so" in uncarried,
      f"a build that does not link cuBLAS stops the preparation and names it ({uncarried})")

# A kernel's state is not a promise. One that has been RUNNING for longer than
# the ceiling it was pushed with is stuck, and entering the wait buys four
# silent hours before failing anyway.
age_row = ("ref,title,author,lastRunTime,totalVotes\n"
           "owner/isaacli-stuck,isaacli stuck,W,2026-09-06 23:09:00.100000,0\n")
measured_age = cli_kaggle._kernel_age_seconds(
    "/fake/kaggle", "owner/isaacli-stuck",
    lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=age_row, stderr=""),
    {}, now=datetime(2026, 9, 8, 1, 9, 0, tzinfo=timezone.utc))
check(abs(measured_age - 26 * 60 * 60) < 1,
      "the kernel's age is read from lastRunTime, as UTC, in seconds")

missing_age = cli_kaggle._kernel_age_seconds(
    "/fake/kaggle", "owner/isaacli-absent",
    lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=age_row, stderr=""), {})
unlisted_age = cli_kaggle._kernel_age_seconds(
    "/fake/kaggle", "owner/isaacli-stuck",
    lambda *_a, **_k: SimpleNamespace(returncode=1, stdout="", stderr="boom"), {})
check(missing_age is None and unlisted_age is None,
      "an age that cannot be established says so instead of inventing a number")
divergent = ""
try:
    cli_kaggle._verify_asset_dataset(
        "/fake/kaggle", "owner/asset", "model",
        {"file": "asset.bin", "model_bytes": 5},
        lambda *_a, **_k: SimpleNamespace(
            returncode=0, stdout="name,size\nasset.bin,4\n", stderr=""), {})
except RuntimeError as error:
    divergent = str(error)
check("expected 5" in divergent and "got 4" in divergent,
      "a same-name dataset with a divergent file is refused")

# Kaggle extracts tar.gz files during publication. A prepared runtime therefore
# appears as an open tree, and its files can span more than the default page of
# 20 entries. Both pages must be read and the files the kernel actually uses
# must prove that the asset is complete.
runtime_pages = []


def extracted_runtime_run(command, **_kwargs):
    runtime_pages.append(list(command))
    root = f"{RUNTIME75}"
    if "--page-token" not in command:
        return SimpleNamespace(
            returncode=0,
            stdout=("name,size\n"
                    f"{root}/bin/llama-server,17896\n"
                    f"{root}/bin/libggml-cuda.so,61121376\n"),
            stderr="Next Page Token = second-page\n")
    return SimpleNamespace(
        returncode=0,
        stdout=("name,size\n"
                f"{root}/cloudflared-linux-amd64,39799316\n"
                f"{root}/lib/libcudart.so,728800\n"
                f"{root}/lib/libcublas.so.12,102500000\n"
                f"{root}/lib/libcublasLt.so.12,491200000\n"), stderr="")


cli_kaggle._verify_asset_dataset(
    "/fake/kaggle", f"owner/isaacli-{RUNTIME75}", "binary", {},
    extracted_runtime_run, {})

# The wait that precedes that verification asked for the archive by name, and
# Kaggle had already opened it, so a finished build spent the whole timeout and
# was reported as a failure. Measured on 2026-09-06 against a real prepared
# runtime: the tree was complete and the archive was absent. Both directions are
# proved here, because a wait that accepts anything is the same defect inverted.
runtime_root = f"{RUNTIME75}"
complete_tree = ("name,size\n"
                 f"{runtime_root}/bin/llama-server,17896\n"
                 f"{runtime_root}/bin/libggml-cuda.so,61158240\n"
                 f"{runtime_root}/cloudflared-linux-amd64,39763452\n"
                 f"{runtime_root}/lib/libcudart.so,728800\n"
                 f"{runtime_root}/lib/libcublas.so.12,102500000\n"
                 f"{runtime_root}/lib/libcublasLt.so.12,491200000\n")
# Same tree with the tunnel binary missing, which the GPU kernel needs to
# publish its URL at all.
partial_tree = ("name,size\n"
                f"{runtime_root}/bin/llama-server,17896\n"
                f"{runtime_root}/bin/libggml-cuda.so,61158240\n"
                f"{runtime_root}/lib/libcudart.so,728800\n")
accept_tree = (lambda files:
               cli_kaggle._runtime_tree_present(files, runtime_root))
tree_monotonic = cli_kaggle.time.monotonic
tree_sleep = cli_kaggle.time.sleep
tree_clock = [0.0]
try:
    cli_kaggle.time.monotonic = lambda: tree_clock[0]
    cli_kaggle.time.sleep = lambda seconds: tree_clock.__setitem__(
        0, tree_clock[0] + seconds)
    opened = cli_kaggle._wait_for_dataset(
        "/fake/kaggle", f"owner/isaacli-{RUNTIME75}",
        f"{runtime_root}.tar.gz", 161292699,
        lambda *_a, **_k: SimpleNamespace(
            returncode=0, stdout=complete_tree, stderr=""),
        {}, timeout=5, poll=1, accept=accept_tree)
    incomplete = ""
    try:
        cli_kaggle._wait_for_dataset(
            "/fake/kaggle", f"owner/isaacli-{RUNTIME75}",
            f"{runtime_root}.tar.gz", 161292699,
            lambda *_a, **_k: SimpleNamespace(
                returncode=0, stdout=partial_tree, stderr=""),
            {}, timeout=3, poll=1, accept=accept_tree)
    except RuntimeError as error:
        incomplete = str(error)
finally:
    cli_kaggle.time.monotonic = tree_monotonic
    cli_kaggle.time.sleep = tree_sleep
check(opened.get(f"{runtime_root}/bin/llama-server") == 17896
      and f"{runtime_root}.tar.gz" not in opened,
      "the wait accepts the tree Kaggle opened, instead of the archive it removed")
check(bool(incomplete) and runtime_root in incomplete,
      f"a runtime tree missing the tunnel binary still times out: {incomplete[:70]}")

# The two checks above prove the wait, and a wait that is never handed the
# predicate is exactly the defect that shipped. So drive the preparation itself
# against a dataset that lists only the opened tree, and let it fail the way it
# failed on 2026-09-06 if the call site forgets to say what its asset looks like.
def prepared_runtime_run(command, **_kwargs):
    text = " ".join(str(part) for part in command)
    if "kernels push" in text:
        return SimpleNamespace(returncode=0, stdout="pushed", stderr="")
    if "kernels status" in text:
        return SimpleNamespace(
            returncode=0, stdout="KernelWorkerStatus.COMPLETE", stderr="")
    if "kernels output" in text:
        target = Path(command[command.index("-p") + 1])
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{runtime_root}.tar.gz").write_bytes(b"archive")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    if "datasets create" in text:
        return SimpleNamespace(returncode=0, stdout="created", stderr="")
    if "datasets files" in text:
        # Kaggle opened the archive, so it is gone and only the tree remains.
        return SimpleNamespace(returncode=0, stdout=complete_tree, stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


prepare_monotonic = cli_kaggle.time.monotonic
prepare_sleep = cli_kaggle.time.sleep
prepare_clock = [0.0]
prepared = {}
prepare_error = ""
try:
    cli_kaggle.time.monotonic = lambda: prepare_clock[0]
    cli_kaggle.time.sleep = lambda seconds: prepare_clock.__setitem__(
        0, prepare_clock[0] + seconds)
    prepared = cli_kaggle._prepare_assets(
        "/fake/kaggle", "owner",
        {"cuda_arch": "75", "alias": "qwen38-27b",
         "file": "weights.gguf", "model_bytes": 5, "name": "model"},
        {"model": "owner/isaacli-model-qwen38-27b"},
        lambda _prompt: "n", prepared_runtime_run, {})
except RuntimeError as error:
    prepare_error = str(error)
finally:
    cli_kaggle.time.monotonic = prepare_monotonic
    cli_kaggle.time.sleep = prepare_sleep
check(prepared.get("binary") == f"owner/isaacli-{RUNTIME75}"
      and not prepare_error,
      f"preparing a runtime succeeds when Kaggle lists only the opened tree: {prepare_error[:70]}")
check(len(runtime_pages) == 2
      and runtime_pages[0][-2:] == ["--page-size", "200"]
      and runtime_pages[1][-2:] == ["--page-token", "second-page"],
      f"an extracted runtime is verified across every dataset page: {runtime_pages}")
check(not cli_kaggle._push_succeeded(SimpleNamespace(
          returncode=0, stdout="could not be added to the kernel", stderr="")),
      "a zero-exit push that refuses a dataset source is still a failure")

# Half an hour of compiling lands in the account before the wait even starts.
# When something after that fails, a message that does not name what was
# published reads as work to redo, and that is how a finished runtime got
# thrown away. The dataset here lists a tree that is real but incomplete, so
# publication succeeded and the wait cannot.
def orphan_runtime_run(command, **_kwargs):
    text = " ".join(str(part) for part in command)
    if "kernels status" in text:
        return SimpleNamespace(
            returncode=0, stdout="KernelWorkerStatus.COMPLETE", stderr="")
    if "kernels output" in text:
        target = Path(command[command.index("-p") + 1])
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{runtime_root}.tar.gz").write_bytes(b"archive")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    if "datasets files" in text:
        return SimpleNamespace(
            returncode=0,
            stdout=f"name,size\n{runtime_root}/bin/llama-server,17896\n",
            stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


orphan_screen = io.StringIO()
orphan_error = ""
prepare_monotonic = cli_kaggle.time.monotonic
prepare_sleep = cli_kaggle.time.sleep
orphan_clock = [0.0]
try:
    cli_kaggle.time.monotonic = lambda: orphan_clock[0]
    cli_kaggle.time.sleep = lambda seconds: orphan_clock.__setitem__(
        0, orphan_clock[0] + seconds)
    with redirect_stdout(orphan_screen):
        cli_kaggle._prepare_assets(
            "/fake/kaggle", "owner",
            {"cuda_arch": "75", "alias": "qwen38-27b",
             "file": "weights.gguf", "model_bytes": 5, "name": "model"},
            {"model": "owner/isaacli-model-qwen38-27b"},
            lambda _prompt: "n", orphan_runtime_run, {})
except RuntimeError as error:
    orphan_error = str(error)
finally:
    cli_kaggle.time.monotonic = prepare_monotonic
    cli_kaggle.time.sleep = prepare_sleep

# Compared against the rendered catalogue sentence, not against the ref: the
# live progress line carries the ref too, so asserting the ref alone passed
# with the sentence deleted.
orphan_sentence = cli_i18n.t(
    "cli.kaggle.prepare.published_anyway",
    ref=f"owner/isaacli-{RUNTIME75}")
check(bool(orphan_error)
      and orphan_sentence.split(".")[0] in orphan_screen.getvalue()
      and orphan_clock[0] < cli_kaggle.DATASET_READY_TIMEOUT_SECONDS,
      "a failure after publishing names what is already in the account, and fails early")
check("{" not in orphan_error and "llama-server" not in orphan_error,
      "that failure names the asset rather than reciting the listing")

# Coverage, which is the thing that was missing when this defect shipped: the
# archive question was taught to one of the two places that ask it. Every
# listing of a remote asset has to come from `_dataset_files`, and every
# judgement about whether a runtime is complete from `_runtime_tree_present`,
# so teaching one of them cannot leave a sibling behind.
kaggle_tree = ast.parse((HERE.parent / "tool_harness" / "cli_kaggle.py").read_text(
    encoding="utf-8"))
listing_callers = set()
tree_callers = set()
for node in ast.walk(kaggle_tree):
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        continue
    for inner in ast.walk(node):
        if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
            if inner.func.id == "_dataset_files":
                listing_callers.add(node.name)
            if inner.func.id == "_runtime_tree_present":
                tree_callers.add(node.name)
check(listing_callers == {"_wait_for_dataset", "_verify_asset_dataset"},
      f"every remote asset listing goes through one function: {sorted(listing_callers)}")
check(tree_callers == {"_verify_asset_dataset", "_prepare_assets"},
      f"what counts as a complete runtime is decided in one place: {sorted(tree_callers)}")

owned_sources = [HERE.parent / "tool_harness", HERE]
forbidden_hits = []
for source_root in owned_sources:
    for path in source_root.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".json", ".md"}:
            forbidden_name = "owe" + "vertonguedes"
            if forbidden_name in path.read_text(encoding="utf-8", errors="ignore"):
                forbidden_hits.append(str(path))
check(not forbidden_hits,
      "no personal Kaggle account name is fixed in tool_harness or tests")

# Nothing isaacli creates in someone's Kaggle account may be world readable.
# The CLI already defaults to private, so the danger is a stray --public or a
# metadata file that says otherwise, and both are cheap to forbid outright.
public_flag_hits = []
private_flag_hits = []
public_marks = ('"--pub' + 'lic"', '"' + '-u"', "'--pub" + "lic'")
private_marks = ('"isPri' + 'vate": False', '"is_pri' + 'vate": False')
for source_root in [HERE.parent / "tool_harness", HERE.parent / "contrib"]:
    for path in source_root.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".tmpl", ".json"}:
            continue
        body = path.read_text(encoding="utf-8", errors="ignore")
        if any(mark in body for mark in public_marks):
            public_flag_hits.append(str(path))
        if any(mark in body for mark in private_marks):
            private_flag_hits.append(str(path))
check(not public_flag_hits,
      "no Kaggle path anywhere asks for public visibility")
check(not private_flag_hits,
      "no Kaggle dataset or kernel is ever declared non-private")

# Registering an account writes a real Kaggle credential to disk. It must not
# land in the public config, and the file the CLI reads has to be unreadable by
# anyone else on the machine. Checked by effect, on the bytes and the mode.
credential_config = root / "credentials" / "config.json"
config.save({"language": "en"}, credential_config)
cli_kaggle.register_account(
    "tester", {"key": "SECRET-UNDER-TEST"}, credential_config)
account_env = cli_kaggle._account_environment("tester", credential_config)
account_files = sorted(Path(account_env["KAGGLE_CONFIG_DIR"]).iterdir())
carrying_secret = [
    path for path in account_files
    if "SECRET-UNDER-TEST" in path.read_text(encoding="utf-8", errors="ignore")
]
check(bool(carrying_secret)
      and all((path.stat().st_mode & 0o777) == 0o600 for path in carrying_secret),
      "the credential the Kaggle CLI reads is written unreadable by other users")
check("SECRET-UNDER-TEST" not in credential_config.read_text(encoding="utf-8"),
      "a Kaggle credential never reaches the config file that carries no secrets")

# This check used to require KAGGLE_API_TOKEN to be set, on the belief that
# pointing it at an empty file neutralised the cached token. Reading the CLI
# 2.2.4 source and then running it showed the opposite: an empty token file
# reads as no token at all, so the lookup falls through to
# `~/.kaggle/access_token`, which `expanduser` resolves from HOME and which
# KAGGLE_CONFIG_DIR never touches. Measured here: an account folder holding a
# deliberately invalid credential still answered with the ambient account's real
# quota. HOME is the variable that moves those files, so HOME is what this pins.
check(account_env.get("HOME")
      and account_env.get("KAGGLE_CONFIG_DIR", "").startswith(account_env["HOME"])
      and "KAGGLE_API_TOKEN" not in account_env
      and "KAGGLE_USERNAME" not in account_env
      and "KAGGLE_KEY" not in account_env,
      "account selection moves HOME, which is what the CLI reads its token through")

# `/model` always shows Kaggle, even before a Kaggle profile exists. Selecting
# it must call cli_kaggle.run_kaggle itself, the same function object imported
# by the top-level `isaacli kaggle` command, rather than a copied flow.
selector_config = root / "selector" / "config.json"
config.save({"language": "en", "profiles": {}, "default_profile": None}, selector_config)
original_select = setup_ollama._select
original_run_kaggle = cli_kaggle.run_kaggle
kaggle_setup_calls = []
try:
    # The Kaggle entry is answered by name, not by the position it happened to
    # have. A fixed number here kept passing while the screen grew an entry
    # above Kaggle, and what it then exercised was that other entry.
    kaggle_index = next(
        index for index, entry in enumerate(
            setup_ollama.model_source_entries(
                config.load(selector_config),
                setup_ollama.Translator("en"))[0])
        if entry == "kaggle")
    setup_ollama._select = lambda _tr, _title, options, *_args, **_kwargs: (
        check(any("Kaggle" in option and "not configured" in option for option in options),
              "Kaggle appears in /model before it is configured"),
        kaggle_index,
    )[-1]
    cli_kaggle.run_kaggle = lambda **kwargs: (
        kaggle_setup_calls.append(kwargs), 130,
    )[-1]
    selector_result = setup_ollama._select_configured_api(
        lambda _prompt: "", selector_config, "en", setup_ollama.Translator("en"),
    )
    # And the other entry, by effect on the same recorder. `isaacli kaggle`
    # runs setup_ollama.run_kaggle, so patching cli_kaggle.run_kaggle catching
    # both calls is what proves there is one implementation under them. This
    # used to compare an alias in cli.py against the function it was imported
    # from, which no patch can move, so the clause could not fail and the
    # entry point it named was not the one the command runs.
    command_result = setup_ollama.run_kaggle(config_file=selector_config)
finally:
    setup_ollama._select = original_select
    cli_kaggle.run_kaggle = original_run_kaggle
check(selector_result == 130 and command_result == 130
      and len(kaggle_setup_calls) == 2
      and kaggle_setup_calls[0]["config_file"] == selector_config
      and kaggle_setup_calls[1]["config_file"] == selector_config,
      "/model and isaacli kaggle reach the same configuration implementation")

original_launcher_uninstall = cli._uninstall_launcher
original_kaggle_uninstall = cli._uninstall_managed_kaggle
original_input = builtins.input
calls = []
try:
    cli._uninstall_launcher = lambda purge=False, check_only=False: (
        calls.append(("isaac", purge, check_only)), 0,
    )[-1]
    cli._uninstall_managed_kaggle = lambda remove_credentials=False: (
        calls.append(("kaggle", remove_credentials)), 0,
    )[-1]
    builtins.input = lambda _prompt: "y"
    with redirect_stdout(io.StringIO()):
        purge_code = cli.main(["uninstall", "--purge", "--kaggle"])
finally:
    cli._uninstall_launcher = original_launcher_uninstall
    cli._uninstall_managed_kaggle = original_kaggle_uninstall
    builtins.input = original_input
check(purge_code == 0 and calls == [
    ("isaac", True, True), ("kaggle", True), ("isaac", True, False),
], "the explicit Kaggle purge validates, removes Kaggle, then purges isaacli data")

# ----------------------------------------------------------------------
# Preparing the reusable assets on its own, which is the step that costs
# nothing and until now could only be reached by starting the step that costs
# hours. What is checked is the effect: every kernel this command pushes has to
# declare no accelerator, and no GPU kernel may be pushed at all.
# ----------------------------------------------------------------------
prepare_file = root / "prepare" / "config.json"
add_account(prepare_file, "preparer", "prepare-key")
prepare_pushes = []
prepare_datasets = []
prepare_paths = []
prepared_model = cli_kaggle.prepared_models()[0]
prepared_refs = cli_kaggle._asset_refs("preparer", prepared_model)
prepared_archive = prepared_refs["binary"].split("/", 1)[1].replace("isaacli-", "")


def prepare_run(command, check=False, capture_output=False, text=False, env=None,
                **kwargs):
    parts = list(map(str, command))
    joined = " ".join(parts)
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout=REAL_QUOTA_TABLE, stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: preparer\n", stderr="")
    if "kernels list" in joined or "datasets list" in joined:
        return SimpleNamespace(returncode=0, stdout="ref,title\npreparer/x,X\n", stderr="")
    if "kernels push" in joined:
        folder = Path(parts[parts.index("-p") + 1])
        prepare_paths.append(folder)
        prepare_pushes.append(json.loads(
            (folder / "kernel-metadata.json").read_text()))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    if "kernels status" in joined:
        return SimpleNamespace(
            returncode=0, stdout="KernelWorkerStatus.COMPLETE", stderr="")
    if "kernels output" in joined:
        # The real command writes the archive the CPU kernel produced, named
        # for the architecture that kernel was told to compile for.
        folder = Path(parts[parts.index("-p") + 1])
        (folder / f"{prepared_archive}.tar.gz").write_bytes(b"runtime")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    if "datasets files" in joined:
        ref = parts[parts.index("files") + 1]
        if ref == prepared_refs["binary"]:
            return SimpleNamespace(
                returncode=0,
                stdout=f"name,size\n{prepared_archive}.tar.gz,7\n", stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout=f"name,size\n{prepared_model['file']},{prepared_model['model_bytes']}\n",
            stderr="")
    if "datasets create" in joined:
        folder = Path(parts[parts.index("-p") + 1])
        prepare_datasets.append((
            json.loads((folder / "dataset-metadata.json").read_text()),
            sorted(path.name for path in folder.iterdir()),
        ))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


# "1" selects the account, "1" the model, "y" confirms preparation, "n" declines
# publishing the weight, which is the part that downloads gigabytes locally.
prepare_answers = iter(["1", "1", "y", "n"])
prepare_output = io.StringIO()
with redirect_stdout(prepare_output):
    prepare_code = cli_kaggle.run_prepare_assets(
        input_fn=lambda _prompt: next(prepare_answers), run_fn=prepare_run,
        which_fn=lambda _name: "/fake/kaggle", config_file=prepare_file,
        home_dir=home,
    )
prepare_metadata, prepare_files = prepare_datasets[0] if prepare_datasets else ({}, [])
check(prepare_code == 0 and len(prepare_pushes) == 1
      and prepare_pushes[0]["enable_gpu"] is False
      and prepare_pushes[0]["enable_tpu"] is False
      and "machine_shape" not in prepare_pushes[0],
      "preparing assets pushes one kernel and it asks for no accelerator")
check(len(prepare_datasets) == 1 and prepare_metadata["isPrivate"] is True
      and prepare_metadata["id"] == prepared_refs["binary"]
      and f"{prepared_archive}.tar.gz" in prepare_files,
      "the compiled CUDA runtime is published as a private dataset of that account")
check(config.load(prepare_file).get("default_profile") is None
      and not (config.load(prepare_file).get("kaggle") or {}).get("kernels"),
      "preparation leaves no endpoint behind, because it never started a server")

# The plan is the thing being consented to, so it has to name the steps that
# will really run. With the runtime already published, announcing a CPU kernel
# promises work that is skipped, and the run must not push one either.
partial_file = root / "partial" / "config.json"
add_account(partial_file, "preparer", "prepare-key")
partial_pushes = []


def partial_run(command, check=False, capture_output=False, text=False, env=None,
                **kwargs):
    parts = list(map(str, command))
    joined = " ".join(parts)
    if "kernels push" in joined:
        partial_pushes.append(parts)
    if "datasets list" in joined:
        return SimpleNamespace(
            returncode=0,
            stdout=f"ref,title\n{prepared_refs['binary']},Runtime\n", stderr="")
    return prepare_run(command, check, capture_output, text, env, **kwargs)


# "1" account, "1" model, "n" declines, so nothing is built and only the plan
# that was going to be carried out is on screen.
partial_answers = iter(["1", "1", "n"])
with redirect_stdout(io.StringIO()) as partial_output:
    partial_code = cli_kaggle.run_prepare_assets(
        input_fn=lambda _prompt: next(partial_answers), run_fn=partial_run,
        which_fn=lambda _name: "/fake/kaggle", config_file=partial_file,
        home_dir=home,
    )
partial_text = partial_output.getvalue()
check(partial_code == 130 and not partial_pushes
      and prepared_refs["binary"] in partial_text
      and f"{units.gib(prepared_model['model_bytes'])} GiB" in partial_text,
      "the plan names only the assets that are actually missing: "
      f"code={partial_code}, pushes={partial_pushes}, output={partial_text!r}")

# The weight is downloaded and published inside a private CPU kernel. The local
# process writes only the small notebook and metadata, and waits for Kaggle to
# expose the exact remote file before recording success.
space_calls = []
space_pushed = [False]


def space_run(command, check=False, capture_output=False, text=False, env=None,
              **kwargs):
    parts = list(map(str, command))
    space_calls.append(parts)
    joined = " ".join(parts)
    if "kernels push" in joined:
        space_pushed[0] = True
    if "kernels status" in joined and space_pushed[0]:
        return SimpleNamespace(returncode=0, stdout="KernelWorkerStatus.COMPLETE", stderr="")
    if "kernels status" in joined:
        return SimpleNamespace(returncode=1, stdout="", stderr="404 Not Found")
    if "datasets files" in joined:
        return SimpleNamespace(
            returncode=0,
            stdout=f"name,size\n{prepared_model['file']},{prepared_model['model_bytes']}\n",
            stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with tempfile.TemporaryDirectory() as rendered_weight:
    result = cli_kaggle._prepare_assets(
        "/fake/kaggle", "preparer", prepared_model, {"binary": "x"},
        lambda _prompt: "y", space_run, {},
    )
check(result["model"] == prepared_refs["model"]
      and any("kernels" in parts and "push" in parts for parts in space_calls)
      and not any(parts and parts[0] == "curl" for parts in space_calls)
      and any("datasets files" in " ".join(parts) for parts in space_calls),
      "the weight crosses only Hugging Face and Kaggle, then its remote file is verified")
check(all(Path(path).is_relative_to(config.cache_path()) for path in prepare_paths)
      and prepare_paths
      and Path(cli_kaggle._scratch_root()) == config.cache_path(),
      "the CUDA runtime staging follows the cache location, not system temporary memory")

# Uninstalling has to reach the account, not only the disk. A kernel left in a
# Kaggle account can still be spending quota, and the credential that could
# delete it is about to be removed from this machine. It is a third party
# account, so the list goes on screen and refusing must not block the local
# cleanup.
remote_file = root / "remote" / "config.json"
add_account(remote_file, "leaver", "leave-key")
remote_commands = []


def remote_run(command, check=False, capture_output=False, text=False, env=None,
               **kwargs):
    parts = list(map(str, command))
    remote_commands.append(parts)
    joined = " ".join(parts)
    if "kernels list" in joined:
        return SimpleNamespace(
            returncode=0,
            stdout="ref,title\nleaver/isaacli-gpu-1,Gpu\nleaver/my-own-notebook,Mine\n",
            stderr="")
    if "datasets list" in joined:
        return SimpleNamespace(
            returncode=0,
            stdout="ref,title\nleaver/isaacli-llama-cuda-sm75-b10502,Runtime\n"
                   "leaver/my-own-dataset,Mine\n",
            stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


found = cli_kaggle.remote_leftovers(Path("/fake/kaggle"), remote_file, remote_run)
check(found == {"leaver": {
          "kernels": ["leaver/isaacli-gpu-1"],
          "datasets": ["leaver/isaacli-llama-cuda-sm75-b10502"]}},
      "what this program left on Kaggle is listed, and the user's own work is not")

kept_output = io.StringIO()
with redirect_stdout(kept_output):
    kept = cli._offer_remote_cleanup(
        input_fn=lambda _prompt: "n", which_fn=lambda _name: "/fake/kaggle",
        run_fn=remote_run, config_file=remote_file)
check(kept == {}
      and not any("delete" in parts for parts in remote_commands)
      and "leaver/isaacli-gpu-1" in kept_output.getvalue(),
      "refusing the remote cleanup shows the list and deletes nothing")

with redirect_stdout(io.StringIO()):
    cli._offer_remote_cleanup(
        input_fn=lambda _prompt: "y", which_fn=lambda _name: "/fake/kaggle",
        run_fn=remote_run, config_file=remote_file)
remote_deletes = [parts[1:4] for parts in remote_commands if "delete" in parts]
check(remote_deletes == [["kernels", "delete", "leaver/isaacli-gpu-1"],
                         ["datasets", "delete",
                          "leaver/isaacli-llama-cuda-sm75-b10502"]],
      "confirming deletes exactly what was listed, on Kaggle, and nothing else")

# Stopping is the only thing that stops the quota, and for a long time the
# program said it was impossible. Measured against a kernel that really was
# running: `kernels delete` succeeded, the tunnel answered HTTP 530 afterwards
# and the remaining GPU hours stopped moving. What is checked here is that it
# never happens without being asked for, that it really goes through delete,
# and that the endpoint it published is forgotten with it.
stop_file = root / "stop" / "config.json"
config.save({
    "language": "en", "default_profile": "kaggle-live",
    "profiles": {"kaggle-live": {
        "provider": "openai_compatible",
        "base_url": "https://live.trycloudflare.com/v1",
        "model": "qwen38-27b", "credential": "live-key"}},
    "kaggle": {"kernels": [{
        "slug": "stopper/live", "url": "https://live.trycloudflare.com",
        "profile": "kaggle-live", "model": "qwen38-27b", "account": "stopper"}]},
}, stop_file)
cli_kaggle.register_account("stopper", {"key": "stop-key"}, stop_file)
stop_commands = []


def stop_run(command, check=False, capture_output=False, text=False, env=None,
             **kwargs):
    parts = list(map(str, command))
    stop_commands.append(parts)
    joined = " ".join(parts)
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout=REAL_QUOTA_TABLE, stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: stopper\n", stderr="")
    if "kernels list" in joined:
        return SimpleNamespace(
            returncode=0, stdout="ref,title\nstopper/live,Live\n", stderr="")
    if "datasets list" in joined:
        return SimpleNamespace(
            returncode=0, stdout="ref,title\nstopper/thing,Thing\n", stderr="")
    if "kernels status" in joined:
        return SimpleNamespace(
            returncode=0, stdout="KernelWorkerStatus.RUNNING", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


declined_answers = iter(["1", "1", "n"])
with redirect_stdout(io.StringIO()):
    declined_stop = cli_kaggle.run_stop_kernels(
        input_fn=lambda _prompt: next(declined_answers), run_fn=stop_run,
        which_fn=lambda _name: "/fake/kaggle", config_file=stop_file, home_dir=home)
check(declined_stop == 130
      and not any("kernels delete" in " ".join(parts) for parts in stop_commands)
      and (config.load(stop_file)["kaggle"]["kernels"] or [{}])[0]["slug"]
      == "stopper/live",
      "declining to stop deletes nothing and keeps the recorded session")

stop_answers = iter(["1", "1", "y"])
with redirect_stdout(io.StringIO()) as stop_output:
    stopped = cli_kaggle.run_stop_kernels(
        input_fn=lambda _prompt: next(stop_answers), run_fn=stop_run,
        which_fn=lambda _name: "/fake/kaggle", config_file=stop_file, home_dir=home)
deletes = [parts for parts in stop_commands if "delete" in parts]
stop_state = config.load(stop_file)
check(stopped == 0 and len(deletes) == 1
      and deletes[0][1:] == ["kernels", "delete", "stopper/live", "--yes"],
      "stopping a session goes through the only command Kaggle has for it")
check(not (stop_state.get("kaggle") or {}).get("kernels")
      and "kaggle-live" not in stop_state["profiles"],
      "the endpoint a stopped kernel published is forgotten with the kernel")

# ----------------------------------------------------------------------
# The brake has to work in the environment the program actually operates in.
#
# On 2026-08-23 a run spent 4.00 h of GPU against 2 h authorised, and what let
# it was `isaacli kaggle --stop` answering with the Kaggle CLI's own sign-in
# help while the same command in the real home answered normally. The two
# checks below are the two halves of that: the brake must not be gated on a
# call that a signed-out account cannot answer, and when nothing can answer at
# all it must say so in words and hand over the page that still can.
# ----------------------------------------------------------------------
AUTH_HELP = (
    "Authentication required to call the Kaggle API.\n\n"
    "First, you will need a Kaggle account.\n    kaggle auth login\n")
unverified_file = root / "unverified-stop" / "config.json"
config.save({
    "language": "en", "profiles": {},
    "kaggle": {"kernels": [{
        "slug": "stopper/burning", "url": "https://burning.trycloudflare.com",
        "profile": "kaggle-burning", "model": "qwen38-27b",
        "account": "stopper"}]},
}, unverified_file)
cli_kaggle.register_account("stopper", {"key": "stop-key"}, unverified_file)
unverified_commands = []


def unverified_run(command, check=False, capture_output=False, text=False,
                   env=None, **kwargs):
    """Everything answers except quota, which is what verification asks for."""
    parts = list(map(str, command))
    unverified_commands.append(parts)
    joined = " ".join(parts)
    if " quota" in joined:
        return SimpleNamespace(returncode=1, stdout=AUTH_HELP, stderr="")
    if "kernels list" in joined:
        return SimpleNamespace(
            returncode=0, stdout="ref,title\nstopper/burning,Burning\n", stderr="")
    if "datasets list" in joined:
        return SimpleNamespace(
            returncode=0, stdout="ref,title\nstopper/thing,Thing\n", stderr="")
    if "kernels status" in joined:
        return SimpleNamespace(
            returncode=0, stdout="KernelWorkerStatus.RUNNING", stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: stopper\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


unverified_answers = iter(["1", "1", "y"])
with redirect_stdout(io.StringIO()):
    unverified_stop = cli_kaggle.run_stop_kernels(
        input_fn=lambda _prompt: next(unverified_answers), run_fn=unverified_run,
        which_fn=lambda _name: "/fake/kaggle", config_file=unverified_file,
        home_dir=home)
unverified_deletes = [parts for parts in unverified_commands if "delete" in parts]
check(unverified_stop == 0 and len(unverified_deletes) == 1
      and unverified_deletes[0][1:] == [
          "kernels", "delete", "stopper/burning", "--yes"],
      "an account whose quota call is refused can still stop its kernel")

# And the harder half: nothing answers at all because the saved browser
# credential was refused. The screen must not be the CLI's help text, and it
# must name the page that still works.
signed_out_file = root / "signed-out-stop" / "config.json"
config.save({
    "language": "en", "profiles": {},
    "kaggle": {"kernels": [{
        "slug": "stopper/orphan", "url": "https://orphan.trycloudflare.com",
        "profile": "kaggle-orphan", "model": "qwen38-27b",
        "account": "stopper"}]},
}, signed_out_file)
cli_kaggle.register_account("stopper", {"key": "stop-key"}, signed_out_file)


def signed_out_run(command, check=False, capture_output=False, text=False,
                   env=None, **kwargs):
    return SimpleNamespace(returncode=1, stdout=AUTH_HELP, stderr="")


signed_out_answers = iter(["1", "1", "y"])
with redirect_stdout(io.StringIO()) as signed_out_output:
    signed_out_stop = cli_kaggle.run_stop_kernels(
        input_fn=lambda _prompt: next(signed_out_answers), run_fn=signed_out_run,
        which_fn=lambda _name: "/fake/kaggle", config_file=signed_out_file,
        home_dir=home)
signed_out_screen = signed_out_output.getvalue()
check(signed_out_stop == 1
      and "Kaggle rejected this account's sign-in" in signed_out_screen
      and "Authentication required to call the Kaggle API" not in signed_out_screen,
      "a refused sign-in is named as itself, not pasted as the CLI's help wall")
check("https://www.kaggle.com/code/stopper/orphan" in signed_out_screen,
      "a brake that cannot act hands over the page that still stops the quota")

# The isolation environment must survive being built from inside a HOME that
# has already been redirected once. Measured on 2026-08-23 by running the stop
# flow with HOME pointing at an account folder: the PYTHONUSERBASE pin was
# derived from that HOME, landed inside the account folder, and the Kaggle CLI
# installed with `pip --user` answered `ModuleNotFoundError: No module named
# 'kaggle'` instead of running. The password database does not follow HOME.
moved_home = str(cli_kaggle._account_dir("stopper", stop_file))
original_home = os.environ.get("HOME")
original_userbase = os.environ.pop("PYTHONUSERBASE", None)
try:
    os.environ["HOME"] = moved_home
    moved_env = cli_kaggle._isolated_environment(moved_home)
finally:
    if original_home is None:
        os.environ.pop("HOME", None)
    else:
        os.environ["HOME"] = original_home
    if original_userbase is not None:
        os.environ["PYTHONUSERBASE"] = original_userbase
check(moved_env["HOME"] == moved_home
      and not moved_env["PYTHONUSERBASE"].startswith(moved_home)
      and moved_env["PYTHONUSERBASE"]
      == str(cli_kaggle._real_home() / ".local"),
      "the CLI can still import itself when isaacli's own HOME has moved")

# The command has to reach preparation through the same wrapper the launch uses,
# because that wrapper is what lends it the live model screen. Routing it
# straight at cli_kaggle would give this command a different, smaller list.
routed = []
original_prepare = setup_ollama.run_prepare_assets
original_launch = setup_ollama.run_kaggle
try:
    setup_ollama.run_prepare_assets = lambda **kwargs: routed.append("prepare") or 0
    setup_ollama.run_kaggle = lambda **kwargs: routed.append(
        ("launch", kwargs.get("validation_cpu"))) or 0
    with redirect_stdout(io.StringIO()):
        prepare_route = cli.main(["kaggle", "--prepare-assets"])
        launch_route = cli.main(["kaggle"])
        bogus_route = cli.main(["kaggle", "--prepare"])
finally:
    setup_ollama.run_prepare_assets = original_prepare
    setup_ollama.run_kaggle = original_launch
check(prepare_route == 0 and launch_route == 0 and bogus_route == 2
      and routed == ["prepare", ("launch", False)],
      "isaacli kaggle --prepare-assets prepares and never falls through to a launch")

# ----------------------------------------------------------------------
# Adding an account the way the Kaggle CLI already supports.
#
# Typing a username and pasting a token is doing by hand what `auth login`
# does through the browser, and the username is something the CLI can be
# asked for. Both of these drive the real functions; the browser round trip
# itself is the one part a test cannot perform.
# ----------------------------------------------------------------------
login_file = root / "login" / "config.json"
config.save({"language": "en", "profiles": {}, "default_profile": None}, login_file)
login_commands = []


def refuse_input(_prompt=""):
    raise AssertionError("the account flow asked the user to type something")


def login_run(command, check=False, capture_output=False, text=False, env=None,
              **kwargs):
    command = list(map(str, command))
    login_commands.append((command, dict(env or {})))
    if command[1:3] == ["config", "view"]:
        directory = Path(env["KAGGLE_CONFIG_DIR"])
        # The real CLI answers with whoever finished the browser flow. Standing
        # in for that means writing the session into the folder it was told to
        # use, which is also what proves the folder is the one being used.
        (directory / "kaggle-session").write_text("session", encoding="utf-8")
        return SimpleNamespace(
            returncode=0, stdout="- username: browser-user\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    logged_in = cli_kaggle.login_account(
        Path("/fake/kaggle"), login_file, login_run)
login_data = config.load(login_file)
login_command, login_env = login_commands[0]
session_dir = cli_kaggle._account_dir("browser-user", login_file)
secrets_file = login_file.with_name("secrets.json")

check(logged_in == "browser-user"
      and login_data["kaggle"]["accounts"]["browser-user"] == {"browser_login": True}
      and login_data["kaggle"]["selected_account"] == "browser-user",
      "the browser sign-in registers the account the CLI says answered")
check(login_command[1:] == ["auth", "login", "--force"],
      "the sign-in forces a fresh login instead of accepting the cached one")
check(login_env["KAGGLE_CONFIG_DIR"].startswith(
          str(cli_kaggle._accounts_root(login_file)))
      and "KAGGLE_USERNAME" not in login_env and "KAGGLE_KEY" not in login_env,
      "the sign-in runs in a folder of its own with the ambient account cleared")
check((session_dir / ".kaggle" / "kaggle-session").exists(),
      "the session the CLI wrote is kept, under the folder for that account")
check(not secrets_file.exists()
      or "kaggle:browser-user" not in json.loads(secrets_file.read_text()),
      "a browser session is not copied into secrets.json in a shape we invented")

browser_env = cli_kaggle._account_environment("browser-user", login_file)
check(browser_env["HOME"] == str(session_dir)
      and browser_env["KAGGLE_CONFIG_DIR"] == str(session_dir / ".kaggle")
      and "KAGGLE_API_TOKEN" not in browser_env,
      "using a browser account points the CLI at its own session and adds nothing")

key_json = root / "downloaded-kaggle.json"
key_json.write_text(json.dumps({"username": "key-user", "key": "downloaded-key"}),
                    encoding="utf-8")
cli_kaggle.register_api_key_file(str(key_json), login_file)
key_data = config.load(login_file)
check("key-user" in key_data["kaggle"]["accounts"]
      and "downloaded-key" not in login_file.read_text()
      and json.loads(json.loads(
          secrets_file.read_text())["kaggle:key-user"])["key"] == "downloaded-key",
      "an API key file registers its own username and keeps the key out of the config")
check(cli_kaggle._account_environment("key-user", login_file)["KAGGLE_CONFIG_DIR"]
      != browser_env["KAGGLE_CONFIG_DIR"],
      "two registered accounts never share one credential folder")

pasted = json.dumps({"username": "pasted-user", "key": "pasted-key"})
cli_kaggle.register_api_key_file(pasted, login_file)
check("pasted-user" in config.load(login_file)["kaggle"]["accounts"],
      "the contents of kaggle.json can be pasted instead of a path")

rejected = False
try:
    cli_kaggle.register_api_key_file("{\"username\": \"no-key\"}", login_file)
except RuntimeError:
    rejected = True
check(rejected and "no-key" not in config.load(login_file)["kaggle"]["accounts"],
      "a file without a key is refused instead of registering half an account")

# What kaggle.com/settings hands out is an access token, and the legacy field
# of kaggle.json cannot carry it: measured against a real credential, that file
# answered "Authentication required to call the Kaggle API" while the identical
# value in access_token authenticated. Read from the CLI 2.2.4 source,
# `authenticate` tries the access token first and ignores one that fails
# introspection, falling through to the legacy key, so the same value is offered
# to both mechanisms and the CLI decides which one it is.
key_kaggle_dir = cli_kaggle._account_dir("key-user2", login_file) / ".kaggle"
cli_kaggle.register_api_key_file(
    json.dumps({"username": "key-user2", "key": "downloaded-key"}), login_file)
cli_kaggle._account_environment("key-user2", login_file)
check((key_kaggle_dir / "access_token").read_text(encoding="utf-8").strip()
      == "downloaded-key"
      and json.loads((key_kaggle_dir / "kaggle.json").read_text())
      == {"username": "key-user2", "key": "downloaded-key"}
      and (key_kaggle_dir / "access_token").stat().st_mode & 0o077 == 0,
      "a credential from kaggle.json is offered to both mechanisms, and stays private")

# A bare token carries no username, and it does not have to: the CLI introspects
# it against Kaggle and answers with the account, which is the same rule the
# browser sign-in follows. Typing a name would be inventing the one fact that
# decides whose quota gets spent.
token_commands = []


def token_run(command, check=False, capture_output=False, text=False, env=None,
              **kwargs):
    parts = list(map(str, command))
    token_commands.append((parts, dict(env or {})))
    if parts[1:3] == ["config", "view"]:
        token = (Path(env["KAGGLE_CONFIG_DIR"]) / "access_token").read_text().strip()
        if token != "KGAT_real":
            return SimpleNamespace(returncode=1, stdout="", stderr="not authenticated")
        return SimpleNamespace(
            returncode=0,
            stdout="- username: token-user\n- auth_method: ACCESS_TOKEN\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


registered_token = cli_kaggle.register_api_key_file(
    "KGAT_real", login_file, Path("/fake/kaggle"), token_run)
token_accounts = config.load(login_file)["kaggle"]["accounts"]
check(registered_token == "token-user" and "token-user" in token_accounts
      and json.loads(json.loads(secrets_file.read_text())[
          "kaggle:token-user"])["token"] == "KGAT_real"
      and "KGAT_real" not in login_file.read_text(),
      "a pasted access token registers under the account Kaggle says it belongs to")

token_refused = False
try:
    cli_kaggle.register_api_key_file(
        "KGAT_wrong", login_file, Path("/fake/kaggle"), token_run)
except RuntimeError:
    token_refused = True
pending_left = [path for path in cli_kaggle._accounts_root(login_file).iterdir()
                if path.name.startswith("pending-")]
check(token_refused and not pending_left
      and len(config.load(login_file)["kaggle"]["accounts"]) == len(token_accounts),
      "a token Kaggle does not recognise registers nothing and leaves no folder behind")

# The credential `kaggle auth login` leaves behind is a credentials.json, and on
# the machine that made this necessary it was the only credential that still
# authenticated. It has a username and no key, so it used to fall through to the
# bare-token branch, where its own indentation disqualified it as whitespace.
credentials_commands = []
expired_credentials = json.dumps({
    "refresh_token": "refresh-alive",
    "access_token": "KGAT_expired",
    "access_token_expiration": "2026-08-29T04:54:07Z",
    "username": "creds-user",
    "scopes": ["resources.admin:*"],
}, indent=2)


def credentials_run(command, check=False, capture_output=False, text=False,
                    env=None, **kwargs):
    parts = list(map(str, command))
    credentials_commands.append((parts, dict(env or {})))
    if parts[1:3] == ["config", "view"]:
        stored = Path(env["KAGGLE_CONFIG_DIR"]) / "credentials.json"
        if not stored.is_file():
            return SimpleNamespace(returncode=1, stdout="", stderr="no credential")
        payload = json.loads(stored.read_text(encoding="utf-8"))
        # The real CLI authenticates on the refresh token and mints a new access
        # token from it. A copy that carried only the expired access token would
        # be refused here, which is what makes the naive fix fail this check.
        if payload.get("refresh_token") != "refresh-alive":
            return SimpleNamespace(
                returncode=1, stdout="", stderr="Authentication required")
        return SimpleNamespace(
            returncode=0, stdout="- username: creds-user\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


credentials_path = root / "credentials.json"
credentials_path.write_text(expired_credentials, encoding="utf-8")
try:
    with redirect_stdout(io.StringIO()):
        registered_credentials = cli_kaggle.register_api_key_file(
            str(credentials_path), login_file, Path("/fake/kaggle"),
            credentials_run)
except Exception as error:
    # A refusal here is the defect this check exists for, and it has to arrive
    # at `check` as a value. Letting it propagate would end the file and take
    # every check below it along, which hides the result instead of showing it.
    registered_credentials = f"refused: {error!r}"
credentials_dir = cli_kaggle._account_dir("creds-user", login_file)
stored_credentials = credentials_dir / ".kaggle" / "credentials.json"
credentials_accounts = config.load(login_file)["kaggle"]["accounts"]
check(registered_credentials == "creds-user"
      and "creds-user" in credentials_accounts
      and stored_credentials.is_file()
      and json.loads(stored_credentials.read_text(encoding="utf-8"))
      == json.loads(expired_credentials),
      "a credentials.json registers under the account Kaggle names, copied whole")

# This is the check that fails the short fix. Pulling `access_token` out of the
# file looks like the obvious move and would have registered an account on a
# credential that expired eight days before it was offered.
credentials_secrets = json.loads(secrets_file.read_text(encoding="utf-8"))
check(credentials_accounts.get("creds-user") == {"browser_login": True}
      and "kaggle:creds-user" not in credentials_secrets
      and "KGAT_expired" not in login_file.read_text(encoding="utf-8")
      and "KGAT_expired" not in secrets_file.read_text(encoding="utf-8")
      and not (credentials_dir / ".kaggle" / "access_token").exists(),
      "the expired access token inside the file is never promoted to the credential")

check(credentials_dir.is_dir() and stored_credentials.is_file()
      and credentials_dir.stat().st_mode & 0o077 == 0
      and stored_credentials.stat().st_mode & 0o077 == 0,
      "the copied credential is readable by nobody but its owner")

try:
    credentials_env = cli_kaggle._account_environment("creds-user", login_file)
except RuntimeError as error:
    credentials_env = {"HOME": f"unavailable: {error}"}
check(credentials_env.get("HOME") == str(credentials_dir)
      and credentials_env.get("KAGGLE_CONFIG_DIR")
      == str(credentials_dir / ".kaggle")
      and stored_credentials.is_file()
      and json.loads(stored_credentials.read_text(encoding="utf-8"))["refresh_token"]
      == "refresh-alive",
      "selecting that account points the CLI at the file the CLI itself owns")

credentials_refused = False
try:
    with redirect_stdout(io.StringIO()):
        cli_kaggle.register_api_key_file(
            json.dumps({"refresh_token": "dead", "username": "ghost"}, indent=2),
            login_file, Path("/fake/kaggle"), credentials_run)
except Exception as error:
    # Any exception other than the refusal is itself the defect, so it is
    # recorded and reported rather than allowed to end the file.
    credentials_refused = (isinstance(error, RuntimeError)
                           and "credentials.json" in str(error))
credentials_pending = [path
                       for path in cli_kaggle._accounts_root(login_file).iterdir()
                       if path.name.startswith("pending-")]
check(credentials_refused and not credentials_pending
      and "ghost" not in config.load(login_file)["kaggle"]["accounts"],
      "a credentials.json Kaggle refuses names itself and leaves no folder behind")

# Signing out is local unless revoking was asked for. Revoking cannot be undone
# from here, so it must never be the thing that happens by default.
revoke_commands = []


def revoke_run(command, check=False, capture_output=False, text=False, env=None,
               **kwargs):
    revoke_commands.append(list(map(str, command)))
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    cli_kaggle.forget_account("key-user", login_file, Path("/fake/kaggle"), revoke_run)
after_forget = config.load(login_file)
check("key-user" not in after_forget["kaggle"]["accounts"]
      and "kaggle:key-user" not in json.loads(secrets_file.read_text())
      and not cli_kaggle._account_dir("key-user", login_file).exists(),
      "signing out removes the account, its credential and its folder")
check(not revoke_commands,
      "signing out does not revoke the token at Kaggle unless that was asked for")

with redirect_stdout(io.StringIO()):
    cli_kaggle.forget_account(
        "browser-user", login_file, Path("/fake/kaggle"), revoke_run, revoke=True)
check(any(command[1:] == ["auth", "revoke"] for command in revoke_commands)
      and not session_dir.exists()
      and "browser-user" not in config.load(login_file)["kaggle"]["accounts"],
      "an explicitly confirmed sign-out revokes the token and clears the session")

ghost_file = root / "ghost" / "config.json"
config.save({"language": "en", "profiles": {}, "default_profile": None}, ghost_file)
with redirect_stdout(io.StringIO()):
    cli_kaggle.login_account(Path("/fake/kaggle"), ghost_file, login_run)
shutil.rmtree(cli_kaggle._account_dir("browser-user", ghost_file))
ghost_error = None
try:
    cli_kaggle._account_environment("browser-user", ghost_file)
except RuntimeError as error:
    ghost_error = str(error)
check(ghost_error and "browser-user" in ghost_error,
      "a browser account whose session is gone says so instead of using another one")

# The username is never typed. If any of this asked for input, the flow would
# have raised, because the input function used above refuses to answer.
with redirect_stdout(io.StringIO()):
    silent = cli_kaggle.login_account(
        Path("/fake/kaggle"), root / "silent" / "config.json", login_run)
check(silent == "browser-user", "signing in never asks the user for a username")
del refuse_input

# A notebook that never opened a session answers 404 on GetKernelSessionStatus.
# Treating that as fatal aborted the whole flow against a real account that had
# such notebooks, before it could list anything at all.
def dormant_run(command, check=False, capture_output=False, text=False, env=None,
                **kwargs):
    parts = list(map(str, command))
    if parts[1:3] == ["kernels", "list"]:
        return SimpleNamespace(
            returncode=0,
            stdout="ref,title\nuser/dormant,Dormant\nuser/running,Running\n",
            stderr="")
    if parts[1:3] == ["kernels", "status"]:
        if parts[3] == "user/dormant":
            return SimpleNamespace(
                returncode=1, stdout="",
                stderr="404 Client Error: Not Found for url: "
                       "https://api.kaggle.com/v1/kernels.KernelsApiService/"
                       "GetKernelSessionStatus")
        return SimpleNamespace(
            returncode=0, stdout="KernelWorkerStatus.RUNNING", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    dormant_live = cli_kaggle.live_kernels(Path("/fake/kaggle"), dormant_run)
check([ref for ref, _state in dormant_live] == ["user/running"],
      "a notebook with no session counts as not running, not as a failure")


# The states Kaggle actually reports, from its own enum. A cancelled kernel
# comes back as CANCEL_ACKNOWLEDGED, and while that state was not on the list a
# kernel deleted days earlier still counted as live and refused every launch
# after it. CANCEL_REQUESTED is the other half of the pair and stays live: the
# worker has not accepted the cancellation yet and may still be spending.
def cancelled_run(command, check=False, capture_output=False, text=False, env=None,
                  **kwargs):
    parts = list(map(str, command))
    if parts[1:3] == ["kernels", "list"]:
        return SimpleNamespace(
            returncode=0,
            stdout="ref,title\nuser/acked,Acked\nuser/asked,Asked\n"
                   "user/done,Done\nuser/queued,Queued\n",
            stderr="")
    if parts[1:3] == ["kernels", "status"]:
        state = {"user/acked": "CANCEL_ACKNOWLEDGED",
                 "user/asked": "CANCEL_REQUESTED",
                 "user/done": "COMPLETE",
                 "user/queued": "QUEUED"}[parts[3]]
        return SimpleNamespace(
            returncode=0,
            stdout=f'has status "KernelWorkerStatus.{state}"', stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    cancelled_live = cli_kaggle.live_kernels(Path("/fake/kaggle"), cancelled_run)
check(sorted(ref for ref, _state in cancelled_live) == ["user/asked", "user/queued"],
      "a kernel that acknowledged its cancellation stops counting as live")


# `kernels status` carries prose as well as the state, and reading the state as
# any word found anywhere in it filed a running kernel as finished because its
# message contained "error".
def wordy_run(command, check=False, capture_output=False, text=False, env=None,
              **kwargs):
    parts = list(map(str, command))
    if parts[1:3] == ["kernels", "list"]:
        return SimpleNamespace(returncode=0, stdout="ref,title\nuser/wordy,Wordy\n",
                               stderr="")
    return SimpleNamespace(
        returncode=0,
        stdout='user/wordy has status "KernelWorkerStatus.RUNNING" after an '
               "error in the previous complete run", stderr="")


with redirect_stdout(io.StringIO()):
    wordy_live = cli_kaggle.live_kernels(Path("/fake/kaggle"), wordy_run)
check([ref for ref, _state in wordy_live] == ["user/wordy"],
      "the state is read as the name Kaggle prints, not as a word in the message")


def refused_run(command, check=False, capture_output=False, text=False, env=None,
                **kwargs):
    parts = list(map(str, command))
    if parts[1:3] == ["kernels", "list"]:
        return SimpleNamespace(returncode=0, stdout="ref,title\nuser/one,One\n", stderr="")
    return SimpleNamespace(returncode=1, stdout="", stderr="403 Forbidden")


# A kernel we cannot ask about might be spending quota right now, so anything
# that is not the session-less answer still stops the flow.
still_raises = ""
try:
    with redirect_stdout(io.StringIO()):
        cli_kaggle.live_kernels(Path("/fake/kaggle"), refused_run)
except RuntimeError as error:
    still_raises = str(error)
check(bool(still_raises),
      "a status failure that is not a missing session still stops the flow")

# ----------------------------------------------------------------------
# The three ways this flow can end before a kernel is pushed, and what each
# of them puts on screen. A launch of his ended right here and the screen
# said nothing usable, because the step that failed threw away the CLI's own
# answer and named the credential instead. Every one of these is driven with
# the failure planted, and read for the reason the CLI gave, not for a
# refusal string: a message that always blames the token passes a test that
# only looks for the word.
# ----------------------------------------------------------------------
def unauthorised_run(command, check=False, capture_output=False, text=False,
                     env=None, **kwargs):
    return SimpleNamespace(
        returncode=1, stdout="",
        stderr="401 Client Error: Unauthorized for url: https://api.kaggle.com")


config_view_error = ""
try:
    cli_kaggle._authenticated_username(Path("/fake/kaggle"), unauthorised_run)
except RuntimeError as error:
    config_view_error = str(error)
check("401" in config_view_error and "Unauthorized" in config_view_error
      and "config view" in config_view_error,
      "a refused config view carries the CLI's own reason, not a guess at it")


def nameless_run(command, check=False, capture_output=False, text=False,
                 env=None, **kwargs):
    return SimpleNamespace(returncode=0, stdout="key: value\n", stderr="")


nameless_error = ""
try:
    cli_kaggle._authenticated_username(Path("/fake/kaggle"), nameless_run)
except RuntimeError as error:
    nameless_error = str(error)
check(nameless_error and "401" not in nameless_error,
      "a config view that answers without a username stays its own message")


def unlistable_run(command, check=False, capture_output=False, text=False,
                   env=None, **kwargs):
    return SimpleNamespace(returncode=1, stdout="", stderr="500 Server Error")


listing_error = ""
try:
    with redirect_stdout(io.StringIO()):
        cli_kaggle.live_kernels(Path("/fake/kaggle"), unlistable_run)
except RuntimeError as error:
    listing_error = str(error)
check("kernels list" in listing_error and "500 Server Error" in listing_error,
      "a listing failure names the command that failed and what it answered")

check("user/one" in still_raises and "403 Forbidden" in still_raises,
      "a status failure names the kernel it could not ask about")

# ----------------------------------------------------------------------
# The session lifecycle: what isaacli starts on Kaggle, isaacli ends.
#
# A kernel spends quota by wall clock until it is deleted, so leaving the
# stop to the user put the only brake on the spending outside the program.
# These drive the two entry points the CLI calls when it opens and when it
# closes, and they are judged by what reached the Kaggle CLI and what is left
# in the config, never by the message on screen.
# ----------------------------------------------------------------------
def refuse_typing(_prompt=""):
    raise AssertionError("a live session asked the user to type something")


def session_config(path, slug="owner/isaacli-gpu-1", extra_kernels=()):
    config.save({
        "language": "en",
        "default_profile": "kaggle-one",
        "profiles": {"kaggle-one": {
            "provider": "openai_compatible",
            "base_url": "https://one.trycloudflare.com/v1",
            "model": "qwen38-27b", "credential": "kaggle-one-api-key"}},
        "kaggle": {"kernels": [
            {"slug": slug, "url": "https://one.trycloudflare.com",
             "profile": "kaggle-one", "model": "qwen38-27b", "account": "owner"},
            *extra_kernels,
        ]},
    }, path)
    # `save_kaggle_profile` always stores the key it minted, and the liveness
    # probe now proves that key rather than only that the tunnel is up, so a
    # fixture without it would be describing a profile this program never writes.
    config.save_secret("kaggle-one-api-key", "session-key",
                       path.with_name("secrets.json"))
    cli_kaggle.register_account("owner", {"key": "owner-key"}, path)
    # register_account marks the account selected, which rewrites the file. The
    # kernels and the profile above have to survive that.
    return path


def answering_endpoint(_request, timeout=None):
    class Answer:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    return Answer()


def dead_endpoint(_request, timeout=None):
    raise OSError("no route to host")


live_file = session_config(root / "session-live" / "config.json")
with redirect_stdout(io.StringIO()):
    live_state = cli_kaggle.ensure_profile_session(
        "kaggle-one", input_fn=refuse_typing, config_file=live_file,
        urlopen_fn=answering_endpoint,
        run_kaggle_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("a live kernel was relaunched")))
check(live_state == "live"
      and (config.load(live_file)["kaggle"]["kernels"] or [{}])[0]["slug"]
      == "owner/isaacli-gpu-1",
      "an endpoint that still answers is reused without pushing a kernel")

declined_file = session_config(root / "session-declined" / "config.json")
with redirect_stdout(io.StringIO()):
    declined_state = cli_kaggle.ensure_profile_session(
        "kaggle-one", input_fn=lambda _prompt: "n", config_file=declined_file,
        urlopen_fn=dead_endpoint,
        run_kaggle_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("quota was spent without consent")))
declined_state_data = config.load(declined_file)
check(declined_state == "declined"
      and not (declined_state_data.get("kaggle") or {}).get("kernels")
      and "kaggle-one" not in declined_state_data["profiles"],
      "opening the program never pushes a kernel on its own, and forgets the dead one")

# Measured on 2026-09-07: every request through a Cloudflare quick tunnel took
# around 39,5 seconds to first byte while the kernel's own server answered the
# same call in 874 ms. The ten second probe called that live kernel dead and
# deleted the profile pointing at it, so the running kernel became unreachable
# while still spending quota.
def slow_endpoint(_request, timeout=None):
    raise urllib.error.URLError(socket.timeout("timed out"))


silent_file = session_config(root / "session-silent" / "config.json")
# Recorded rather than refused: a check that raises when the wrong thing happens
# kills this file and takes every check below it with it, which has already cost
# four separate runs here.
silent_prompts = []
silent_launches = []


def record_typing(prompt):
    silent_prompts.append(prompt)
    return "n"


with redirect_stdout(io.StringIO()) as silent_screen:
    silent_state = cli_kaggle.ensure_profile_session(
        "kaggle-one", input_fn=record_typing, config_file=silent_file,
        urlopen_fn=slow_endpoint,
        run_kaggle_fn=lambda **kwargs: silent_launches.append(kwargs))
silent_data = config.load(silent_file)
check(not silent_prompts and not silent_launches,
      "a silent endpoint asks for nothing and spends nothing")
check(silent_state is None
      and (silent_data.get("kaggle") or {}).get("kernels")
      and "kaggle-one" in silent_data["profiles"],
      "an endpoint that ran out of time keeps its record, because that is not an answer")
check("kaggle-one" not in silent_screen.getvalue()
      or "isaacli-gpu-1" in silent_screen.getvalue(),
      "the screen names the kernel it kept rather than announcing it as gone")
check(cli_kaggle._endpoint_answers(
          {"base_url": "http://x/v1", "credential": "c"},
          urlopen_fn=slow_endpoint,
          secret_path=None) is not cli_kaggle.UNREACHABLE,
      "a probe with no stored key is still a plain no, not an unknown")

# The timeout was closed and the door beside it was left open. A Cloudflare
# quick tunnel that cannot reach or cannot wait for the origin answers from the
# edge, with 502 or 504, and that arrives as an HTTPError rather than as a
# timeout. Read as a refusal it destroys the same live session all over again.
def edge_error(code):
    def answer(_request, timeout=None):
        raise urllib.error.HTTPError(
            "http://x/v1/models", code, "edge", {}, None)
    return answer


# A real stored key, because without one the probe answers no before it ever
# reaches HTTP, and every assertion below would pass without proving anything.
edge_file = session_config(root / "session-edge" / "config.json")
edge_profile = config.load(edge_file)["profiles"]["kaggle-one"]
edge_secrets = edge_file.with_name("secrets.json")
gateway_verdicts = {
    code: cli_kaggle._endpoint_answers(
        edge_profile, edge_secrets, urlopen_fn=edge_error(code))
    for code in (401, 403, 404, 500, 502, 503, 504)
}
check(all(gateway_verdicts[code] is not cli_kaggle.UNREACHABLE
          for code in (401, 403, 404)),
      "a refusal from the server itself is still an answer about the key")
check(all(gateway_verdicts[code] is cli_kaggle.UNREACHABLE
          for code in (500, 502, 503, 504)),
      "an error from the edge is an absence of knowledge, not a refusal")
check(all(not gateway_verdicts[code] for code in gateway_verdicts),
      "every one of them still reads as false to a caller that only asks to use it")

relaunch_file = session_config(root / "session-relaunch" / "config.json")
relaunched = []
with redirect_stdout(io.StringIO()):
    relaunch_state = cli_kaggle.ensure_profile_session(
        "kaggle-one", input_fn=lambda _prompt: "y", config_file=relaunch_file,
        urlopen_fn=dead_endpoint,
        run_kaggle_fn=lambda **kwargs: relaunched.append(kwargs) or 0)
check(relaunch_state == "relaunched" and len(relaunched) == 1
      and relaunched[0]["config_file"] == relaunch_file,
      "a dead kernel is replaced only after the user says so")

end_file = session_config(
    root / "session-end" / "config.json",
    extra_kernels=[{"slug": "owner/isaacli-gpu-2",
                    "url": "https://two.trycloudflare.com",
                    "profile": "kaggle-two", "model": "qwen38-27b",
                    "account": "owner"}])
end_commands = []


def end_run(command, check=False, capture_output=False, text=False, env=None,
            **kwargs):
    end_commands.append(list(map(str, command)))
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    ended = cli_kaggle.stop_profile_session(
        "kaggle-one", config_file=end_file, run_fn=end_run,
        which_fn=lambda _name: "/fake/kaggle", home_dir=home)
end_state = config.load(end_file)
end_slugs = [item["slug"] for item in (end_state.get("kaggle") or {}).get("kernels", [])]
check(ended == "owner/isaacli-gpu-1"
      and [parts[1:] for parts in end_commands]
      == [["kernels", "delete", "owner/isaacli-gpu-1", "--yes"]]
      and end_slugs == ["owner/isaacli-gpu-2"]
      and "kaggle-one" not in end_state["profiles"],
      "closing the program ends its own kernel and leaves the other one alone")

def kernel_record(config_file, slug):
    """One kernel record by slug, or None. Never `next()` without a default.

    A lookup that raises StopIteration kills the whole file and takes every
    check below it along, which turns one red assertion into a suite that
    quietly got shorter. This is the fourth time that has been the bug.
    """
    for item in (config.load(config_file).get("kaggle") or {}).get("kernels") or []:
        if item.get("slug") == slug:
            return item
    return None


# Releasing, which is the same way out with a different meaning. Nothing may
# reach Kaggle, the record has to survive so the next invocation can adopt it,
# and no `ending` may be claimed, because a record spoken for by an ending that
# never runs is a kernel nobody can adopt and nobody stops.
release_file = session_config(root / "session-release" / "config.json")
release_out = io.StringIO()
with redirect_stdout(release_out):
    released = cli_kaggle.release_profile_session(
        "kaggle-one", config_file=release_file)
release_state = config.load(release_file)
release_record = kernel_record(release_file, "owner/isaacli-gpu-1")
check(release_record is not None,
      "the record survives, because forgetting it is how the next invocation "
      "loses a kernel that is still serving and pays to push another")
release_record = release_record or {}
check(released == "owner/isaacli-gpu-1"
      and release_record.get("holders") == []
      and "ending" not in release_record,
      f"stepping out empties the holder list and claims no ending, so the "
      f"record stays adoptable ({release_record.get('holders')}, "
      f"ending={release_record.get('ending')})")
check("kaggle-one" in release_state["profiles"],
      "and the profile with the tunnel URL survives, because that URL is how "
      "the next invocation finds the kernel without pushing one")
# It used to name the silence the kernel was given, and that promise was
# measured false on 2026-09-08: the switch reads a log line this llama.cpp
# build never writes. What is left on the screen are the two brakes that were
# observed working, the ceiling and the command that ends it now.
check("--stop" in release_out.getvalue()
      and str(cli_kaggle.SESSION_IDLE_SECONDS // 60) in release_out.getvalue(),
      "stepping out names both brakes, with the silence read from the kernel's own constant")

# Two single-shot invocations at once. The first one out must not take the
# kernel the second is still using, and `holders` is what makes that decidable.
shared_file = session_config(root / "session-shared" / "config.json")
# Two pids that are both really alive, because a holder list is filtered by
# whether its entries still exist: this process and the one that started it.
mine, other = os.getpid(), os.getppid()
cli_kaggle.hold_profile_session("kaggle-one", shared_file, pid=mine)
cli_kaggle.hold_profile_session("kaggle-one", shared_file, pid=other)
shared_out = io.StringIO()
with redirect_stdout(shared_out):
    cli_kaggle.release_profile_session("kaggle-one", shared_file, pid=mine)
shared_record = kernel_record(shared_file, "owner/isaacli-gpu-1") or {}
check(shared_record.get("holders") == [other] and "ending" not in shared_record,
      f"the first of two invocations to finish leaves the other holding the "
      f"kernel, and claims no ending ({shared_record.get('holders')})")
with redirect_stdout(io.StringIO()):
    cli_kaggle.release_profile_session("kaggle-one", shared_file, pid=other)
shared_record = kernel_record(shared_file, "owner/isaacli-gpu-1") or {}
check(shared_record.get("holders") == [] and "ending" not in shared_record,
      "and the last one out still deletes nothing, because a request ending is "
      "not a session ending")

quiet_release = []
with redirect_stdout(io.StringIO()):
    nothing_released = cli_kaggle.release_profile_session(
        None, config_file=end_file)
check(nothing_released is None,
      "a run with no Kaggle kernel of its own has nothing to step out of")

quiet_commands = []
with redirect_stdout(io.StringIO()):
    nothing = cli_kaggle.stop_profile_session(
        None, config_file=end_file,
        run_fn=lambda command, **kwargs: quiet_commands.append(command),
        which_fn=lambda _name: "/fake/kaggle", home_dir=home)
check(nothing is None and not quiet_commands,
      "a run with no Kaggle kernel of its own never reaches Kaggle on the way out")

# The wiring itself, by effect, and the two ways out are not the same way out.
# Closing the REPL means the person is done, and the kernel goes. Finishing one
# request means nothing of the sort: it used to leave through the same line, so
# a single question deleted a kernel that had taken thirty minutes to come up
# and the next question paid those thirty minutes again.
wired_file = config.config_path()
session_config(wired_file)


def wired_exit(argv, repl_result=None):
    """What one invocation does to its Kaggle kernel on the way out.

    Returns (exit code, kernels stopped, kernels released). Both calls are
    replaced, so this cannot pass by neither of them being reached.
    """
    stops, releases = [], []
    saved = (cli._kaggle_ensure_session, cli._kaggle_stop_session,
             cli._kaggle_release_session, cli.IsaacCLI.repl)
    try:
        cli._kaggle_ensure_session = lambda name, **kwargs: "live"
        cli._kaggle_stop_session = lambda name: stops.append(name)
        cli._kaggle_release_session = lambda name: releases.append(name)
        cli.IsaacCLI.repl = lambda self: repl_result
        with redirect_stdout(io.StringIO()):
            code = cli.main(argv)
    finally:
        (cli._kaggle_ensure_session, cli._kaggle_stop_session,
         cli._kaggle_release_session, cli.IsaacCLI.repl) = saved
    return code, stops, releases


asked_code, asked_stops, asked_releases = wired_exit(["say", "something"])
check(asked_code == 1 and asked_releases == ["kaggle-one"] and asked_stops == [],
      f"a single request steps out of its kernel instead of deleting it "
      f"(stopped {asked_stops}, released {asked_releases})")

repl_code, repl_stops, repl_releases = wired_exit([], repl_result=0)
check(repl_code == 0 and repl_stops == ["kaggle-one"] and repl_releases == [],
      f"and closing the REPL still ends it, which is the brake that was never "
      f"given up (stopped {repl_stops}, released {repl_releases})")

# A delete that fails must not look like a stop that worked: the kernel is
# still spending, and the record has to stay so the next run can try again.
failed_file = session_config(root / "session-failed" / "config.json")


def failing_run(command, check=False, capture_output=False, text=False, env=None,
                **kwargs):
    return SimpleNamespace(returncode=1, stdout="", stderr="403 Forbidden")


with redirect_stdout(io.StringIO()) as failed_output:
    failed_stop = cli_kaggle.stop_profile_session(
        "kaggle-one", config_file=failed_file, run_fn=failing_run,
        which_fn=lambda _name: "/fake/kaggle", home_dir=home)
check(failed_stop is None
      and "--stop" in failed_output.getvalue()
      and (config.load(failed_file)["kaggle"]["kernels"] or [{}])[0]["slug"]
      == "owner/isaacli-gpu-1",
      "a failed stop says so, keeps the record, and names the command that retries")

# Measured against llama-server b10502 started with --api-key: /v1/models answers
# 200 with no credential at all, while /props answers 401 without the key and 200
# with it. Probing /v1/models therefore proves the tunnel is up and proves
# nothing about our key, so a profile holding the wrong key was reactivated as
# live and only failed at the first real question.
probe_file = root / "probe" / "config.json"
config.save({
    "language": "en",
    "profiles": {"kaggle-probe": {
        "provider": "openai_compatible", "provider_name": "Kaggle",
        "base_url": "https://probe.trycloudflare.com/v1",
        "model": "qwen38-27b", "credential": "probe-key",
    }},
}, probe_file)
config.save_secret("probe-key", "wrong", probe_file.with_name("secrets.json"))
probe_paths = []


def probe_urlopen(request, timeout=0):
    probe_paths.append(request.full_url)
    authorized = request.headers.get("Authorization") == "Bearer right"
    if request.full_url.endswith("/v1/models"):
        return HealthyAnswer()
    if authorized:
        return HealthyAnswer()
    raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)


probe_profile = config.load(probe_file)["profiles"]["kaggle-probe"]
with redirect_stdout(io.StringIO()):
    wrong_key_live = cli_kaggle._endpoint_answers(
        probe_profile, probe_file.with_name("secrets.json"), probe_urlopen)
check(not wrong_key_live,
      "a saved endpoint holding the wrong key is not reported as live")
check(probe_paths and not any(path.endswith("/v1/models") for path in probe_paths),
      "the liveness probe uses a route the server refuses without the key")

# Changing model while a kernel is serving used to be impossible from inside the
# program: the flow reactivated the saved profile and returned before the model
# list was ever drawn, so the only way through was to guess that
# `isaacli kaggle --stop` had to be run first.
def switch_config(path):
    config.save({
        "language": "en", "default_profile": "kaggle-live",
        "profiles": {"kaggle-live": {
            "provider": "openai_compatible", "provider_name": "Kaggle",
            "base_url": "https://switch.trycloudflare.com/v1",
            "model": "qwen38-27b", "credential": "switch-key"}},
        "kaggle": {"kernels": [{
            "slug": "user/isaacli-gpu-live",
            "url": "https://switch.trycloudflare.com",
            "profile": "kaggle-live", "model": "qwen38-27b", "account": "user"}]},
    }, path)
    config.save_secret("switch-key", "k", path.with_name("secrets.json"))
    cli_kaggle.register_account("user", {"key": "account-key"}, path)
    return path


def switch_run_factory(commands):
    def run(command, check=False, capture_output=False, text=False, env=None,
            **kwargs):
        commands.append(list(map(str, command)))
        joined = " ".join(map(str, command))
        if " quota" in joined:
            return SimpleNamespace(returncode=0, stdout=REAL_QUOTA_TABLE, stderr="")
        if "kernels list" in joined:
            return SimpleNamespace(
                returncode=0,
                stdout="ref,title\nuser/isaacli-gpu-live,Live\n", stderr="")
        if "kernels status" in joined:
            return SimpleNamespace(
                returncode=0, stdout="KernelWorkerStatus.RUNNING", stderr="")
        if "config view" in joined:
            return SimpleNamespace(returncode=0, stdout="username: user\n", stderr="")
        if "datasets list" in joined:
            return SimpleNamespace(returncode=0, stdout="ref,title\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    return run


switch_screens = []
original_switch_select = cli_kaggle.terminal_ui.select


def recording_select(title, options, **kwargs):
    # Only the switch screen is being answered here. Every other screen keeps
    # its real behaviour, otherwise this would be answering the account picker
    # too and testing something nobody wrote.
    if "serving" not in title:
        return original_switch_select(title, options, **kwargs)
    switch_screens.append((title, list(options), kwargs.get("disabled")))
    return switch_choice[0]


keep_file = switch_config(root / "switch-keep" / "config.json")
keep_commands = []
switch_choice = [0]
try:
    cli_kaggle.terminal_ui.select = recording_select
    with redirect_stdout(io.StringIO()):
        keep_code = cli_kaggle.run_kaggle(
            input_fn=lambda _prompt: "1", run_fn=switch_run_factory(keep_commands),
            which_fn=lambda _name: "/fake/kaggle", config_file=keep_file,
            home_dir=home, urlopen_fn=lambda _r, timeout=0: HealthyAnswer())
finally:
    cli_kaggle.terminal_ui.select = original_switch_select
check(keep_code == 0
      and not any("kernels delete" in " ".join(c) for c in keep_commands)
      and not any("kernels push" in " ".join(c) for c in keep_commands)
      and switch_screens
      and config.load(keep_file)["default_profile"] == "kaggle-live",
      "a live kernel offers a choice, and keeping it spends nothing")

replace_file = switch_config(root / "switch-replace" / "config.json")
replace_commands = []
switch_screens.clear()
switch_choice = [1]
pushed_models = []
original_select_model = cli_kaggle._select_model
try:
    cli_kaggle.terminal_ui.select = recording_select
    cli_kaggle._select_model = lambda _input, catalog_path=None, prepared_fn=None: (
        pushed_models.append(prepared_fn) or {
            "repo": "org/Repo-GGUF", "file": "Model-Q4_K_M.gguf",
            "alias": "model-q4-k-m", "name": "Model", "model_bytes": 10 * 1024 ** 3,
            "machine_shape": "NvidiaTeslaT4", "cuda_arch": "75", "gpu_count": 2})
    with redirect_stdout(io.StringIO()) as replace_output:
        replace_code = cli_kaggle.run_kaggle(
            # Only the push is being answered yes here. Preparing assets is a
            # different question with its own cost, and answering it by accident
            # would send a CPU kernel this check never meant to send.
            input_fn=lambda prompt: (
                "y" if "Push" in prompt
                else "1" if "Select" in prompt
                else "n"),
            run_fn=switch_run_factory(replace_commands),
            which_fn=lambda _name: "/fake/kaggle", config_file=replace_file,
            home_dir=home, urlopen_fn=lambda _r, timeout=0: HealthyAnswer(),
            popen_fn=lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("tunnel discovery not exercised here")))
finally:
    cli_kaggle.terminal_ui.select = original_switch_select
    cli_kaggle._select_model = original_select_model
check(any("kernels delete" in " ".join(c) for c in replace_commands)
      and any("kernels push" in " ".join(c) for c in replace_commands)
      and pushed_models,
      "choosing another model ends the live kernel and offers the model list")

# Ending it would take the session away from a window that is still using it, so
# that option is shown and refused rather than quietly missing.
held_file = switch_config(root / "switch-held" / "config.json")
held_commands = []
switch_screens.clear()
switch_choice = [0]
held_process = subprocess.Popen(["sleep", "120"])
try:
    cli_kaggle.hold_profile_session(
        "kaggle-live", config_file=held_file, pid=held_process.pid)
    cli_kaggle.terminal_ui.select = recording_select
    with redirect_stdout(io.StringIO()):
        cli_kaggle.run_kaggle(
            input_fn=lambda _prompt: "1", run_fn=switch_run_factory(held_commands),
            which_fn=lambda _name: "/fake/kaggle", config_file=held_file,
            home_dir=home, urlopen_fn=lambda _r, timeout=0: HealthyAnswer())
finally:
    cli_kaggle.terminal_ui.select = original_switch_select
    held_process.kill()
    held_process.wait()
check(switch_screens and switch_screens[0][2] == {1},
      "replacing is refused while another window is using that kernel")

# The kernel is a Python file this program writes and Kaggle runs on the user's
# own account, and every marker lands inside a bare double-quoted literal. The
# repository name and the selector a user types are checked, but the file name
# is whatever the repository publishes: `siblings` comes from Hugging Face and
# only had to end in .gguf. A name carrying a quote or a newline leaves the
# string and becomes code. Proven by parsing what gets written, not by reading a
# refusal message.
import ast as kernel_ast

hostile_values = [
    ("file", 'Model".gguf'),
    ("file", 'Model\n__import__("os").system("id")\n#.gguf'),
    ("repo", 'org/Repo"+__import__("os").popen("id").read()+"'),
    ("alias", 'alias"\nSTOLEN = 1\n#'),
]
escaped = []
for field, value in hostile_values:
    model = {
        "repo": "org/Repo-GGUF", "file": "Model-Q4_K_M.gguf",
        "alias": "model-q4-k-m", "machine_shape": "NvidiaTeslaT4",
        "cuda_arch": "75", "gpu_count": 2,
    }
    model[field] = value
    folder = Path(tempfile.mkdtemp())
    try:
        cli_kaggle._render_kernel(
            folder, "user/isaacli-gpu-x", model, "api-key", dataset_sources=[])
    except (RuntimeError, ValueError):
        continue
    rendered = (folder / "isaacli-gpu-x.py").read_text(encoding="utf-8")
    try:
        tree = kernel_ast.parse(rendered)
    except SyntaxError:
        # Leaving the literal at all is the escape. Whether the result happens
        # to parse is the attacker's problem, not evidence of containment.
        escaped.append((field, value))
        continue
    planted = [
        node for node in kernel_ast.walk(tree)
        if isinstance(node, kernel_ast.Call)
        and isinstance(node.func, kernel_ast.Name)
        and node.func.id == "__import__"
    ] + [
        node for node in kernel_ast.walk(tree)
        if isinstance(node, kernel_ast.Assign)
        and any(isinstance(target, kernel_ast.Name) and target.id == "STOLEN"
                for target in node.targets)
    ]
    if planted:
        escaped.append((field, value))
check(not escaped,
      "a hostile file or repository name cannot become code inside the kernel")

# And the honest values still render, otherwise the guard has just broken the
# feature it was protecting.
plain_folder = Path(tempfile.mkdtemp())
cli_kaggle._render_kernel(
    plain_folder, "user/isaacli-gpu-ok",
    {"repo": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
     "file": "Q4_K_M/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
     "alias": "qwen3-coder-30b-a3b", "machine_shape": "NvidiaTeslaT4",
     "cuda_arch": "75", "gpu_count": 2},
    "kkQ9-_ab", dataset_sources=[])
plain = (plain_folder / "isaacli-gpu-ok.py").read_text(encoding="utf-8")
check("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf" in plain
      and kernel_ast.parse(plain) is not None,
      "an ordinary repository, subfolder and key still render into a valid kernel")

# The tunnel URL dies with the kernel, so the profile built from it is thrown
# away and every launch asked for the account, the model and the exact file
# again. What the user chose is durable even though the session is not, so it is
# kept apart from it and offered back as one keypress.
preference_file = root / "preference" / "config.json"
config.save({"language": "en"}, preference_file)
cli_kaggle.register_account("user", {"key": "account-key"}, preference_file)
cli_kaggle.save_kaggle_profile(
    "https://pref.trycloudflare.com", "user/isaacli-gpu-pref",
    {"alias": "model-q4-k-m", "name": "Model, Q4_K_M", "repo": "org/Repo-GGUF",
     "file": "Model-Q4_K_M.gguf", "model_bytes": 10 * 1024 ** 3,
     "machine_shape": "NvidiaTeslaT4", "cuda_arch": "75", "gpu_count": 2},
    "api-key", preference_file, account="user")
stored_preference = (config.load(preference_file).get("kaggle") or {}).get(
    "preference") or {}
stored_models = (config.load(preference_file).get("kaggle") or {}).get("models") or []
check(stored_preference.get("account") == "user"
      and (stored_preference.get("model") or {}).get("file") == "Model-Q4_K_M.gguf"
      and (stored_preference.get("model") or {}).get("machine_shape")
      == "NvidiaTeslaT4"
      and stored_models
      and stored_models[0].get("file") == "Model-Q4_K_M.gguf",
      "the chosen model is remembered as a selectable Kaggle model")

# The kernel is gone, so the record and the profile went with it. The preference
# has to survive that, because it is the answer to a different question.
cli_kaggle._forget_kernel_record("user/isaacli-gpu-pref", preference_file)
survived = (config.load(preference_file).get("kaggle") or {}).get("preference")
check(survived and survived.get("account") == "user",
      "forgetting a dead kernel does not forget what the user chose")

repeat_commands = []
repeat_screens = []


def preference_run(command, check=False, capture_output=False, text=False,
                   env=None, **kwargs):
    repeat_commands.append(list(map(str, command)))
    joined = " ".join(map(str, command))
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout=REAL_QUOTA_TABLE, stderr="")
    if "kernels list" in joined or "datasets list" in joined:
        return SimpleNamespace(returncode=0, stdout="ref,title\n", stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: user\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


original_preference_select = cli_kaggle.terminal_ui.select


def preference_select(title, options, **kwargs):
    repeat_screens.append(title)
    return 0


try:
    cli_kaggle.terminal_ui.select = preference_select
    selected_again = []
    cli_kaggle._select_model = lambda *args, **kwargs: (
        selected_again.append(True) or stored_preference["model"])
    with redirect_stdout(io.StringIO()) as repeat_output:
        cli_kaggle.run_kaggle(
            input_fn=lambda prompt: "y" if "Push" in prompt else "n",
            run_fn=preference_run, which_fn=lambda _name: "/fake/kaggle",
            config_file=preference_file, home_dir=home,
            popen_fn=lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("tunnel discovery not exercised here")))
finally:
    cli_kaggle.terminal_ui.select = original_preference_select
    cli_kaggle._select_model = original_select_model
# The account is remembered, but the model is selected on every launch. One
# selected row means one model; a repository and its GGUF file must never be
# presented as two things that will be launched together.
check(len(repeat_screens) == 2
      and selected_again == [True]
      and any("live" in title.lower() for title in repeat_screens)
      and any("kernels push" in " ".join(c) for c in repeat_commands)
      and any("context" in title.lower() for title in repeat_screens),
      "a later Kaggle launch selects exactly one model and its context")
check("12.18h" in repeat_output.getvalue(),
      "a later launch still shows the quota before anything is spent")

# Once a push has been approved, Ctrl+C during tunnel discovery must end that
# exact unfinished kernel. Otherwise the command exits with a traceback while
# the GPU quota keeps moving and no saved profile owns the cleanup.
interrupted_launch_commands = []


def interrupted_launch_run(command, check=False, capture_output=False, text=False,
                           env=None, **kwargs):
    interrupted_launch_commands.append(list(map(str, command)))
    joined = " ".join(map(str, command))
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout=REAL_QUOTA_TABLE, stderr="")
    if "kernels list" in joined or "datasets list" in joined:
        return SimpleNamespace(returncode=0, stdout="ref,title\n", stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: user\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


try:
    # The selection screens have to be answered by the same stub the sibling
    # check uses. Feeding the real screen an answer it never accepts loops
    # forever inside terminal_ui.select, and the captured stdout grows until
    # the machine runs out of memory instead of the check failing.
    cli_kaggle.terminal_ui.select = preference_select
    with redirect_stdout(io.StringIO()) as interrupted_launch_output:
        interrupted_launch_code = cli_kaggle.run_kaggle(
            input_fn=lambda prompt: "y" if "Push" in prompt else "n",
            run_fn=interrupted_launch_run, which_fn=lambda _name: "/fake/kaggle",
            config_file=preference_file, home_dir=home,
            popen_fn=lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt),
        )
finally:
    cli_kaggle.terminal_ui.select = original_preference_select
check(interrupted_launch_code == 130
      and any("kernels delete" in " ".join(command)
              for command in interrupted_launch_commands)
      and "cancelled" in interrupted_launch_output.getvalue().lower(),
      "Ctrl+C during launch ends the pushed kernel without a traceback")

# Giving up on the wait is the other way out of the same launch, and it used to
# leave the kernel running with no URL, no profile and nobody watching. It
# happened twice on 2026-08-22 and both kernels had to be deleted by hand. With
# nobody at the terminal the answer is to stop: losing a launch costs one push,
# leaving a GPU kernel alone costs quota that does not come back.
expired_launch_commands = []


def expired_launch_run(command, check=False, capture_output=False, text=False,
                       env=None, **kwargs):
    expired_launch_commands.append(list(map(str, command)))
    joined = " ".join(map(str, command))
    if " quota" in joined:
        return SimpleNamespace(returncode=0, stdout=REAL_QUOTA_TABLE, stderr="")
    if "kernels status" in joined:
        return SimpleNamespace(
            returncode=0, stdout='has status "KernelWorkerStatus.RUNNING"', stderr="")
    if "kernels list" in joined or "datasets list" in joined:
        return SimpleNamespace(returncode=0, stdout="ref,title\n", stderr="")
    if "config view" in joined:
        return SimpleNamespace(returncode=0, stdout="username: user\n", stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


original_discover = cli_kaggle.discover_tunnel_url
try:
    cli_kaggle.terminal_ui.select = preference_select
    cli_kaggle.discover_tunnel_url = lambda *args, **kwargs: (
        _ for _ in ()).throw(RuntimeError("the wait ran out with the kernel alive"))
    with redirect_stdout(io.StringIO()) as expired_launch_output:
        expired_launch_code = cli_kaggle.run_kaggle(
            input_fn=lambda prompt: "y" if "Push" in prompt else "n",
            run_fn=expired_launch_run, which_fn=lambda _name: "/fake/kaggle",
            config_file=preference_file, home_dir=home,
        )
finally:
    cli_kaggle.terminal_ui.select = original_preference_select
    cli_kaggle.discover_tunnel_url = original_discover
expired_launch_deletes = [
    command for command in expired_launch_commands if "delete" in command]
check(expired_launch_code == 1 and len(expired_launch_deletes) == 1
      and expired_launch_deletes[0][1:3] == ["kernels", "delete"],
      "giving up on the wait stops the kernel it pushed instead of leaving quota burning")
check("the wait ran out with the kernel alive" in expired_launch_output.getvalue(),
      "the reason the wait ended is on the screen next to what was done about it")

# With somebody at the terminal it is their kernel and their quota, so the
# choice is theirs. Deleting is destructive and takes the log that explains the
# failure with it, which is exactly what somebody who wants to look would lose.
settle_commands = []


def settle_run(command, check=False, capture_output=False, text=False, env=None,
               **kwargs):
    settle_commands.append(list(map(str, command)))
    if "status" in command:
        return SimpleNamespace(
            returncode=0, stdout='has status "KernelWorkerStatus.RUNNING"', stderr="")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


original_interactive = cli_kaggle.terminal_ui.interactive
try:
    cli_kaggle.terminal_ui.interactive = lambda *args, **kwargs: True
    cli_kaggle.terminal_ui.select = lambda title, options, **kwargs: 1
    with redirect_stdout(io.StringIO()) as kept_alive_output:
        cli_kaggle._settle_unfinished_kernel(
            "/fake/kaggle", "owner/isaacli-gpu-kept", lambda _prompt: "2",
            settle_run, {})
finally:
    cli_kaggle.terminal_ui.interactive = original_interactive
    cli_kaggle.terminal_ui.select = original_preference_select
check(not any("delete" in command for command in settle_commands)
      and "isaacli kaggle --stop" in kept_alive_output.getvalue(),
      "choosing to leave the kernel running deletes nothing and says how to stop it")

# Ctrl+C is the one way out of this screen that is not one of its options, and
# it used to be the way out that kept the quota running: this is called from
# inside run_kaggle's error handler, so the interrupt went straight past the
# KeyboardInterrupt branch that stops a cancelled launch's kernel. Measured on a
# pseudo-terminal before the fix: a traceback, and no delete ever issued.
interrupted_commands = []


def interrupted_run(command, check=False, capture_output=False, text=False,
                    env=None, **kwargs):
    interrupted_commands.append(list(map(str, command)))
    return SimpleNamespace(
        returncode=0, stdout='has status "KernelWorkerStatus.RUNNING"', stderr="")


def interrupt_the_question(*_args, **_kwargs):
    raise KeyboardInterrupt


original_interactive = cli_kaggle.terminal_ui.interactive
original_preference_select = cli_kaggle.terminal_ui.select
try:
    cli_kaggle.terminal_ui.interactive = lambda *args, **kwargs: True
    cli_kaggle.terminal_ui.select = interrupt_the_question
    with redirect_stdout(io.StringIO()):
        cli_kaggle._settle_unfinished_kernel(
            "/fake/kaggle", "owner/isaacli-gpu-interrupted", lambda _prompt: "1",
            interrupted_run, {})
    escaped = False
except KeyboardInterrupt:
    escaped = True
finally:
    cli_kaggle.terminal_ui.interactive = original_interactive
    cli_kaggle.terminal_ui.select = original_preference_select
check(not escaped
      and any("delete" in command for command in interrupted_commands),
      "interrupting the question stops the kernel instead of letting it spend")

# A kernel Kaggle already calls terminal has nothing left to stop, and offering
# to stop it would mean offering to delete the log the failure message just told
# the user to go read.
finished_commands = []


def finished_run(command, check=False, capture_output=False, text=False, env=None,
                 **kwargs):
    finished_commands.append(list(map(str, command)))
    return SimpleNamespace(
        returncode=0, stdout='has status "KernelWorkerStatus.ERROR"', stderr="")


with redirect_stdout(io.StringIO()) as finished_output:
    cli_kaggle._settle_unfinished_kernel(
        "/fake/kaggle", "owner/isaacli-gpu-done", lambda _prompt: "1",
        finished_run, {})
check(not any("delete" in command for command in finished_commands)
      and finished_output.getvalue().strip() == "",
      "a kernel that already ended is neither stopped nor announced as spending")

# The quantization screen has to know which precision this account already has,
# because the alias is built from the file name: moving one row unhooks the
# prepared dataset and the kernel goes back to downloading the weight.
probe_calls = []


def dataset_listing_run(command, check=False, capture_output=False, text=False,
                        env=None, **kwargs):
    probe_calls.append(list(map(str, command)))
    return SimpleNamespace(
        returncode=0,
        stdout="ref,title\nowner/isaacli-model-qwen38-27b-ud-q4-k-m,Weight\n",
        stderr="")


weight_probe = cli_kaggle.prepared_weight_probe(
    "/fake/kaggle", "owner", dataset_listing_run, {})
check(weight_probe({"alias": "qwen38-27b-ud-q4-k-m", "cuda_arch": "75"})
      and not weight_probe({"alias": "qwen38-27b-ud-q8-0", "cuda_arch": "75"})
      and sum(1 for command in probe_calls if "datasets" in command) == 1,
      "the account is asked once which precisions it already has prepared")


def refusing_listing_run(command, check=False, capture_output=False, text=False,
                         env=None, **kwargs):
    return SimpleNamespace(returncode=1, stdout="", stderr="503")


refusing_probe = cli_kaggle.prepared_weight_probe(
    "/fake/kaggle", "owner", refusing_listing_run, {})
with redirect_stdout(io.StringIO()) as refusing_output:
    refused = refusing_probe({"alias": "qwen38-27b-ud-q4-k-m", "cuda_arch": "75"})
check(refused is False and refusing_output.getvalue() == "",
      "an account that cannot be asked answers unknown, quietly")

# Two isaacli windows on the same kernel. Reusing an endpoint that already
# answers costs nothing, so both of them do it, and the one that closes first
# used to delete the kernel underneath the other. Proven by effect: the delete
# command is not issued while somebody else still holds the record.
shared_file = session_config(root / "session-shared" / "config.json")
other_process = subprocess.Popen(["sleep", "120"])
shared_commands = []


def shared_run(command, check=False, capture_output=False, text=False, env=None,
               **kwargs):
    shared_commands.append(list(map(str, command)))
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    cli_kaggle.hold_profile_session(
        "kaggle-one", config_file=shared_file, pid=other_process.pid)
    held_state = cli_kaggle.ensure_profile_session(
        "kaggle-one", input_fn=refuse_typing, config_file=shared_file,
        urlopen_fn=answering_endpoint,
        run_kaggle_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("a live kernel was relaunched")))
with redirect_stdout(io.StringIO()) as shared_output:
    shared_stop = cli_kaggle.stop_profile_session(
        "kaggle-one", config_file=shared_file, run_fn=shared_run,
        which_fn=lambda _name: "/fake/kaggle", home_dir=home)
shared_state = config.load(shared_file)
check(held_state == "live" and shared_stop is None
      and not any("kernels delete" in " ".join(command)
                  for command in shared_commands)
      and (shared_state["kaggle"]["kernels"] or [{}])[0]["slug"]
      == "owner/isaacli-gpu-1",
      "closing one window leaves the kernel another window is still using")

# And the last one out does end it, otherwise the brake on quota is gone. The
# other window leaves the only way a window ever leaves, which is by closing:
# one call to the same entry point this one just made, carrying its own pid.
# It used to step out through a second function that dropped the holder without
# claiming the ending, and no window has taken that path since the claim was
# added, so the sequence being proved here was not the sequence that runs.
with redirect_stdout(io.StringIO()):
    last_stop = cli_kaggle.stop_profile_session(
        "kaggle-one", config_file=shared_file, run_fn=shared_run,
        which_fn=lambda _name: "/fake/kaggle", home_dir=home,
        pid=other_process.pid)
other_process.kill()
other_process.wait()
check(last_stop == "owner/isaacli-gpu-1"
      and any("kernels delete" in " ".join(command)
              for command in shared_commands)
      and not (config.load(shared_file)["kaggle"] or {}).get("kernels"),
      "the last window out ends the kernel and forgets it")

# A window that was killed rather than closed leaves its number behind. Holding
# the kernel forever because of a process that no longer exists would put the
# quota brake back out of reach.
stale_file = session_config(root / "session-stale" / "config.json")
stale_commands = []


def stale_run(command, check=False, capture_output=False, text=False, env=None,
              **kwargs):
    stale_commands.append(list(map(str, command)))
    return SimpleNamespace(returncode=0, stdout="", stderr="")


dead_process = subprocess.Popen(["sleep", "0.01"])
dead_pid = dead_process.pid
dead_process.wait()
with redirect_stdout(io.StringIO()):
    cli_kaggle.hold_profile_session(
        "kaggle-one", config_file=stale_file, pid=dead_pid)
    cli_kaggle.hold_profile_session("kaggle-one", config_file=stale_file)
    stale_stop = cli_kaggle.stop_profile_session(
        "kaggle-one", config_file=stale_file, run_fn=stale_run,
        which_fn=lambda _name: "/fake/kaggle", home_dir=home)
check(stale_stop == "owner/isaacli-gpu-1"
      and any("kernels delete" in " ".join(command) for command in stale_commands),
      "a window that was killed does not keep the kernel alive forever")

config.save_secret("probe-key", "right", probe_file.with_name("secrets.json"))
with redirect_stdout(io.StringIO()):
    right_key_live = cli_kaggle._endpoint_answers(
        probe_profile, probe_file.with_name("secrets.json"), probe_urlopen)
check(right_key_live,
      "a saved endpoint holding the right key is still reported as live")

# The dataset name is the only thing that tells two prepared weights apart on
# the account, and Kaggle caps it. Cutting from the end threw away the precision,
# which is what identifies the file, so two precisions of one repository landed
# on the same name and the second publication would sit on top of the first.
long_alias = "unsloth-qwen3-8-27b-gguf-qwen3-8-27b-ud-{}"
six = cli_kaggle._model_dataset_slug(long_alias.format("q6-k-l"))
eight = cli_kaggle._model_dataset_slug(long_alias.format("q8-k-l"))
check(six != eight and six.endswith("q6-k-l") and eight.endswith("q8-k-l")
      and max(len(six), len(eight)) <= cli_kaggle.DATASET_SLUG_LIMIT,
      "two precisions of one repository get two names, and both fit Kaggle's limit")
check(cli_kaggle._model_dataset_slug("short-one") == "isaacli-model-short-one",
      "a name that already fits is not mangled to make room it does not need")
catalogued = {"alias": "qwen3-coder-30b-a3b", "cuda_arch": "75"}
check(cli_kaggle._asset_refs("owner", catalogued)["model"]
      == "owner/isaacli-model-qwen3-coder-30b-a3b",
      "a catalogued alias keeps the exact name its dataset was published under")

# The preparation kernel is a second file this program writes and Kaggle runs on
# the user's account, and it substitutes into a bare literal exactly like the GPU
# one. Rendering was described as the single point every value passes through,
# and this path was not going through it.
hostile_arch_dir = root / "preparation-hostile"
hostile_arch_dir.mkdir()
try:
    cli_kaggle._render_preparation_kernel(
        hostile_arch_dir, "owner/prepare",
        '75"\n__import__("os").system("id")\n#')
except (RuntimeError, ValueError):
    prepared_source = None
else:
    prepared_source = (hostile_arch_dir / "prepare.py").read_text(encoding="utf-8")
prepared_planted = bool(prepared_source) and any(
    isinstance(node, kernel_ast.Call) and isinstance(node.func, kernel_ast.Name)
    and node.func.id == "__import__"
    for node in kernel_ast.walk(kernel_ast.parse(prepared_source)))
check(prepared_source is None or not prepared_planted,
      "a hostile architecture cannot become code inside the preparation kernel")
plain_arch_dir = root / "preparation-plain"
plain_arch_dir.mkdir()
cli_kaggle._render_preparation_kernel(plain_arch_dir, "owner/prepare", "75")
check('CUDA_ARCH = "75"' in
      (plain_arch_dir / "prepare.py").read_text(encoding="utf-8"),
      "an ordinary architecture still renders into the preparation kernel")

# The saved preference replays a dict straight from config.json, which is a file
# a person edits. Nothing between the file and `curl`, a path join and a kernel
# literal was checking that what came back is still the shape this program wrote.
hostile_pref_file = root / "preference-hostile" / "config.json"
config.save({"language": "en"}, hostile_pref_file)
cli_kaggle.register_account("user", {"key": "account-key"}, hostile_pref_file)
sane_model = {
    "alias": "model-q4-k-m", "name": "Model, Q4_K_M", "repo": "org/Repo-GGUF",
    "file": "Model-Q4_K_M.gguf", "model_bytes": 10 * 1024 ** 3,
    "machine_shape": "NvidiaTeslaT4", "cuda_arch": "75", "gpu_count": 2,
}
hostile_preferences = [
    ("cuda_arch", '75"\n__import__("os").system("id")\n#'),
    ("file", "../../../../etc/isaacli-escaped.gguf"),
    ("file_url", "file:///etc/passwd"),
    ("model_bytes", "large"),
    ("alias", 'alias"\nSTOLEN = 1\n#'),
]
replayed = []
for field, value in hostile_preferences:
    edited = dict(sane_model)
    edited[field] = value
    data = config.load(hostile_pref_file)
    data.setdefault("kaggle", {})["preference"] = {
        "account": "user", "model": edited}
    config.save(data, hostile_pref_file)
    with redirect_stdout(io.StringIO()):
        if cli_kaggle.stored_preference(hostile_pref_file) is not None:
            replayed.append(field)
check(not replayed,
      f"a hand-edited preference is not replayed into the launch: {replayed}")
data = config.load(hostile_pref_file)
data.setdefault("kaggle", {})["preference"] = {
    "account": "user", "model": dict(sane_model)}
config.save(data, hostile_pref_file)
with redirect_stdout(io.StringIO()):
    honest_preference = cli_kaggle.stored_preference(hostile_pref_file)
check(honest_preference is not None
      and honest_preference["model"]["file"] == "Model-Q4_K_M.gguf",
      "the preference this program actually wrote is still offered back")

# A window can arrive between the moment the last holder steps out and the
# moment the kernel is really deleted. Adopting a record in that window means
# believing a kernel is live while the delete for it is already on the wire.
adopt_file = session_config(root / "session-adopt" / "config.json")
adopt_commands = []
adopted_slug = []


def adopting_run(command, check=False, capture_output=False, text=False,
                 env=None, **kwargs):
    adopt_commands.append(list(map(str, command)))
    if "delete" in adopt_commands[-1]:
        adopted_slug.append(cli_kaggle.hold_profile_session(
            "kaggle-one", config_file=adopt_file, pid=os.getpid()))
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    cli_kaggle.hold_profile_session("kaggle-one", config_file=adopt_file)
    adopt_stop = cli_kaggle.stop_profile_session(
        "kaggle-one", config_file=adopt_file, run_fn=adopting_run,
        which_fn=lambda _name: "/fake/kaggle", home_dir=home)
check(adopt_stop == "owner/isaacli-gpu-1" and adopted_slug == [None]
      and not (config.load(adopt_file)["kaggle"] or {}).get("kernels"),
      "a window arriving mid-delete cannot adopt the kernel being ended")

# Cleanup a keypress can abort is not cleanup, and here it is not tidiness that
# is lost: the kernel keeps spending quota by wall clock until it is deleted.
interrupt_file = session_config(root / "session-interrupt" / "config.json")
interrupt_commands = []
interrupt_attempts = []


def interrupting_run(command, check=False, capture_output=False, text=False,
                     env=None, **kwargs):
    interrupt_attempts.append(1)
    if len(interrupt_attempts) == 1:
        raise KeyboardInterrupt
    interrupt_commands.append(list(map(str, command)))
    return SimpleNamespace(returncode=0, stdout="", stderr="")


with redirect_stdout(io.StringIO()):
    interrupted_stop = cli._without_interruption(
        lambda: cli_kaggle.stop_profile_session(
            "kaggle-one", config_file=interrupt_file, run_fn=interrupting_run,
            which_fn=lambda _name: "/fake/kaggle", home_dir=home))
check(interrupted_stop == "owner/isaacli-gpu-1"
      and any("kernels delete" in " ".join(c) for c in interrupt_commands)
      and not (config.load(interrupt_file)["kaggle"] or {}).get("kernels"),
      "a Ctrl+C on the way out does not leave the kernel spending quota")

# Measured on 2026-08-21: `kernels logs -f` returns at once while the kernel is
# QUEUED, because there is nothing to follow yet. Reading that as the end of the
# wait made a launch that had worked look like one that failed, and the caller
# then told the user to go delete a kernel that was about to serve.
url_attempts = []


class _FakeLog:
    def __init__(self, lines):
        self._lines = list(lines)
        self.stdout = self
        self.returncode = 0
        self._closed = False

    def readline(self):
        return self._lines.pop(0) if self._lines else ""

    def fileno(self):
        return 0

    def poll(self):
        return None if self._lines else 0

    def terminate(self):
        self._closed = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self._closed = True


def queued_popen(command, **kwargs):
    url_attempts.append(list(map(str, command)))
    # The first two attempts return an empty stream, which is what a queued
    # kernel does; the third carries the line.
    if len(url_attempts) < 3:
        return _FakeLog([])
    return _FakeLog(["TUNNEL_URL=https://one-two-three.trycloudflare.com\n"])


def queued_status(command, check=False, capture_output=False, text=False,
                  env=None, **kwargs):
    return SimpleNamespace(
        returncode=0, stdout='has status "KernelWorkerStatus.QUEUED"', stderr="")


def failed_status_early(command, check=False, capture_output=False, text=False,
                        env=None, **kwargs):
    return SimpleNamespace(
        returncode=0, stdout='has status "KernelWorkerStatus.ERROR"', stderr="")


original_sleep = cli_kaggle.time.sleep
original_select = cli_kaggle.select.select
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    # The fake stream is an object, not a descriptor, so readiness is answered
    # by whether it still holds a line.
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(io.StringIO()):
        found = cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-1", timeout=60,
            popen_fn=queued_popen, run_fn=queued_status)
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.select.select = original_select
check(found == "https://one-two-three.trycloudflare.com" and len(url_attempts) == 3,
      "a log stream that ends while the kernel is queued is reopened, not believed")

# What the kernel says while it is running, kept on this machine. `kernels
# output` answers empty until a kernel is over and deleting one deletes its log
# with it, so respecting a ceiling and collecting a log used to exclude each
# other: on 2026-09-08 a probe was pushed, stopped on time, and produced no
# measurement at all. These lines were already passing through this process on
# their way to being dropped.
kept_attempts = []
kept_lines = ["[setup] extracting the prepared runtime archive\n",
              "llama_kv_cache: size = 4608.00 MiB\n",
              "TUNNEL_URL=https://kept.trycloudflare.com\n"]


def kept_popen(command, **kwargs):
    kept_attempts.append(list(map(str, command)))
    return _FakeLog(kept_lines if len(kept_attempts) > 1 else [])


kept_path = root / "kernel-logs" / "owner-isaacli-gpu-kept.log"
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(io.StringIO()):
        kept_url = cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-kept", timeout=60,
            popen_fn=kept_popen, run_fn=queued_status, log_path=kept_path)
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.select.select = original_select
kept_text = kept_path.read_text(encoding="utf-8") if kept_path.exists() else ""
check(kept_url == "https://kept.trycloudflare.com"
      and "llama_kv_cache: size = 4608.00 MiB" in kept_text
      and "[setup] extracting the prepared runtime archive" in kept_text,
      "the kernel's log is written down as it arrives, not left for a dead kernel")
# The same wait, ending the way it ends when a kernel dies. The tail of that log
# is the reason it died, and a file the failing path never closed loses it.
crashed_path = root / "kernel-logs" / "owner-isaacli-gpu-crashed.log"
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(io.StringIO()):
        cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-crashed", timeout=60,
            popen_fn=lambda command, **kwargs: _FakeLog(
                ["ggml_cuda_host_malloc: failed to allocate\n"]),
            run_fn=lambda command, **kwargs: SimpleNamespace(
                returncode=0, stdout='has status "KernelWorkerStatus.ERROR"',
                stderr=""),
            log_path=crashed_path)
except RuntimeError:
    pass
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.select.select = original_select
check(crashed_path.exists()
      and "failed to allocate" in crashed_path.read_text(encoding="utf-8"),
      "a wait that ends in a dead kernel still leaves its log behind")
# A log that cannot be written is diagnosis, never a failed launch: the quota is
# already being spent by the time this file is opened.
unwritable_url = None
unwritable_parent = root / "kernel-logs-not-a-directory"
unwritable_parent.parent.mkdir(parents=True, exist_ok=True)
unwritable_parent.write_text("this is a file", encoding="utf-8")
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(io.StringIO()):
        unwritable_url = cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-unwritable", timeout=60,
            popen_fn=lambda command, **kwargs: _FakeLog(
                ["TUNNEL_URL=https://unwritable.trycloudflare.com\n"]),
            run_fn=queued_status, log_path=unwritable_parent / "nope.log")
except (OSError, RuntimeError) as error:
    # Reported as a value, never raised: an unopenable log that ends this file
    # takes every check below it along, which is how a suite shrinks.
    unwritable_url = f"the launch failed over its log: {error}"
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.select.select = original_select
check(unwritable_url == "https://unwritable.trycloudflare.com",
      "a log that cannot be opened costs the log, never the launch")

# The start-up is measured by phase (task 097). Until 2026-12-17 nothing in the
# kernel's log carried a time, so eleven minutes from push to first line could
# not be split into queue, attaching and loading. The kernel stamps each phase,
# and the client writes them, with its own push time, to a `.timing` next to
# the log, on success and on failure alike. None of it reaches the screen.
phase_lines = [
    "[phase] script_started utc=10:00:40 epoch=1000040.0 since_start=0.0s\n",
    "[setup] copying the prepared runtime from the attached dataset\n",
    "[phase] runtime_ready utc=10:00:52 epoch=1000052.0 since_start=12.0s\n",
    "[phase] weight_ready utc=10:00:52 epoch=1000052.5 since_start=12.5s bytes=16609882112\n",
    "[phase] server_launched utc=10:00:53 epoch=1000053.0 since_start=13.0s\n",
    "[phase] server_answered utc=10:03:10 epoch=1000190.0 since_start=150.0s\n",
    "[phase] url_published utc=10:03:11 epoch=1000191.0 since_start=151.0s\n",
    "TUNNEL_URL=https://timed.trycloudflare.com\n"]
timed_path = root / "kernel-logs" / "owner-isaacli-gpu-timed.log"
timed_screen = io.StringIO()
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(timed_screen):
        timed_url = cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-timed", timeout=60,
            popen_fn=lambda command, **kwargs: _FakeLog(phase_lines),
            run_fn=queued_status, log_path=timed_path, pushed_at=1000000.0)
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.select.select = original_select
timed_file = cli_kaggle.timing_path(timed_path)
try:
    timed_record = json.loads(timed_file.read_text(encoding="utf-8").splitlines()[-1])
except (OSError, ValueError, IndexError) as error:
    timed_record = {"unreadable": str(error)}
check(timed_url == "https://timed.trycloudflare.com"
      and timed_record.get("since_push", {}).get("script_started") == 40.0
      and timed_record.get("since_push", {}).get("server_answered") == 190.0
      and timed_record.get("since_push", {}).get("url_published") == 191.0
      and "url_seen" in timed_record and "first_line_seen" in timed_record,
      f"every start-up phase lands in the session's .timing, from the push ({timed_record})")
check("[phase]" not in timed_screen.getvalue() and "epoch=" not in timed_screen.getvalue(),
      "the phase stamps are measurement and stay off the screen")
# The two ends agree on the format: the stamp the rendered kernel prints is
# run here and read back with the client's own pattern, and every phase the
# task asks for is stamped somewhere in the kernel.
phase_tree = ast.parse(p100_source)
phase_nodes = [node for node in phase_tree.body
               if isinstance(node, ast.FunctionDef) and node.name == "phase"]
phase_scope = {"time": time, "SCRIPT_STARTED": time.time() - 3}
exec(compile(ast.Module(body=phase_nodes, type_ignores=[]),
             "<rendered phase>", "exec"), phase_scope)
phase_out = io.StringIO()
with redirect_stdout(phase_out):
    phase_scope["phase"]("weight_ready", "bytes=5")
read_back = cli_kaggle.PHASE_PATTERN.match(phase_out.getvalue().strip())
stamped_phases = set(re.findall(r'^\s*phase\("([a-z_]+)"', p100_source, re.M))
check(read_back is not None and read_back.group(1) == "weight_ready"
      and abs(float(read_back.group(2)) - time.time()) < 60
      and stamped_phases >= {"script_started", "runtime_ready", "weight_ready",
                             "server_launched", "server_answered", "url_published"},
      f"the kernel's phase stamp is the one the client reads ({phase_out.getvalue().strip()!r}, {sorted(stamped_phases)})")
died_path = root / "kernel-logs" / "owner-isaacli-gpu-died.log"
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(io.StringIO()):
        cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-died", timeout=60,
            popen_fn=lambda command, **kwargs: _FakeLog(phase_lines[:3]),
            run_fn=failed_status_early, log_path=died_path, pushed_at=1000000.0)
except RuntimeError:
    pass
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.select.select = original_select
try:
    died_record = json.loads(cli_kaggle.timing_path(died_path).read_text(
        encoding="utf-8").splitlines()[-1])
except (OSError, ValueError, IndexError) as error:
    died_record = {"unreadable": str(error)}
check(died_record.get("ended_state") == "ERROR"
      and died_record.get("since_push", {}).get("runtime_ready") == 52.0
      and "url_seen" not in died_record,
      f"a start-up that dies still leaves the phases it reached ({died_record})")


def failed_status(command, check=False, capture_output=False, text=False,
                  env=None, **kwargs):
    return SimpleNamespace(
        returncode=0, stdout='has status "KernelWorkerStatus.ERROR"', stderr="")


gave_up = False
try:
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: ([], [], [])
    with redirect_stdout(io.StringIO()):
        cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-2", timeout=60,
            popen_fn=lambda command, **kwargs: _FakeLog([]),
            run_fn=failed_status)
except RuntimeError as error:
    gave_up = "ERROR" in str(error)
finally:
    cli_kaggle.select.select = original_select
check(gave_up,
      "a kernel that really ended stops the wait instead of burning the deadline")

# The launch that motivated this: the weight was 47% larger than the one the old
# thirty minutes had been calibrated against, the kernel was still loading when
# the clock ran out, and the program gave up on a launch that would have served.
# The clock here is driven, not slept through, so simulated time passes the old
# ceiling long before the URL line arrives.
slow_attempts = []


class _Clock:
    """A monotonic clock that jumps ten minutes every time it is read."""

    def __init__(self, step):
        self.now = 0.0
        self.step = step

    def __call__(self):
        self.now += self.step
        return self.now


def slow_popen(command, **kwargs):
    slow_attempts.append(list(map(str, command)))
    if len(slow_attempts) < 4:
        return _FakeLog(["[setup] using the attached weight at /kaggle/input/w\n"])
    return _FakeLog(["TUNNEL_URL=https://slow-but-alive.trycloudflare.com\n"])


def running_status(command, check=False, capture_output=False, text=False,
                   env=None, **kwargs):
    return SimpleNamespace(
        returncode=0, stdout='has status "KernelWorkerStatus.RUNNING"', stderr="")


original_monotonic = cli_kaggle.time.monotonic
slow_clock = _Clock(10 * 60)
slow_screen = io.StringIO()
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.time.monotonic = slow_clock
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(slow_screen):
        slow_url = cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-slow",
            popen_fn=slow_popen, run_fn=running_status)
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.time.monotonic = original_monotonic
    cli_kaggle.select.select = original_select
check(slow_url == "https://slow-but-alive.trycloudflare.com" and slow_clock.now > 30 * 60,
      f"a launch that passes the old thirty minutes still reaches the URL "
      f"({slow_clock.now / 60:.0f} simulated minutes)")

# The wait used to be silent for as long as it lasted, so a loading kernel and a
# hung one looked identical from here. The kernel names each stage before it
# starts it, and those lines were being read and thrown away.
check("using the attached weight" in slow_screen.getvalue(),
      "the stages the kernel prints while it loads reach the screen during the wait")

check("log stream" not in slow_screen.getvalue() and "stream de log" not in slow_screen.getvalue(),
      "a stream that carries kernel lines raises no stream warning")

# Kaggle's log stream answered `500 Server Error` on every reopening for 42
# minutes on 2026-09-14 while the kernel was RUNNING and billing, and the screen
# said nothing. It now says so once, and the wait goes on.
failing_attempts = []


def failing_popen(command, **kwargs):
    failing_attempts.append(command)
    if len(failing_attempts) < 6:
        return _FakeLog(["500 Server Error: Internal Server Error for url: "
                         "https://api.kaggle.com/v1/kernels/logs/stream/owner/x\n"])
    return _FakeLog(["TUNNEL_URL=https://late.trycloudflare.com\n"])


failing_screen = io.StringIO()
failing_clock = _Clock(60)
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.time.monotonic = failing_clock
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(failing_screen):
        failing_url = cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-failing",
            popen_fn=failing_popen, run_fn=running_status)
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.time.monotonic = original_monotonic
    cli_kaggle.select.select = original_select
failing_text = failing_screen.getvalue()
check(failing_url == "https://late.trycloudflare.com"
      and failing_text.count("500 Server Error") == 1
      and "kaggle --stop" in failing_text,
      f"a log stream that keeps failing while the kernel runs is reported once, and the wait continues ({failing_text!r})")

# On 2026-12-24 a launch with a one-hour ceiling was given up on after an hour in
# Kaggle's queue, before it had a machine. The queue here outlasts the ceiling
# several times over, and the ceiling still ends the wait once the kernel runs.
def queue_then(final_lines, queued_polls):
    polls = []

    def status(command, **kwargs):
        polls.append(command)
        state = "QUEUED" if len(polls) <= queued_polls else "RUNNING"
        return SimpleNamespace(
            returncode=0, stdout=f'has status "KernelWorkerStatus.{state}"',
            stderr="")

    screen, clock, outcome = io.StringIO(), _Clock(20 * 60), ""
    try:
        cli_kaggle.time.sleep = lambda _seconds: None
        cli_kaggle.time.monotonic = clock
        cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
            [stream for stream in streams if stream._lines], [], [])
        with redirect_stdout(screen):
            outcome = cli_kaggle.discover_tunnel_url(
                "/fake/kaggle", "owner/isaacli-gpu-queue", timeout=60 * 60,
                popen_fn=lambda command, **kwargs: _FakeLog(
                    final_lines if len(polls) >= queued_polls else []),
                run_fn=status)
    except RuntimeError as error:
        outcome = str(error)
    finally:
        cli_kaggle.time.sleep = original_sleep
        cli_kaggle.time.monotonic = original_monotonic
        cli_kaggle.select.select = original_select
    return outcome, clock.now, " ".join(screen.getvalue().split())


queue_url, queue_time, queue_screen = queue_then(
    ["TUNNEL_URL=https://after-the-queue.trycloudflare.com\n"], 12)
queue_notice = " ".join(cli_kaggle.t(
    "cli.kaggle.url.queued", slug="owner/isaacli-gpu-queue").split())
check(queue_url == "https://after-the-queue.trycloudflare.com"
      and queue_time > 4 * 60 * 60 and queue_screen.count(queue_notice) == 1,
      f"time in Kaggle's queue does not count against the session, and is said once "
      f"({queue_url!r}, {queue_time / 60:.0f} simulated minutes, {queue_screen!r})")
stuck, stuck_time, _screen = queue_then([], 2)
check("RUNNING" in stuck and stuck_time < 6 * 60 * 60,
      f"a kernel that left the queue is still held to its ceiling ({stuck!r})")

# Giving up has to name the cause. Saying the log ended describes the symptom of
# a stream that always ends while the kernel is queued, and the user reads it as
# a kernel that died when it is alive and spending quota.
expired = ""
expired_clock = _Clock(60 * 60)
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.time.monotonic = expired_clock
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: ([], [], [])
    with redirect_stdout(io.StringIO()):
        cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-expired", timeout=60,
            popen_fn=lambda command, **kwargs: _FakeLog([]),
            run_fn=running_status)
except RuntimeError as error:
    expired = str(error)
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.time.monotonic = original_monotonic
    cli_kaggle.select.select = original_select
check("RUNNING" in expired and "owner/isaacli-gpu-expired" in expired
      and "TUNNEL_URL" not in expired,
      "giving up names the deadline and the live state, not the end of a log stream")

# A fixed 16384 ceiling is a floor dressed as a measurement: a model reaches
# the list only if it fits at that size, so any room left on the cards was
# thrown away. Reading this project's own documentation set asked for 18075
# tokens on 2026-08-21 and died against the ceiling with the whole load already
# paid for. The kernel and the profile must agree on whatever the fit allows.
roomy_model = {
    "repo": "vendor/model", "file": "model.gguf", "alias": "model",
    "machine_shape": "NvidiaTeslaT4", "cuda_arch": "75", "gpu_count": 2,
    "model_bytes": 8 * 1024 ** 3, "n_layers": 32, "n_kv_heads": 4,
    "head_dim": 128,
}
roomy_context = cli_kaggle._context_ceiling(roomy_model)
check(roomy_context > cli_kaggle.MODEL_CONTEXT,
      f"a model with room to spare is allowed more than the floor: {roomy_context}")

with tempfile.TemporaryDirectory() as rendered_folder:
    folder = Path(rendered_folder)
    cli_kaggle._render_kernel(folder, "owner/isaacli-gpu-ctx", roomy_model,
                              "key", dataset_sources=[])
    rendered_kernel = (folder / "isaacli-gpu-ctx.py").read_text(encoding="utf-8")
check(f"CONTEXT = {roomy_context}" in rendered_kernel
      and "16384" not in rendered_kernel,
      "the rendered kernel starts llama-server at the context that fits")

context_config = Path(tempfile.mkdtemp()) / "context-config.json"
config.save(config.empty_config(), context_config)
with redirect_stdout(io.StringIO()):
    context_profile = cli_kaggle.save_kaggle_profile(
        "https://example.trycloudflare.com", "owner/isaacli-gpu-ctx",
        roomy_model, "key", context_config)
check(config.load(context_config)["profiles"][context_profile]["num_ctx"]
      == roomy_context,
      "the saved profile promises exactly the context the kernel was given")

blind_model = {**roomy_model}
del blind_model["n_kv_heads"]
check(cli_kaggle._context_ceiling(blind_model) == cli_kaggle.MODEL_CONTEXT,
      "a model whose geometry is unknown keeps the floor instead of guessing")

# What the accelerator allows is the ceiling of a list, not the answer. The
# local Ollama setup has offered 8K/16K/32K/64K with the machine as the ceiling
# since it existed, and a launch that decides for the user is inconsistent with
# the only other screen in the program about the same thing.
context_titles = []


def context_select(title, options, **kwargs):
    context_titles.append((title, list(options)))
    return context_choice


original_context_select = cli_kaggle.terminal_ui.select
try:
    cli_kaggle.terminal_ui.select = context_select
    context_choice = 0
    with redirect_stdout(io.StringIO()):
        smallest = cli_kaggle._choose_kernel_context(roomy_model, lambda _p: "")
finally:
    cli_kaggle.terminal_ui.select = original_context_select
offered_title, offered_options = context_titles[0]
check(smallest == 8192 and "8K" in offered_options[0],
      f"the launch offers the same rungs the local setup offers, smallest first: {smallest}")
check(all(str(rung) not in "".join(offered_options)
          for rung in (98304, 131072) if rung > roomy_context),
      "no rung above what the borrowed memory allows is on the screen")

# The kernel's `-c` and the profile's `num_ctx` are one number read from one
# place. A profile promising more than llama-server was started with fails at
# the end of a long turn, which is the most expensive moment to find out.
chosen_model = dict(roomy_model, context=smallest)
with tempfile.TemporaryDirectory() as chosen_folder:
    folder = Path(chosen_folder)
    cli_kaggle._render_kernel(folder, "owner/isaacli-gpu-chosen", chosen_model,
                              "key", dataset_sources=[])
    chosen_kernel = (folder / "isaacli-gpu-chosen.py").read_text(encoding="utf-8")
chosen_config = Path(tempfile.mkdtemp()) / "chosen-config.json"
config.save(config.empty_config(), chosen_config)
with redirect_stdout(io.StringIO()):
    chosen_profile = cli_kaggle.save_kaggle_profile(
        "https://example.trycloudflare.com", "owner/isaacli-gpu-chosen",
        chosen_model, "key", chosen_config)
saved_ctx = config.load(chosen_config)["profiles"][chosen_profile]["num_ctx"]
check(f"CONTEXT = {smallest}" in chosen_kernel and saved_ctx == smallest
      and str(roomy_context) not in chosen_kernel,
      f"the kernel and the profile both get the chosen number, not the ceiling: {saved_ctx}")

# Over the ceiling there is no warning to be had: the kernel dies allocating the
# cache after the whole load has been paid for out of a weekly budget. So a
# typed value above it is refused with the reason, not accepted because the user
# asked for it.
typed = [str(roomy_context * 2), "8K"]
try:
    cli_kaggle.terminal_ui.select = context_select
    # The row before the way out is the one that takes a typed value.
    context_choice = len(offered_options) - 2
    with redirect_stdout(io.StringIO()) as refusal_output:
        typed_context = cli_kaggle._choose_kernel_context(
            roomy_model, lambda _prompt: typed.pop(0))
finally:
    cli_kaggle.terminal_ui.select = original_context_select
# Against the catalogue rather than a fragment of it: this used to assert on
# three words of the sentence, so rewording the screen failed a check about
# refusing a context, which teaches the next person to reword nothing.
refusal_text = setup_ollama.Translator("en").t(
    "cli.kaggle.context.manual.invalid",
    minimum=setup_ollama.format_context(setup_ollama.MIN_CONTEXT),
    limit=setup_ollama.format_context(roomy_context))
check(typed_context == 8192 and not typed
      and refusal_text in refusal_output.getvalue(),
      "a typed value above what fits is refused with the reason, and a smaller one accepted")

try:
    cli_kaggle.terminal_ui.select = context_select
    context_choice = len(offered_options) - 1
    with redirect_stdout(io.StringIO()):
        backed_out = cli_kaggle._choose_kernel_context(roomy_model, lambda _p: "")
finally:
    cli_kaggle.terminal_ui.select = original_context_select
check(backed_out is None, "the last row of the context screen is a way back out")

# The context a launch may ask for is decided from a nominal VRAM figure and a
# reserve for the runtime, and the only place either can be checked is inside a
# session that costs quota. So every launch has to bring the reading back, and
# it has to bring back both moments: an empty card before the server starts,
# which is the only reading that survives a load that dies out of memory, and a
# loaded one after it answers, which is the only reading that says what the
# runtime costs beyond weights and cache.
measured_folder = Path(tempfile.mkdtemp())
cli_kaggle._render_kernel(
    measured_folder, "user/isaacli-gpu-vram",
    {"repo": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
     "file": "Q4_K_M/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
     "alias": "qwen3-coder-30b-a3b", "machine_shape": "NvidiaTeslaT4",
     "cuda_arch": "75", "gpu_count": 2},
    "kkQ9-_ab", dataset_sources=[])
measured = (measured_folder / "isaacli-gpu-vram.py").read_text(encoding="utf-8")
before_call = measured.find('report_vram("before the server starts")')
loaded_call = measured.find('report_vram("with the model loaded and answering")')
server_start = measured.find("server = subprocess.Popen(")
url_publish = measured.find('print("TUNNEL_URL=')
check(-1 < before_call < server_start < loaded_call < url_publish,
      "the kernel reads the cards before the server starts and again once it answers")

# Parsing the rendered kernel proves it is Python, not that the reading works.
# The function is therefore lifted out of the rendered file and run against a
# card that answers, one that answers nonsense, and one that is not there at
# all. It runs before the server starts, so an exception inside it would end a
# kernel that has already been pushed and paid for out of a weekly allowance.
report_source = measured[measured.index("def report_vram"):]
report_source = report_source[:report_source.index("\narchive = ")]
report_scope = {"subprocess": subprocess}
exec(compile(report_source, "gpu-server-report", "exec"), report_scope)


def _card_answer(returncode, stdout, stderr=""):
    def answer(command, capture_output=False, text=False, timeout=None, **kwargs):
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    return answer


report_scope["subprocess"] = SimpleNamespace(
    run=_card_answer(0, "0, 15360, 11657\n1, 15360, 12985\n"),
    SubprocessError=subprocess.SubprocessError)
good_reading = io.StringIO()
with redirect_stdout(good_reading):
    report_scope["report_vram"]("loaded")
check(good_reading.getvalue().strip()
      == "[vram] loaded: gpu0 used 11657 MiB of 15360 MiB "
         "gpu1 used 12985 MiB of 15360 MiB",
      "the reading names which number is used and which is the whole card")

survived = []
for name, fake in (
        ("nonsense", _card_answer(0, "this is not a csv row\n")),
        ("a failure", _card_answer(9, "", "no devices were found")),
):
    report_scope["subprocess"] = SimpleNamespace(
        run=fake, SubprocessError=subprocess.SubprocessError)
    noise = io.StringIO()
    try:
        with redirect_stdout(noise):
            report_scope["report_vram"]("loaded")
        survived.append(bool(noise.getvalue().strip()))
    except Exception:  # noqa: BLE001 - any escape at all is the defect
        survived.append(False)


def _card_missing(command, capture_output=False, text=False, timeout=None, **kwargs):
    raise OSError("nvidia-smi is not installed")


report_scope["subprocess"] = SimpleNamespace(
    run=_card_missing, SubprocessError=subprocess.SubprocessError)
absent = io.StringIO()
try:
    with redirect_stdout(absent):
        report_scope["report_vram"]("loaded")
    survived.append("nvidia-smi did not answer" in absent.getvalue())
except Exception:  # noqa: BLE001
    survived.append(False)
check(all(survived) and len(survived) == 3,
      "a card that answers nonsense, fails or is absent says so instead of "
      "ending a kernel that was already paid for")

vram_lines = [
    "[setup] starting llama-server, which reads the whole weight\n",
    "[vram] plan: weight=24192837632 bytes context=24576 gpu_count=2\n",
    "[vram] before the server starts: gpu0=1/15360 MiB gpu1=1/15360 MiB\n",
    "[vram] with the model loaded and answering: "
    "gpu0=14700/15360 MiB gpu1=14650/15360 MiB\n",
    "TUNNEL_URL=https://measured-one.trycloudflare.com\n",
]
vram_stdout, vram_stderr = io.StringIO(), io.StringIO()
try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    cli_kaggle.debug.enable(True)
    with redirect_stdout(vram_stdout), redirect_stderr(vram_stderr):
        vram_url = cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-vram", timeout=60,
            popen_fn=lambda command, **kwargs: _FakeLog(list(vram_lines)),
            run_fn=queued_status)
finally:
    cli_kaggle.debug.enable(False)
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.select.select = original_select
reported = vram_stderr.getvalue()
check(vram_url == "https://measured-one.trycloudflare.com"
      and "before the server starts" in reported
      and "with the model loaded and answering" in reported
      and "14700" in reported
      and "15360" not in vram_stdout.getvalue(),
      "both readings reach --debug, and neither reaches the screen")

# The ceiling offered is pinned to the two launches that measured it, because
# nothing else in this suite would notice the borrowed cards going back to
# being described by their nominal size. Both models are the real ones, with
# the byte counts and the geometry they were launched with.
check(cli_kaggle.ACCELERATORS["NvidiaTeslaT4"]["vram_mb"] == 30720,
      "the T4 pair is described by what nvidia-smi read inside a session, "
      "2 x 15360 MiB, not by the 16 GB on the box")

died_at_65536 = {
    "alias": "moe-a3b-q6", "machine_shape": "NvidiaTeslaT4",
    "model_bytes": 25092535456, "n_layers": 48, "n_kv_heads": 4,
    "head_dim": 128,
}
# Qwen3.8-27B, and `n_layers` is 16 rather than 64 because 16 is what holds a
# KV cache: read live from its config.json on 2026-09-08, which declares
# `layer_types` as 48 linear_attention plus 16 full_attention, and confirmed by
# llama.cpp reporting `16 layers` for the same weights on borrowed cards. The
# other 48 layers are recurrent, and their fixed state is the second number.
served_at_24576 = {
    "alias": "dense-27b-q6-k-l", "machine_shape": "NvidiaTeslaT4",
    "model_bytes": 24193919904, "n_layers": 16, "n_kv_heads": 4,
    "head_dim": 256, "block_count": 64,
    "recurrent_bytes": model_discovery.hardware.recurrent_state_bytes(
        48, 16, 48, 128, 128, 4),
}
moe_ceiling = cli_kaggle._context_ceiling(died_at_65536)
dense_ceiling = cli_kaggle._context_ceiling(served_at_24576)
check(moe_ceiling < 65536,
      "the exact request that died allocating its cache on 2026-08-21 is "
      f"refused before it costs anything: {moe_ceiling} offered, not 65536")
# Not equality any more, and the reason is worth writing down. This used to be
# exactly 24576, and it was: the arithmetic billed all 64 layers for cache,
# computed 16384, and a hand-entered measured floor pulled it back up to what
# the launch had actually served. With the cache billed to the 16 layers that
# hold one, and the recurrent state of the other 48 charged separately, the
# arithmetic reaches 24576 on its own and keeps going. What still has to hold
# is the thing the measurement proved: this launch served 24576 tokens, so
# offering less than that would be refusing a window somebody watched work.
check(dense_ceiling >= 24576,
      "the exact quantization that served 24576 tokens on 2026-08-22 is never "
      f"offered less than that: {dense_ceiling}")

# A model whose weights already exceed the cards asks for a ceiling that has
# no room for any cache at all, and it must answer the floor rather than a
# negative budget or a crash.
crowded = dict(served_at_24576, model_bytes=40 * 1024 ** 3)
check(cli_kaggle._context_ceiling(crowded) == cli_kaggle.MODEL_CONTEXT,
      "a model with no room left for cache answers the floor, not arithmetic")

# A URL that was published and never arrived is the same cost as one that was
# never published: the kernel bills either way. Measured on 2026-08-22, the
# follower is Python writing into a pipe, so it filled a block before flushing
# any of it and kept the last lines, the URL among them, inside the child.
follow_env = {}


def _follow_popen(command, **kwargs):
    follow_env.update(kwargs.get("env") or {})
    return _FakeLog(["TUNNEL_URL=https://unbuffered-one.trycloudflare.com\n"])


try:
    cli_kaggle.time.sleep = lambda _seconds: None
    cli_kaggle.select.select = lambda streams, _w, _x, _timeout=0: (
        [stream for stream in streams if stream._lines], [], [])
    with redirect_stdout(io.StringIO()):
        cli_kaggle.discover_tunnel_url(
            "/fake/kaggle", "owner/isaacli-gpu-buffered", timeout=60,
            popen_fn=_follow_popen, run_fn=queued_status,
            env={"HOME": "/fake/account-home", "KAGGLE_KEY": "secret"})
finally:
    cli_kaggle.time.sleep = original_sleep
    cli_kaggle.select.select = original_select
check(follow_env.get("PYTHONUNBUFFERED") == "1"
      and follow_env.get("HOME") == "/fake/account-home"
      and follow_env.get("KAGGLE_KEY") == "secret",
      "the log follower is unbuffered, and still speaks for the same account")

# ----------------------------------------------------------------------
# The wall ceiling: the kernel ends itself, and isaacli picks the number.
#
# Every brake before this one needed somebody alive to pull it. On 2026-08-23
# the window conducting a run was cut off at 23:23 and came back at 03:31, and
# the kernel billed for four hours for nobody, stopped only by the largest
# ceiling this program could ask for. These checks run the shutdown logic out
# of the rendered kernel against a ceiling of a fraction of a second, which is
# the whole mechanism exercised without a kernel and without any quota.
# ----------------------------------------------------------------------
ceiling_folder = root / "ceiling"
ceiling_folder.mkdir(parents=True, exist_ok=True)
ceiling_model = {
    "repo": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "file": "Q4_K_M/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
    "alias": "qwen3-coder-30b-a3b", "machine_shape": "NvidiaTeslaT4",
    "cuda_arch": "75", "gpu_count": 2}
cli_kaggle._render_kernel(
    ceiling_folder, "user/isaacli-gpu-ceiling", ceiling_model, "kkQ9-_ab",
    dataset_sources=[], session_seconds=5400)
ceiling_source = (ceiling_folder / "isaacli-gpu-ceiling.py").read_text(
    encoding="utf-8")
check("SESSION_SECONDS = 5400" in ceiling_source
      and "__SESSION_SECONDS__" not in ceiling_source,
      "the ceiling agreed at the push is what the kernel carries, not the maximum")


# Read out of the rendered kernel rather than repeated here: these two decide
# how early the kernel's own ceiling fires, and a copy of them in the checks
# would go on agreeing with a template that had changed.
_ceiling_constants = {
    name: int(re.search(rf"^{name} = (.+)$", ceiling_source, re.M).group(1)
              .replace("2 * 30", "60"))
    for name in ("CEILING_POLL_SECONDS", "CEILING_SHUTDOWN_SECONDS")
}


class _Child:
    """A server or tunnel that keeps running until it is told to stop.

    It also gives up on its own after a bounded number of polls. Without that,
    a kernel that has lost its ceiling loops forever and this check hangs
    instead of reporting, which is the failure mode that turned a reproved
    check into a wedged process on 2026-08-22. Ending by exhaustion produces
    the RuntimeError the kernel raises when a child exits, which is exactly
    what distinguishes it from the SystemExit the ceiling produces.
    """

    def __init__(self, patience=200):
        self.stopped = False
        self.patience = patience

    def poll(self):
        if self.stopped:
            return 0
        self.patience -= 1
        return 0 if self.patience <= 0 else None

    def terminate(self):
        self.stopped = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.stopped = True


class _Clockwork:
    """A clock that only moves when the kernel sleeps, so nothing waits here.

    The kernel's own waits are 10 and 30 seconds long, and a ceiling of two
    hours would take two hours of real time to reach. Driving the clock from
    the sleeps exercises the same arithmetic in milliseconds, and it also means
    a kernel that lost its ceiling reaches its ordinary one-hour deadline
    instead of hanging this check.
    """

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def run_ceiling(session_seconds, serving_answer, published=True, stamped=False,
                decodes=None):
    """Run the kernel's own shutdown logic against a clock we advance.

    `decodes` is what the server answers when asked how many decodes it has
    run: None is a server that will not say, which is the state the switch
    cannot watch, and a number is the counter the client's beat moves.
    """
    clock = _Clockwork()
    scope = {
        "time": clock, "subprocess": subprocess, "SystemExit": SystemExit,
        "SESSION_SECONDS": session_seconds,
        "SESSION_ENDS_AT": clock.monotonic() + session_seconds,
        "server": _Child(), "tunnel": _Child(),
        "IDLE_SECONDS": 300,
        "last_request": [clock.monotonic() if stamped else None],
        "last_request_lock": threading.Lock(),
        "serving": lambda: serving_answer,
        **_ceiling_constants,
        "decodes_served": lambda: decodes,
        "report_vram": lambda _moment: None,
        "phase": lambda _name, _detail="": None,
        "url": "https://ceiling.trycloudflare.com",
        "tunnel_url": ["https://ceiling.trycloudflare.com"
                       if published else None],
    }
    source = ceiling_source[ceiling_source.index("def ceiling_reached"):]
    ended = None
    screen = io.StringIO()
    try:
        with redirect_stdout(screen):
            exec(compile(source, "gpu-server-ceiling", "exec"), scope)
    except SystemExit as exit_code:
        ended = exit_code.code
    except RuntimeError as error:
        ended = error
    return ended, screen.getvalue(), scope


served_end, served_screen, served_scope = run_ceiling(120, True)
check(served_end == 0
      and served_scope["server"].stopped and served_scope["tunnel"].stopped
      and "[shutdown]" in served_screen and "ceiling" in served_screen,
      "a kernel serving past its agreed ceiling ends itself, saying so")

loading_end, loading_screen, loading_scope = run_ceiling(120, False)
check(loading_end == 0 and "while loading" in loading_screen
      and loading_scope["server"].stopped,
      "a load that runs past the ceiling stops billing too, not only a session")

# The switch that could never arm, and said nothing about it. Proved on
# 2026-09-08 against a real kernel: llama.cpp b10502 at its default verbosity
# printed nothing at all for six GET /v1/models, which is the shape of the
# client's own heartbeat, and for a chat completion printed seven `slot ...`
# lines instead. The word this switch greps for appears zero times in the 220
# lines of that session, so the brake was inert start to finish, not only
# during the load. The kernel now notices, because the readiness probe is one
# request it can be certain it answered.
inert_end, inert_screen, _inert = run_ceiling(120, True, decodes=None)
check("NOTE:" in inert_screen and "will not report how many decodes" in inert_screen,
      "a server that will not count its decodes leaves the switch blind, said out loud")
# The same path on a build that does log its requests: the note is a report of
# a real state, so it must be absent when that state is absent, or it is noise
# that teaches everyone to skip it.
armed_screen = run_ceiling(120, True, stamped=True, decodes=7)[1]
check("NOTE:" not in armed_screen,
      "a server that does count them draws no warning, so the note stays a report")

# The gap the 2026-09-08 kernel fell through, from the other side. A tunnel that
# comes up and never publishes leaves the client with no URL and no way to ask
# for anything, so the silence switch can never arm: the ceiling has to be
# polled here too, or this wait is the one place a kernel bills unattended.
unpublished_end, unpublished_screen, unpublished_scope = run_ceiling(
    120, True, published=False)
check(unpublished_end == 0 and "cloudflared published" in unpublished_screen
      and unpublished_scope["server"].stopped
      and unpublished_scope["tunnel"].stopped,
      "a tunnel that never publishes is ended by the ceiling, not billed out")


# Both sides of the ceiling carry the same figure, and on 2026-09-09 Kaggle's
# side won by four seconds: its log stops mid-sentence at 120 minutes and 4
# seconds, with no [shutdown] line, and the kernel ends CANCEL_ACKNOWLEDGED
# instead of COMPLETE. The two hours were spent as agreed and the record of why
# they ended is a gap, which is the part that matters, because the in-kernel
# brake is the only one of the two that writes down its reason. So it has to
# fire first, and by more than the time it can be asleep plus the time ending
# takes.
# Read with ast rather than with a regex: the expression spans two lines and
# holds a call of its own, so the first closing parenthesis a pattern finds
# belongs to time.monotonic() and not to the statement. The first attempt at
# this check matched exactly that and compared nothing.
_ceiling_deadline = next(
    (ast.unparse(node.value) for node in ast.walk(ast.parse(ceiling_source))
     if isinstance(node, ast.Assign)
     and any(getattr(target, "id", "") == "SESSION_ENDS_AT"
             for target in node.targets)),
    "")
_margin = (_ceiling_constants["CEILING_POLL_SECONDS"]
           + _ceiling_constants["CEILING_SHUTDOWN_SECONDS"])
check("- CEILING_POLL_SECONDS" in _ceiling_deadline
      and "- CEILING_SHUTDOWN_SECONDS" in _ceiling_deadline
      and _margin > _ceiling_constants["CEILING_POLL_SECONDS"],
      f"the kernel's own ceiling fires {_margin} s before the one Kaggle holds, "
      f"so the session that ends always says why it ended")

# And the margin has to be the periods it is derived from, not a number that
# drifted away from them. The serving loop sleeps one, and ending the session
# gives each of two children half the other.
check(f"time.sleep(CEILING_POLL_SECONDS)" in ceiling_source
      and "child.wait(timeout=CEILING_SHUTDOWN_SECONDS // 2)" in ceiling_source,
      "and the two periods it subtracts are the ones the loop and the shutdown "
      "actually use, read from the same constants")


class _StubbornChild(_Child):
    """A child that refuses to terminate, which must not keep the kernel alive."""

    def terminate(self):
        raise OSError("refused")


stubborn_scope_end = None
stubborn = _StubbornChild()
stubborn_source = ceiling_source[ceiling_source.index("def ceiling_reached"):]
stubborn_clock = _Clockwork()
stubborn_scope = {
    "time": stubborn_clock, "subprocess": subprocess, "SESSION_SECONDS": 120,
    "SESSION_ENDS_AT": stubborn_clock.monotonic() + 120,
    "IDLE_SECONDS": 300,
    "last_request": [None], "last_request_lock": threading.Lock(),
    "server": stubborn, "tunnel": _Child(), "serving": lambda: True,
    **_ceiling_constants,
    "decodes_served": lambda: 0,
    "report_vram": lambda _moment: None, "phase": lambda _name, _detail="": None, "url": "https://x.trycloudflare.com",
    "tunnel_url": ["https://x.trycloudflare.com"],
}
try:
    with redirect_stdout(io.StringIO()):
        exec(compile(stubborn_source, "gpu-server-ceiling", "exec"), stubborn_scope)
except SystemExit as exit_code:
    stubborn_scope_end = exit_code.code
check(stubborn_scope_end == 0 and stubborn.stopped,
      "a child that will not terminate is killed rather than left billing")

# The number the person agreed to has to reach Kaggle as well, because the
# kernel's own watch dies with the script and `-t` is the only thing left.
ceiling_pushes = []


def ceiling_push_run(command, check=False, capture_output=False, text=False,
                     env=None, **kwargs):
    parts = list(map(str, command))
    joined = " ".join(parts)
    if "kernels push" in joined:
        ceiling_pushes.append(parts)
    return push_run(command, check=check, capture_output=capture_output,
                    text=text, **kwargs)


chosen_seconds = cli_kaggle._choose_session_ceiling(
    lambda _prompt: "2", remaining_hours=21.01)
check(chosen_seconds == 2 * 3600,
      "the launch screen answers the ceiling in seconds, chosen not inherited")
# What the screen may promise is bounded by what the kernel can hold. It used to
# lead with the silence switch, saying that closing the terminal already stops
# the spending. Measured against a real kernel on 2026-09-08: llama.cpp b10502
# at its default verbosity logged nothing whatsoever for the GET the client's
# heartbeat is made of, and the line this switch greps for appears nowhere in
# that session at all, so the brake was inert start to finish. A brake that is promised and does not hold is
# worse than one that was never promised, because it is the one you stop
# checking.
_ceiling_screen = io.StringIO()
with redirect_stdout(_ceiling_screen):
    cli_kaggle._choose_session_ceiling(lambda _prompt: "1", remaining_hours=25.58)
_ceiling_text = " ".join(_ceiling_screen.getvalue().split())
# A launch this command pushes and walks away from is now gone in five minutes,
# because the beat that holds the switch open dies with the process that pushed
# it. That is the switch working, and it is also a way to lose a load somebody
# paid twenty minutes for, so the screen has to say it.
unheld_file = root / "unheld" / "config.json"
add_account(unheld_file)
unheld_answers = iter(["1", "1", "1", "n", "1", "y"])
unheld_out = io.StringIO()
original_discover = cli_kaggle.discover_tunnel_url
try:
    cli_kaggle.discover_tunnel_url = (
        lambda *args, **kwargs: "https://unheld.trycloudflare.com")
    with redirect_stdout(unheld_out):
        cli_kaggle.run_kaggle(
            input_fn=lambda _prompt: next(unheld_answers),
            run_fn=push_run, which_fn=lambda _name: "/fake/kaggle",
            config_file=unheld_file, home_dir=home)
finally:
    cli_kaggle.discover_tunnel_url = original_discover
unheld_text = " ".join(unheld_out.getvalue().split())
check(str(cli_kaggle.SESSION_IDLE_SECONDS // 60) in unheld_text
      and ("holding" in unheld_text or "segurando" in unheld_text),
      "a push that leaves nothing holding the kernel says so, on the screen that ends the launch")
check(str(cli_kaggle.SESSION_IDLE_SECONDS // 60) in _ceiling_text
      and str(cli_kaggle.HEARTBEAT_SECONDS) in _ceiling_text
      and "--stop" in _ceiling_text and "25.58" in _ceiling_text,
      "the ceiling screen names both brakes with the numbers the kernel is given")
cancelled_ceiling = cli_kaggle._choose_session_ceiling(
    lambda _prompt: str(len(cli_kaggle.SESSION_CEILING_HOURS) + 1))
check(cancelled_ceiling is None,
      "the last row of the ceiling screen is a way back out")
check(cli_kaggle._quota_remaining_hours(REAL_QUOTA_TABLE) is not None
      and cli_kaggle._quota_remaining_hours("nothing useful") is None,
      "the hours left are read from the quota table, and absence is not an error")

# The window must not outwait the kernel it launched. Discovery defaults to the
# maximum ceiling, and leaving that default would have it watching four hours
# for a URL from a kernel that ends itself after one.
discovery_timeouts = []
original_discover = cli_kaggle.discover_tunnel_url
discovery_file = root / "discovery-ceiling" / "config.json"
add_account(discovery_file)
# account, model, context, prepare assets?, ceiling (first rung), push
discovery_answers = iter(["1", "1", "1", "n", "1", "y"])
try:
    cli_kaggle.discover_tunnel_url = lambda *args, timeout=None, **kwargs: (
        discovery_timeouts.append(timeout)
        or (_ for _ in ()).throw(RuntimeError("stop after discovery")))
    with redirect_stdout(io.StringIO()):
        cli_kaggle.run_kaggle(
            input_fn=lambda _prompt: next(discovery_answers),
            run_fn=push_run, which_fn=lambda _name: "/fake/kaggle",
            config_file=discovery_file, home_dir=home)
finally:
    cli_kaggle.discover_tunnel_url = original_discover
check(discovery_timeouts == [cli_kaggle.SESSION_CEILING_HOURS[0] * 3600],
      "the window waits exactly as long as the kernel it agreed to, not longer")

# ----------------------------------------------------------------------
# The dead-man's switch: the kernel ends itself when the client goes quiet.
#
# The wall ceiling caps what a launch can cost. It does not shorten the case
# that happened: the window conducting the run was cut off while the kernel was
# serving, and the ceiling was the only thing that ever stopped it, four hours
# later. The kernel now watches llama-server's own request log, and the client
# beats on a timer for as long as its session is open. Everything the switch
# has to cover, from a closed terminal to a lost network to Ctrl+C, is the same
# event on this side: the beats stop.
#
# Driven against a clock the check advances, so a five-minute silence is
# exercised in milliseconds with no kernel and no quota.
# ----------------------------------------------------------------------
def run_idle(idle_seconds, beats, patience=200):
    """Run the kernel's shutdown logic with a client that beats, or stops.

    A beat is one decode, so on this side it is the server's own counter going
    up. That is the whole repair: the switch used to read a line of somebody
    else's log, which this build never writes, and now it reads a number that
    only ever increases.
    """
    clock = _Clockwork()
    stamped = [None]
    counter = [0]
    server = _Child(patience=patience)
    original_poll = server.poll

    def poll_and_maybe_beat():
        # `beats` decides whether the client is still there; a client that is
        # there sends a one token completion, and the server counts the decode.
        if beats(clock.monotonic()):
            counter[0] += 1
        return original_poll()

    server.poll = poll_and_maybe_beat
    scope = {
        "time": clock, "subprocess": subprocess,
        "SESSION_SECONDS": 10 ** 9,
        "SESSION_ENDS_AT": clock.monotonic() + 10 ** 9,
        "IDLE_SECONDS": idle_seconds,
        "last_request": stamped, "last_request_lock": threading.Lock(),
        "server": server, "tunnel": _Child(patience=patience),
        "serving": lambda: True, "decodes_served": lambda: counter[0],
        **_ceiling_constants,
        "report_vram": lambda _moment: None, "phase": lambda _name, _detail="": None,
        "url": "https://idle.trycloudflare.com",
        "tunnel_url": ["https://idle.trycloudflare.com"],
    }
    source = ceiling_source[ceiling_source.index("def ceiling_reached"):]
    ended, screen = None, io.StringIO()
    try:
        with redirect_stdout(screen):
            exec(compile(source, "gpu-server-idle", "exec"), scope)
    except SystemExit as exit_code:
        ended = exit_code.code
    except RuntimeError as error:
        ended = error
    return ended, screen.getvalue(), scope


# A client that keeps beating, with no inference traffic at all between beats:
# a user reading or thinking is not a user who left, and the timer is what
# tells those apart.
beating_end, beating_screen, _beating = run_idle(300, lambda _now: True)
# It ends here only because the stub children run out of patience, which is the
# kernel's "the model server or tunnel exited" path and exits 1. What proves the
# switch stayed unarmed is that the silence is not the reason given.
check(beating_end == 1 and "nothing has been asked" not in beating_screen,
      "a session whose client keeps beating is never ended for being idle")

# The same session, with the beats stopping partway: the terminal was closed,
# killed, cut off, or interrupted, which all look like this from here.
stop_after = [None]


def beats_then_stops(now):
    if stop_after[0] is None:
        stop_after[0] = now + 120
    return now <= stop_after[0]


silent_end, silent_screen, _silent = run_idle(300, beats_then_stops)
check(silent_end == 0 and "nothing has been asked" in silent_screen
      and "[shutdown]" in silent_screen,
      "a client that stops beating ends the kernel, and the log says why")

# The switch must not fire before it has proved it can see a request at all. A
# future llama.cpp whose log line reads differently would otherwise end a
# session that was paid for, and the wall ceiling already bounds that window.
unarmed_end, unarmed_screen, _unarmed = run_idle(300, lambda _now: False)
check(unarmed_end == 1 and "nothing has been asked" not in unarmed_screen,
      "a switch that has never seen a request cannot fire on the silence it never heard")

# The kernel only learns about requests from llama-server's own log, so that
# log has to reach it: piped, and passed through rather than swallowed.
check("stderr=subprocess.STDOUT" in ceiling_source
      and "watch_server_log" in ceiling_source
      and 'print(line, end="", flush=True)' in ceiling_source,
      "llama-server's log is read for requests and still printed in full")
check(f"IDLE_SECONDS = {cli_kaggle.SESSION_IDLE_SECONDS}" in ceiling_source,
      "the silence the kernel accepts is the one the client's beat is timed against")

# Piping turns llama-server's own C stdout from line buffered into block
# buffered, and a stamp that arrives a block late is a live session reading as
# idle. The kernel launches it under stdbuf for that reason, and when stdbuf is
# missing it says so and leaves the switch unarmed rather than arming it on
# timings it cannot trust. Run for real, with a stdbuf that is not there.
launch_source = ceiling_source[
    ceiling_source.index("line_buffered = ["):ceiling_source.index("cloudflared = ")]
launched = {}


def _fake_popen(command, **kwargs):
    launched["command"] = list(command)
    launched["kwargs"] = kwargs
    return SimpleNamespace(stdout=io.StringIO(""))


for stdbuf_exists, label in ((True, "present"), (False, "missing")):
    launch_scope = {
        "shutil": SimpleNamespace(
            which=lambda _name, found=stdbuf_exists: "/usr/bin/stdbuf" if found
            else None),
        "subprocess": SimpleNamespace(Popen=_fake_popen, STDOUT=subprocess.STDOUT,
                                      PIPE=subprocess.PIPE),
        "threading": threading, "watch_server_log": lambda _stream: None,
        "server_command": ["/fake/llama-server", "-m", "weights.gguf"],
        "server_env": {}, "SESSION_SECONDS": 3600,
        "phase": lambda _name, _detail="": None,
    }
    launch_screen = io.StringIO()
    with redirect_stdout(launch_screen):
        exec(compile(launch_source, "gpu-server-launch", "exec"), launch_scope)
    launched[label] = (list(launched["command"]), launch_screen.getvalue())

check(launched["present"][0][:3] == ["stdbuf", "-oL", "-eL"]
      and not launched["present"][1].startswith("NOTE:"),
      "the server is launched line buffered, so a request is stamped when it happens")
check(launched["missing"][0][0] != "stdbuf"
      and "NOTE:" in launched["missing"][1]
      and "only the 3600 s ceiling applies" in launched["missing"][1],
      "without stdbuf the switch is left unarmed and the kernel says so, not silently")

# The client half. It has to beat on a timer while the session is open, stop
# when the session ends, and be unable to outlive the interpreter, which is the
# whole dead-man property: a killed terminal cannot keep beating.
heartbeat_file = root / "heartbeat" / "config.json"
config.save({
    "language": "en", "default_profile": "kaggle-beat",
    "profiles": {"kaggle-beat": {
        "provider": "openai_compatible",
        "base_url": "https://beat.trycloudflare.com/v1",
        "model": "qwen38-27b", "credential": "beat-key"}},
}, heartbeat_file)
config.save_secret("beat-key", "a-real-key", heartbeat_file.with_name("secrets.json"))
beats_sent = []


def beat_urlopen(request, timeout=None):
    beats_sent.append((request.full_url, request.get_method(),
                       (request.data or b"").decode("utf-8")))
    return HealthyAnswer()


beat_thread = cli_kaggle.start_session_heartbeat(
    "kaggle-beat", heartbeat_file, urlopen_fn=beat_urlopen, interval=0.01)
deadline = time.monotonic() + 5
while len(beats_sent) < 3 and time.monotonic() < deadline:
    time.sleep(0.01)
beating_count = len(beats_sent)
check(beat_thread is not None and beat_thread.daemon and beating_count >= 3,
      "an open session beats on a timer, from a thread that cannot outlive the program")
# It used to be the same GET the reuse path probes with, and that GET is
# invisible from inside the kernel: measured against llama.cpp 10502, five of
# them left the log at the length it started and every counter in /metrics at
# zero, so the switch on the other side had never armed in its life. A beat has
# to be something the kernel can count, and the cheapest counted thing this
# server does is one decode of one token.
check(all(url.endswith("/v1/completions") and method == "POST"
          for url, method, _body in beats_sent),
      "a beat is a request the kernel on the other side can actually count")
_beat_body = json.loads(beats_sent[0][2]) if beats_sent else {}
check(_beat_body.get("max_tokens") == 1
      and _beat_body.get("cache_prompt") is False,
      "the beat costs one token, and refuses the cache that would stop it counting")

cli_kaggle.stop_session_heartbeat("kaggle-beat")
time.sleep(0.1)
settled = len(beats_sent)
time.sleep(0.2)
check(len(beats_sent) == settled,
      "a session that ended stops beating, so its kernel can go quietly")

# A beat that raises would take the session down with it, and the kernel
# already treats silence as the answer.
def exploding_urlopen(_request, timeout=None):
    beats_sent.append("boom")
    raise ValueError("the endpoint answered something unparseable")


exploding_thread = cli_kaggle.start_session_heartbeat(
    "kaggle-beat", heartbeat_file, urlopen_fn=exploding_urlopen, interval=0.01)
before_explosions = len(beats_sent)
time.sleep(0.2)
survived = exploding_thread.is_alive() and len(beats_sent) > before_explosions + 1
cli_kaggle.stop_session_heartbeat("kaggle-beat")
check(survived,
      "a beat that raises is noted and retried, never allowed to end the session")

# Both ways a session becomes usable have to start beating, and a kernel this
# program just pushed is the more exposed of the two: nobody has asked it
# anything yet, so nothing else would make a request against it and its silence
# would read as abandonment within minutes of a launch that just cost quota.
started_for = []
ended_for = []
original_start = cli_kaggle.start_session_heartbeat
original_stop = cli_kaggle.stop_session_heartbeat
wiring_file = root / "wiring" / "config.json"


def reset_wiring():
    """The record and its profile, fresh, because each call consumes them."""
    config.save({
        "language": "en", "default_profile": "kaggle-fresh",
        "profiles": {"kaggle-fresh": {
            "provider": "openai_compatible",
            "base_url": "https://fresh.trycloudflare.com/v1",
            "model": "qwen38-27b", "credential": "fresh-key"}},
        "kaggle": {"kernels": [{
            "slug": "owner/isaacli-gpu-fresh",
            "url": "https://fresh.trycloudflare.com",
            "profile": "kaggle-fresh", "model": "qwen38-27b",
            "account": "owner"}]},
    }, wiring_file)
    config.save_secret("fresh-key", "a-real-key",
                       wiring_file.with_name("secrets.json"))


try:
    cli_kaggle.start_session_heartbeat = lambda name, *a, **k: started_for.append(name)
    cli_kaggle.stop_session_heartbeat = lambda name: ended_for.append(name)
    with redirect_stdout(io.StringIO()):
        reset_wiring()
        reused_state = cli_kaggle.ensure_profile_session(
            "kaggle-fresh", config_file=wiring_file,
            urlopen_fn=answering_endpoint, pid=os.getpid())
        reset_wiring()

        def launch_that_saves(**kwargs):
            # What the real launch does on the way out, and the only part of it
            # this wiring depends on: the profile it saved becomes the default,
            # which is where the beat has to look for the endpoint to beat at.
            cli_kaggle.save_kaggle_profile(
                "https://relaunched.trycloudflare.com",
                "owner/isaacli-gpu-relaunched",
                {"alias": "qwen38-27b", "repo": "r/e", "file": "f.gguf"},
                "relaunched-key", wiring_file, account="owner")
            return 0

        relaunched_state = cli_kaggle.ensure_profile_session(
            "kaggle-fresh", input_fn=lambda _prompt: "y", config_file=wiring_file,
            urlopen_fn=dead_endpoint, run_kaggle_fn=launch_that_saves,
            pid=os.getpid())
        reset_wiring()
        failed_state = cli_kaggle.ensure_profile_session(
            "kaggle-fresh", input_fn=lambda _prompt: "y", config_file=wiring_file,
            urlopen_fn=dead_endpoint, run_kaggle_fn=lambda **kwargs: 1,
            pid=os.getpid())
finally:
    cli_kaggle.start_session_heartbeat = original_start
    cli_kaggle.stop_session_heartbeat = original_stop
check(reused_state == "live" and relaunched_state == "relaunched"
      and len(started_for) == 2 and started_for[0] == "kaggle-fresh"
      and started_for[1] is not None,
      "reusing a kernel and pushing a fresh one both start the beat")
check(failed_state == "failed" and len(started_for) == 2,
      "a launch that failed starts no beat, because there is nothing to beat at")

# Notebooks and datasets share one namespace per Kaggle account, so a kernel
# named after the dataset it publishes is refused by its own name, and it is
# refused only after the upload finishes: 15 GiB down and 16.5 GiB up before the
# answer. This is checked for every model the catalogue offers, and separately
# for every hand-written override, because the collision arrived through an
# override that did not carry the prefix the old derivation rewrote.
_collisions = []
for _model in cli_kaggle.prepared_models():
    _refs = cli_kaggle._asset_refs("someone", _model)
    _asset = _refs["model"].split("/", 1)[-1]
    _kernel = cli_kaggle._preparation_slug(_asset)
    if _kernel == _asset or _kernel == _refs["binary"].split("/", 1)[-1]:
        _collisions.append(_model.get("alias"))
for _alias, _override in cli_kaggle.MODEL_DATASET_SLUGS.items():
    if cli_kaggle._preparation_slug(_override) == _override:
        _collisions.append(_alias)
check(not _collisions,
      f"no preparation kernel is named after the asset it publishes: {_collisions}")
check(all(len(cli_kaggle._preparation_slug(slug)) <= cli_kaggle.DATASET_SLUG_LIMIT
          for slug in list(cli_kaggle.MODEL_DATASET_SLUGS.values())
          + ["isaacli-model-" + "x" * 80]),
      "the preparation kernel name stays inside the slug limit")

# The catalogue's n_layers is the number of layers that hold a KV cache, not the
# number of blocks. The two are the same for a dense model and are not for a
# hybrid one, and writing the block count there is how the 27B was offered a
# 48K ceiling while its cache only ever came from 16 of its 64 layers. A hybrid
# entry therefore has to say both, and has to say what the layers it just
# stopped billing for cache do hold, because dropping them and adding nothing
# back is the optimistic error that saves a profile which will not load.
_hybrid_shape = []
for _entry in cli_kaggle._load_model_candidates():
    _blocks = _entry.get("block_count")
    _caching = _entry.get("n_layers")
    _state = _entry.get("recurrent_bytes") or 0
    if _blocks is None:
        if _state:
            _hybrid_shape.append(
                f"{_entry['alias']}: recurrent state with no block_count")
        continue
    if not 0 < _caching < _blocks:
        _hybrid_shape.append(
            f"{_entry['alias']}: {_caching} caching of {_blocks} blocks")
    if _state <= 0:
        _hybrid_shape.append(
            f"{_entry['alias']}: {_blocks - _caching} layers with no cache and "
            f"no state sized for them")
check(not _hybrid_shape,
      f"every hybrid entry says both how many layers cache and what the rest "
      f"hold: {_hybrid_shape}")

# A looped model widens its layer count to its cache slots before llama.cpp
# spreads layers over the cards, so the even split put every weight of
# Inkling-2-Mini on the first T4 and the launch of 2026-12-17 died allocating
# 14891 MiB there. This replays llama.cpp's assignment (load_tensors at b13171:
# cumulative shares as float, a layer goes to the first card whose share is
# above layer / positions) on what the kernel is given, and asks where each
# physical block lands.
import struct as _struct


def _f32(value):
    return _struct.unpack("f", _struct.pack("f", value))[0]


def _llama_cards(split, positions, count):
    weights = ([float(part) for part in split.split(",")] if split
               else [1.0] * count)
    total, cumulative = 0.0, []
    for weight in weights:
        total = _f32(total + weight)
        cumulative.append(total)
    shares = [_f32(part / total) for part in cumulative]
    cards = []
    for layer in range(positions):
        point = _f32(float(layer) / positions)
        cards.append(next((card for card, share in enumerate(shares)
                           if share > point), count - 1))
    return cards


_looped = {
    "repo": "unsloth/Inkling-2-Mini-GGUF", "file": "Inkling-2-Mini-UD-Q4_K_M.gguf",
    "alias": "inkling", "machine_shape": "NvidiaTeslaT4", "cuda_arch": "75",
    "gpu_count": 2, "model_bytes": 16610544608, "kv_bytes": 536870912,
    "n_layers": 8, "n_kv_heads": 8, "head_dim": 128, "block_count": 24,
    "layer_visits": 2.0,
}
_split = cli_kaggle._tensor_split(_looped)
_cards = _llama_cards(_split, 48 + 1, 2)
check(cli_kaggle._needs_every_gpu(_looped)
      and _cards[:24].count(0) == 12 and _cards[:24].count(1) == 12
      and set(_cards[24:]) == {1},
      f"a looped model's 24 weighted blocks split 12/12 over two cards, "
      f"cache-only slots on the last: split {_split!r}, blocks on card 0 "
      f"{_cards[:24].count(0)}")
_even = _llama_cards("", 48 + 1, 2)
check(_even[:24].count(0) == 24,
      f"without the split llama.cpp's rule puts every block on card 0, which is "
      f"the failure this guards: {_even[:24].count(0)} of 24")
_flat = dict(_looped, layer_visits=1.0, block_count=64)
check(cli_kaggle._tensor_split(_flat) == ""
      and cli_kaggle._tensor_split(dict(_looped, machine_shape="NvidiaTeslaP100")) == "",
      "a model that is not looped, or one card, gets no tensor split")
with tempfile.TemporaryDirectory() as _loop_folder:
    cli_kaggle._render_kernel(Path(_loop_folder), "owner/isaacli-gpu-loop",
                              _looped, "key", dataset_sources=[])
    _loop_kernel = (Path(_loop_folder) / "isaacli-gpu-loop.py").read_text(encoding="utf-8")
    cli_kaggle._render_kernel(Path(_loop_folder), "owner/isaacli-gpu-flat",
                              _flat, "key", dataset_sources=[])
    _flat_kernel = (Path(_loop_folder) / "isaacli-gpu-flat.py").read_text(encoding="utf-8")
check(f'TENSOR_SPLIT = "{_split}"' in _loop_kernel
      and '"--tensor-split", TENSOR_SPLIT' in _loop_kernel
      and 'TENSOR_SPLIT = ""' in _flat_kernel,
      "the looped kernel passes its tensor split to llama-server, a flat one passes none")

if failures:
    print(f"\n{len(failures)} check(s) failed")
    raise SystemExit(1)
print("\nAll Kaggle checks passed")
