#!/usr/bin/env python3
"""Offline checks for live model discovery, exact resolution and fit gates."""
import http.client
import io
import json
import sys
import tempfile
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tool_harness"))

import model_discovery
import setup_ollama
import cli_kaggle


def engine_answer(key, which=lambda _name: "/usr/bin/ollama"):
    """The menu position of one engine, resolved by name.

    The engine screen is built from what the machine actually has, so its
    entries move when a machine gains or loses an engine. A check that answers
    it with a fixed number keeps passing while silently exercising a different
    engine, which is the kind of green that hides a regression. This asks the
    same function the screen asks.
    """
    entries, _notes = setup_ollama._detect_engines(
        setup_ollama.Translator("en"), which_fn=which)
    return str(next(index for index, (name, _label) in enumerate(entries, 1)
                    if name == key))


failures = []


def check(condition, description):
    print(f"[{'ok    ' if condition else 'FAILED'}] {description}")
    if not condition:
        failures.append(description)


# ------------------------------------------------------------------ geometry
#
# How many layers hold a KV cache, which is the number the whole fit
# calculation multiplies. Getting it wrong on a hybrid model overstated
# Qwen3.8-27B's footprint by 45% at a 49152 context; getting it wrong the other
# way, by handing the discount to a dense model, would offer four times the
# context a card can hold and only be discovered by a launch that fails. So
# both directions are checked, and the second one is the one that costs money.

# The real config.json of Qwen3.8-27B, read live on 2026-09-08.
HYBRID_CONFIG = {
    "num_hidden_layers": 64, "num_key_value_heads": 4, "head_dim": 256,
    "full_attention_interval": 4,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16,
    "linear_num_key_heads": 16, "linear_num_value_heads": 48,
    "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}
# The real config.json of Qwen/Qwen3-4B, a dense model, read the same day: it
# declares neither of the two fields. "The field is absent, so bill every
# layer" is the literal reading of what a dense model says about itself.
DENSE_CONFIG = {
    "num_hidden_layers": 36, "num_key_value_heads": 8, "hidden_size": 2560,
    "num_attention_heads": 32,
}

hybrid = model_discovery._geometry(HYBRID_CONFIG)
check(hybrid["n_layers"] == 16 and hybrid["block_count"] == 64,
      f"a hybrid model is billed for the 16 layers that cache, not all 64 "
      f"({hybrid['n_layers']} of {hybrid['block_count']})")
check(hybrid["recurrent_bytes"] == 598 * 1024 ** 2 + 512 * 1024,
      f"and the other 48 layers are charged their declared 598.50 MiB "
      f"({hybrid['recurrent_bytes'] / 1024 ** 2:.2f} MiB)")

dense = model_discovery._geometry(DENSE_CONFIG)
check(dense["n_layers"] == dense["block_count"] == 36,
      f"a dense model, which declares neither field, keeps the full bill "
      f"({dense['n_layers']} of {dense['block_count']})")
check(dense["recurrent_bytes"] == 0,
      "and holds no recurrent state, because it has no recurrent layers")
# Two independent gates stand between a dense model and the discount, and that
# is worth stating because it is what makes the dangerous direction safe.
# Breaking the layer count alone was planted and changed nothing: a dense model
# cannot size recurrent layers either, so the sizing gate refuses the discount
# on its own. It took breaking both at once to get a dense model discounted.
check(model_discovery._recurrent_bytes(DENSE_CONFIG, 27) is None,
      "a dense config can never size recurrent layers, so a misread layer "
      "count alone still cannot hand it the discount")

# Each of the two fields alone reaches the same 16, so a model that declares
# only one is not silently billed as dense.
only_types = model_discovery._geometry(
    {k: v for k, v in HYBRID_CONFIG.items() if k != "full_attention_interval"})
only_interval = model_discovery._geometry(
    {k: v for k, v in HYBRID_CONFIG.items() if k != "layer_types"})
check(only_types["n_layers"] == only_interval["n_layers"] == 16,
      "layer_types and full_attention_interval are read independently, and "
      "agree at 16")

# When they disagree the file is not understood, and an unclear file gets the
# pessimistic reading rather than the convenient one.
disagreeing = dict(HYBRID_CONFIG, full_attention_interval=2)
check(model_discovery._geometry(disagreeing)["n_layers"] == 32,
      "two readings that disagree take the larger, which bills more cache")

# A hybrid this program cannot size does not get the discount at all. Dropping
# 48 layers of cache while adding nothing back is the one error that ends in a
# profile that will not load.
unsizable = {k: v for k, v in HYBRID_CONFIG.items()
             if not k.startswith("linear_")}
blind = model_discovery._geometry(unsizable)
check(blind["n_layers"] == 64 and blind["recurrent_bytes"] == 0,
      f"a hybrid whose recurrent layers cannot be sized keeps the full bill "
      f"({blind['n_layers']} of {blind['block_count']})")


class FakeResponse:
    def __init__(self, payload=None, length=None, status=200):
        self.payload = payload
        self.status = status
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def read(self, _size=-1):
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


GB = 1024 ** 3
calls = []
repos = {
    "test/MoE-30B-GGUF": {
        "id": "test/MoE-30B-GGUF", "downloads": 10,
        "cardData": {"base_model": "source/MoE-30B"},
        "siblings": [{"rfilename": "moe-Q4_K_M.gguf"}],
    },
    "test/Dense-20B-GGUF": {
        "id": "test/Dense-20B-GGUF", "downloads": 999999,
        "cardData": {"base_model": "source/Dense-20B"},
        "siblings": [{"rfilename": "dense-Q4_K_M.gguf"}],
    },
    "test/Huge-GGUF": {
        "id": "test/Huge-GGUF", "downloads": 1,
        "cardData": {"base_model": "source/Huge"},
        "siblings": [{"rfilename": "huge-Q4_K_M.gguf"}],
    },
    # The catalogued Kaggle model, so the screens that offer its other
    # precisions can be exercised against the shelf it really has.
    "unsloth/Qwen3.8-27B-GGUF": {
        "id": "unsloth/Qwen3.8-27B-GGUF", "downloads": 500,
        "cardData": {"base_model": "Qwen/Qwen3.8-27B"},
        "siblings": [
            {"rfilename": "Qwen3.8-27B-UD-Q4_K_M.gguf"},
            {"rfilename": "Qwen3.8-27B-UD-Q6_K_L.gguf"},
            {"rfilename": "Qwen3.8-27B-UD-IQ4_XS.gguf"},
            {"rfilename": "Qwen3.8-27B-BF16-00001-of-00003.gguf"},
        ],
    },
}
configs = {
    "source/MoE-30B": {
        "num_hidden_layers": 48, "num_key_value_heads": 4,
        "head_dim": 128, "num_experts": 128, "num_experts_per_tok": 8,
    },
    "source/Dense-20B": {
        "num_hidden_layers": 40, "num_key_value_heads": 8, "head_dim": 128,
    },
    "source/Huge": {
        "num_hidden_layers": 64, "num_key_value_heads": 8, "head_dim": 128,
    },
    # The real config.json of this model, read live on 2026-09-08. It is hybrid,
    # and the fixture says so, because a fixture that quietly described it as
    # dense would let the discount go untested on the one model that needs it.
    "Qwen/Qwen3.8-27B": {
        "num_hidden_layers": 64, "num_key_value_heads": 4, "head_dim": 256,
        "full_attention_interval": 4,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16,
        "linear_num_key_heads": 16, "linear_num_value_heads": 48,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    },
}
sizes = {
    "moe-Q4_K_M.gguf": 18 * GB,
    "dense-Q4_K_M.gguf": 12 * GB,
    "huge-Q4_K_M.gguf": 40 * GB,
    "Qwen3.8-27B-UD-Q4_K_M.gguf": 16464440224,
    "Qwen3.8-27B-UD-Q6_K_L.gguf": 24193919904,
    "Qwen3.8-27B-UD-IQ4_XS.gguf": 14 * GB,
    "Qwen3.8-27B-BF16-00001-of-00003.gguf": 18 * GB,
}


# The live leaderboards, empty unless a check below fills them. Keyed by the
# dataset path; a value of None answers HTTP 500.
leaderboards = {}
eval_results = {}


def fake_urlopen(request, timeout=None):
    url = request.full_url
    calls.append((url, request.get_method(), timeout))
    if url.startswith(model_discovery.HF_ROOT + "/api/datasets/"):
        dataset = url.split("/api/datasets/", 1)[1].rsplit("/leaderboard", 1)[0]
        rows = leaderboards.get(dataset, [])
        if rows is None:
            raise urllib.error.HTTPError(url, 500, "fake", {}, None)
        return FakeResponse(rows)
    if "?expand[]=evalResults" in url:
        model_id = url.split("/api/models/", 1)[1].split("?", 1)[0]
        return FakeResponse({"id": model_id, "evalResults": eval_results.get(model_id, [])})
    if url.startswith(model_discovery.HF_API + "?filter=base_model"):
        base = urllib.parse.unquote(url.split("quantized%3A", 1)[1].split("&", 1)[0])
        return FakeResponse([{"id": repo} for repo, payload in repos.items()
                             if (payload.get("cardData") or {}).get("base_model") == base])
    if url.startswith(model_discovery.HF_API + "?"):
        return FakeResponse([
            {"id": "test/Dense-20B-GGUF", "downloads": 999999},
            {"id": "test/MoE-30B-GGUF", "downloads": 10},
        ])
    prefix = model_discovery.HF_API + "/"
    if url.startswith(prefix):
        if url[len(prefix):] not in repos:
            raise urllib.error.HTTPError(url, 404, "fake", {}, None)
        return FakeResponse(repos[url[len(prefix):]])
    if url.endswith("/config.json"):
        repo = url.split("huggingface.co/", 1)[1].split("/resolve/", 1)[0]
        if repo not in configs:
            raise urllib.error.HTTPError(url, 404, "fake", {}, None)
        return FakeResponse(configs[repo])
    if request.get_method() == "HEAD":
        return FakeResponse(length=sizes[url.rsplit("/", 1)[-1]])
    raise AssertionError(f"unexpected fake URL {url}")


catalog = setup_ollama.MODEL_CATALOG_PATH
discovered, discovery_errors = model_discovery.discover_models(
    catalog, urlopen_fn=fake_urlopen,
)
by_repo = {item["repo"]: item for item in discovered}
# The search answers Dense first and MoE second, and the MoE reads a tenth of
# the bytes per token. Ordering by that would put the cheap model on top, which
# is a recommendation whether it means to be one or not. Speed and capability
# point opposite ways here, and the ordering must not quietly pick speed.
check(not discovery_errors and [item["repo"] for item in discovered] == [
    "test/Dense-20B-GGUF", "test/MoE-30B-GGUF",
], "discovery keeps the source order instead of promoting the cheapest model")
check(by_repo["test/MoE-30B-GGUF"]["active_ratio"] == 8 / 128
      and by_repo["test/Dense-20B-GGUF"]["active_ratio"] == 1.0,
      "MoE active ratio comes from config.json while a dense model uses 1.0")
check(all(timeout and timeout <= model_discovery.DEFAULT_TIMEOUT
          for _url, _method, timeout in calls),
      "every Hugging Face request has a finite timeout")
check(by_repo["test/MoE-30B-GGUF"]["benchmark"] == ""
      and by_repo["test/MoE-30B-GGUF"]["benchmark_source"] is None,
      "an uncurated model reports no public accepted score instead of inventing one")


# A model released next month reaches the list through the live leaderboards,
# not through somebody typing it into the catalogue. Its owner's GGUF declares
# no base model (as ornith-ai's does), a 400B model is never resolved for a
# 12 GiB machine, and the score keeps its owner, source and harness note.
repos["source/Leader-9B-GGUF"] = {
    "id": "source/Leader-9B-GGUF", "downloads": 5,
    "siblings": [{"rfilename": "Leader-9B-Q4_K_M.gguf"}],
}
configs["source/Leader-9B"] = {
    "num_hidden_layers": 32, "num_key_value_heads": 4, "head_dim": 128,
}
sizes["Leader-9B-Q4_K_M.gguf"] = int(5.4 * GB)
leader_source = {"url": "https://huggingface.co/source/Leader-9B", "name": "Model Card"}
leaderboards.update({
    "SWE-bench/SWE-bench_Verified": [
        {"modelId": "source/Giant-400B", "value": 90.0, "num_parameters": 400e9,
         "author": {"fullname": "Giant"}, "source": {"url": "https://x", "name": "Model Card"}},
        {"modelId": "source/Leader-9B", "value": 70.6, "num_parameters": 9.7e9,
         "author": {"fullname": "Source Org"}, "source": leader_source},
        {"modelId": "source/Dense-20B", "value": 60.0, "num_parameters": 1_469_680,
         "author": {"fullname": "Dense Org"}, "source": {"url": "https://y", "name": "Model Card"}},
    ],
    "ScaleAI/SWE-bench_Pro": [
        {"modelId": "source/Leader-9B", "value": 47.5, "num_parameters": 9.7e9,
         "author": {"fullname": "Source Org"}, "source": leader_source},
    ],
})
eval_results["source/Leader-9B"] = [{"data": {
    "dataset": {"id": "SWE-bench/SWE-bench_Verified"}, "value": 70.6,
    "notes": "OpenHands harness, 256K context"}}]
calls.clear()
led, led_errors = model_discovery.discover_models(
    catalog, urlopen_fn=fake_urlopen, memory_bytes=11 * GB)
leader = led[0] if led else {}
check(leader.get("repo") == "source/Leader-9B-GGUF"
      and leader.get("scores") == {"swebench_verified": 70.6, "swebench_pro": 47.5}
      and leader.get("benchmark_owner") == "Source Org"
      and leader.get("self_reported") is True
      and leader.get("benchmark_source") == leader_source["url"]
      and "OpenHands harness" in leader.get("benchmark", ""),
      f"a leaderboard model leads the list with its scores, owner, source and harness ({leader}, {led_errors})")
check("Source Org" in model_discovery.ranking_cell(leader),
      f"and its row names the owner ({model_discovery.ranking_cell(leader)})")
check(not any(item["repo"] == "test/Dense-20B-GGUF" and item.get("self_reported") for item in led)
      and any("Dense-20B-GGUF" in error and "GiB" in error for error in led_errors),
      f"a leaderboard model that declares too few parameters is still dropped by its real file size ({led_errors})")
check(not any("Giant" in url for url, _m, _t in calls),
      "a leaderboard model whose weights cannot fit the memory is never resolved")
check([item["repo"] for item in led][1:] == ["test/Dense-20B-GGUF", "test/MoE-30B-GGUF"],
      "the GGUF search still follows the leaderboard models")
# The live score passes only to a plain quantization of the model that was run.
repos["someone/Leader-9B-Uncensored-GGUF"] = {
    "id": "someone/Leader-9B-Uncensored-GGUF", "downloads": 9,
    "cardData": {"base_model": "source/Leader-9B"},
    "siblings": [{"rfilename": "Leader-9B-Q4_K_M.gguf"}],
}
uncensored = model_discovery.resolve_hf_model(
    "someone/Leader-9B-Uncensored-GGUF", catalog_path=catalog,
    urlopen_fn=fake_urlopen,
    live_evidence=model_discovery._live_evidence(
        {"model_id": "source/Leader-9B", "scores": {"swebench_verified": 70.6},
         "sources": {"swebench_verified": leader_source["url"]}, "owner": "Source Org"}))
check(uncensored["scores"] == {} and not uncensored["self_reported"],
      f"a modified build of a leaderboard model does not inherit its score ({uncensored['scores']})")
leaderboards["SWE-bench/SWE-bench_Verified"] = None
leaderboards["ScaleAI/SWE-bench_Pro"] = None
down, down_errors = model_discovery.discover_models(
    catalog, urlopen_fn=fake_urlopen, memory_bytes=12 * GB)
check([item["repo"] for item in down] == ["test/Dense-20B-GGUF", "test/MoE-30B-GGUF"]
      and len(down_errors) == 2 and all("500" in error for error in down_errors),
      f"leaderboards that cannot be reached leave the GGUF list and say why ({down_errors})")
leaderboards.clear()

# A model split into shards was sized by its first shard (36 GiB for a
# 240 GiB model) and would be fetched as one file. Refused, with the reason.
repos["test/Split-GGUF"] = {
    "id": "test/Split-GGUF", "cardData": {"base_model": "source/Dense-20B"},
    "siblings": [{"rfilename": "split-Q4_K_M-00001-of-00002.gguf"},
                 {"rfilename": "split-Q4_K_M-00002-of-00002.gguf"}],
}
sizes["split-Q4_K_M-00001-of-00002.gguf"] = 36 * GB
try:
    model_discovery.resolve_hf_model("test/Split-GGUF", catalog_path=catalog,
                                     urlopen_fn=fake_urlopen)
    split_refusal = "resolved"
except model_discovery.DiscoveryError as error:
    split_refusal = str(error)
check("00001-of-00002" in split_refusal and "shard" in split_refusal,
      f"a split GGUF is refused with the reason, not sized by its first shard ({split_refusal})")

# A weight on Xet storage answers HEAD with a 302 whose target, followed, says
# HTTP 400. The size is on the 302 itself.
def xet_head(request, timeout=None):
    raise urllib.error.HTTPError(request.full_url, 302, "Found",
                                 {"X-Linked-Size": "244309803808"}, None)


def refused_head(request, timeout=None):
    raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)


try:
    xet_size = model_discovery._content_length(
        "https://huggingface.co/x/y/resolve/main/a.gguf", urlopen_fn=xet_head)
except model_discovery.DiscoveryError as error:
    xet_size = str(error)
check(xet_size == 244309803808,
      f"a file size is read from the redirect Hugging Face answers, not from where it points ({xet_size})")
try:
    model_discovery._content_length("https://huggingface.co/x/y/resolve/main/a.gguf",
                                    urlopen_fn=refused_head)
    refused_size = "no error"
except model_discovery.DiscoveryError as error:
    refused_size = str(error)
check("400" in refused_size,
      f"a refused size request still fails with its code ({refused_size})")

original_local_vram = model_discovery.local_vram
try:
    model_discovery.local_vram = lambda: (4096, 1)
    huge_out = io.StringIO()
    with redirect_stdout(huge_out):
        refused = setup_ollama._resolve_custom_ollama(
            "hf.co/test/Huge-GGUF:Q4_K_M", lambda _prompt: "no",
            catalog, fake_urlopen,
        )
    shown = huge_out.getvalue()
    check(refused is None and "Fits: no" in shown and "Weights 40.00 GiB" in shown
          and "KV cache at 16K" in shown and "total" in shown,
          "a named model that does not fit shows the numbers and is not installed")
finally:
    model_discovery.local_vram = original_local_vram


class FakeClient:
    def __init__(self):
        self.installed = []

    def models(self):
        return [{"name": item} for item in self.installed]

    def show(self, model):
        return {
            "capabilities": ["completion", "tools"],
            "model_info": {"test.context_length": 32768},
        }


original_client = setup_ollama.OllamaLocal
original_which = setup_ollama.shutil.which
original_server = setup_ollama._ensure_server
original_download = setup_ollama._download_model
original_other = setup_ollama._choose_other_ollama
downloads = []
client = FakeClient()
reference = "hf.co/test/MoE-30B-GGUF:Q4_K_M"
try:
    setup_ollama.OllamaLocal = lambda: client
    setup_ollama.shutil.which = lambda _name: "/usr/bin/ollama"
    setup_ollama._ensure_server = lambda *_args: ("test", None)

    def choose_other(input_fn, tr):
        model_discovery.local_vram = lambda: (32768, 2)
        return setup_ollama._resolve_custom_ollama(
            reference, input_fn, catalog, fake_urlopen,
        )

    def download(executable, model, tr=None):
        downloads.append((executable, model))
        client.installed.append(model)

    setup_ollama._choose_other_ollama = choose_other
    setup_ollama._download_model = download
    # Language, the onboarding task skipped, the engine, the "other model"
    # entry, then the download confirmation. The engine is answered by name
    # rather than by position: the menu is built from what the machine has, so
    # a fixed number would quietly start meaning a different engine.
    # The "other model" row is found by name too: it sits below the curated
    # list, so every curated model added moves it.
    _tr = setup_ollama.Translator("pt-BR")
    _live = setup_ollama._resolve_live
    setup_ollama._resolve_live = lambda *_a, **_k: None
    try:
        _machine, _line = setup_ollama._machine_profile(_tr)
        _menu = setup_ollama.model_menu(
            setup_ollama._resolved_local_catalog(None, _machine, _tr), set(),
            setup_ollama.config.empty_config(), _tr, setup_ollama._row_machine(_machine))
    finally:
        setup_ollama._resolve_live = _live
    other_answer = str([entry for entry in _menu["entries"]
                        if entry is not None].index("__other__") + 1)
    answers = iter(["1", "4", engine_answer("ollama"), other_answer, "1", "1"])
    with redirect_stdout(io.StringIO()):
        code = setup_ollama.run_setup(
            lambda _prompt="": next(answers),
            config_file=Path(tempfile.mkdtemp()) / "config.json",
        )
    check(code == 0 and downloads == [("/usr/bin/ollama", reference)],
          "a fitting exact Ollama reference reaches ollama pull unchanged")
finally:
    model_discovery.local_vram = original_local_vram
    setup_ollama.OllamaLocal = original_client
    setup_ollama.shutil.which = original_which
    setup_ollama._ensure_server = original_server
    setup_ollama._download_model = original_download
    setup_ollama._choose_other_ollama = original_other


def offline(_request, timeout=None):
    raise urllib.error.URLError("network disabled by test")


# A cause printed just before a screen is drawn lands on the page the alternate
# screen replaces, so it has to arrive on the screen itself. The recorder keeps
# the title the selector was handed, which is the only thing the user reads.
screens = []
original_ui_select = setup_ollama.terminal_ui.select
try:
    setup_ollama.terminal_ui.select = lambda title, options, **kwargs: (
        screens.append((title, options)) or len(options) - 1)
    offline_out = io.StringIO()
    with redirect_stdout(offline_out):
        result = setup_ollama._choose_other_ollama(
            lambda _prompt="": "", setup_ollama.Translator("en"), catalog, offline,
        )
    offline_title = screens[-1][0]

    # A single candidate that fails explains a shorter list and nothing else, so
    # it goes to --debug rather than onto a screen about choosing a model.
    original_discover_noise = model_discovery.discover_models
    try:
        model_discovery.discover_models = lambda *_a, **_k: (
            [{"name": "Something", "benchmark": "none", "model_bytes": GB}],
            ["test/Repo-GGUF: no Q4_K_M file was found"])
        with redirect_stdout(io.StringIO()) as quiet_out:
            setup_ollama._choose_other_ollama(
                lambda _prompt="": "", setup_ollama.Translator("en"), catalog, offline)
    finally:
        model_discovery.discover_models = original_discover_noise
finally:
    setup_ollama.terminal_ui.select = original_ui_select

check(result is None and "network disabled by test" in offline_title
      and len(setup_ollama.LOCAL_CATALOG) == 9,
      "discovery that returned nothing puts the cause on the screen, not behind it")
check("Q4_K_M" not in screens[-1][0] and "Q4_K_M" not in quiet_out.getvalue()
      and len(screens[-1][1]) == 3,
      "one failed candidate explains a shorter list in --debug, not on the screen")


original_discover = model_discovery.discover_models
try:
    model_discovery.discover_models = lambda *_args, **_kwargs: ([], [])
    kaggle_answers = iter([
        str(len(cli_kaggle.models_for_accelerator("NvidiaTeslaT4")) + 1),
        "https://huggingface.co/test/MoE-30B-GGUF/blob/main/moe-Q4_K_M.gguf",
    ])
    with redirect_stdout(io.StringIO()):
        kaggle_model = setup_ollama._dynamic_kaggle_selector(
            lambda _prompt="": next(kaggle_answers), catalog, fake_urlopen,
        )
    folder = Path(tempfile.mkdtemp())
    # Through the function the launch runs. The wrapper this used to call sat
    # in setup_ollama, pinned `dataset_sources` to empty and was reached by no
    # user path, so a kernel rendered by the launch and a kernel rendered here
    # were two different calls with nothing keeping them equal.
    import cli_kaggle

    cli_kaggle._render_kernel(
        folder, "tester/dynamic-model", kaggle_model, "secret",
        dataset_sources=[],
    )
    metadata = json.loads((folder / "kernel-metadata.json").read_text())
    generated = (folder / "dynamic-model.py").read_text()
    check(kaggle_model["repo"] == "test/MoE-30B-GGUF"
          and kaggle_model["file"] == "moe-Q4_K_M.gguf"
          and kaggle_model["model_bytes"] == 18 * GB,
          "an exact Kaggle GGUF reaches the launch path with resolved values")
    check(metadata["machine_shape"] == "NvidiaTeslaT4"
          and metadata["dataset_sources"] == []
          and f'MODEL_REPO = "{kaggle_model["repo"]}"' in generated
          and f'MODEL_FILE = "{kaggle_model["file"]}"' in generated,
          "the dynamic Kaggle kernel is self-contained and uses the exact HF file URL")

    # The Kaggle screen is the same screen as the local one and has to be drawn
    # the same way. Replacing the selector with a recorder is what proves it: a
    # screen that goes back to print plus input never reaches it. The declared
    # task decided this order, so the ruler it used belongs on it, and a list
    # ordered by an unstated rule reads as an arbitrary one.
    import cli_kaggle

    drawn = []
    original_select = cli_kaggle.terminal_ui.select
    try:
        cli_kaggle.terminal_ui.select = lambda title, options, **kwargs: (
            drawn.append((title, options)) or next(
                (row for row, option in enumerate(options)
                 if "Qwen3.8-27B" in option), 0))
        with redirect_stdout(io.StringIO()):
            task_model = setup_ollama._dynamic_kaggle_selector(
                lambda _prompt="": "1", catalog, fake_urlopen,
                onboarding_task="fix_bug",
                saved_models=[{
                    **next(item for item in json.loads(
                        Path(catalog).read_text(encoding="utf-8"))["kaggle"]
                        if item["alias"] == "qwen38-27b"),
                    "file": "Qwen3.8-27B-UD-Q6_K_L.gguf",
                    "alias": "saved-qwen38-q6",
                    "model_bytes": 24193919904,
                }],
            )
    finally:
        cli_kaggle.terminal_ui.select = original_select
    ruler = model_discovery.text("onboarding.task.ruler.fix_bug")
    # Every row on this screen reads T4 x2, because that is what it assigns, so
    # the explanation above them must not promise a smaller accelerator.
    check(cli_kaggle.ACCELERATORS["NvidiaTeslaT4"]["column"] in drawn[0][0]
          and "P100" not in drawn[0][0]
          and not any("P100" in option for option in drawn[0][1]),
          "the screen describes the accelerator it actually requests")
    check(all("\n" not in option for option in drawn[0][1])
          and drawn[0][1][-1] == model_discovery.text("model.discovery.exact"),
          "the Kaggle discovery screen is drawn by the shared selector too")
    check(sum("Qwen3.8-27B" in option for option in drawn[0][1]) == 1
          and not any("Q4_K_M" in option or "Q6_K_L" in option
                      for option in drawn[0][1] if "Qwen3.8-27B" in option),
          "the model screen has one quantization-free row per HF repository")
    check(model_discovery.text("model.table.size") not in drawn[0][0]
          and model_discovery.text("model.table.tps") not in drawn[0][0],
          "size and throughput wait for the quantization screen too")
    # Choosing the model and choosing how much of it to keep are two questions.
    # The second one only exists because the repository publishes more than one
    # file, and a split weight is not one of the answers: its Content-Length is
    # one part, so offering it would misstate both fit and speed.
    check(len(drawn) == 2 and "IQ4_XS" in " ".join(drawn[1][1])
          and not any("00001-of-00003" in option for option in drawn[1][1])
          and task_model["file"] == "Qwen3.8-27B-UD-Q6_K_L.gguf",
          "the other precisions of the chosen model are offered, split files aside")
    check(ruler in drawn[0][0],
          "the screen names the public ruler that decided the order it shows")

    huge_answers = iter([
        str(len(cli_kaggle.models_for_accelerator("NvidiaTeslaT4")) + 1),
        "https://huggingface.co/test/Huge-GGUF/blob/main/huge-Q4_K_M.gguf",
        "no",
    ])
    refused_kaggle = False
    try:
        with redirect_stdout(io.StringIO()):
            setup_ollama._dynamic_kaggle_selector(
                lambda _prompt="": next(huge_answers), catalog, fake_urlopen,
            )
    except RuntimeError:
        refused_kaggle = True
    check(refused_kaggle,
          "a Kaggle model that exceeds T4 x2 does not reach kernel rendering silently")
finally:
    model_discovery.discover_models = original_discover


# ----------------------------------------------------------------------
# Ordering by the ruler the declared task selects.
# ----------------------------------------------------------------------
kaggle_catalog = json.loads(Path(catalog).read_text(encoding="utf-8"))["kaggle"]
curated = [item["alias"] for item in kaggle_catalog]

check([item["alias"] for item in model_discovery.order_for_task(kaggle_catalog, None)]
      == curated,
      "no declared task leaves the curated order exactly as it is")
check([item["alias"] for item in
       model_discovery.order_for_task(kaggle_catalog, "unknown_task")] == curated,
      "a task with no ruler does not silently invent an ordering")

# Devstral scores 53.6 on SWE-bench Verified and Qwen3.8-27B scores 61.7 on
# SWE-bench Pro. Pro is the harder set, so ranking Verified above it because
# Verified is the preferred ruler would demote the stronger model while looking
# rigorous. Scores are only ever compared inside one ruler.
fix_order = [item["alias"] for item in
             model_discovery.order_for_task(kaggle_catalog, "fix_bug")]
check(fix_order.index("qwen38-27b") < fix_order.index("devstral-small-2507"),
      "scores from different rulers are not compared against each other")
check(fix_order[-1] == "qwen3-coder-30b-a3b",
      "a model with no score on the chosen ruler falls to the end, not out of the list")
check(sorted(fix_order) == sorted(curated),
      "ordering for a task keeps every model in the list")

build_order = [item["alias"] for item in
               model_discovery.order_for_task(kaggle_catalog, "build_new")]
# The first ruler with a model on it leads, strongest first, and the models
# scored only on the next ruler follow in the same way.
check(build_order[0] == "muse-glimmer-1-5-30b"
      and build_order.index("qwen4-35b-a3b") < build_order.index("qwen38-27b")
      < build_order.index("qwen3-30b-a3b-2507"),
      "build_new promotes the models scored on its rulers, best ruler first")

# Inside one ruler the number does decide, and the curated order does not
# override it: the lower score is listed first in the catalog on purpose here.
same_ruler = [
    {"alias": "weaker", "scores": {"swebench_verified": 20.0}},
    {"alias": "stronger", "scores": {"swebench_verified": 70.0}},
]
check([item["alias"] for item in
       model_discovery.order_for_task(same_ruler, "fix_bug")]
      == ["stronger", "weaker"],
      "two models on the same ruler are ordered by that ruler's score")

# The local list is where the declared task was asked about and then did
# nothing, because all five entries carried an empty score. Asking a question,
# announcing the ruler and producing the identical list is worse than not
# asking. What is checked is the effect on the list the user actually sees.
local_catalog = json.loads(Path(catalog).read_text(encoding="utf-8"))["local"]
local_curated = [item["reference"] for item in local_catalog]


def local_order(task):
    return [item["reference"]
            for item in model_discovery.order_for_task(local_catalog, task)]


check(any(item["scores"] for item in local_catalog)
      and all(item["benchmark_source"] for item in local_catalog if item["scores"])
      and all(not item["scores"] for item in local_catalog
              if not item["benchmark_source"]),
      "a local model with a score cites where it comes from, and none has a loose number")
check(local_order(None) == local_curated
      and local_order("explain_code") != local_curated
      and local_order("fix_bug") != local_curated,
      "the declared task really reorders the local list, not only the Kaggle one")
# Facts about the data, pinned so the next catalogue edit that changes them is
# a visible change, not a silent one. Since 2026-12-17 every task leads with an
# Artificial Analysis ruler: K2-Horizon-7B and MiniCPM5 tie on the
# Intelligence Index (11) but not on Terminal-Bench 4.1 (1.0 against 0.0), so
# fixing puts K2 second and explaining puts MiniCPM5 second. Ornith-1.5-9B
# publishes SWE-bench but neither Aider nor LiveCodeBench, so it is still last
# when building.
nanbeige = "hf.co/Nanbeige/Nanbeige4.3-3B-GGUF:Q4_K_M"
check(local_order("fix_bug") != local_order("build_new")
      and all(local_order(task)[0] == nanbeige
              for task in ("fix_bug", "build_new", "explain_code"))
      and local_order("fix_bug")[1] == "hf.co/IFM/K2-Horizon-7B-GGUF:Q4_K_M"
      and local_order("explain_code")[1] == "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M"
      and local_order("build_new")[-1] == "hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M"
      and local_order("explain_code") != local_order("fix_bug"),
      "reading code selects a different local order than fixing or building does")
check(model_discovery._select_gguf(
          ["Mellum-Q4_K_M.gguf", "mtp/Mellum-MTP-Q4_K_M.gguf"], "Q4_K_M")
      == "Mellum-Q4_K_M.gguf",
      "a precision matching a root file and a subfolder variant picks the root file")
try:
    model_discovery._select_gguf(["a/X-Q4_K_M.gguf", "b/X-Q4_K_M.gguf"], "Q4_K_M")
    two_variants = None
except model_discovery.DiscoveryError as error:
    two_variants = str(error)
check(two_variants is not None,
      "two subfolder variants and no root file are still refused as ambiguous")
ranked = model_discovery.order_for_task(local_catalog, "fix_bug")
check(next(iter(ranked[0]["scores"])) == "aa_terminal_bench"
      and "Terminal-Bench 9.6" in model_discovery.ranking_cell(ranked[0])
      and next(iter(local_catalog[0]["scores"])) == "aa_intelligence",
      "the row shows the score that placed it, without changing the catalogue entry")

check(model_discovery.matched_ruler(
          {"scores": {"gpqa_diamond": 89.2}}, "explain_code") == "gpqa_diamond"
      and model_discovery.matched_ruler({"scores": {}}, "fix_bug") is None,
      "the ruler a model is judged by is reported, or None when it has no score")


# ----------------------------------------------------------------------
# A modified build does not inherit the score of the model it was built from.
#
# Seen on screen against the live API: an uncensored rebuild of Qwen3.8-27B
# declared the official model as its base and was listed with the official
# model's LiveCodeBench, GPQA and SWE-bench numbers, none of which had ever
# been measured on it.
# ----------------------------------------------------------------------
catalogued = next(
    item for item in json.loads(Path(catalog).read_text(encoding="utf-8"))["kaggle"]
    if item.get("benchmark_source")
)
official_gguf = catalogued["repo"]
official_upstream = "/".join(
    catalogued["benchmark_source"].split("huggingface.co/")[1].split("/")[:2])
derivative = f"someone/{official_upstream.split('/')[-1]}-Uncensored-GGUF"
attribution_repos = {
    official_gguf: {
        "id": official_gguf,
        "cardData": {"base_model": official_upstream},
        "siblings": [{"rfilename": "official-Q4_K_M.gguf"}],
    },
    derivative: {
        "id": derivative,
        "cardData": {"base_model": official_upstream},
        "siblings": [{"rfilename": "derivative-Q4_K_M.gguf"}],
    },
}


def attribution_urlopen(request, timeout=None):
    url = request.full_url
    prefix = model_discovery.HF_API + "/"
    if url.startswith(prefix):
        return FakeResponse(attribution_repos[url[len(prefix):]])
    if url.endswith("/config.json"):
        return FakeResponse({
            "num_hidden_layers": 64, "num_key_value_heads": 4, "head_dim": 256,
        })
    if request.get_method() == "HEAD":
        return FakeResponse(length=16 * GB)
    raise AssertionError(f"unexpected fake URL {url}")


official = model_discovery.resolve_hf_model(
    official_gguf, catalog_path=catalog, urlopen_fn=attribution_urlopen)
modified = model_discovery.resolve_hf_model(
    derivative, catalog_path=catalog, urlopen_fn=attribution_urlopen)
check(official["scores"] == catalogued["scores"] and official["scores"],
      "a plain requantization of the catalogued model keeps its published score")
check(modified["scores"] == {}
      and modified["benchmark"] == "",
      "a modified build reports no public score instead of borrowing the original's")
check(modified["n_layers"] == official["n_layers"],
      "the modified build still reads its geometry from the base architecture")
check(model_discovery._is_plain_quantization("unsloth/Model-X-GGUF", "org/Model-X")
      and not model_discovery._is_plain_quantization(
          "someone/Model-X-abliterated-GGUF", "org/Model-X")
      and not model_discovery._is_plain_quantization("unsloth/Model-X-GGUF", None),
      "only a name that adds nothing but the format counts as the same weights")
check(all(model_discovery._is_plain_quantization(name, "Org/Model-X") for name in (
          "bartowski/Org_Model-X-GGUF", "me/Model-X-Q4_K_M-GGUF", "me/Model-X-i1-GGUF",
          "me/Model-X-F16-GGUF", "me/Model-X-UD-IQ2_XS-GGUF"))
      and not any(model_discovery._is_plain_quantization(name, "Org/Model-X") for name in (
          "bartowski/Other_Model-X-GGUF", "me/Model-X-Uncensored-Q4_K_M-GGUF",
          "me/Model-X-MTP-GGUF", "me/Model-X-V2-GGUF")),
      "the owner in front and the precision after are packaging; other words are not")


# ----------------------------------------------------------------------
# What a list of suggestions accepts.
#
# The first real use put `Qwen3.8-27B-Uncensored` and `-OBLITERATED` on a
# screen titled recommendation. The rule is not a list of forbidden words:
# a repository that declares a base model and is not simply a requantization
# of it is a changed model, so nothing published about the base describes it.
# It stays reachable by exact reference and leaves the suggestions.
# ----------------------------------------------------------------------
def suggestion_urlopen(request, timeout=None):
    url = request.full_url
    if "/api/datasets/" in url:
        return FakeResponse([])
    if url.startswith(model_discovery.HF_API + "?"):
        return FakeResponse([{"id": official_gguf}, {"id": derivative}])
    return attribution_urlopen(request, timeout)


suggested, suggestion_errors = model_discovery.discover_models(
    catalog, urlopen_fn=suggestion_urlopen)
with_derived, _errors = model_discovery.discover_models(
    catalog, urlopen_fn=suggestion_urlopen, include_derived=True)
check([item["repo"] for item in suggested] == [official_gguf]
      and any(derivative in message for message in suggestion_errors)
      and [item["repo"] for item in with_derived] == [official_gguf, derivative],
      "a modified build leaves the suggestions and its reason goes to --debug")
check(modified["derived"] and modified["derived_from"] == official_upstream
      and not official["derived"],
      "being a changed model is decided by the declared base, not by the name")
check(model_discovery.origin(official) == "curated"
      and model_discovery.origin(
          {"scores": {"swebench_verified": 1.0}}) == "scored"
      and model_discovery.origin({"scores": {}}) == "discovered",
      "every row can say whether it was reviewed, scored, or merely found")


# A gated repository answers its metadata and refuses its files. Finding that
# out after a kernel is up costs quota; finding it out here costs nothing.
def gated_urlopen(request, timeout=None):
    url = request.full_url
    if url.startswith(model_discovery.HF_API + "/"):
        return FakeResponse({
            "id": "org/Gated-GGUF", "gated": "auto",
            "siblings": [{"rfilename": "gated-Q4_K_M.gguf"}],
        })
    raise AssertionError("a gated repository was read past its metadata")


gated_error = None
try:
    model_discovery.resolve_hf_model(
        "org/Gated-GGUF", catalog_path=catalog, urlopen_fn=gated_urlopen)
except model_discovery.DiscoveryError as error:
    gated_error = str(error)
check(gated_error and "org/Gated-GGUF" in gated_error,
      "a gated repository is refused while it is still free to find out")

# A GGUF repository with no base_model and no config.json of its own was
# refused with a 404 (ornith-ai/Ornith-1.5-35B-A3B-GGUF). The geometry lives in
# the same name without the suffix; the score does not transfer.
bare_seen = []


def bare_urlopen(request, timeout=None):
    url = request.full_url
    bare_seen.append(url)
    if url == model_discovery.HF_API + "/org/Bare-GGUF":
        return FakeResponse({"id": "org/Bare-GGUF",
                             "siblings": [{"rfilename": "bare-Q4_K_M.gguf"}]})
    if url.endswith("/org/Bare-GGUF/resolve/main/config.json"):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    if url.endswith("/org/Bare/resolve/main/config.json"):
        return FakeResponse({"num_hidden_layers": 40, "num_key_value_heads": 2,
                             "head_dim": 256, "full_attention_interval": 4})
    if request.get_method() == "HEAD":
        return FakeResponse(length=20 * GB)
    if url.endswith(".gguf"):
        # The header fallback reads the weight's first bytes; this fixture has
        # none to give, so the error that sent it there is the one reported.
        raise urllib.error.HTTPError(url, 403, "No ranged read here", {}, None)
    raise AssertionError(f"unexpected fake URL {url}")


try:
    suffixless = model_discovery.resolve_hf_model(
        "org/Bare-GGUF", catalog_path=catalog, urlopen_fn=bare_urlopen)
except model_discovery.DiscoveryError as error:
    print(f"resolve failed: {error}")
    suffixless = {"n_layers": None, "scores": None, "benchmark": None}
check(suffixless["n_layers"] == 40 and suffixless["scores"] == {} and suffixless["benchmark"] == "",
      "a GGUF repo without config.json reads geometry from its suffix-less name, not its score")


def bare_other_error(request, timeout=None):
    if request.full_url.endswith("/config.json"):
        raise urllib.error.HTTPError(request.full_url, 500, "Boom", {}, None)
    return bare_urlopen(request, timeout)


bare_error = None
try:
    model_discovery.resolve_hf_model(
        "org/Bare-GGUF", catalog_path=catalog, urlopen_fn=bare_other_error)
except model_discovery.DiscoveryError as error:
    bare_error = str(error)
check(bare_error and "500" in bare_error and "org/Bare-GGUF/resolve" in bare_error,
      "only a 404 moves on to the suffix-less repo; any other error surfaces with its cause")

# The local discovery screen answers "what can I run", so it is drawn against
# this machine and the ones that fit come first.
fit_screens = []
original_detect = setup_ollama.hardware.detect
original_ram = setup_ollama.hardware.ram_available_mb
original_ui = setup_ollama.terminal_ui.select
try:
    # No RAM to spill into, so "No" stays "No" whatever machine runs this.
    setup_ollama.hardware.ram_available_mb = lambda: 0
    setup_ollama.hardware.detect = lambda: {
        "gpus": [{"name": "NVIDIA GeForce GTX 1650", "vram_mb": 16384,
                  "bandwidth_gbs": 128.0}],
        "ram_mb": 15813, "cpu_cores": 12,
    }
    setup_ollama.terminal_ui.select = lambda title, options, **kwargs: (
        fit_screens.append((title, options)) or len(options) - 1)
    with redirect_stdout(io.StringIO()):
        setup_ollama._choose_other_ollama(
            lambda _prompt="": "", setup_ollama.Translator("en"), catalog,
            fake_urlopen)
finally:
    setup_ollama.hardware.detect = original_detect
    setup_ollama.hardware.ram_available_mb = original_ram
    setup_ollama.terminal_ui.select = original_ui
title, options = fit_screens[-1]
rows = options[:-2]
speak = setup_ollama.Translator("en")
yes, no = speak.t("model.fit.yes_cell"), speak.t("model.fit.no_cell")
check(model_discovery.EMPTY_CELL in rows[1].split()[-2:],
      f"a discovered model this card cannot hold claims no throughput ({rows[1]})")
check(len(rows) == 2 and yes in rows[0].split() and no in rows[1].split(),
      f"the discovery screen says what fits this machine, fitting models first "
      f"({rows})")
# The card names the column once, at the top, instead of once per row, and the
# throughput it heads is the throughput of that card.
check("GTX 1650" in title and "NVIDIA" not in title
      and not any("GTX" in row for row in rows),
      f"and the card heads the fit column once, above the list ({title})")
check(all(row.split()[-2].isdigit() or row.split()[-2] == model_discovery.EMPTY_CELL
          for row in rows)
      or all(character.isdigit() or character in ". -"
             for row in rows for character in row.split()[-1]),
      f"with a throughput column that is a number or a dash, never a word "
      f"({rows})")

# Filling the accelerator is the point of borrowing it: the hour costs the same
# whether two thirds of the card sit idle or not. The heaviest that still leaves
# room comes first, and what is not a weight at all never appears.
shelf = {
    "org/Model-GGUF": {
        "id": "org/Model-GGUF",
        "siblings": [
            {"rfilename": "Model-Q4_K_M.gguf"},
            {"rfilename": "Model-Q6_K.gguf"},
            {"rfilename": "Model-Q6_K_L.gguf"},
            {"rfilename": "Model-Q8_0.gguf"},
            {"rfilename": "Model-BF16-00001-of-00002.gguf"},
            {"rfilename": "imatrix_unsloth.gguf"},
            {"rfilename": "mmproj-BF16.gguf"},
            {"rfilename": "MTP/mtp-Model-Q4_0.gguf"},
        ],
    },
}
shelf_sizes = {
    "Model-Q4_K_M.gguf": 10 * GB, "Model-Q6_K.gguf": 13 * GB,
    "Model-Q6_K_L.gguf": 14 * GB, "Model-Q8_0.gguf": 19 * GB,
    "imatrix_unsloth.gguf": GB // 100, "mmproj-BF16.gguf": GB,
    "MTP/mtp-Model-Q4_0.gguf": GB,
}


def shelf_urlopen(request, timeout=None):
    url = request.full_url
    prefix = model_discovery.HF_API + "/"
    if url.startswith(prefix):
        return FakeResponse(shelf[url[len(prefix):]])
    if url.endswith("/config.json"):
        return FakeResponse({
            "num_hidden_layers": 40, "num_key_value_heads": 8, "head_dim": 128,
        })
    if request.get_method() == "HEAD":
        name = url.split("/resolve/main/", 1)[1]
        return FakeResponse(length=shelf_sizes[name])
    raise AssertionError(f"unexpected fake URL {url}")


shelf_model = model_discovery.resolve_hf_model(
    "org/Model-GGUF", "Model-Q4_K_M.gguf", urlopen_fn=shelf_urlopen)
shelf_variants = model_discovery.quantization_variants(
    shelf_model, urlopen_fn=shelf_urlopen)
offered = sorted(item["file"] for item in shelf_variants)
check(offered == ["Model-Q6_K.gguf", "Model-Q6_K_L.gguf", "Model-Q8_0.gguf"],
      "only real precisions of this model are offered, not projectors or calibration")
check(model_discovery.resolve_hf_model(
          "org/Model-GGUF", "Q6_K", urlopen_fn=shelf_urlopen)["file"] == "Model-Q6_K.gguf",
      "a precision that is also the start of a longer one names its own file")
for listed, chosen in (
        (["mmproj-model-f16.gguf", "vision-7b-Q4_K_M.gguf"], "vision-7b-Q4_K_M.gguf"),
        (["V-Q4_K_M.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"],
         "V-Q4_K_M.gguf"),
        (["mmproj-BF16.gguf", "model.gguf"], "model.gguf")):
    try:
        picked = model_discovery._select_gguf(listed)
    except model_discovery.DiscoveryError as error:
        picked = str(error)
    check(picked == chosen, f"a projector is never taken for the model ({picked})")
for listed in (["mmproj-BF16.gguf", "M-Q4_K_M-00001-of-00002.gguf"], ["mmproj-BF16.gguf"],
               ["mmproj-BF16.gguf", "imatrix.gguf", "M-BF16-00001-of-00002.gguf"]):
    try:
        picked = model_discovery._select_gguf(listed)
    except model_discovery.DiscoveryError:
        picked = "refused"
    check("mmproj" not in picked and "imatrix" not in picked, f"nor when no whole weight is published ({picked})")
split_only = ["mmproj-F32.gguf", "MTP/dflash-M-Q4_K_M.gguf",
              "UD-Q4_K_M/M-UD-Q4_K_M-00001-of-00002.gguf",
              "UD-Q4_K_M/M-UD-Q4_K_M-00002-of-00002.gguf"]
for wanted in (None, "Q4_K_M"):
    try:
        picked = model_discovery._select_gguf(split_only, wanted)
    except model_discovery.DiscoveryError:
        picked = "refused"
    check(picked == "refused" or "-of-" in picked,
          f"nor a drafter when every weight is split into parts ({wanted}: {picked})")
long_shelf = [f"M-Q{bits}_{size}.gguf" for bits in range(1, 9) for size in "ABCDE"]
check(len(model_discovery.quantization_variants(
          {"repo": "org/M-GGUF", "file": long_shelf[0], "files": long_shelf},
          urlopen_fn=lambda request, timeout=None: FakeResponse(length=GB)))
      == len(long_shelf) - 1, "a long list of precisions is offered whole")


class CutShort(FakeResponse):
    def read(self, *_args):
        raise http.client.IncompleteRead(b"{", 100)


for what, attempt in (
        ("model page", lambda: model_discovery.resolve_hf_model(
            "org/Model-GGUF", urlopen_fn=lambda *_a, **_k: CutShort({}))),
        ("agreement table", lambda: model_discovery.quantization_agreement(
            "org/Model-GGUF", urlopen_fn=lambda *_a, **_k: CutShort({})))):
    try:
        attempt()
        cut = None
    except Exception as error:  # noqa: BLE001 - the type is what is being checked
        cut = error
    check(cut is None or isinstance(cut, model_discovery.DiscoveryError),
          f"a {what} cut short is reported and not a traceback ({cut!r})")
nested = model_discovery.quantization_variants(
    {"repo": "org/Model-GGUF", "file": "small/Model-Q4_K_M.gguf", "files": [
        "Model-Q8_0.gguf", "small/Model-Q4_K_M.gguf", "small/Model-Q6_K.gguf",
        "small/mmproj-BF16.gguf", "other/Model-Q6_K.gguf"]},
    urlopen_fn=lambda request, timeout=None: FakeResponse(length=GB))
check([item["file"] for item in nested] == ["small/Model-Q6_K.gguf"],
      f"a file chosen inside a folder is offered that folder's precisions, "
      f"and only those ({[item['file'] for item in nested]})")
check(model_discovery.quantization_label("Model-Q6_K.gguf") == "Q6_K"
      and model_discovery.quantization_label("Model-Q6_K_L.gguf") == "Q6_K_L"
      and model_discovery.quantization_label("m-UD-Q4_K_M.gguf") == "UD-Q4_K_M",
      "each precision reads as itself instead of collapsing onto a shorter name")

references = {name: model_discovery.ollama_reference({"repo": "org/x", "file": name})
              for name in ("m-Q4_K_M.gguf", "m-UD-Q4_K_XL.gguf", "m-Q6_K.gguf",
                           "m-Q6_K_L.gguf", "m-IQ4_XS.gguf", "m-BF16.gguf")}
check(references == {
    "m-Q4_K_M.gguf": "hf.co/org/x:Q4_K_M", "m-UD-Q4_K_XL.gguf": "hf.co/org/x:UD-Q4_K_XL",
    "m-Q6_K.gguf": "hf.co/org/x:Q6_K", "m-Q6_K_L.gguf": "hf.co/org/x:Q6_K_L",
    "m-IQ4_XS.gguf": "hf.co/org/x:IQ4_XS", "m-BF16.gguf": "hf.co/org/x:BF16"},
      f"Ollama is asked for the whole precision, never a shortened one: {references}")

shelf_screens = []
original_shelf_ui = setup_ollama.terminal_ui.select
try:
    setup_ollama.terminal_ui.select = lambda title, options, **kwargs: (
        shelf_screens.append((options, kwargs.get("initial"))) or kwargs.get("initial", 0))
    with redirect_stdout(io.StringIO()):
        picked = setup_ollama._choose_quantization(
            shelf_model, lambda _prompt="": "", setup_ollama.Translator("en"),
            shelf_urlopen, vram_mb=16384, overhead_mb=768)
finally:
    setup_ollama.terminal_ui.select = original_shelf_ui
rows, cursor = shelf_screens[-1]
# 16 GiB minus overhead leaves 15.25 GiB. Q8_0 at 19 GiB does not fit; Q6_K_L at
# 14 GiB plus 2.5 GiB of cache does not either; Q6_K at 13 GiB is the heaviest
# that fits, and it still has to leave a tenth of the card free.
check([row.split(" ")[0] for row in rows]
      == ["Q8_0", "Q6_K_L", "Q6_K", "Q4_K_M"],
      "the precisions are drawn heaviest first, so the card gets filled")
check(picked["file"] == "Model-Q4_K_M.gguf" and cursor == 3,
      "the cursor starts on the heaviest precision that still leaves room")

# Picking a precision the account has no dataset for silently changes the alias,
# so the prepared input stops matching and the kernel goes back to downloading
# tens of gigabytes with nothing on screen saying so. The row that is already
# prepared says so and is where the cursor starts.
def quantization_screen(prepared_fn, vram_mb=24576, overhead_mb=768):
    screens = []
    original = setup_ollama.terminal_ui.select
    try:
        setup_ollama.terminal_ui.select = lambda title, options, **kwargs: (
            screens.append((options, kwargs.get("initial")))
            or kwargs.get("initial", 0))
        with redirect_stdout(io.StringIO()):
            picked = setup_ollama._choose_quantization(
                shelf_model, lambda _prompt="": "", setup_ollama.Translator("en"),
                shelf_urlopen, vram_mb=vram_mb, overhead_mb=overhead_mb,
                prepared_fn=prepared_fn)
    finally:
        setup_ollama.terminal_ui.select = original
    return picked, screens[-1][0], screens[-1][1]


# On 24 GiB the headroom rule alone would stop on Q6_K_L, so a cursor that lands
# on Q4_K_M is the prepared weight winning and not a coincidence of ordering.
_default_pick, _default_rows, default_cursor = quantization_screen(None)
prepared_pick, prepared_rows, prepared_cursor = quantization_screen(
    lambda item: item["file"] == "Model-Q4_K_M.gguf")
check(default_cursor == 1 and prepared_pick["file"] == "Model-Q4_K_M.gguf"
      and prepared_cursor == 3,
      "the cursor starts on the precision this account already has prepared")
check(sum(1 for row in prepared_rows if "prepared" in row) == 1
      and "prepared" in prepared_rows[3],
      "only the prepared precision is marked as prepared")

# A prepared weight that will not load is still worth marking and is the wrong
# place to leave the cursor: the launch would spend the hour and fail.
too_big_pick, too_big_rows, too_big_cursor = quantization_screen(
    lambda item: item["file"] == "Model-Q8_0.gguf", vram_mb=16384)
check(too_big_pick["file"] == "Model-Q4_K_M.gguf" and too_big_cursor == 3
      and "prepared" in too_big_rows[0],
      "a prepared precision that does not fit is marked but not preselected")

# A lookup that cannot answer is unknown, not an error: the screen still draws,
# and it falls back to the rule it had before anybody asked about datasets.
def refusing_lookup(_item):
    raise RuntimeError("kaggle is unreachable")


unknown_pick, unknown_rows, unknown_cursor = quantization_screen(
    refusing_lookup, vram_mb=16384)
check(unknown_pick["file"] == "Model-Q4_K_M.gguf" and unknown_cursor == 3
      and not any("prepared" in row for row in unknown_rows),
      "a lookup that fails leaves the screen unmarked instead of breaking it")

# Every scored row in the catalogue is a quantized GGUF whose number was measured
# on the original weights: all six `benchmark_source` values are the upstream
# model page. The sentence that says so was only printed after the choice, and
# the choice happens on the list, where the number sat on the row of a file
# nobody had scored. That is the same error as inheriting a score for a
# derivative build, and the rule against it does not care which direction the
# inheritance runs.
scored_row = model_discovery.ranking_cell({"scores": {"swebench_verified": 73.4}})
unscored_row = model_discovery.ranking_cell({"scores": {}})
check("73.4" in scored_row and scored_row.strip("0123456789. "),
      f"a score on a row never appears without the ruler that owns it "
      f"({scored_row})")
check(unscored_row == "",
      f"a model with no score is not given one ({unscored_row})")
# An unknown ruler keeps its key rather than being renamed to a benchmark
# nobody published.
check(model_discovery.ranking_cell({"scores": {"some_new_ruler": 12.0}})
      .startswith("some_new_ruler"),
      "a ruler this program does not know is quoted, not invented")

catalogue = json.loads(
    (HERE.parent / "tool_harness" / "model_catalog.json").read_text(encoding="utf-8"))
unsourced = [item["name"] for section in catalogue.values() for item in section
             if item.get("benchmark") and not item.get("benchmark_source")]
check(not unsourced,
      "no row carries a number without a source to check it against"
      + (f" (found {', '.join(unsourced)})" if unsourced else ""))

# The number belongs to whoever published it, and the list is where the choice
# is made, so the owner is on the row and not only on the line after it.
unowned = [item["name"] for section in catalogue.values() for item in section
           if item.get("scores") and not item.get("benchmark_owner")]
check(not unowned,
      "every scored catalogue row names who published the number"
      + (f" (found {', '.join(unowned)})" if unowned else ""))
owned_row = model_discovery.ranking_cell(
    {"scores": {"swebench_verified": 70.6}, "benchmark_owner": "ornith-ai"})
check("70.6" in owned_row and "ornith-ai" in owned_row,
      f"the row shows the score together with its owner ({owned_row})")

# Both local engines split a model too big for the card, so the card column
# says so instead of "No". Ornith-1.5-9B Q4_K_M geometry, on a 4 GB card.
ornith_9b = {"model_bytes": 5_780_090_816, "n_layers": 8, "n_kv_heads": 4,
             "head_dim": 256, "recurrent_bytes": 210_763_776}
spilled = model_discovery.fit_report(ornith_9b, 4096, ram_mb=8000)
stranded = model_discovery.fit_report(ornith_9b, 4096)
check(not spilled["fits"] and spilled["partial"]
      and model_discovery.fit_cell(spilled) == model_discovery.text("model.fit.partial_cell")
      and not stranded["partial"]
      and model_discovery.fit_cell(stranded) == model_discovery.text("model.fit.no_cell"),
      "a model bigger than the card but not than card plus RAM reads part on CPU, and only when RAM was offered")

# A SWE-bench number is not a property of the weights. Measured against the
# public submissions on 2026-08-23: Devstral Small 2507 scores 53.6 on the
# OpenHands scaffold its own model card reports, and 190 of 500 = 38.0 on the
# SWE-agent submission in swe-bench/experiments. Same weights, 15.6 points
# apart. Qwen3-Coder-30B-A3B-Instruct appears twice in the same repository
# under the same agent, at 261/500 and 302/500. So the harness owns as much of
# the number as the model does, and a row that prints the number without
# naming the harness is hiding the larger half of where it came from.
#
# The rule is written around the two words the sources themselves use, checked
# against all five: Mistral says "scaffold", Cohere says "harness", Qwen says
# both, OpenAI says "scaffold".
agentic_without_harness = [
    item["name"] for section in catalogue.values() for item in section
    if "swe-bench" in (item.get("benchmark") or "").casefold()
    and not any(word in item["benchmark"].casefold()
                for word in ("scaffold", "harness"))
]
check(not agentic_without_harness,
      "an agentic score names the harness that produced it"
      + (f" (found {', '.join(agentic_without_harness)})"
         if agentic_without_harness else ""))

# A measurement taken here is the only number in the program entitled to name a
# machine, and the only one anybody can re-run. It also has the most room to
# rot: the report can be deleted, the file re-quantized, the digest changed.
# Every field the row prints is checked back against the report on disk.
REPORT_FIELDS = ("humaneval", "tokens_per_second", "gpu", "date",
                 "native_tool_call")
measured_rows = [item for section in catalogue.values() for item in section
                 if item.get("measured_here")]
check(measured_rows, "at least one row carries a measurement taken here")
broken = []
for item in measured_rows:
    measured = item["measured_here"]
    report = HERE.parent / measured["report"]
    payload = report.with_suffix(".json")
    if not report.is_file() or not payload.is_file():
        broken.append(f"{item['name']}: {measured['report']} is missing")
        continue
    data = json.loads(payload.read_text(encoding="utf-8"))
    actual = {
        "humaneval": f"{data['summary']['humaneval_passed']}"
                     f"/{data['summary']['humaneval_graded']}",
        "tokens_per_second": data["summary"]["median_tokens_per_second"],
        "gpu": data["meta"]["machine"]["gpus"][0]["name"],
        "date": data["meta"]["machine"]["date"],
        "native_tool_call": data["summary"]["tool_call_effect_correct"],
    }
    for field in REPORT_FIELDS:
        if measured.get(field) != actual[field]:
            broken.append(f"{item['name']}: {field} says {measured.get(field)!r}, "
                          f"the report says {actual[field]!r}")
    if measured.get("artifact_sha256") != data["meta"]["artifact_sha256"]:
        broken.append(f"{item['name']}: the row names a different file digest "
                      "than the report it points at")
    if measured.get("file") != data["meta"]["artifact"]:
        broken.append(f"{item['name']}: the row names a different file "
                      "than the report it points at")
check(not broken,
      "every locally measured row repeats its report exactly"
      + (f" ({'; '.join(broken)})" if broken else ""))

# And the measurement belongs to the file, not to the repository. Live
# resolution picks a file by precision, and if it ever picks a different one
# the number has to go, or a local measurement becomes an inherited score.
sample = measured_rows[0]["measured_here"]
check(model_discovery.carried_measurement(
          measured_rows[0], sample["file"]) is sample,
      "a measurement follows the exact file it was taken on")
check(model_discovery.carried_measurement(
          measured_rows[0], "some-other-quantization.gguf") is None,
      "a measurement is dropped when resolution lands on another file")
check(model_discovery.carried_measurement({"name": "x"}, "any.gguf") is None,
      "a row with no measurement is not given one")

# Where a row's measurement is looked up is one rule, and the origin label and
# the throughput cell have to be reading the same one: a row that says
# "measured here" while the legend under the table does not name it is two
# answers to one question.
carried = {"name": "curated row", "catalog": {"measured_here": sample}}
check(model_discovery.local_measurement(carried) is sample
      and model_discovery.origin(carried) == "measured",
      "a measurement carried on the catalogue entry is found by both readers")
check(model_discovery.local_measurement({"name": "x"}) is None
      and model_discovery.origin({"name": "x"}) == "discovered",
      "and a row with none is measured by neither")

# These read the row in both languages on purpose. The session's language is
# whatever the machine is configured for, so a check that reads the row through
# the default translator silently stops testing the other catalogue, and the
# rule here is about what the row says, not about which language says it.
for language in ("en", "pt-BR"):
    speak = setup_ollama.Translator(language).t
    # The card and the date are what a throughput means nothing without, and
    # the cell is a bare number, so they are said once under the table. Built
    # through model_table, which is what every screen draws.
    card = model_discovery.machine(vram_mb=4096, gpu_count=1,
                                   bandwidth_gbs=128.0, name=sample["gpu"])
    measured_row = model_discovery.model_row(
        measured_rows[0], card, translate=speak)
    measured_table = model_discovery.model_table(
        [measured_row], card, translate=speak)
    check(measured_row["tps"] == f"{sample['tokens_per_second']:.0f}"
          and sample["humaneval"] in measured_row["rankings"],
          f"[{language}] the throughput and the pass count measured here reach "
          f"the row ({measured_row})")
    check(measured_row["name"] in measured_table["legend"]
          and speak("model.origin.measured") in measured_table["legend"],
          f"[{language}] and the legend names which rows were measured here "
          f"({measured_table['legend']})")

    # A row that has both a local measurement and a public score shows the one
    # anybody can re-run, and the public one keeps its ruler.
    both = model_discovery.ranking_cell(
        {"scores": {"swebench_verified": 73.4}, "measured_here": sample}, speak)
    check(sample["humaneval"] in both,
          f"[{language}] a measurement of this exact file outranks a score "
          f"taken on the original weights ({both})")

    # "Verified" is reserved for a number produced here. Nothing may put it
    # next to a score that came out of somebody else's run.
    public_only = model_discovery.ranking_cell(
        {"scores": {"swebench_pro": 61.7}}, speak)
    check("verified" not in public_only.casefold()
          and "verificado" not in public_only.casefold(),
          f"[{language}] a public score is never called verified ({public_only})")

# The line printed after the choice used to carry only the public score, so a
# model measured here and scored nowhere read as "no public score" and nothing
# else, which hid the only evidence on the row anybody can re-run.
detail = model_discovery.benchmark_line(measured_rows[0])
check(sample["report"] in detail and sample["gpu"] in detail
      and sample["date"] in detail,
      f"the detail line points at the report, the card and the date ({detail})")
check(model_discovery.no_public_score() in detail,
      "a measured model with no public score still says it has no public score")

# The Kaggle path used to hand `_choose_quantization` a translator built on the
# spot, which is always English, so this one screen came out in English inside a
# Portuguese session while every screen around it was translated. Comparing the
# two catalogs cannot see that: both catalogs have the key and both are correct.
# Only running the screen in a Portuguese session can, so that is what this does.
import cli_i18n
kaggle_titles = []
original_select = setup_ollama.terminal_ui.select
original_choose = cli_kaggle._choose
original_candidates = cli_kaggle._load_model_candidates
original_discover = model_discovery.discover_models
try:
    cli_i18n.set_language("pt-BR")
    setup_ollama.terminal_ui.select = lambda title, options, **kwargs: (
        kaggle_titles.append(title) or kwargs.get("initial", 0))
    cli_kaggle._choose = lambda _title, _options, _input_fn: 0
    model_discovery.discover_models = lambda *args, **kwargs: ([], [])
    cli_kaggle._load_model_candidates = lambda *args, **kwargs: [shelf_model]

    with redirect_stdout(io.StringIO()):
        setup_ollama._dynamic_kaggle_selector(
            lambda _prompt="": "", urlopen_fn=shelf_urlopen)
finally:
    setup_ollama.terminal_ui.select = original_select
    cli_kaggle._choose = original_choose
    cli_kaggle._load_model_candidates = original_candidates
    model_discovery.discover_models = original_discover
    cli_i18n.set_language("en")

# The exact-reference row on Kaggle asks one question, like the local paths:
# the reference. The file comes from it, or from the quantization screen.
exact_prompts = []
try:
    cli_kaggle._choose = lambda _title, options, _input_fn: len(options) - 1
    model_discovery.discover_models = lambda *args, **kwargs: ([], [])
    cli_kaggle._load_model_candidates = lambda *args, **kwargs: []
    with redirect_stdout(io.StringIO()):
        exact_model = setup_ollama._dynamic_kaggle_selector(
            lambda prompt="": exact_prompts.append(prompt) or "org/Bare-GGUF",
            urlopen_fn=bare_urlopen)
except Exception as error:  # reported by the check below, not as a traceback
    print(f"exact reference path failed: {error!r}")
    exact_model = {"file": None}
finally:
    cli_kaggle._choose = original_choose
    cli_kaggle._load_model_candidates = original_candidates
    model_discovery.discover_models = original_discover
check(len(exact_prompts) == 1 and exact_model["file"] == "bare-Q4_K_M.gguf",
      f"the Kaggle exact reference asks only for the reference ({exact_prompts})")
check(model_discovery.parse_hf_reference(
          "https://huggingface.co/org/Repo-GGUF?show_file_info=Repo-Q6_K.gguf")
      == ("org/Repo-GGUF", "Repo-Q6_K.gguf"),
      "a repository URL with the file info panel open names that file")

pt_title = setup_ollama.Translator("pt-BR").t("model.quantization.title")
en_title = setup_ollama.Translator("en").t("model.quantization.title")
check(kaggle_titles and pt_title in kaggle_titles[-1]
      and en_title not in kaggle_titles[-1] and pt_title != en_title,
      "the Kaggle quantization screen speaks the language the session chose")

# The same mistake anywhere else in the module would be just as invisible, so
# the rule is the guard: only cli_i18n decides what a bare translator is.
sources = sorted((HERE.parent / "tool_harness").glob("*.py"))
bare = [f"{path.name}:{number}" for path in sources if path.name != "cli_i18n.py"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "Translator()" in line]
check(not bare,
      "no module builds a language-less translator behind the session's back"
      + (f" (found {', '.join(bare)})" if bare else ""))

# ------------------------------------------- what is new, and where it runs
#
# Inkling-2-Mini on 2026-12-16: discovery returned no model and three errors.
# One repository published no Q4_K_M at all, one put its weights for mainline
# llama.cpp under Mainline_Support/ as `.gguf_file`, and its config.json named
# its experts `n_routed_experts` and looped its middle layers.
import gguf_fixture
import llama_cpp

INKLING_FILES = [
    "Inkling-2-Mini-UD-IQ3_XXS.gguf", "Inkling-2-Mini-UD-Q3_K_XL.gguf",
    "Inkling-2-Mini-UD-IQ4_XS.gguf", "Inkling-2-Mini-UD-Q8_K_XL.gguf",
    "mmproj-BF16.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf",
]
check(model_discovery._select_gguf(INKLING_FILES) == "Inkling-2-Mini-UD-IQ4_XS.gguf",
      "a repository with no Q4_K_M starts from its four-bit weight, not an error "
      "and not the projector or the drafter")
only_ud = ["mmproj-BF16.gguf", "Inkling-2-Mini-UD-Q4_K_M.gguf",
           "dspark-Inkling-2-Mini-Q8_0.gguf"]
check(model_discovery._select_gguf(only_ud) == "Inkling-2-Mini-UD-Q4_K_M.gguf",
      "a repository with only UD-Q4_K_M resolves to it")
three_bit = model_discovery._select_gguf([
    "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
    "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf", "mmproj-Inkling-2-Mini-BF16.gguf"])
check(model_discovery.quantization_bits(three_bit) == 3,
      f"with nothing at four bits the nearest precision stands in ({three_bit})")
nothing = None
try:
    model_discovery._select_gguf(["notes.gguf", "calibration.gguf"])
except model_discovery.DiscoveryError as error:
    nothing = str(error)
check(bool(nothing), "a repository whose files carry no precision still asks for a file")

twins = model_discovery._gguf_files({"siblings": [
    {"rfilename": "Inkling-2-Mini-UD-Q4_K_M.gguf"},
    {"rfilename": "Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file"},
    {"rfilename": "Inkling-2-Mini-UD-Q8_K_XL.gguf"},
    {"rfilename": "Old_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file"},
]})
check(twins == ["Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file",
                "Inkling-2-Mini-UD-Q8_K_XL.gguf"],
      f"a root file with a mainline twin is replaced by the twin, and only then ({twins})")
check(model_discovery.quantization_label(twins[0]) == "UD-Q4_K_M"
      and model_discovery._weight_stem(twins[0]) == "inkling-2-mini"
      and model_discovery._weight_stem(twins[1]) == "inkling-2-mini",
      "a mainline twin keeps its precision and its model name")

# config.json in a format this reader does not know hands the geometry to the
# weight's own header, read with one ranged request.
LOOP_TENSORS = [("token_embd.weight", 0), ("blk.0.ffn_up_exps.weight", 100),
                ("blk.0.attn_q.weight", 1000)]
loop_dir = Path(tempfile.mkdtemp())
loop_header = gguf_fixture.write_gguf(
    loop_dir / "loop.gguf", gguf_fixture.looped_moe_keys(), tensor_count=3,
    body=gguf_fixture.tensor_directory(LOOP_TENSORS)).read_bytes()
loop_file_size = -(-len(loop_header) // 32) * 32 + 1100


class RangeResponse:
    def __init__(self, body, size):
        self.body = body
        self.headers = {"Content-Range": f"bytes 0-{len(body) - 1}/{size}"}

    def read(self, limit=-1):
        return self.body[:limit] if limit and limit > 0 else self.body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


LOOP_CONFIG = {"text_config": {
    "num_hidden_layers": 24, "num_key_value_heads": 8, "head_dim": 128,
    "n_routed_experts": 128, "num_experts_per_tok": 8,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}}}
loop_requests = []
# What the repository's card says, swapped per scenario below. None is a card
# that answers 404.
LOOP_CARD = [None]


class TextResponse(FakeResponse):
    def __init__(self, body):
        super().__init__()
        self.body = body

    def read(self, _size=-1):
        return self.body.encode("utf-8")




def loop_urlopen(request, timeout=None):
    url = request.full_url
    loop_requests.append((request.get_method(), url, request.get_header("Range")))
    if url == model_discovery.HF_API + "/maker/Loop-GGUF":
        return FakeResponse({"id": "maker/Loop-GGUF", "gguf": {"architecture": "inkling2_loop"},
                             "cardData": {"base_model": "maker/Loop"},
                             "siblings": [{"rfilename": f}
                                          for f in ("Loop-UD-Q4_K_M.gguf",
                                                    "Loop-UD-Q8_K_XL.gguf")]})
    if url.endswith("/maker/Loop/resolve/main/config.json"):
        return FakeResponse(LOOP_CONFIG)
    if url.endswith("/maker/Loop-GGUF/raw/main/README.md"):
        if LOOP_CARD[0] is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return TextResponse(LOOP_CARD[0])
    if request.get_method() == "HEAD":
        return FakeResponse(length={"Loop-UD-Q4_K_M.gguf": 16 * GB,
                                    "Loop-UD-Q8_K_XL.gguf": 22 * GB}[url.rsplit("/", 1)[-1]])
    if url.endswith("/Loop-UD-Q4_K_M.gguf") and request.get_header("Range"):
        return RangeResponse(loop_header, loop_file_size)
    raise AssertionError(f"unexpected fake URL {url}")


try:
    looped = model_discovery.resolve_hf_model(
        "maker/Loop-GGUF", catalog_path=catalog, urlopen_fn=loop_urlopen)
except model_discovery.DiscoveryError as error:
    looped = {"error": str(error)}
check(looped.get("n_layers") == 8 and looped.get("layer_visits") == 2.0
      and looped.get("recurrent_bytes") == 770310144
      and looped.get("architecture") == "inkling2_loop"
      and abs(looped.get("expert_fraction", 0) - 900 / 1100) < 1e-9
      and looped.get("active_ratio") == 8 / 128,
      f"a looped MoE config hands geometry to the GGUF header: 48 cache slots, "
      f"8 of them full context, the experts' share of the file ({looped})")
check(any(method == "GET" and (rng or "").startswith("bytes=0-")
          for method, _url, rng in loop_requests),
      "the header is read with a ranged request, not the whole weight")
# Planted: with the loop removed from the config, the reading that ignores the
# loop is the one that runs, and it bills half the cache slots. That is the
# defect the refusal exists to prevent.
plain = model_discovery._geometry({"text_config": {
    k: v for k, v in LOOP_CONFIG["text_config"].items() if k != "loop_config"}})
check(plain["n_layers"] == 24 and plain["active_ratio"] == 8 / 128,
      "n_routed_experts is read as the expert count")
loop_refused = None
try:
    model_discovery._geometry(LOOP_CONFIG)
except model_discovery.DiscoveryError as error:
    loop_refused = str(error)
check(loop_refused and "loop" in loop_refused,
      f"a config with looped layers is refused by the config reader ({loop_refused})")

# Experts in RAM: too big for the card, the shared part fits it.
moe_like = {"model_bytes": 12 * GB, "n_layers": 8, "n_kv_heads": 8,
            "head_dim": 128, "recurrent_bytes": 0, "active_ratio": 8 / 128,
            "expert_fraction": 0.9, "layer_visits": 2.0}
in_ram = model_discovery.fit_report(moe_like, 4096, overhead_mb=768,
                                     ram_mb=16000, bandwidth_gbs=128.0,
                                     ram_bandwidth_gbs=14.0)
shared_s = 1.2 * GB * 2 / (128e9 * 0.595)
expert_s = 10.8 * GB * (8 / 128) * 2 / (14e9 * 0.595)
check(not in_ram["fits"] and in_ram["experts_in_ram"]
      and in_ram["experts_tps"] is not None
      and abs(in_ram["experts_tps"] - 1 / (shared_s + expert_s)) < 1e-6,
      f"a MoE too big for the card runs with its experts in RAM, at the speed of "
      f"two buses ({in_ram['experts_tps']} tok/s)")
check(model_discovery.fit_cell(in_ram, model_discovery.text)
      == model_discovery.text("model.fit.experts_cell"),
      "and the card column says so")
dense_like = dict(moe_like, expert_fraction=0.0, active_ratio=1.0)
dense_report = model_discovery.fit_report(dense_like, 4096, overhead_mb=768,
                                          ram_mb=16000, bandwidth_gbs=128.0,
                                          ram_bandwidth_gbs=14.0)
check(not dense_report["experts_in_ram"] and dense_report["partial"],
      "a dense model of the same size has no experts to move, only layers")
short_ram = model_discovery.fit_report(moe_like, 4096, overhead_mb=768,
                                       ram_mb=8000)
check(not short_ram["experts_in_ram"],
      "experts that do not fit the RAM left are not offered there")
check(abs(model_discovery.bytes_per_token(moe_like)
          - (1.2 * GB + 10.8 * GB * 8 / 128) * 2) < 1,
      "a token reads the shared part whole, its experts, and every loop visit")

# One precision per target, the largest that runs there, and why.
# The fixture's experts are 900 of 1100 bytes, so Q8's shared part is 4 GiB.
small_target = {"name": "Small", "vram_mb": 8192, "overhead_mb": 768,
                "ram_mb": 30000, "bandwidth_gbs": 128.0, "ram_bandwidth_gbs": 14.0,
                "context": 16384, "build": 10955}
big_target = {"name": "Big", "vram_mb": 30720, "overhead_mb": 1536,
              "ram_mb": None, "bandwidth_gbs": 300.0, "ram_bandwidth_gbs": None,
              "context": 16384, "build": 13171}
tiny_target = dict(big_target, name="Tiny", vram_mb=8192, overhead_mb=768)
empty_pick = {"quantization": None, "mode": None, "loads": None,
              "tokens_per_second": None, "file": None, "reason": ""}
# The card of the real repository, read 2026-12-17, cut to the table and a
# line on each side so the parser has to find it rather than be handed it.
INKLING_CARD = """Some prose before the table.

| Quant | Size (GB) | Mean KLD vs UD-Q8_K_XL | Same top token |
|---|---|---|---|
| UD-IQ3_XXS | 11.66 | 0.0269 | 94.7% |
| UD-Q3_K_XL | 13.63 | 0.0174 | 96.3% |
| UD-IQ4_XS | 15.73 | 0.0109 | 97.7% |
| UD-Q4_K_M | 16.61 | 0.0108 | 97.9% |
| UD-Q4_K_XL | 17.63 | 0.0107 | 98.0% |

<table><tr><td>Benchmark</td><td>79.2%</td></tr></table>
"""
card_reference, card_table = model_discovery.parse_agreement_table(INKLING_CARD)
check(card_reference == "UD-Q8_K_XL" and card_table.get("ud-q4_k_m") == 97.9
      and card_table.get("ud-iq3_xxs") == 94.7 and len(card_table) == 5,
      f"the agreement table is read off the card as published ({card_reference}, {card_table})")
check(model_discovery.parse_agreement_table(
          "| Benchmark | Score |\n|---|---|\n| SWE | 79.2% |\n") == (None, {}),
      "a card without the agreement column yields no table, not a guess")


def choose_loop(card):
    LOOP_CARD[0] = card
    try:
        found = {pick["target"]: pick for pick in model_discovery.choose_quantizations(
            looped, [small_target, big_target, tiny_target], urlopen_fn=loop_urlopen)}
    except (KeyError, model_discovery.DiscoveryError, AssertionError) as error:
        found = {}
        empty_pick["reason"] = f"{type(error).__name__}: {error}"
    return {name: found.get(name, empty_pick) for name in ("Small", "Big", "Tiny")}


# With the card's table, the big card gets the smallest precision that keeps
# 97.5% of top tokens, not the largest that fits: the rule the user chose.
picks = choose_loop("| Quant | Size | Same top token |\n|---|---|---|\n"
                    "| UD-Q4_K_M | 16 | 97.9% |\n")
check(picks["Big"]["quantization"] == "UD-Q4_K_M" and picks["Big"]["mode"] == "fits"
      and picks["Big"]["loads"] is True and picks["Big"]["tokens_per_second"]
      and "97.9" in picks["Big"]["reason"]
      and "UD-Q8_K_XL" not in picks["Big"]["reason"],
      f"the big card gets the smallest precision the card's table vouches for ({picks['Big']})")
check(picks["Small"]["mode"] == "experts_in_ram"
      and picks["Small"]["quantization"] == "UD-Q4_K_M"
      and picks["Small"]["loads"] is False
      and "10955" in picks["Small"]["reason"] and "12611" in picks["Small"]["reason"],
      f"the small card keeps the experts in RAM and says its llama.cpp is too old "
      f"({picks['Small']['reason']})")
check(picks["Tiny"]["file"] is None and "UD-Q4_K_M" in picks["Tiny"]["reason"]
      and "7.25" in picks["Tiny"]["reason"],
      f"a card nothing fits says how much the smallest needs ({picks['Tiny']['reason']})")
# A card that answers 404 has no table, and Q4_K_M is the ceiling; a table that
# puts Q4_K_M under the floor vouches for nothing, and the ceiling holds too.
# Either way the larger precision that fits is not taken silently.
for label, card in (("no card", None),
                    ("below the floor", "| Quant | Same top token |\n|---|---|\n"
                                        "| UD-Q4_K_M | 96.0% |\n")):
    picks = choose_loop(card)
    check(picks["Big"]["quantization"] == "UD-Q4_K_M"
          and model_discovery.text("model.pick.rule_ceiling") in picks["Big"]["reason"],
          f"{label}: Q4_K_M is the default ceiling and the reason says so ({picks['Big']['reason']})")
LOOP_CARD[0] = None

print()
if failures:
    print(f"{len(failures)} FAILURE(S):")
    for failure in failures:
        print(f"  - {failure}")
    raise SystemExit(1)
print("ISAAC MODEL DISCOVERY OK: offline seed, metadata, fit gates and ordering")
