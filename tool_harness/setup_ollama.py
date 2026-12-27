"""Guided setup for local Ollama models."""
import http.client
import json
import getpass
import os
import platform
import re
import shlex
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import agent
import config
import debug
import hardware
import model_discovery
import terminal_ui
import units
from cli_i18n import translator
from cli_presentation import say
from i18n import SUPPORTED_LANGUAGES, Translator


MODEL_CATALOG_PATH = Path(__file__).resolve().parent / "model_catalog.json"


def _load_catalog(key, path=MODEL_CATALOG_PATH):
    """Load a curated section; installed models still come from Ollama."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        models = data[key]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as e:
        raise RuntimeError(
            translator().t("setup.catalog.invalid", path=path, error=e)) from e
    required = {"name", "reference", "benchmark", "benchmark_source", "scores"}
    if not isinstance(models, list) or not models or not all(
            isinstance(item, dict) and required <= item.keys()
            and isinstance(item["name"], str) and item["name"].strip()
            and isinstance(item["reference"], str) and item["reference"].strip()
            and isinstance(item["scores"], dict)
            for item in models):
        raise RuntimeError(translator().t("setup.catalog.not_list", path=path))
    # This section is the reviewed list, and every screen that draws it says so
    # on the row itself, next to rows that were merely found.
    return [{**item, "curated": True} for item in models]


LOCAL_CATALOG = _load_catalog("local")
TASK_VALUES = ("fix_bug", "build_new", "explain_code")
# How much of the accelerator the suggested precision is allowed to claim. A
# launch that runs out of memory still spends the hour it was given.
QUANTIZATION_HEADROOM = 0.9
_UNCHANGED = object()
_LOCAL_RESOLUTION_CACHE = {}
# The model screen has to draw fast and has to work with the network down. Each
# hf.co entry costs three requests, so resolving them one after another at the
# default eight second ceiling can freeze the screen for the best part of a
# minute on a bad link. They go together, under a short ceiling, and whatever
# misses it degrades to the honest "size unknown" state instead of stalling.
# The urlopen seam exists so the suite stays offline, which its first line
# promises.
LOCAL_RESOLUTION_TIMEOUT = 4
LOCAL_RESOLUTION_URLOPEN = urllib.request.urlopen

CONTEXT_LEVELS = [
    ("context.compact", 8192),
    ("context.standard", 16384),
    ("context.long", 32768),
    ("context.extended", 65536),
]
MIN_CONTEXT = 8192

# The thinking levels an API profile can carry, in the order the screen draws
# them, and the empty one first because a provider that was never asked for
# reasoning is the state a new profile starts in. Both screens that offer this
# used to spell the list out for themselves, and a list written twice is a list
# that can disagree with itself; a test answering either of them by position
# had nothing to derive that position from but the same literal, copied a third
# time.
API_THINKING_LEVELS = [None, "low", "medium", "high"]
API_THINKING_KEYS = ["thinking.disabled", "thinking.low", "thinking.medium",
                     "thinking.high"]

# The provider_name a local llama.cpp profile carries. Written by
# setup_llamacpp and read by the screens that have to tell a local engine apart
# from somebody's remote endpoint, so it is one constant rather than three
# copies of the same string.
LLAMACPP_PROVIDER_NAME = "llama.cpp"


def _base_url():
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/")


class OllamaLocal:
    def __init__(self, base_url=None):
        self.base_url = (base_url or _base_url()).rstrip("/")

    def _request(self, method, path, payload=None, timeout=10):
        payload_bytes = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base_url + path, data=payload_bytes, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def version(self):
        return self._request("GET", "/api/version", timeout=2).get("version")

    def models(self):
        return self._request("GET", "/api/tags").get("models", [])

    def show(self, model):
        return self._request("POST", "/api/show", {"model": model})


def max_context(show):
    candidates = []
    for key, value in (show.get("model_info") or {}).items():
        if key.endswith(".context_length") and "original_context" not in key:
            try:
                candidates.append(int(value))
            except (TypeError, ValueError):
                pass
    return max(candidates) if candidates else None


def format_context(value):
    if value % 1024 == 0:
        return f"{value // 1024}K"
    return f"{value:,}".replace(",", ".")


def parse_context(texto):
    value = texto.strip().lower().replace(".", "")
    multiplier = 1024 if value.endswith("k") else 1
    if multiplier != 1:
        value = value[:-1]
    try:
        return int(value) * multiplier
    except ValueError:
        return 0


def _title(title, explanation=None):
    parts = [title]
    if explanation:
        parts.extend(("", explanation))
    return "\n".join(parts)


def _select(tr, title, options, input_fn=input, explanation=None, initial=0,
                disabled=None):
    return terminal_ui.select(
        _title(title, explanation), options, input_fn=input_fn,
        prompt=tr.t("select.prompt"), invalid=tr.t("select.invalid"), initial=initial,
        disabled=disabled,
        more_above=tr.t("ui.more_above", count="{count}"),
        more_below=tr.t("ui.more_below", count="{count}"),
    )


def _choose_language(input_fn):
    languages = list(SUPPORTED_LANGUAGES)
    index = _select(
        Translator("en"), "Isaac CLI · Language / Idioma",
        [SUPPORTED_LANGUAGES[code] for code in languages], input_fn,
        "Use ↑/↓ e Enter · Use ↑/↓ and Enter",
    )
    return languages[index]


def _ollama_install_instructions(tr):
    terminal_ui.clear()
    say(tr.t("ollama.missing.title"))
    say(tr.t("ollama.missing.explain"))
    key = {"linux": "ollama.install.linux", "darwin": "ollama.install.macos",
             "windows": "ollama.install.windows"}.get(platform.system().lower(),
                                                       "ollama.install.other")
    say(tr.t(key))
    say(tr.t("ollama.install.retry"))


def _ensure_server(client, ollama_exe, tr=None):
    tr = tr or translator()
    try:
        return client.version(), None
    except (OSError, TimeoutError) as error:
        # Nothing listening is what this probe is asking about, and the answer
        # fits on one line. Anything else is a surprise and keeps its traceback.
        debug.note("setup_ollama._ensure_server probe",
                   f"Ollama is not answering yet: {error}")
    except Exception:
        debug.swallowed("setup_ollama._ensure_server probe")
    proc = subprocess.Popen([ollama_exe, "serve"], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(40):
        time.sleep(0.25)
        try:
            return client.version(), proc
        except Exception:
            if proc.poll() is not None:
                break
    if proc.poll() is None:
        proc.terminate()
    raise RuntimeError(tr.t("ollama.server.failed"))


def _download_model(ollama_exe, model, tr=None):
    tr = tr or translator()
    say(tr.t("model.download.running", model=model))
    result = subprocess.run([ollama_exe, "pull", model], check=False)
    if result.returncode != 0:
        raise RuntimeError(tr.t("model.download.failed", code=result.returncode))


def _model_item(model, recommended=False, catalog=None):
    normalized = model.removesuffix(":latest")
    slug = re.sub(r"[^a-z0-9]+", "-", normalized.lower()).strip("-") or "local"
    item = {
        "id": slug, "name": model, "base_model": model,
        "temperature": 0, "thinking_kind": "detect", "recommended": recommended,
    }
    if catalog:
        item["catalog"] = catalog
    return item


def _installed_models(installed):
    return [_model_item(model) for model in sorted(installed, key=str.casefold)]


def model_menu(recommended_items, installed, current_config, tr,
               row_machine=None):
    """The rows of the /model screen, and what each row means.

    Built here rather than inline in the screen, and public for the same reason
    `model_source_entries` and `_detect_engines` are: a check has to be able to
    answer this screen by naming a model instead of counting to it. A number
    typed into a check keeps passing while the row it lands on moves, which is
    how a green run ends up exercising a different model than it claims.

    Two rows carry no model and are what makes counting fragile: the section
    headings, which are drawn as disabled rows so nobody can land on them, and
    which sit at 0, 1 and after the last recommendation. Adding one curated
    model moves everything below it by one.

    Returns `entries` (what each row is: a heading is None, a model is its dict,
    and the last two are the markers the screen branches on), `options` (the
    text drawn), `headers` (the rows that cannot be chosen) and the built table.
    """
    catalogued = {
        item["base_model"].removesuffix(":latest").casefold()
        for item in recommended_items
    }
    configured_derivatives = {
        profile.get("model", "").removesuffix(":latest").casefold()
        for profile in ((current_config or {}).get("profiles") or {}).values()
        if profile.get("provider", "ollama") == "ollama"
        and profile.get("base_model")
        and profile.get("model") != profile.get("base_model")
    }
    local_items = [
        item for item in _installed_models(installed)
        if item["base_model"].removesuffix(":latest").casefold() not in catalogued
        and item["base_model"].removesuffix(":latest").casefold()
        not in configured_derivatives
    ]
    table = model_discovery.model_table(
        [_model_cells(item, installed, tr, row_machine)
         for item in recommended_items],
        row_machine, translate=tr.t,
        state_header=tr.t("model.table.installed"))
    entries = [
        None, None, *recommended_items, None, *local_items,
        "__back__", "__other__",
    ]
    options = [
        tr.t("model.section.recommended"),
        table["header"],
        *table["rows"],
        tr.t("model.section.installed", count=len(local_items)),
        *[item["base_model"] for item in local_items],
        tr.t("navigation.back"),
        model_discovery.text("model.discovery.other"),
    ]
    # The column headings sit immediately above the rows they name, rather than
    # in the explanation, because a second section follows and a heading five
    # lines away heads nothing. They are disabled lines: rows nobody can land on
    # by mistake.
    headers = {0, 1, len(recommended_items) + 2}
    return {"entries": entries, "options": options, "headers": headers,
            "table": table, "local_items": local_items}


def _is_installed(model, installed):
    wanted = model.removesuffix(":latest").casefold()
    return any(item.removesuffix(":latest").casefold() == wanted for item in installed)


def _model_cells(item, installed, tr, row_machine=None):
    """The cells for one suggested model, from the one piece every screen uses.

    The suggestion list is the screen the choice is made on, so evidence that
    only appears after the choice is evidence nobody used: the row carries the
    size, whether it fits, the throughput and the ranking with its owner, and
    the table above it writes each of those headings once.
    """
    base = item["base_model"]
    return model_discovery.model_row(
        item.get("row_model") or item, row_machine, translate=tr.t,
        fit=item.get("fit_cell") or model_discovery.EMPTY_CELL,
        fits=(item.get("fit_report") or {}).get("fits"),
        state=tr.t("model.table.installed_yes"
                   if _is_installed(base, installed)
                   else "model.table.installed_no"),
    )


def _is_local_engine(item):
    """Whether a saved openai_compatible profile is a local engine of ours.

    The protocol is not the question. A profile that carries an autostart
    command is a server this program starts on this machine, so listing it among
    somebody's remote endpoints would offer a model swap that queries a server
    which is not running, and would show the engine twice: once as an engine and
    once as an API. The provider name is checked too, for a profile written
    before autostart existed.
    """
    return (item.get("provider_name") == LLAMACPP_PROVIDER_NAME
            or bool((item.get("autostart") or {}).get("cmd")))


def _detect_engines(tr, which_fn=None, candidates=()):
    """The four sources, always listed, each saying what this machine has.

    Hiding an engine that is not installed is how Ollama disappeared from a
    machine that could have used it, leaving a screen whose absences nobody
    could tell apart from a program that never had the feature. So the menu is
    fixed and the evidence is in the label: what is already here says so, and
    what is not says so too, rather than being left out.

    Ollama is the one entry this program cannot install for the user, so its
    missing label promises nothing more than the screen behind it delivers,
    which is the official instructions and a way back. Installing it ourselves
    means the whole lifecycle, ownership record and removal included, and that
    is its own piece of work.

    Returns (entries, notes) where entries are (key, label) pairs.
    """
    import llama_cpp
    import local_models

    # Resolved when called, not when imported, so that whatever is standing in
    # for the filesystem sees the same machine the rest of this module does.
    which_fn = shutil.which if which_fn is None else which_fn
    entries = []
    notes = []

    server, owner = llama_cpp.find_server(
        which_fn=which_fn, candidates=candidates)
    try:
        ollama_models = local_models.ollama_manifests()
    except Exception:
        # Reading somebody else's store is a convenience, so failing to read it
        # shortens a label rather than stopping the screen.
        debug.swallowed("setup_ollama._detect_engines ollama store")
        ollama_models = []
    ollama_exe = which_fn("ollama")

    # Whose build it is decides nothing here and cost the row half its width, so
    # it stays in --debug, where the uninstall path is the one that needs it.
    debug.note("setup_ollama._detect_engines",
               f"llama-server: {server or 'none'} ({owner or 'nobody'})")
    entries.append(("llamacpp", tr.t("engine.llamacpp.found" if server is not None
                                     else "engine.llamacpp.install")))

    entries.append(("ollama", tr.t("engine.ollama.found",
                                   count=len(ollama_models))
                    if ollama_exe else tr.t("engine.ollama.install")))
    # The one line the owner asked for, and the only claim it makes is one this
    # program can keep: the weights are reused where they are. It says nothing
    # about speed, because the measurement this project has puts the two engines
    # inside each other's noise, pointing the other way.
    if ollama_exe and server is None and ollama_models:
        notes.append(tr.t("engine.llamacpp.reuse", count=len(ollama_models)))

    entries.append(("api", tr.t("engine.api")))
    entries.append(("modal", tr.t("engine.modal")))
    entries.append(("kaggle", tr.t("engine.kaggle")))
    return entries, notes


def _task_ruler(task, tr):
    return tr.t(f"onboarding.task.ruler.{task}") if task else ""


def _choose_task(data, input_fn, tr):
    stored = (data.get("onboarding") or {}).get("task")
    # The skip row sits after the tasks, so its index is however many there
    # are. Written as a literal 3 it was right only while there were exactly
    # three, and a fourth task would have moved the default highlight onto the
    # last task instead, silently.
    initial = (TASK_VALUES.index(stored) if stored in TASK_VALUES
               else len(TASK_VALUES))
    index = _select(
        tr, tr.t("onboarding.task.title"),
        [tr.t(f"onboarding.task.{value}") for value in TASK_VALUES]
        + [tr.t("onboarding.task.skip")],
        input_fn, tr.t("onboarding.task.explain"), initial=initial,
    )
    return TASK_VALUES[index] if index < len(TASK_VALUES) else None


def _store_onboarding(data, task):
    if task:
        data.setdefault("onboarding", {})["task"] = task
        return
    onboarding = data.get("onboarding")
    if isinstance(onboarding, dict):
        onboarding.pop("task", None)
        if not onboarding:
            data.pop("onboarding", None)


def _machine_profile(tr):
    try:
        profile = hardware.detect()
        if not isinstance(profile, dict):
            raise TypeError("hardware.detect returned a non-object")
        ram_mb = float(profile.get("ram_mb") or 0)
        cores = int(profile.get("cpu_cores") or 0)
        gpus = []
        for raw in profile.get("gpus") or []:
            if not isinstance(raw, dict):
                continue
            vram_mb = float(raw.get("vram_mb") or 0)
            if vram_mb <= 0:
                continue
            gpus.append({
                "name": raw.get("name") or tr.t("hardware.unknown"),
                "vram_mb": vram_mb,
                # Carried because the model table draws a throughput column
                # against this card, and dropping it here turned every cell in
                # that column into a dash on a card whose bandwidth is known.
                "bandwidth_gbs": raw.get("bandwidth_gbs"),
            })
    except Exception:
        debug.swallowed("setup_ollama._machine_profile")
        ram_mb = 0
        cores = 0
        gpus = []
    profile = {"gpus": gpus, "ram_mb": ram_mb, "cpu_cores": cores}
    ram_gib = ram_mb / 1024
    if not gpus:
        line = tr.t("hardware.local.no_gpu", ram=f"{ram_gib:.1f}", cores=cores)
    else:
        gpu_labels = tr.t("hardware.local.separator").join(
            tr.t(
                "hardware.local.gpu_item", name=item["name"],
                vram=f"{item['vram_mb'] / 1024:.1f}",
            )
            for item in gpus
        )
        line = tr.t(
            "hardware.local.summary", gpus=gpu_labels, ram=f"{ram_gib:.1f}", cores=cores,
        )
    return profile, line


def _row_machine(profile):
    """The card the suggestion rows are drawn against: this machine's.

    One profile for the whole list, because the column heading names the card
    once. What counts as one machine's worth of cards, including which of them
    lends its bandwidth to the estimate, is `hardware.summarise`.
    """
    return model_discovery.machine(**hardware.summarise(profile.get("gpus")))


def _catalog_row_name(reference):
    """The model's own name, without the path it happens to be fetched by.

    A curated entry is named by its reference, `hf.co/org/Model-GGUF:Q4_K_M`,
    which is forty-two columns of which the organisation, the word GGUF and the
    hosting prefix identify nothing to the person reading the row.
    """
    if not reference.startswith("hf.co/"):
        # An Ollama reference is already the model's name: `gpt-oss:20b`.
        return reference
    repo, _separator, selector = reference[len("hf.co/"):].partition(":")
    name = re.sub(r"[-_.]?gguf$", "", repo.split("/")[-1], flags=re.I)
    return f"{name} {selector}".strip() if selector else name


def _resolve_live(reference):
    """Live metadata for one catalogued reference, or None when unresolvable.

    Returning None is a real answer here: it becomes the "size unknown" state on
    screen, which is the honest thing to say about a model nobody measured.
    """
    if reference in _LOCAL_RESOLUTION_CACHE:
        return _LOCAL_RESOLUTION_CACHE[reference]
    try:
        live = model_discovery.resolve_hf_model(
            reference, catalog_path=MODEL_CATALOG_PATH,
            urlopen_fn=LOCAL_RESOLUTION_URLOPEN,
            timeout=LOCAL_RESOLUTION_TIMEOUT,
        )
    except model_discovery.DiscoveryError as error:
        debug.note(f"setup_ollama._resolve_live {reference}", str(error))
        live = None
    except Exception:
        debug.swallowed(f"setup_ollama._resolve_live {reference}")
        live = None
    # A failure is cached too. Without that, every redraw pays the timeout again
    # for the reference that already failed, which is the slowest case asking to
    # be repeated.
    _LOCAL_RESOLUTION_CACHE[reference] = live
    return live


def curated_gguf_models(task=None):
    """The reviewed catalogue, as GGUF files a download screen can offer.

    What Hugging Face answers to "what is popular in GGUF" is, on any given day,
    a page of 27B models and their uncensored derivatives: measured live on
    2026-08-24, one of six candidates survived resolution and it did not fit the
    card asking. A list like that is not an answer to "what can I run here", and
    the reviewed catalogue is: it is the only list in this program with evidence
    behind it and with small models in it.

    Entries that are not GGUF references are left out rather than shown broken.
    `gpt-oss:20b` is an Ollama name and there is no file to fetch behind it.
    """
    catalogued = [item for item in model_discovery.order_for_task(LOCAL_CATALOG, task)
                  if item["reference"].startswith("hf.co/")]
    pending = [item["reference"] for item in catalogued
               if item["reference"] not in _LOCAL_RESOLUTION_CACHE]
    if pending:
        with ThreadPoolExecutor(max_workers=len(pending)) as executor:
            list(executor.map(_resolve_live, pending))
    models = []
    for catalog in catalogued:
        live = _resolve_live(catalog["reference"])
        if not live or not live.get("repo") or not live.get("file"):
            continue
        # The live payload carries whatever evidence the seed happened to attach
        # to a neighbouring repository. The curated entry is the authority for
        # this model, and `curated` is what makes the row say so instead of
        # passing a reviewed model off as something the search just turned up.
        models.append({**live, "curated": True,
                       "benchmark": catalog["benchmark"],
                       "benchmark_source": catalog["benchmark_source"],
                       "benchmark_owner": catalog.get("benchmark_owner"),
                       "scores": catalog["scores"]})
    return models


def _resolved_local_catalog(task, profile, tr):
    local = hardware.summarise(profile.get("gpus"))
    vram_mb, gpu_count = local["vram_mb"], local["gpu_count"]
    overhead_mb = hardware.overhead_mb(gpu_count)
    ordered = model_discovery.order_for_task(LOCAL_CATALOG, task)
    pending = [
        item["reference"] for item in ordered
        if item["reference"].startswith("hf.co/")
        and item["reference"] not in _LOCAL_RESOLUTION_CACHE
    ]
    if pending:
        with ThreadPoolExecutor(max_workers=len(pending)) as executor:
            list(executor.map(_resolve_live, pending))
    items = []
    for catalog in ordered:
        reference = catalog["reference"]
        resolved = dict(catalog)
        live = _resolve_live(reference) if reference.startswith("hf.co/") else None
        if live:
            resolved.update(live)
            # The live payload carries its own benchmark evidence, derived from
            # the Kaggle seed. The curated entry is the authority for this
            # model, so it wins rather than being overwritten by a neighbour.
            resolved.update({
                "benchmark": catalog["benchmark"],
                "benchmark_source": catalog["benchmark_source"],
                "benchmark_owner": catalog.get("benchmark_owner"),
                "scores": catalog["scores"],
            })
        measured = model_discovery.carried_measurement(
            catalog, resolved.get("file"))
        if measured:
            resolved["measured_here"] = measured
        else:
            resolved.pop("measured_here", None)
        complete = all(
            key in resolved
            for key in ("model_bytes", "n_layers", "n_kv_heads", "head_dim")
        )
        item = _model_item(reference, recommended=True, catalog=catalog)
        # What the row is drawn from: the live size, geometry and evidence, under
        # the name a person recognises. The reference stays in `base_model`,
        # which is what Ollama is asked to pull.
        item["row_model"] = dict(resolved, name=_catalog_row_name(reference))
        item["row_model"].pop("quantization", None)
        if not gpu_count:
            # Without a GPU there is no VRAM to fit into, so "does not fit" would
            # be answering a question nobody asked. What the user needs to know
            # is that it runs on CPU and system RAM, and that this is slow.
            item["fit_label"] = (
                tr.t("model.fit.no_gpu_sized",
                     weights=units.gib(resolved["model_bytes"]))
                if complete else tr.t("model.fit.no_gpu")
            )
            # Nothing was computed against a card, because there is no card.
            # The column heading already says CPU, and the explanation above
            # the table says what that costs; inventing a yes here would be
            # claiming this machine's RAM holds the model, which nobody asked.
            item["fit_cell"] = model_discovery.EMPTY_CELL
        elif complete:
            report = model_discovery.fit_report(
                resolved, vram_mb, overhead_mb=overhead_mb,
                ram_mb=hardware.ram_available_mb(),
            )
            item["fit_report"] = report
            item["fit_label"] = model_discovery.format_fit(
                report, tr.t, state_key="model.fit.report",
                fit_yes_key="model.fit.fits", fit_no_key="model.fit.does_not_fit",
            )
            # The column is headed by the card, so the cell answers the card's
            # question and nothing else. The arithmetic behind it, weights
            # against cache against what the card has left, is what --debug is
            # for: on the row it cost a hundred and twenty columns per model.
            item["fit_cell"] = model_discovery.fit_cell(report, tr.t)
        else:
            item["fit_label"] = tr.t("model.fit.unknown")
            # Nothing resolved, so the size cell is a dash too and the pair
            # reads as what it is: this row could not be sized, so it cannot be
            # placed in a card either.
            item["fit_cell"] = model_discovery.EMPTY_CELL
        # The sentence the row no longer has room for stays reachable, for
        # every row and not only the ones that resolved.
        debug.note(f"setup_ollama._resolved_local_catalog {reference}",
                   item["fit_label"])
        items.append(item)
    return items


def _confirm_model_fit(model, input_fn, vram_mb=None, overhead_mb=None):
    """Show exact fit inputs and require consent when the model does not fit."""
    if vram_mb is None:
        vram_mb, gpu_count = model_discovery.local_vram()
        overhead_mb = hardware.overhead_mb(gpu_count)
    report = model_discovery.fit_report(
        model, vram_mb, overhead_mb=overhead_mb or hardware.overhead_mb(),
    )
    say(model_discovery.format_fit(report))
    say(model_discovery.benchmark_line(model))
    if report["fits"]:
        return report
    answer = input_fn(model_discovery.text("model.discovery.continue")).strip().casefold()
    return report if answer == model_discovery.text("model.discovery.yes") else None


def _is_prepared(prepared_fn, item):
    """Whether this exact file is already a dataset on the selected account.

    A lookup that cannot answer is unknown, not a failure. The screen exists to
    choose a precision, and losing it because Kaggle was unreachable would trade
    a missing mark for a missing screen.
    """
    if prepared_fn is None:
        return False
    try:
        return bool(prepared_fn(item))
    except (RuntimeError, OSError) as error:
        debug.note("setup_ollama._is_prepared", str(error))
        return False


def _choose_quantization(model, input_fn, tr, urlopen_fn=urllib.request.urlopen,
                         vram_mb=None, overhead_mb=None, prepared_fn=None):
    """Offer the other precisions of the model that was just chosen.

    Which model and how much of it are two different questions, and only the
    first was being asked. Fewer bits mean fewer bytes read per token and less
    memory, at a cost in quality nobody here has measured, so the screen states
    size and fit and says nothing about quality.

    Precision is also what decides whether the prepared weight on the Kaggle
    account still matches: the alias is built from the file name, so moving one
    row changes it, the attached dataset stops being found and the kernel goes
    back to downloading tens of gigabytes. That download has been measured at
    both 50 MB/s and 5.7 MB/s on the same day, so it is the difference between
    minutes and more than an hour of somebody's quota. The row that is already
    prepared says so, and is where the cursor starts.

    A weight that lives in a named public dataset has no other precision there.
    """
    if model.get("dataset_ref"):
        return model
    try:
        if "files" not in model and model.get("repo") and model.get("file"):
            # A curated row carries the one file that was reviewed, not the
            # shelf it came from. The shelf is one request away, and the
            # evidence stays the curated one.
            live = model_discovery.resolve_hf_model(
                model["repo"], model["file"], urlopen_fn=urlopen_fn)
            model = {**model, "files": live.get("files") or []}
        variants = model_discovery.quantization_variants(
            model, urlopen_fn=urlopen_fn)
    except model_discovery.DiscoveryError as error:
        debug.note("setup_ollama._choose_quantization", str(error))
        return model
    if not variants:
        return model
    if vram_mb is None:
        vram_mb, gpu_count = model_discovery.local_vram()
        overhead_mb = hardware.overhead_mb(gpu_count)
    # Heaviest first, and the cursor starts on the heaviest that fits. Filling
    # the accelerator is the point: a borrowed GPU costs the same hour whether
    # two thirds of it sit idle or not, and more bits of the same weights is
    # quality that this hour is already paying for. What it costs is bytes read
    # per token, so the row says the size and the fit and nothing about speed.
    ranked = sorted([model, *variants],
                    key=lambda item: -item["model_bytes"])
    options, entries, initial, tight, ready = [], [], None, None, None
    for item in ranked:
        report = model_discovery.fit_report(
            item, vram_mb, overhead_mb=overhead_mb or hardware.overhead_mb())
        if report["fits"]:
            available = max(0, report["vram_mb"] - report["overhead_mb"]) * 1024 ** 2
            used = report["model_bytes"] + report["kv_bytes"]
            # The cursor stops on the heaviest that still leaves room, not on
            # the heaviest that arithmetic allows. The one measured overshoot
            # of this estimate was 16% on the safe side, but a launch that runs
            # out of memory spends the hour anyway, so the default keeps a
            # tenth of the card in reserve and the tighter rows stay one keypress
            # away for whoever wants them.
            if initial is None and used <= available * QUANTIZATION_HEADROOM:
                initial = len(entries)
            if tight is None:
                tight = len(entries)
        prepared = _is_prepared(prepared_fn, item)
        if prepared and report["fits"] and ready is None:
            ready = len(entries)
        entries.append(item)
        options.append(tr.t(
            "model.quantization.option_prepared" if prepared
            else "model.quantization.option",
            quantization=model_discovery.quantization_label(item["file"]),
            size=units.gib(item["model_bytes"]),
            fit=tr.t("model.fit.fits") if report["fits"]
            else tr.t("model.fit.does_not_fit")))
    index = _select(
        tr, tr.t("model.quantization.title"), options, input_fn,
        tr.t("model.quantization.explain"),
        # A precision this account already has prepared wins the cursor, because
        # moving off it is what silently turns a five minute launch back into a
        # download. Otherwise the heaviest that leaves room, then whatever fits
        # at all, then the smallest, which is the only one with a chance.
        initial=(ready if ready is not None
                 else initial if initial is not None
                 else tight if tight is not None else len(entries) - 1))
    return entries[index]


def _resolve_custom_ollama(reference, input_fn, catalog_path=MODEL_CATALOG_PATH,
                           urlopen_fn=urllib.request.urlopen, tr=None):
    """Resolve an Ollama reference before pull, or disclose what is unknown."""
    if reference.startswith(("hf.co/", "https://huggingface.co/",
                             "http://huggingface.co/")):
        model = model_discovery.resolve_hf_model(
            reference, catalog_path=catalog_path, urlopen_fn=urlopen_fn,
        )
        chosen = _choose_quantization(
            model, input_fn, tr or translator(), urlopen_fn)
        report = _confirm_model_fit(chosen, input_fn)
        if report is None:
            return None
        # What the user typed is what they meant, and Ollama accepts it. Only a
        # file changed on the quantization screen has to be renamed, because
        # what they typed no longer names the file they picked.
        item = _model_item(
            reference if chosen["file"] == model["file"]
            else model_discovery.ollama_reference(chosen))
        item["resolved"] = report
        return item
    say(model_discovery.text(
      "model.discovery.unresolved",
      error=model_discovery.text("model.discovery.ollama_unresolved"),
  ))
    answer = input_fn(model_discovery.text("model.discovery.continue")).strip().casefold()
    return (_model_item(reference) if
            answer == model_discovery.text("model.discovery.yes") else None)


def _choose_other_ollama(input_fn, tr, catalog_path=MODEL_CATALOG_PATH,
                         urlopen_fn=urllib.request.urlopen):
    """One secondary screen for live discovery and exact Ollama references."""
    vram_mb, _gpus = model_discovery.local_vram()
    discovered, rows, header, legend, errors = model_discovery.live_candidates(
        catalog_path, translate=tr.t, urlopen_fn=urlopen_fn,
        memory_bytes=(vram_mb + hardware.ram_available_mb()) * 1024 * 1024)
    # Printing the causes here and then drawing a screen put them on the page the
    # alternate screen replaces, so on a real terminal nobody ever read them.
    # A candidate that failed explains why the list is shorter and belongs in
    # --debug; a discovery that returned nothing at all is the answer to what the
    # user just asked for, so its cause goes on the screen they are looking at.
    for error in errors:
        debug.note("setup_ollama._choose_other_ollama discovery", error)
    explanation = None if discovered else "\n".join(
        model_discovery.text("model.discovery.failed", error=error)
        for error in errors) or None
    entries = [*discovered, "__exact__", "__back__"]
    options = [
        *rows,
        model_discovery.text("model.discovery.exact"),
        model_discovery.text("model.discovery.back"),
    ]
    # The header and the legend are written once, above the list, and never as
    # a selectable row.
    explanation = "\n".join(filter(None, [explanation, header, legend])) or None
    index = _select(
        tr, model_discovery.text("model.discovery.section"), options, input_fn,
        explanation,
    )
    chosen = entries[index]
    if chosen == "__back__":
        return None
    if chosen == "__exact__":
        # A prompt asking for a "model reference" and nothing else is a question
        # only somebody who already knows the answer can answer, and there are
        # four accepted spellings of it.
        say(model_discovery.text("model.discovery.prompt.explain"))
        reference = input_fn(model_discovery.text("model.discovery.prompt")).strip()
        if not reference:
            return None
        try:
            return _resolve_custom_ollama(
                reference, input_fn, catalog_path, urlopen_fn, tr,
            )
        except model_discovery.DiscoveryError as error:
            say(model_discovery.text("model.discovery.unresolved", error=error))
            return None
    chosen = _choose_quantization(chosen, input_fn, tr, urlopen_fn)
    report = _confirm_model_fit(chosen, input_fn)
    if report is None:
        return None
    item = _model_item(model_discovery.ollama_reference(chosen))
    item["resolved"] = report
    return item


def _choose_context(limit, input_fn, tr):
    """Offer the contexts that fit, always including at least one.

    MIN_CONTEXT is the smallest rung worth offering when there is room for it,
    not a floor the hardware has to clear. Treated as a floor, a ceiling below
    it emptied the menu of every rung and then rejected every typed value,
    including the ceiling itself: a screen whose only working key was Back,
    under a prompt reading "use a value between 8K and 6,730".
    """
    levels = [level for level in CONTEXT_LEVELS if not limit or level[1] <= limit]
    if limit and limit not in {value for _, value in levels}:
        levels.append(("context.maximum", limit))
    # Below the smallest rung the ceiling is the only thing on offer, so it is
    # also the floor: the range the prompt names is never an empty one.
    floor = min(MIN_CONTEXT, limit) if limit else MIN_CONTEXT
    options = ([tr.t(key, limit=format_context(value)) for key, value in levels]
              + [tr.t("context.manual"), tr.t("navigation.back")])
    explanation = tr.t("context.explain")
    if limit:
        explanation += "\n" + tr.t("context.limit", limit=format_context(limit))
    index = _select(tr, tr.t("context.title"), options, input_fn, explanation)
    if index == len(levels) + 1:
        return None
    if index < len(levels):
        return levels[index][1]
    while True:
        say(_title(tr.t("context.title"), explanation))
        value = parse_context(input_fn(
            tr.t("context.manual.prompt", minimum=format_context(floor))))
        if floor <= value and (not limit or value <= limit):
            return value
        ceiling = format_context(limit) if limit else "∞"
        if limit and floor == limit:
            # A range of one is not a range, and naming it twice reads as a
            # typo in the program rather than as the only value that fits.
            say(tr.t("context.manual.only", limit=ceiling))
            continue
        say(tr.t("context.manual.invalid",
                 minimum=format_context(floor), limit=ceiling))


def _choose_thinking(item, input_fn, tr):
    if item["thinking_kind"] == "none":
        return False
    index = _select(
        tr, tr.t("thinking.gpt.title"),
        [tr.t("thinking.low"), tr.t("thinking.medium"), tr.t("thinking.high"),
         tr.t("navigation.back")],
        input_fn, tr.t("thinking.gpt.explain"), initial=1,
    )
    return ["low", "medium", "high", "__context__"][index]


def _save_ollama_profile(data, item, num_ctx, limit, thinking):
    """Persist a logical model; context does not create another model/profile."""
    base = item["base_model"]
    profiles = data.setdefault("profiles", {})
    duplicates = [
        name for name, profile in profiles.items()
        if profile.get("provider", "ollama") == "ollama"
        and (profile.get("base_model") or profile.get("model")) == base
    ]
    for name in duplicates:
        profiles.pop(name, None)
    name = item["id"]
    profiles[name] = {
        "provider": "ollama", "model": base, "base_model": base,
        "num_ctx": num_ctx, "context_limit": limit, "thinking": thinking,
        "temperature": item["temperature"],
    }
    data["default_profile"] = name
    return name


def _normalize_api_url(base_url):
    url = base_url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if url.endswith(suffix):
            url = url[:-len(suffix)]
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise RuntimeError(translator().t("api.url.invalid"))
    return url


def _api_http_message(error):
    detail = ""
    try:
        body = error.read().decode("utf-8", errors="replace")
        data = json.loads(body)
        item = data.get("error", data)
        detail = item.get("message", "") if isinstance(item, dict) else str(item)
    except (OSError, ValueError, AttributeError):
        pass
    detail = re.sub(r"(?i)(api[_ -]?key\s*[=:]?\s*)\S+",
                    lambda m: m.group(1) + translator().t("api.key.redacted"), detail)
    return f"HTTP {error.code}" + (f": {detail}" if detail else "")


def _list_api_models(base_url, api_key):
    """Query {base_url}/models live: the same call used to validate and to
    para trocar de model sem reinformar endpoint/key (ver _setup_api)."""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json",
                 "User-Agent": agent.USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as e:
        raise RuntimeError(_api_http_message(e)) from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            translator().t("api.connect.failed", reason=e.reason)) from e
    except http.client.HTTPException as e:
        raise RuntimeError(translator().t("api.connect.failed", reason=e)) from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise RuntimeError(translator().t("api.models.invalid_json")) from e
    return sorted(item.get("id") for item in payload.get("data", [])
                  if isinstance(item, dict) and item.get("id"))


def _validate_api(base_url, api_key, model):
    models = _list_api_models(base_url, api_key)
    if model not in models:
        close_matches = sorted(m for m in models if model.lower() in m.lower() or
                          m.lower() in model.lower())[:5]
        suggestion = (translator().t("api.model.suggestion",
                                     options=", ".join(close_matches))
                      if close_matches else "")
        raise RuntimeError(translator().t("api.model.unavailable",
                                          model=model, suggestion=suggestion))


def _api_profile_name(provider_name, model):
    slug = re.sub(r"[^a-z0-9]+", "-", (provider_name or "api").lower()).strip("-") or "api"
    return f"{slug}-{re.sub(r'[^a-z0-9]+', '-', model.lower()).strip('-')}"


def _ask_autostart(base_url, input_fn, tr):
    """Offer to manage a server the user runs themselves (llama-server or any
    other compatible one), the way isaacli already manages Ollama.

    Only offered for a local endpoint: there is nothing to start on a machine
    that is not this one. An empty answer keeps the previous behaviour, where
    the user starts the server before opening isaacli."""
    say(_title(tr.t("api.autostart.title"), tr.t("api.autostart.explain")))
    raw = input_fn(tr.t("api.autostart.prompt")).strip()
    if not raw:
        return None
    try:
        cmd = shlex.split(raw)
    except ValueError as e:
        say(tr.t("api.autostart.invalid", error=e))
        return None
    if not cmd:
        return None
    # /models is the route every OpenAI-compatible server has to answer, and
    # the probe counts any HTTP answer as up, so even a 404 proves reachability.
    return {"cmd": cmd, "health_url": base_url.rstrip("/") + "/models"}


def _setup_api(language, input_fn, config_file, tr, onboarding_task=_UNCHANGED):
    field_error = None
    while True:
        terminal_ui.clear()
        explanation = tr.t("api.explain")
        if field_error:
            explanation += "\n\n" + field_error
        say(_title(tr.t("api.title"), explanation))
        field_error = None
        name = input_fn(tr.t("api.name.prompt")).strip()
        base_url = input_fn(tr.t("api.url.prompt")).strip()
        model = input_fn(tr.t("api.model.prompt")).strip()
        if not name or not base_url or not model:
            field_error = tr.t("api.fields.missing")
            continue
        try:
            base_url = _normalize_api_url(base_url)
        except RuntimeError as e:
            field_error = tr.t("api.validation.failed", error=e)
            continue
        local_endpoint = config.is_local_endpoint(base_url)
        prompt_key = ("api.key.prompt.local" if local_endpoint
                      else "api.key.prompt")
        key = (getpass.getpass(tr.t(prompt_key)) if input_fn is input
                 else input_fn(tr.t(prompt_key))).strip()
        if not key and not local_endpoint:
            field_error = tr.t("api.key.missing")
            continue
        say(tr.t("api.validating"))
        try:
            _validate_api(base_url, key, model)
        except RuntimeError as e:
            validation_error = tr.t("api.validation.failed", error=e)
            action = _select(
                tr, tr.t("api.retry.title"),
                [tr.t("api.retry.yes"), tr.t("api.save.unverified"),
                 tr.t("navigation.back")], input_fn, validation_error,
            )
            if action == 0:
                continue
            if action == 2:
                return "__engine__"
        break
    index = _select(
        tr, tr.t("thinking.api.title"),
        [tr.t(key) for key in API_THINKING_KEYS], input_fn,
        tr.t("thinking.api.explain"),
        initial=API_THINKING_LEVELS.index("medium"),
    )
    thinking = API_THINKING_LEVELS[index]
    autostart = _ask_autostart(base_url, input_fn, tr) if local_endpoint else None
    profile_name = _api_profile_name(name, model)
    credential = f"api:{profile_name}"
    secret_path = (Path(config_file).with_name("secrets.json")
                    if config_file else None)
    config.save_secret(credential, key, secret_path)
    data = config.load(config_file)
    data["language"] = language
    if onboarding_task is not _UNCHANGED:
        _store_onboarding(data, onboarding_task)
    data["profiles"][profile_name] = {
        "provider": "openai_compatible", "provider_name": name,
        "base_url": base_url, "model": model, "thinking": thinking,
        "credential": credential, "temperature": 0,
    }
    if autostart:
        data["profiles"][profile_name]["autostart"] = autostart
    data["default_profile"] = profile_name
    config.save(data, config_file)
    return 0


def _setup_rented(run_fn, language, input_fn, config_file,
                  onboarding_task=_UNCHANGED):
    """One rented-GPU path shared by setup and the model selector."""
    from cli_i18n import set_language

    data = config.load(config_file)
    data["language"] = language
    if onboarding_task is not _UNCHANGED:
        _store_onboarding(data, onboarding_task)
    config.save(data, config_file)
    set_language(language)
    return run_fn(
        input_fn=input_fn, config_file=config_file, onboarding_task=onboarding_task,
    )


def _kaggle_fit(model, accelerator):
    """Restate fit for this accelerator after the file underneath changed."""
    report = model_discovery.fit_report(
        model, accelerator["vram_mb"], overhead_mb=accelerator["overhead_mb"])
    report.update({
        "machine_shape": next(
            name for name, item in _kaggle_accelerators().items()
            if item is accelerator),
        "machine_label": accelerator["label"],
        "gpu_count": accelerator["gpu_count"],
    })
    return report


def _kaggle_accelerators():
    import cli_kaggle

    return cli_kaggle.ACCELERATORS


def _dynamic_kaggle_selector(input_fn, catalog_path=MODEL_CATALOG_PATH,
                             urlopen_fn=urllib.request.urlopen, onboarding_task=None,
                             prepared_fn=None, saved_models=None,
                             machine_shape="NvidiaTeslaT4",
                             section="cli.kaggle.models.section",
                             title="cli.kaggle.models.title_t4"):
    """Combine the offline seed with live GGUF discovery for one rented card."""
    import cli_kaggle

    seeded = cli_kaggle._load_model_candidates(catalog_path)
    try:
        discovered, errors = model_discovery.discover_models(
            catalog_path, urlopen_fn=urlopen_fn,
            memory_bytes=cli_kaggle.ACCELERATORS[machine_shape]["vram_mb"] * 1024 * 1024,
        )
    except model_discovery.DiscoveryError as error:
        discovered, errors = [], [str(error)]
    # A repository that publishes no Q4_K_M is not a problem the user has to
    # read about while choosing a model. It is why one candidate is missing from
    # a list they never saw, which is exactly what --debug is for.
    for error in errors:
        debug.note("setup_ollama._dynamic_kaggle_selector discovery", error)
    merged = {}
    for item in [*seeded, *(saved_models or []), *discovered]:
        # A Hugging Face repository is one model on this screen. Its GGUF files
        # are quantization choices on the next screen. Keying this merge by the
        # file too put saved or curated Q4 and Q6 weights on separate rows even
        # though selecting either row immediately offered both files again.
        # The curated entry stays first and keeps the reviewed evidence.
        merged.setdefault(item["repo"].casefold(), item)
    accelerator = cli_kaggle.ACCELERATORS[machine_shape]
    models = []
    for item in merged.values():
        report = model_discovery.fit_report(
            item, accelerator["vram_mb"],
            overhead_mb=accelerator["overhead_mb"],
        )
        if report["fits"]:
            report.update({
                "machine_shape": machine_shape,
                "machine_label": accelerator["label"],
                "gpu_count": accelerator["gpu_count"],
            })
            models.append(report)
    models = model_discovery.order_for_task(models, onboarding_task)
    # The ruler belongs on the screen whose order it decided. Announcing it in
    # setup and then drawing a differently ordered list without it leaves the
    # order looking arbitrary.
    # This screen assigns T4 x2 to every candidate, so it may not describe the
    # P100 the seeded catalogue screen can still choose. Saying a smaller
    # accelerator is used when the model fits it, next to rows that all read
    # "T4 x2", would be describing a path this screen does not take.
    explanation = [model_discovery.text(title)]
    if onboarding_task:
        explanation.append(model_discovery.text(
            f"onboarding.task.ruler.{onboarding_task}"))
    # Every row on this screen runs on the same pair of T4s, so the card heads
    # the column once instead of being repeated down it.
    row_machine = cli_kaggle.accelerator_machine(machine_shape)
    table = model_discovery.model_table(
        cli_kaggle.model_rows(
            models, fit=model_discovery.text("model.fit.yes_cell")),
        row_machine, state_header=model_discovery.text("model.table.origin"),
        columns=("name", "rankings", "state"), legend="")
    selected = cli_kaggle._choose(
        "\n\n".join([
            model_discovery.text(section), *explanation,
            "\n".join([table["header"], table["legend"]])]),
        [
            *table["rows"],
            model_discovery.text("model.discovery.exact"),
        ],
        input_fn,
    )
    if selected < len(models):
        model = _choose_quantization(
            models[selected], input_fn, translator(), urlopen_fn,
            vram_mb=accelerator["vram_mb"],
            overhead_mb=accelerator["overhead_mb"], prepared_fn=prepared_fn)
        model = _kaggle_fit(model, accelerator)
        cli_kaggle.print_model_evidence(model)
        return model
    # The reference alone is enough, as on the local paths: without a file the
    # repository's Q4_K_M is resolved and the quantization screen below offers
    # the whole shelf with size and fit. Asking for a file name first made the
    # person type what that screen already lists.
    say(model_discovery.text("model.discovery.prompt.explain"))
    reference = input_fn(model_discovery.text("model.discovery.prompt")).strip()
    try:
        model = model_discovery.resolve_hf_model(
            reference, catalog_path=catalog_path, urlopen_fn=urlopen_fn,
        )
    except model_discovery.DiscoveryError as error:
        raise RuntimeError(str(error)) from error
    model = _choose_quantization(
        model, input_fn, translator(), urlopen_fn,
        vram_mb=accelerator["vram_mb"], overhead_mb=accelerator["overhead_mb"],
        prepared_fn=prepared_fn)
    report = model_discovery.fit_report(
        model, accelerator["vram_mb"], overhead_mb=accelerator["overhead_mb"],
    )
    say(model_discovery.format_fit(report))
    say(model_discovery.benchmark_line(model))
    if not report["fits"]:
        answer = input_fn(model_discovery.text("model.discovery.continue")).strip().casefold()
        if answer != model_discovery.text("model.discovery.yes"):
            raise RuntimeError(model_discovery.text("model.discovery.not_selected"))
    report.update({
        "machine_shape": machine_shape,
        "machine_label": accelerator["label"],
        "gpu_count": accelerator["gpu_count"],
    })
    return report


def run_kaggle(**kwargs):
    """Run cli_kaggle through the shared dynamic selector without duplicating flow."""
    import cli_kaggle

    return _with_dynamic_selector(
        cli_kaggle.run_kaggle, kwargs,
        kwargs.get("urlopen_fn", urllib.request.urlopen))


def run_modal(input_fn=None, config_file=None, onboarding_task=_UNCHANGED):
    """The Modal flow, with the same model screen drawn for the rented card."""
    import cli_modal

    if onboarding_task is _UNCHANGED:
        try:
            onboarding_task = (
                config.load(config_file).get("onboarding") or {}).get("task")
        except ValueError as error:
            say(translator().t("setup.error", error=error))
            return 1
    ask = input if input_fn is None else input_fn
    return cli_modal.run_modal(
        lambda shape: _dynamic_kaggle_selector(
            ask, onboarding_task=onboarding_task, machine_shape=shape,
            section="cli.modal.models.section", title="cli.modal.models.title"),
        input_fn=ask, config_file=config_file)


def run_prepare_assets(**kwargs):
    """Prepare the reusable assets from the same screens the launch uses.

    Preparation reaches Hugging Face to draw the model screen, but never reaches
    a saved endpoint, so the probe function is for the screen alone and does not
    travel into the entry point.
    """
    import cli_kaggle

    return _with_dynamic_selector(
        cli_kaggle.run_prepare_assets, kwargs,
        kwargs.pop("urlopen_fn", urllib.request.urlopen))


def _with_dynamic_selector(entry, kwargs, urlopen_fn):
    """Lend one Kaggle entry point the merged offline plus live model screen."""
    import cli_kaggle

    original_select = cli_kaggle._select_model
    onboarding_task = kwargs.pop("onboarding_task", _UNCHANGED)
    if onboarding_task is _UNCHANGED:
        try:
            onboarding_task = (
                config.load(kwargs.get("config_file")).get("onboarding") or {}
            ).get("task")
        except ValueError:
            debug.swallowed("setup_ollama._with_dynamic_selector onboarding")
            onboarding_task = None
    state = config.load(kwargs.get("config_file")).get("kaggle") or {}
    saved_models = [
        item for item in (state.get("models") or [])
        if isinstance(item, dict) and not cli_kaggle._replayable_model(item)
    ]
    legacy_model = (state.get("preference") or {}).get("model")
    if (isinstance(legacy_model, dict)
            and not cli_kaggle._replayable_model(legacy_model)
            and not any(
            item.get("repo") == legacy_model.get("repo")
            and item.get("file") == legacy_model.get("file")
            for item in saved_models)):
        saved_models.insert(0, legacy_model)
    cli_kaggle._select_model = lambda _input, catalog_path=MODEL_CATALOG_PATH, \
            prepared_fn=None: (
        _dynamic_kaggle_selector(
            _input, catalog_path=catalog_path, urlopen_fn=urlopen_fn,
            onboarding_task=onboarding_task, prepared_fn=prepared_fn,
            saved_models=saved_models,
        )
    )
    try:
        return entry(**kwargs)
    finally:
        cli_kaggle._select_model = original_select


def _run_setup(input_fn=input, config_file=None, initial_language=None,
                    ollama_only=False):
    if initial_language:
        language = initial_language
    else:
        try:
            language = _choose_language(input_fn)
        except KeyboardInterrupt:
            say("\n" + Translator("en").t("setup.cancelled"))
            return 130
    from cli_i18n import set_language
    set_language(language)
    tr = Translator(language)
    say(tr.t("setup.title") + "\n")
    onboarding_task = _UNCHANGED
    ruler_line = ""

    try:
        if not ollama_only:
            setup_data = config.load(config_file)
            previous_task = (setup_data.get("onboarding") or {}).get("task")
            onboarding_task = _choose_task(setup_data, input_fn, tr)
            _store_onboarding(setup_data, onboarding_task)
            if onboarding_task or previous_task:
                config.save(setup_data, config_file)
            ruler_line = _task_ruler(onboarding_task, tr)
            engine_explanation = tr.t("engine.explain")
            if ruler_line:
                engine_explanation += "\n" + ruler_line
            import llama_cpp

            engines, engine_notes = _detect_engines(
                tr, candidates=llama_cpp.profile_servers(setup_data))
            if engine_notes:
                engine_explanation += "\n" + "\n".join(engine_notes)
            engine = _select(
                tr, tr.t("engine.title"),
                [label for _key, label in engines], input_fn,
                engine_explanation,
            )
            chosen_engine = engines[engine][0]
            if chosen_engine == "llamacpp":
                import setup_llamacpp
                result = setup_llamacpp.run(
                    language, input_fn, config_file, tr, onboarding_task,
                )
                if result == "__engine__":
                    return _run_setup(input_fn, config_file, initial_language=language)
                return result
            if chosen_engine == "api":
                api_result = _setup_api(
                    language, input_fn, config_file, tr, onboarding_task,
                )
                if api_result == "__engine__":
                    return _run_setup(input_fn, config_file, initial_language=language)
                return api_result
            if chosen_engine in ("kaggle", "modal"):
                return _setup_rented(
                    run_kaggle if chosen_engine == "kaggle" else run_modal,
                    language, input_fn, config_file, onboarding_task,
                )
    except (RuntimeError, ValueError, urllib.error.URLError) as e:
        say(tr.t("setup.error", error=e))
        return 1
    except KeyboardInterrupt:
        say("\n" + tr.t("setup.cancelled"))
        return 130

    ollama_exe = shutil.which("ollama")
    if not ollama_exe:
        _ollama_install_instructions(tr)
        return 2

    client = OllamaLocal()
    started = None
    try:
        version, started = _ensure_server(client, ollama_exe, tr)
        installed = {m.get("name", "").removesuffix(":latest") for m in client.models()}
        current_config = config.load(config_file)
        machine, machine_line = _machine_profile(tr)
        row_machine = _row_machine(machine)
        # /model does not ask the task again, but it must not contradict the
        # answer either: reordering the same list differently in the two screens
        # would read as the recommendation having changed.
        if onboarding_task is _UNCHANGED:
            screen_task = (current_config.get("onboarding") or {}).get("task")
            ruler_line = _task_ruler(screen_task, tr)
        else:
            screen_task = onboarding_task
        recommended_items = _resolved_local_catalog(screen_task, machine, tr)
        while True:
            menu = model_menu(recommended_items, installed, current_config, tr,
                              row_machine)
            entries = menu["entries"]
            options = menu["options"]
            headers = menu["headers"]
            table = menu["table"]
            _current_profile, current_item = config.profile(current_config)
            modelo_atual = (
                (current_item.get("base_model") or current_item.get("model", ""))
                .removesuffix(":latest").casefold()
                if current_item else ""
            )
            initial = next(
                (i for i, entrada in enumerate(entries)
                 if isinstance(entrada, dict)
                 and entrada["base_model"].removesuffix(":latest").casefold()
                 == modelo_atual),
                0,
            )
            model_index = _select(
                tr, tr.t("model.title"), options, input_fn,
                terminal_ui.dim(
                    "\n".join(filter(None, [
                        tr.t("model.recommended.explain", version=version),
                        machine_line,
                        ruler_line,
                        tr.t("model.benchmark.scope"),
                        table["legend"],
                    ])), input_fn,
                ),
                initial=initial,
                disabled=headers,
            )
            chosen = entries[model_index]
            if chosen == "__back__":
                if ollama_only:
                    return 130
                return _run_setup(input_fn, config_file, initial_language=language)
            if chosen == "__other__":
                chosen = _choose_other_ollama(input_fn, tr)
                if chosen is None:
                    continue
            base = chosen["base_model"]
            if not _is_installed(base, installed):
                index = _select(
                    tr, tr.t("model.download.confirm", model=base),
                    [tr.t("model.download.yes"), tr.t("navigation.back")], input_fn,
                )
                if index:
                    continue
                _download_model(ollama_exe, base, tr)
                installed.add(base.removesuffix(":latest"))

            info = client.show(base)
            if "tools" not in set(info.get("capabilities") or []):
                say(tr.t("model.tools.missing", model=base))
                return 1
            if chosen.get("thinking_kind") == "detect":
                chosen["thinking_kind"] = (
                    "levels" if "thinking" in set(info.get("capabilities") or []) else "none"
                )
            limit = max_context(info)
            voltar_modelo = False
            while True:
                num_ctx = _choose_context(limit, input_fn, tr)
                if num_ctx is None:
                    voltar_modelo = True
                    break
                thinking = _choose_thinking(chosen, input_fn, tr)
                if thinking == "__context__":
                    continue
                if thinking == "__model__":
                    voltar_modelo = True
                    break
                break
            if not voltar_modelo:
                break

        data = config.load(config_file)
        data["language"] = language
        if onboarding_task is not _UNCHANGED:
            _store_onboarding(data, onboarding_task)
        _save_ollama_profile(data, chosen, num_ctx, limit, thinking)
        config.save(data, config_file)
        return 0
    except (RuntimeError, ValueError, urllib.error.URLError) as e:
        say(tr.t("setup.error", error=e))
        return 1
    except KeyboardInterrupt:
        say("\n" + tr.t("setup.cancelled"))
        return 130
    finally:
        if started and started.poll() is None:
            started.terminate()
            try:
                started.wait(timeout=3)
            except subprocess.TimeoutExpired:
                started.kill()
                started.wait(timeout=3)


def run_setup(input_fn=input, config_file=None):
    # A single alternate buffer keeps the main terminal from showing between
    # steps. Without Ollama, the instructions have to stay visible.
    if not shutil.which("ollama") or not terminal_ui.interactive(input_fn):
        return _run_setup(input_fn, config_file)
    with terminal_ui.alternate_screen(input_fn):
        code = _run_setup(input_fn, config_file)
    if code != 0:
        try:
            language = config.load(config_file).get("language", "en")
        except ValueError:
            language = "en"
        key = "setup.cancelled" if code == 130 else "setup.incomplete"
        say(Translator(language).t(key))
    return code


def model_source_entries(data, tr, which_fn=None):
    """What the /model source screen offers, as (entries, options, initial).

    Built here rather than inline in the screen so a check can ask for the
    position of an entry by name instead of hard-coding a number. A number
    keeps passing while quietly selecting a different source, which is the kind
    of green that hides a regression, and this screen has already grown one
    entry.
    """
    kaggle_profiles = [
        (name, item) for name, item in (data.get("profiles") or {}).items()
        if item.get("provider") == "openai_compatible"
        and item.get("provider_name") == "Kaggle"
    ]
    # A llama.cpp profile is stored as openai_compatible because that is the
    # protocol it speaks, but it is a local engine, not somebody's endpoint.
    # Left in the API list it would be offered for a model swap that queries a
    # server which is not running, so it gets its own entry and its own screen.
    llamacpp_profiles = [
        (name, item) for name, item in (data.get("profiles") or {}).items()
        if item.get("provider") == "openai_compatible" and _is_local_engine(item)
    ]
    api_profiles = [
        (name, item) for name, item in (data.get("profiles") or {}).items()
        if item.get("provider") == "openai_compatible"
        and item.get("provider_name") != "Kaggle"
        and not _is_local_engine(item)
    ]
    kaggle_state = "model.configured" if kaggle_profiles else "model.not_configured"

    # The same detection the setup screen runs, so a feature that exists in one
    # branch exists in the other. This screen used to be a fixed list, which is
    # how the local engine could work in setup and be unreachable from /model.
    import llama_cpp

    engines, _notes = _detect_engines(
        tr, which_fn=which_fn, candidates=llama_cpp.profile_servers(data))
    entries = []
    options = []
    for key, label in engines:
        if key in ("api", "kaggle", "modal"):
            continue
        entries.append(key)
        options.append(label)
    entries.append("modal")
    options.append(tr.t("engine.modal"))
    entries.append("kaggle")
    options.append(tr.t("engine.kaggle.state", state=tr.t(kaggle_state)))
    for name, item in api_profiles:
        entries.append(("api", name))
        options.append(f"{item.get('provider_name') or 'API'} · {item.get('model')}")
    entries.append("api_new")
    options.append(tr.t("api.configure.new"))

    current = data.get("default_profile")
    initial = next(
        (index for index, entry in enumerate(entries)
         if (entry == "kaggle" and any(name == current
                                       for name, _item in kaggle_profiles))
         or (entry == "llamacpp" and any(name == current
                                         for name, _item in llamacpp_profiles))
         or (isinstance(entry, tuple) and entry[1] == current)),
        0,
    )
    return entries, options, initial


def _select_configured_api(input_fn, config_file, language, tr, release_fn=None):
    data = config.load(config_file)
    api_profiles = [
        (name, item) for name, item in (data.get("profiles") or {}).items()
        if item.get("provider") == "openai_compatible"
        and item.get("provider_name") != "Kaggle"
        and not _is_local_engine(item)
    ]
    entries, options, initial = model_source_entries(data, tr)
    index = _select(
        tr, tr.t("model.source.title"), options, input_fn,
        tr.t("model.source.explain"), initial=initial,
    )
    chosen = entries[index]
    if chosen == "ollama":
        return "__ollama__"
    if chosen == "llamacpp":
        import setup_llamacpp
        result = setup_llamacpp.run(language, input_fn, config_file, tr,
                                    release_fn=release_fn)
        # Going back out of the local screen returns to this one rather than
        # leaving the session on whatever was selected before it opened.
        if result == "__engine__":
            return _select_configured_api(
                input_fn, config_file, language, tr, release_fn)
        return result
    if chosen in ("kaggle", "modal"):
        return _setup_rented(run_kaggle if chosen == "kaggle" else run_modal,
                             language, input_fn, config_file)
    if chosen == "api_new":
        return _setup_api(language, input_fn, config_file, tr)

    name, original = next(
        (entry for entry in api_profiles if entry[0] == chosen[1]))
    item = dict(original)
    import cli_modal
    if item.get("credential") == cli_modal.SECRET:
        # One app serves one model, and asking which would start the machine.
        data["default_profile"] = name
        config.save(data, config_file)
        return 0
    secret_path = Path(config_file).with_name("secrets.json") if config_file else None
    try:
        key = config.load_secret(item.get("credential"), secret_path)
        models = _list_api_models(item["base_url"], key)
    except (RuntimeError, KeyError) as e:
        say(tr.t("api.model.fetch.failed", error=e))
        models = None
    if models:
        atual_modelo = item.get("model")
        inicial_modelo = models.index(atual_modelo) if atual_modelo in models else 0
        escolha_modelo = _select(
            tr, tr.t("api.model.select.title"), models, input_fn,
            tr.t("api.model.select.explain"), initial=inicial_modelo,
        )
        novo_modelo = models[escolha_modelo]
        if novo_modelo != atual_modelo:
            item["model"] = novo_modelo
            # The profile name follows the model (same convention as
            # _setup_api); without this the UI would show the old model's slug
            # after the swap.
            novo_nome = _api_profile_name(item.get("provider_name"), novo_modelo)
            if novo_nome != name and novo_nome not in data["profiles"]:
                data["profiles"].pop(name, None)
                name = novo_nome
    current = item.get("thinking")
    initial = (API_THINKING_LEVELS.index(current)
               if current in API_THINKING_LEVELS else 0)
    choice = _select(
        tr, tr.t("thinking.api.title"),
        [tr.t(key) for key in API_THINKING_KEYS],
        input_fn, tr.t("thinking.api.explain"), initial=initial,
    )
    item["thinking"] = API_THINKING_LEVELS[choice]
    data["profiles"][name] = item
    data["default_profile"] = name
    config.save(data, config_file)
    return 0


def run_model_selector(input_fn=input, config_file=None, release_fn=None):
    """Troca model sem repetir language, workspace ou o restante do setup."""
    try:
        data = config.load(config_file)
        language = data.get("language") or "en"
        tr = Translator(language)
        with terminal_ui.alternate_screen(input_fn):
            source = _select_configured_api(
                input_fn, config_file, language, tr, release_fn)
            if source == "__ollama__":
                source = _run_setup(
                    input_fn, config_file, initial_language=language,
                    ollama_only=True,
                )
            # The alternate screen is torn down on the way out of this block,
            # taking with it everything printed inside it. A path that failed
            # says why on that screen and then the REPL says only "model
            # unchanged", which is how a Kaggle launch that reported a real
            # error looked, from the outside, like the command doing nothing.
            # The reason is held on screen until it has been read.
            if source not in (0, 130) and terminal_ui.interactive(input_fn):
                try:
                    input_fn("\n" + tr.t("model.failed.acknowledge"))
                except (EOFError, KeyboardInterrupt):
                    # Not reading the reason is allowed; it does not turn a
                    # failure into a cancellation, so the code is unchanged.
                    print()
            return source
    except (RuntimeError, ValueError, urllib.error.URLError) as e:
        say(Translator("en").t("setup.error", error=e))
        return 1
    except KeyboardInterrupt:
        say("\n" + Translator("en").t("setup.cancelled"))
        return 130
