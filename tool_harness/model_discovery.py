"""Discover GGUF models and resolve exact Hugging Face metadata.

The curated JSON remains the offline seed and benchmark authority. Live
discovery can add candidates, but it cannot manufacture quality evidence.
"""
import http.client
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import agent
import debug
import gguf
import hardware
import units
from cli_i18n import t


HF_ROOT = "https://huggingface.co"
HF_API = HF_ROOT + "/api/models"
# The benchmark leaderboards Hugging Face builds from what model repositories
# declare in `.eval_results`. Every row is self-reported by the model's owner
# (on 2026-09-14 none of the 111 rows was `verified`), and every row links the
# source it came from, which is what lets a model released next month reach the
# list without anybody typing it into the catalogue.
LEADERBOARDS = {
    "swebench_verified": "SWE-bench/SWE-bench_Verified",
    "swebench_pro": "ScaleAI/SWE-bench_Pro",
}
# Weight bytes per parameter of a Q4_K_M file, the precision the rows are sized
# at. Measured from two files: Ornith-1.5-9B 5780090816 B over 9.7B parameters
# and Ornith-1.5-35B-A3B 21713463040 B over 36.0B, both about 0.60. Only a
# pre-filter: the fit shown on screen is computed from the real file.
Q4_K_M_BYTES_PER_PARAMETER = 0.6
# How many leaderboard models are resolved per screen, best score first. Each
# costs about five requests, and the screen has to draw in seconds.
LEADERBOARD_CANDIDATES = 12
DEFAULT_TIMEOUT = 8
DEFAULT_CONTEXT = 16384
# A benchmark string is a proper noun and a number and stays as published. The
# absence of one is a sentence this program writes, so it is translated like
# every other sentence: a Portuguese screen was printing "no public score on the
# accepted coding benchmarks" in the middle of it.
NO_PUBLIC_SCORE_KEY = "model.score.none"


def no_public_score(translate=None):
    return (translate or text)(NO_PUBLIC_SCORE_KEY)
# Artificial Analysis runs its own evaluations on the original weights, so its
# figures are third-party measurements, unlike the self-reported rows above.
# Each task leads with the one of its rulers that asks the task's question:
# Terminal-Bench 4.1 is an agent working in a terminal, FrontierCode-AA writes
# new code, and the Intelligence Index is the broad one for explaining.
TASK_RULERS = {
    "fix_bug": (
        "aa_terminal_bench", "swebench_verified", "swebench_lite",
        "swebench_pro", "aider_polyglot",
    ),
    "build_new": ("aa_frontiercode", "aider_polyglot", "livecodebench_v6"),
    "explain_code": ("aa_intelligence", "gpqa_diamond"),
}


class DiscoveryError(RuntimeError):
    pass


def text(key, **values):
    return t(key, **values)


def _json_request(url, timeout=DEFAULT_TIMEOUT, urlopen_fn=urllib.request.urlopen):
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": agent.USER_AGENT},
    )
    try:
        with urlopen_fn(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise DiscoveryError(text(
            "model.discovery.error.http", code=error.code, url=url,
        )) from error
    except urllib.error.URLError as error:
        raise DiscoveryError(text(
            "model.discovery.error.request", reason=error.reason, url=url,
        )) from error
    except (OSError, json.JSONDecodeError, UnicodeDecodeError,
            http.client.HTTPException) as error:
        raise DiscoveryError(text(
            "model.discovery.error.request", reason=error, url=url,
        )) from error


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


_HEAD_OPENER = urllib.request.build_opener(_NoRedirect)


def _content_length(url, timeout=DEFAULT_TIMEOUT,
                    urlopen_fn=urllib.request.urlopen):
    """The file size Hugging Face declares, read without following the file.

    A weight on Xet storage answers HEAD with a 302 to a URL signed for GET, and
    following it ends in HTTP 400 (Ornith-1.5-397B-Q4_K_M.gguf, measured
    2026-09-14). The 302 itself carries X-Linked-Size, the real size, so the
    redirect is not followed.
    """
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": agent.USER_AGENT},
    )
    if urlopen_fn is urllib.request.urlopen:
        urlopen_fn = _HEAD_OPENER.open
    try:
        with urlopen_fn(request, timeout=timeout) as response:
            value = (response.headers.get("X-Linked-Size")
                     or response.headers.get("Content-Length"))
    except urllib.error.HTTPError as error:
        linked = error.headers.get("X-Linked-Size") if error.headers else None
        if 300 <= error.code < 400 and linked:
            value = linked
        else:
            raise DiscoveryError(text(
                "model.discovery.error.size_http", code=error.code,
            )) from error
    except urllib.error.URLError as error:
        raise DiscoveryError(text(
            "model.discovery.error.size_request", reason=error.reason,
        )) from error
    except (OSError, http.client.HTTPException) as error:
        raise DiscoveryError(text(
            "model.discovery.error.size_request", reason=error,
        )) from error
    try:
        size = int(value)
    except (TypeError, ValueError) as error:
        raise DiscoveryError(text("model.discovery.error.size_missing")) from error
    if size <= 0:
        raise DiscoveryError(text("model.discovery.error.size_invalid"))
    return size


def parse_hf_reference(reference, file_name=None):
    """Return (repo, file or selector) for supported HF and Ollama syntax."""
    raw = str(reference or "").strip()
    if not raw:
        raise DiscoveryError(text("model.discovery.error.empty"))
    if raw.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(raw)
        if parsed.hostname not in {"huggingface.co", "www.huggingface.co"}:
            raise DiscoveryError(text("model.discovery.error.host"))
        parts = [urllib.parse.unquote(item) for item in parsed.path.split("/") if item]
        if len(parts) < 2:
            raise DiscoveryError(text("model.discovery.error.url_repo"))
        repo = "/".join(parts[:2])
        if len(parts) >= 5 and parts[2] in {"blob", "resolve"}:
            return repo, "/".join(parts[4:])
        # The file info panel of the repository page puts the file in the query
        # (?show_file_info=name.gguf), which is what the browser hands over.
        shown = urllib.parse.parse_qs(parsed.query).get("show_file_info")
        return repo, file_name or (shown[0] if shown else None)
    if raw.startswith("hf.co/"):
        raw = raw[len("hf.co/"):]
        repo, separator, selector = raw.partition(":")
        if len(repo.split("/")) != 2:
            raise DiscoveryError(text("model.discovery.error.hf_syntax"))
        return repo, selector if separator else file_name
    parts = raw.split()
    repo = parts[0]
    selected_file = file_name or (parts[1] if len(parts) == 2 else None)
    if len(repo.split("/")) != 2 or len(parts) > 2:
        raise DiscoveryError(text("model.discovery.error.syntax"))
    return repo, selected_file


def _model_id(payload):
    return payload.get("id") or payload.get("modelId")


def _base_model(payload):
    card = payload.get("cardData") or {}
    base = card.get("base_model") or payload.get("base_model")
    if isinstance(base, list):
        base = next((item for item in base if isinstance(item, str)), None)
    if isinstance(base, dict):
        base = base.get("name") or base.get("id")
    return base if isinstance(base, str) and len(base.split("/")) == 2 else None


# What a repository publishes is not a name this program chose, and the file
# name ends up inside a Python literal in the kernel Kaggle runs on the user's
# account. Rendering refuses an unusable name, which is the guarantee; leaving
# it out here as well means it is never offered in the first place, so the
# refusal cannot arrive after a model has been chosen.
SAFE_GGUF_NAME = re.compile(r"[A-Za-z0-9_./+ -]+")


# Unsloth publishes some models twice: the root files in its own layout, which
# only its llama.cpp fork loads, and the same tensors renamed for mainline
# llama.cpp under this folder, with a `.gguf_file` extension "so that tools
# listing this repo do not mix the two layouts" (unsloth/Inkling-2-Mini-GGUF,
# Mainline_Support/README.md, read 2026-12-16). This program runs mainline, so
# where a root file has a twin here, the twin is the file.
MAINLINE_DIR = "Mainline_Support/"


def _gguf_files(payload):
    names = []
    mainline = set()
    for sibling in payload.get("siblings") or []:
        name = sibling.get("rfilename") if isinstance(sibling, dict) else None
        if not isinstance(name, str):
            continue
        if name.startswith(MAINLINE_DIR) and name.lower().endswith(".gguf_file"):
            mainline.add(name)
        elif not name.lower().endswith(".gguf"):
            continue
        if ".." in name or not SAFE_GGUF_NAME.fullmatch(name):
            debug.note("model_discovery._gguf_files",
                       f"skipping a file whose name cannot be used safely: {name[:80]}")
            mainline.discard(name)
            continue
        if name not in mainline:
            names.append(name)
    return [twin if (twin := f"{MAINLINE_DIR}{name}_file") in mainline else name
            for name in names]


def quantization_bits(file_name):
    """The bits per weight a precision label names, or None.

    `UD-Q4_K_XL` is 4, `IQ3_XXS` is 3, `BF16` is 16. Only a ranking key for
    choosing a default file before any size is known; the fit is decided later
    from the real sizes.
    """
    label = quantization_label(file_name).casefold()
    match = re.search(r"(?:^|[-_.])i?q(\d+)", label)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:^|[-_.])b?f(\d+)", label)
    return int(match.group(1)) if match else None


def weight_files(files):
    """The files that are the model itself, without projectors and drafters.

    A repository's weights are the bulk of its files and share one name; the
    projector (`mmproj-*`), the speculative drafter (`dspark-*`) and the
    calibration data carry other names. The most common name is the model, and
    on a tie the name the others are built on: `dspark-inkling-2-mini` names
    the drafter of `inkling-2-mini`, never the other way round.

    A projector is known by name, because counting is not enough: three of them
    beside a single weight outnumber the model. When only one file is left and
    it names no precision (`model.gguf`), it is the model.
    """
    models = [name for name in files if "mmproj" not in name.casefold()]
    stems = {}
    for name in models:
        stem = _weight_stem(name)
        if stem is not None and not SPLIT_GGUF.search(name):
            stems.setdefault(stem, []).append(name)
    if not stems:
        alone = len(models) == 1 and not SPLIT_GGUF.search(models[0])
        return models if alone else []
    best = max(stems, key=lambda stem: (
        len(stems[stem]), sum(stem in other for other in stems if other != stem)))
    return stems[best]


def _select_gguf(files, selector=None):
    if not files:
        raise DiscoveryError(text("model.discovery.error.no_gguf"))
    if selector:
        wanted = selector.casefold()
        exact = [name for name in files if name.casefold() == wanted]
        if exact:
            return exact[0]
        normalized = re.sub(r"[^a-z0-9]", "", wanted)
        matches = [name for name in files
                   if normalized in re.sub(r"[^a-z0-9]", "", name.casefold())]
        if len(matches) == 1:
            return matches[0]
        # Q6_K is also the start of Q6_K_L: the file at exactly that precision
        # is the one that was asked for.
        same = [name for name in weight_files(files)
                if quantization_label(name).casefold() == wanted]
        if len(same) == 1:
            return same[0]
        # A file in a subfolder is a variant of the one at the top: JetBrains
        # publishes Mellum2.1's Q4_K_M at the root and an MTP-grafted Q4_K_M
        # under mtp/. Asking for the precision means the plain one; a variant
        # is still reachable by its exact path.
        top_level = [name for name in matches if "/" not in name]
        if len(top_level) == 1:
            return top_level[0]
        if not matches:
            raise DiscoveryError(text(
                "model.discovery.error.no_match", selector=selector,
            ))
        raise DiscoveryError(text(
            "model.discovery.error.many_matches", selector=selector,
        ))
    # With every weight split into parts, a part is what gets named, so that the
    # caller refuses the repository for that and not a drafter passing for it.
    pool = (weight_files(files)
            or [name for name in files if SPLIT_GGUF.search(name)] or files)
    preferred = [name for name in pool if "q4_k_m" in name.casefold()]
    if preferred:
        return min(preferred, key=len)
    # No Q4_K_M: the precision nearest to four bits stands in, so a repository
    # that publishes only IQ3 and Q2 files is still a model and not an error.
    # It is the starting row only; which precision fits each machine is chosen
    # from the real sizes by `choose_quantizations`.
    ranked = [name for name in weight_files(files)
              if quantization_bits(name) is not None]
    if ranked:
        return min(ranked, key=lambda name: (
            abs(quantization_bits(name) - 4), -quantization_bits(name), len(name)))
    if len(weight_files(files)) == 1:
        return weight_files(files)[0]
    raise DiscoveryError(text("model.discovery.error.file_required"))


LINEAR_ATTENTION_KEYS = ("linear_num_key_heads", "linear_num_value_heads",
                         "linear_key_head_dim", "linear_value_head_dim",
                         "linear_conv_kernel_dim")


def _caching_layers(payload, block_count):
    """How many of a model's layers actually hold a KV cache.

    A dense model caches in every layer, and declares neither of the two fields
    read here: checked against Qwen/Qwen3-4B, which has no `layer_types` and no
    `full_attention_interval`. So "the field is absent, bill every layer" is
    not a precaution somebody invented, it is the literal reading of what a
    dense model says about itself, and it is also the safe side: overestimating
    refuses a window that would have fitted, underestimating saves a profile
    that will not load, and only the second costs GPU quota to discover.

    A hybrid model says it twice, and both are read. Qwen3.8-27B declares
    `layer_types` with 16 `full_attention` among 64, and
    `full_attention_interval: 4` over 64 layers, which is the same 16 by
    division; llama.cpp then reported 16 layers of cache for the same weights.
    When the two disagree, the larger wins, because a disagreement means the
    file is not understood and an unclear file gets the pessimistic reading.
    """
    counts = []
    types = payload.get("layer_types")
    if isinstance(types, list) and types:
        full = sum(1 for entry in types if entry == "full_attention")
        if full:
            counts.append(full)
    interval = payload.get("full_attention_interval")
    if isinstance(interval, int) and not isinstance(interval, bool) and interval > 0:
        counts.append(max(1, block_count // interval))
    if not counts:
        return block_count
    return min(block_count, max(counts))


def _recurrent_bytes(payload, recurrent_layers):
    """The fixed state of the non-attention layers, or None when unreadable.

    None is not zero. Zero would say the layers cost nothing, which is the
    optimistic error this whole correction exists to avoid; None says the model
    is hybrid and this program cannot size it, and the caller answers that by
    declining the discount altogether rather than by guessing.
    """
    if recurrent_layers <= 0:
        return 0
    try:
        heads_k, heads_v, dim_k, dim_v, conv = (
            int(payload[name]) for name in LINEAR_ATTENTION_KEYS)
    except (KeyError, TypeError, ValueError):
        return None
    return hardware.recurrent_state_bytes(
        recurrent_layers, heads_k, heads_v, dim_k, dim_v, conv)


def _geometry(config_payload):
    payload = config_payload.get("text_config") or config_payload
    try:
        layers = int(payload["num_hidden_layers"])
        kv_heads = int(payload["num_key_value_heads"])
        head_dim = payload.get("head_dim")
        if head_dim is None:
            head_dim = int(payload["hidden_size"]) // int(payload["num_attention_heads"])
        head_dim = int(head_dim)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise DiscoveryError(text("model.discovery.error.geometry")) from error
    if payload.get("loop_config") or config_payload.get("loop_config"):
        # Looped layers get a cache slot per visit in llama.cpp, and nothing in
        # this reading counts visits. Refusing hands the model to the GGUF
        # header, which says it in llama.cpp's own words.
        raise DiscoveryError(text("model.discovery.error.loop"))
    experts = payload.get("num_experts", payload.get(
        "num_local_experts", payload.get("n_routed_experts")))
    active = payload.get("num_experts_per_tok", payload.get("num_selected_experts"))
    if experts is None and active is None:
        ratio = 1.0
    else:
        try:
            ratio = float(active) / float(experts)
        except (TypeError, ValueError, ZeroDivisionError) as error:
            raise DiscoveryError(text("model.discovery.error.experts")) from error
        if not 0 < ratio <= 1:
            raise DiscoveryError(text("model.discovery.error.ratio"))

    caching = _caching_layers(payload, layers)
    recurrent = _recurrent_bytes(payload, layers - caching)
    if recurrent is None:
        # Hybrid, and it did not say enough about its recurrent layers for
        # them to be sized. Declining the discount leaves the model billed the
        # way it was before any of this existed, which is pessimistic and
        # therefore safe; taking the discount here would drop 48 layers of
        # cache and add nothing back.
        debug.note("model_discovery._geometry",
                   f"hybrid model declares {layers - caching} recurrent layers "
                   "but not the dimensions to size them; billing every layer "
                   "for KV cache instead of taking the discount")
        caching, recurrent = layers, 0
    return {
        "n_layers": caching,
        "block_count": layers,
        "n_kv_heads": kv_heads,
        "head_dim": head_dim,
        "active_ratio": ratio,
        "recurrent_bytes": recurrent,
    }


def _config_payload(config_repos, urlopen_fn, timeout):
    for index, config_repo in enumerate(config_repos):
        config_url = (f"{HF_ROOT}/{urllib.parse.quote(config_repo, safe='/')}"
                      "/resolve/main/config.json")
        try:
            return _json_request(config_url, timeout=timeout, urlopen_fn=urlopen_fn)
        except DiscoveryError as error:
            missing = getattr(error.__cause__, "code", None) == 404
            if not missing or index == len(config_repos) - 1:
                raise
            debug.note("model_discovery.config",
                       f"{config_url} answered 404, reading geometry from {config_repos[index + 1]}")
    raise DiscoveryError(text("model.discovery.error.geometry"))


def _header_shape(file_url, urlopen_fn, timeout):
    """The geometry `_geometry` returns, read from the weight's own header."""
    try:
        header = gguf.read_remote_header(file_url, urlopen_fn, timeout,
                                         agent.USER_AGENT)
        shape = gguf.header_geometry(header, Path(file_url).stem)
    except gguf.GGUFError as error:
        raise DiscoveryError(text("model.discovery.error.header", error=error)) from error
    if not all(shape.get(key) for key in ("n_layers", "n_kv_heads", "head_dim")):
        raise DiscoveryError(text("model.discovery.error.geometry"))
    experts, used = shape.get("expert_count"), shape.get("expert_used_count")
    total = sum(header["tensor_bytes"].values())
    return {
        "n_layers": shape["n_layers"],
        "block_count": shape["block_count"],
        "n_kv_heads": shape["n_kv_heads"],
        "head_dim": shape["head_dim"],
        "active_ratio": (used / experts if experts and used and used <= experts
                         else 1.0),
        "recurrent_bytes": shape["recurrent_bytes"] or 0,
        # A fraction, not bytes, so the repository's other precisions get an
        # estimate without a header read each. It is close, not exact: dynamic
        # quantizations keep the shared tensors wider, and the experts are
        # 0.896 of Inkling-2-Mini's UD-Q3_K_XL and 0.858 of its UD-Q8_K_XL.
        "expert_fraction": shape["expert_bytes"] / total if total else 0.0,
        "layer_visits": shape["cache_slots"] / shape["block_count"],
        "architecture": shape["architecture"],
    }


def bytes_per_token(model):
    """Weight bytes one token reads: everything shared plus its experts.

    `active_ratio` alone bills only the experts' share of the file, as if the
    attention and embeddings were experts too. When the header said how much
    of the file the experts are, the shared part is read in full and the
    experts at the ratio, and a looped model reads it all once per visit
    (Inkling-2-Mini: 48 visits of 24 layers).
    """
    total = model["model_bytes"]
    ratio = model.get("active_ratio", 1.0)
    fraction = model.get("expert_fraction") or 0.0
    visits = model.get("layer_visits") or 1.0
    if fraction:
        return (total * (1 - fraction) + total * fraction * ratio) * visits
    return hardware.bytes_read_per_token(total, ratio) * visits


def _seed_maps(catalog_path):
    try:
        items = json.loads(Path(catalog_path).read_text(encoding="utf-8"))["kaggle"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise DiscoveryError(text(
            "model.discovery.error.catalog", error=error,
        )) from error
    by_gguf = {}
    by_upstream = {}
    for item in items:
        repo = item.get("repo")
        source = item.get("benchmark_source", "")
        upstream = "/".join(urllib.parse.urlparse(source).path.strip("/").split("/")[:2])
        evidence = {
            "benchmark": item.get("benchmark") or "",
            "benchmark_source": source or None,
            "benchmark_owner": item.get("benchmark_owner"),
            "upstream_repo": upstream or None,
            "scores": item.get("scores") or {},
        }
        if repo:
            by_gguf[repo.casefold()] = evidence
        if upstream:
            by_upstream[upstream.casefold()] = evidence
    return by_gguf, by_upstream


def _is_plain_quantization(repo, upstream):
    """Whether `repo` is just `upstream` requantized, rather than a new model.

    A repackaging keeps the model name and adds only a format suffix, so
    `unsloth/Qwen3.8-27B-GGUF` is the same weights as `Qwen/Qwen3.8-27B`. Two
    more habits say the same thing: the original owner in front of the name
    (`bartowski/Qwen_Qwen3.8-27B-GGUF`) and the precision after it (`-Q4_K_M`,
    or `-i1` for weights made with an importance matrix). Any
    extra word, `Uncensored`, `abliterated`, `MTP` and the rest, describes a
    model that was changed and therefore was never the one that was measured.
    """
    if not upstream:
        return False
    name = re.sub(r"[-_.]?gguf$", "", str(repo).split("/")[-1], flags=re.I)
    name = re.sub(r"[-_.](?:i1|(?:ud[-_.])?(?:i?q\d+(?:_[a-z0-9]+)*|bf16|f16|f32))$", "",
                  name, flags=re.I).casefold()
    owner, _, original = str(upstream).casefold().rpartition("/")
    return name in (original, f"{owner}_{original}")


def leaderboard_evidence(urlopen_fn=urllib.request.urlopen, timeout=DEFAULT_TIMEOUT):
    """Scores from the live leaderboards, keyed by the model they were run on.

    Returns (evidence, errors). One leaderboard failing leaves the other; the
    error says which, for --debug. A model with several rows (gpt-oss-20b has
    three, one per reasoning effort) keeps its best one, and `benchmark` names
    the note of that row when the model card gives one.
    """
    evidence = {}
    errors = []
    for ruler, dataset in LEADERBOARDS.items():
        url = f"{HF_ROOT}/api/datasets/{dataset}/leaderboard"
        try:
            rows = _json_request(url, timeout=timeout, urlopen_fn=urlopen_fn)
        except DiscoveryError as error:
            errors.append(str(error))
            continue
        if not isinstance(rows, list):
            errors.append(text("model.discovery.error.search_json"))
            continue
        for row in rows:
            model_id = row.get("modelId") if isinstance(row, dict) else None
            value = row.get("value") if isinstance(row, dict) else None
            if not isinstance(model_id, str) or not isinstance(value, (int, float)):
                continue
            entry = evidence.setdefault(model_id.casefold(), {
                "model_id": model_id, "scores": {}, "sources": {},
                "num_parameters": row.get("num_parameters") or 0,
                "owner": _row_owner(row),
            })
            if value > entry["scores"].get(ruler, float("-inf")):
                entry["scores"][ruler] = value
                entry["sources"][ruler] = (row.get("source") or {}).get("url")
    return evidence, errors


def _row_owner(row):
    """Who published a leaderboard number: the model's org for its own card."""
    author = row.get("author") or {}
    source = row.get("source") or {}
    org = author.get("fullname") or author.get("name") or ""
    name = str(source.get("name") or "")
    url = str(source.get("url") or "")
    if (not name or "card" in name.casefold()
            or f"huggingface.co/{row.get('modelId')}".casefold() in url.casefold()):
        return org or name
    return name


def _live_evidence(entry, notes=None):
    """The fields a catalogue row carries, built from one leaderboard entry."""
    labels = {"swebench_verified": "SWE-bench Verified",
              "swebench_pro": "SWE-bench Pro"}
    parts = []
    for ruler, value in entry["scores"].items():
        note = (notes or {}).get((ruler, value))
        parts.append(f"{labels[ruler]} {value:g}" + (f" ({note})" if note else ""))
    sources = [url for url in entry["sources"].values() if url]
    return {
        "benchmark": text("model.discovery.self_reported",
                          scores=", ".join(parts), owner=entry["owner"]),
        "benchmark_source": sources[0] if sources else None,
        "benchmark_owner": entry["owner"],
        "upstream_repo": entry["model_id"],
        "scores": dict(entry["scores"]),
        "self_reported": True,
    }


def _eval_notes(model_id, urlopen_fn, timeout):
    """The harness notes the model card attached to each leaderboard value."""
    datasets = {dataset: ruler for ruler, dataset in LEADERBOARDS.items()}
    try:
        payload = _json_request(
            f"{HF_API}/{urllib.parse.quote(model_id, safe='/')}?expand[]=evalResults",
            timeout=timeout, urlopen_fn=urlopen_fn)
    except DiscoveryError as error:
        debug.note("model_discovery._eval_notes", str(error))
        return {}
    notes = {}
    for result in payload.get("evalResults") or []:
        data = result.get("data") or {}
        ruler = datasets.get((data.get("dataset") or {}).get("id"))
        if ruler and data.get("notes") and isinstance(data.get("value"), (int, float)):
            notes[(ruler, data["value"])] = str(data["notes"])
    return notes


def _resolve_upstream(entry, catalog_path, urlopen_fn, timeout):
    """A plain Q4_K_M quantization of one leaderboard model, with its scores.

    The owner's own `<model>-GGUF` is tried first, because the owner's GGUF
    often declares no base model and so never appears under the quantized
    filter (ornith-ai's does not). Then the most downloaded GGUFs that declare
    this model as their base and keep its name: an Uncensored or MTP build is a
    different model and never inherits the score.
    """
    upstream = entry["model_id"]
    notes = _eval_notes(upstream, urlopen_fn, timeout)
    live = _live_evidence(entry, notes)
    repos = [f"{upstream}-GGUF"]
    try:
        payload = _json_request(
            HF_API + "?" + urllib.parse.urlencode([
                ("filter", f"base_model:quantized:{upstream}"),
                ("filter", "gguf"), ("sort", "downloads"), ("limit", "10")]),
            timeout=timeout, urlopen_fn=urlopen_fn)
        repos += [repo for repo in (_model_id(item) for item in payload
                                    if isinstance(item, dict))
                  if repo and _is_plain_quantization(repo, upstream)
                  and repo.casefold() != repos[0].casefold()]
    except DiscoveryError as error:
        debug.note("model_discovery._resolve_upstream", str(error))
    last = None
    for repo in repos[:3]:
        try:
            return resolve_hf_model(repo, catalog_path=catalog_path,
                                    urlopen_fn=urlopen_fn, timeout=timeout,
                                    live_evidence=live)
        except DiscoveryError as error:
            last = error
    raise last or DiscoveryError(text("model.discovery.error.no_plain_gguf", repo=upstream))


def resolve_hf_model(reference, file_name=None, catalog_path=None,
                     urlopen_fn=urllib.request.urlopen, timeout=DEFAULT_TIMEOUT,
                     live_evidence=None):
    """Resolve one exact GGUF without downloading its body."""
    repo, selector = parse_hf_reference(reference, file_name)
    if (not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
            or selector and (".." in selector or not re.fullmatch(
                r"[A-Za-z0-9_./+ -]+", selector))):
        raise DiscoveryError(text("model.discovery.error.unsafe"))
    quoted_repo = urllib.parse.quote(repo, safe="/")
    repo_payload = _json_request(
        f"{HF_API}/{quoted_repo}", timeout=timeout, urlopen_fn=urlopen_fn,
    )
    if repo_payload.get("gated"):
        # Hugging Face answers the metadata of a gated repository and refuses
        # its files, so the download only fails after the user has chosen it and
        # a kernel is already spending quota. Ask now, while it is still free.
        raise DiscoveryError(text("model.discovery.error.gated", repo=repo))
    selected_file = _select_gguf(_gguf_files(repo_payload), selector)
    if SPLIT_GGUF.search(selected_file):
        # Sized from its first shard, a 240 GiB model read as 36 GiB, and the
        # download and the Kaggle kernel fetch one file. Refused with the
        # reason until shards are handled end to end.
        raise DiscoveryError(text("model.discovery.error.split", file=selected_file))
    upstream = _base_model(repo_payload)
    # A repository that declares a base model and does not merely requantize it
    # is a changed model: Uncensored, abliterated, a merge, an aggressive MTP
    # graft. It may be exactly what somebody wants, and it stays reachable by
    # exact reference, but it was never the model anybody measured, so it is not
    # something this program puts in front of a user as a suggestion.
    derived = bool(upstream) and not _is_plain_quantization(repo, upstream)
    derived_from = upstream if derived else None
    by_gguf, by_upstream = _seed_maps(catalog_path) if catalog_path else ({}, {})
    evidence = by_gguf.get(repo.casefold())
    if evidence and not upstream:
        upstream = evidence.get("upstream_repo")
    guessed = re.sub(r"-gguf$", "", repo, flags=re.I)
    if not upstream:
        upstream = guessed if guessed.casefold() in by_upstream else None
    config_repos = [upstream or repo]
    # A GGUF repository usually ships no config.json and often declares no base
    # (ornith-ai/Ornith-1.5-35B-A3B-GGUF did both). The same name without the
    # suffix, in the same org, is where the architecture lives. Only geometry
    # comes from it: `upstream` stays unset, so no score is inherited.
    if not upstream and guessed != repo:
        config_repos.append(guessed)
    file_url = (f"{HF_ROOT}/{quoted_repo}/resolve/main/"
                f"{urllib.parse.quote(selected_file, safe='/')}")
    try:
        shape = _geometry(_config_payload(config_repos, urlopen_fn, timeout))
    except DiscoveryError as error:
        # config.json is written for transformers, and each new architecture
        # names its fields its own way (Inkling 2 says n_routed_experts and
        # loops its middle layers). The GGUF header is written for llama.cpp,
        # in the names llama.cpp allocates from, so it is the second reading.
        try:
            shape = _header_shape(file_url, urlopen_fn, timeout)
        except DiscoveryError as header_error:
            debug.note("model_discovery.header", str(header_error))
            raise error from None
        debug.note("model_discovery.header",
                   f"{repo}: {error}; geometry read from the GGUF header instead")
    # Geometry may come from the upstream model, because a derivative keeps the
    # architecture. A score may not. An uncensored or otherwise modified build
    # declares the official model as its base, and inheriting the base model's
    # numbers would put "LiveCodeBench v6 90.3" next to a model nobody measured.
    # Seen on screen against the live Hugging Face API, which is how it was
    # caught. Only a plain quantization of the catalogued model keeps the score.
    if evidence is None and not _is_plain_quantization(repo, upstream):
        upstream = None
    model_bytes = _content_length(file_url, timeout=timeout, urlopen_fn=urlopen_fn)
    evidence = evidence or by_upstream.get((upstream or "").casefold())
    if (evidence is None and live_evidence
            and _is_plain_quantization(repo, live_evidence["upstream_repo"])):
        # The catalogue stays the authority for the models it names; the live
        # leaderboard scores the rest, and only a plain quantization of the
        # exact model that was run.
        evidence = live_evidence
        upstream = live_evidence["upstream_repo"]
    evidence = evidence or {}
    benchmark = evidence.get("benchmark") or ""
    alias = re.sub(
        r"[^a-z0-9]+", "-", f"{repo}-{Path(selected_file).stem}".casefold(),
    ).strip("-")
    return {
        "name": f"{repo}, {Path(selected_file).stem}",
        "repo": repo,
        "file": selected_file,
        "alias": alias,
        "source": f"{HF_ROOT}/{repo}",
        "model_bytes": model_bytes,
        # n_layers is the caching count, not the block count: it is what the
        # KV cache term multiplies. block_count is kept beside it because it is
        # what a person reads as "how deep is this model", and because the
        # difference between the two is the thing that made the estimate wrong.
        "n_layers": shape["n_layers"],
        "block_count": shape["block_count"],
        "n_kv_heads": shape["n_kv_heads"],
        "head_dim": shape["head_dim"],
        "recurrent_bytes": shape["recurrent_bytes"],
        "active_ratio": shape["active_ratio"],
        "expert_fraction": shape.get("expert_fraction", 0.0),
        "layer_visits": shape.get("layer_visits", 1.0),
        "architecture": shape.get("architecture") or (
            repo_payload.get("gguf") or {}).get("architecture"),
        "benchmark": benchmark,
        "benchmark_source": evidence.get("benchmark_source"),
        "benchmark_owner": evidence.get("benchmark_owner"),
        "self_reported": bool(evidence.get("self_reported")),
        "scores": evidence.get("scores") or {},
        "benchmark_scope": "original weights, not quantized GGUF",
        "upstream_repo": upstream,
        "downloads": repo_payload.get("downloads", 0),
        "file_url": file_url,
        "files": _gguf_files(repo_payload),
        "curated": bool(by_gguf.get(repo.casefold())),
        "derived": derived,
        "derived_from": derived_from,
    }


SPLIT_GGUF = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
# The precision always sits at the end of the file name, so the pattern is
# anchored there. Anchoring is what keeps `UD-Q6_K_L` from being read as
# `UD-Q6_K`: three different files were collapsing onto one label, and the
# screen showed three identical rows with three different sizes.
QUANTIZATION = re.compile(
    r"(?i)(?:^|[-_.])((?:ud[-_.])?(?:i?q\d+|bf16|f16|f32)(?:[-_.][a-z0-9]+)*)"
    r"\.gguf(?:_file)?$")


def quantization_label(file_name):
    match = QUANTIZATION.search(file_name)
    return match.group(1) if match else Path(file_name).stem


def _weight_stem(file_name):
    """The model name a weight file carries, without its precision.

    A repository holds more than weights: `imatrix_unsloth.gguf` is calibration
    data, `mmproj-BF16.gguf` is a projector, `MTP/mtp-*.gguf` is a speculative
    head. All three were being offered as if they were the model, one of them at
    0.01 GiB and reported as fitting. What separates them is not a list of
    forbidden names, which would age: a real precision of this model carries
    this model's name and a precision, and lives beside it.
    """
    if file_name.startswith(MAINLINE_DIR):
        file_name = file_name[len(MAINLINE_DIR):]
    match = QUANTIZATION.search(file_name)
    if not match or "/" in file_name:
        return None
    return file_name[:match.start()].strip("-_.").casefold()


def _weight_shelf(file_name):
    """The folder a weight file lives in and the model name it carries.

    `_weight_stem` refuses subfolders so that a drafter never passes for the
    model. A file somebody chose inside one still has siblings there, and
    without the folder their precisions disappeared from the screen unsaid.
    """
    if file_name.startswith(MAINLINE_DIR):
        return "", _weight_stem(file_name)
    folder, _, base = file_name.rpartition("/")
    return folder, _weight_stem(base)


def quantization_variants(model, urlopen_fn=urllib.request.urlopen,
                          timeout=DEFAULT_TIMEOUT):
    """The same weights at the other precisions the repository publishes.

    Choosing a model and choosing how much of it to keep are two questions, and
    only the first was ever asked: discovery picked one Q4_K_M per repository
    and the rest of the shelf was invisible unless the exact file name was
    typed. Fewer bits is fewer bytes read per token and less memory, at a cost
    in quality that this program has not measured and does not claim.

    Geometry and evidence belong to the weights, so they are carried over
    unchanged; only the file, its size and what follows from the size differ.
    Split files are left out: their `Content-Length` is one part of a model, and
    presenting a part as the whole would misstate both fit and speed.
    """
    shelf = _weight_shelf(model["file"])
    others = [
        name for name in model.get("files") or []
        if name != model["file"] and not SPLIT_GGUF.search(name)
        and shelf[1] is not None and _weight_shelf(name) == shelf
    ]
    if not others:
        return []
    repo = urllib.parse.quote(model["repo"], safe="/")
    variants = []
    with ThreadPoolExecutor(max_workers=min(6, len(others))) as executor:
        pending = {}
        for name in others:
            url = f"{HF_ROOT}/{repo}/resolve/main/{urllib.parse.quote(name, safe='/')}"
            pending[executor.submit(
                _content_length, url, timeout=timeout, urlopen_fn=urlopen_fn,
            )] = (name, url)
        for future in as_completed(pending):
            name, url = pending[future]
            try:
                size = future.result()
            except DiscoveryError as error:
                debug.note(f"model_discovery.quantization_variants {name}", str(error))
                continue
            variant = dict(model)
            variant.update({
                "file": name,
                "file_url": url,
                "model_bytes": size,
                "name": f"{model['repo']}, {Path(name).stem}",
                "alias": re.sub(
                    r"[^a-z0-9]+", "-",
                    f"{model['repo']}-{Path(name).stem}".casefold()).strip("-"),
            })
            variants.append(variant)
    order = {name: position for position, name in enumerate(others)}
    variants.sort(key=lambda item: order[item["file"]])
    return variants


def default_targets():
    """Where a model can run: this machine, then each Kaggle accelerator.

    This machine counts its RAM, because both local engines spill what the
    card cannot hold. A Kaggle kernel does not: it launches with every layer on
    the card, so only the card is offered there.
    """
    import cli_kaggle
    import llama_cpp

    local = hardware.summarise(hardware.detect().get("gpus"))
    targets = [{
        "name": machine_label(local) if local["gpu_count"] else text("model.table.no_gpu"),
        "vram_mb": local["vram_mb"],
        "overhead_mb": hardware.overhead_mb(local["gpu_count"]),
        "ram_mb": hardware.ram_available_mb(),
        "bandwidth_gbs": local["bandwidth_gbs"],
        "ram_bandwidth_gbs": hardware.ram_bandwidth_gbs(),
        "context": DEFAULT_CONTEXT,
        "build": llama_cpp.local_build(),
    }]
    for shape in cli_kaggle.ACCELERATOR_PREFERENCE:
        accelerator = cli_kaggle.ACCELERATORS[shape]
        targets.append({
            "name": accelerator["column"],
            "vram_mb": accelerator["vram_mb"],
            "overhead_mb": accelerator["overhead_mb"],
            "ram_mb": None,
            "bandwidth_gbs": accelerator["bandwidth_gbs"],
            "ram_bandwidth_gbs": None,
            "context": cli_kaggle.MODEL_CONTEXT,
            "build": llama_cpp.build_number(cli_kaggle.LLAMA_CPP_BUILD),
            "machine_shape": shape,
        })
    return targets


# The rule the user chose on 2026-12-17 for which precision a model gets when
# several fit: the smallest that still picks the same top token as the
# repository's reference for this share of tokens, by the repository's own
# table. Fewer bytes per token is speed, and past this point the table says the
# difference is small. Without a table, Q4_K_M is the default ceiling. A larger
# precision is always one choice away on the quantization screen.
AGREEMENT_FLOOR_PERCENT = 97.5
DEFAULT_CEILING_LABEL = "q4_k_m"
AGREEMENT_HEADER = "same top token"


def parse_agreement_table(markdown):
    """The "same top token" share per precision a model card publishes.

    unsloth's cards carry a markdown table with a `Quant` column and a `Same
    top token` column measured against their largest precision (Inkling-2-Mini,
    read 2026-12-17: `| UD-Q4_K_M | 16.61 | 0.0108 | 97.9% |`). Returns the
    reference the header names and `{label casefolded: percent}`; an empty dict
    when the card has no such table, which is most cards.
    """
    lines = markdown.splitlines()
    for index, line in enumerate(lines):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        lowered = [cell.casefold() for cell in cells]
        if not line.lstrip().startswith("|") or AGREEMENT_HEADER not in lowered:
            continue
        quant_column = next((position for position, cell in enumerate(lowered)
                             if cell.startswith("quant")), None)
        if quant_column is None:
            continue
        agreement_column = lowered.index(AGREEMENT_HEADER)
        reference = re.search(r"(?i)\bvs\.?\s+([A-Za-z0-9_.-]+)", line)
        table = {}
        for row in lines[index + 1:]:
            if not row.lstrip().startswith("|"):
                break
            values = [cell.strip() for cell in row.strip().strip("|").split("|")]
            if len(values) <= max(quant_column, agreement_column):
                continue
            share = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*%",
                                 values[agreement_column])
            if share and values[quant_column]:
                table[values[quant_column].casefold()] = float(share.group(1))
        if table:
            return (reference.group(1) if reference else None), table
    return None, {}


def quantization_agreement(repo, urlopen_fn=urllib.request.urlopen,
                           timeout=DEFAULT_TIMEOUT):
    """The agreement table on `repo`'s card, or `(None, {})` without one.

    A card that cannot be read is the same as a card without the table: the
    rule then falls back to its ceiling, and the cause goes to --debug.
    """
    url = f"{HF_ROOT}/{urllib.parse.quote(repo, safe='/')}/raw/main/README.md"
    request = urllib.request.Request(url, headers={"User-Agent": agent.USER_AGENT})
    try:
        with urlopen_fn(request, timeout=timeout) as response:
            markdown = response.read(1024 * 1024).decode("utf-8", errors="replace")
    except (OSError, ValueError, http.client.HTTPException) as error:
        debug.note("model_discovery.quantization_agreement", f"{url}: {error}")
        return None, {}
    return parse_agreement_table(markdown)


def preferred_report(fitting, reports, agreement):
    """Which of the precisions that fit is the default, and by which rule.

    `fitting` are the reports that run in one mode, `reports` every precision,
    so the Q4_K_M ceiling is found even when it is not among the fitting ones.
    Returns the report and "table", "ceiling" or "largest".
    """
    agreeing = [report for report in fitting
                if agreement.get(quantization_label(report["file"]).casefold(), 0)
                >= AGREEMENT_FLOOR_PERCENT]
    if agreeing:
        return min(agreeing, key=lambda item: item["model_bytes"]), "table"
    ceiling = [report["model_bytes"] for report in reports
               if quantization_label(report["file"]).casefold().endswith(
                   DEFAULT_CEILING_LABEL)]
    if ceiling:
        capped = [report for report in fitting
                  if report["model_bytes"] <= max(ceiling)]
    else:
        capped = [report for report in fitting
                  if (quantization_bits(report["file"]) or 99) <= 4]
    if capped:
        return max(capped, key=lambda item: item["model_bytes"]), "ceiling"
    return max(fitting, key=lambda item: item["model_bytes"]), "largest"


def choose_quantizations(model, targets, urlopen_fn=urllib.request.urlopen,
                         timeout=DEFAULT_TIMEOUT):
    """The default precision of `model` on each target, and why.

    Not the largest that fits: the rule in `preferred_report`, chosen by the
    user on 2026-12-17. unsloth's Inkling-2-Mini card lists the same top token
    for 97.9% of tokens at UD-Q4_K_M (16.61 GB) and 98.0% at UD-Q4_K_XL, so
    UD-Q8_K_XL (22.9 GB) bought a sliver of agreement for a third more bytes
    read per token. Whole on the card comes first; then, on a machine whose
    RAM counts, experts in RAM, then layers split. Returns one entry per
    target, `file` None when nothing fits at all.
    """
    import llama_cpp

    variants = [model] + quantization_variants(
        model, urlopen_fn=urlopen_fn, timeout=timeout)
    reference, agreement = ((None, {}) if len(variants) < 2 else
                            quantization_agreement(model["repo"], urlopen_fn, timeout))
    choices = []
    for target in targets:
        reports = [fit_report(
            variant, target["vram_mb"], overhead_mb=target["overhead_mb"],
            context=target["context"], ram_mb=target.get("ram_mb"),
            bandwidth_gbs=target.get("bandwidth_gbs"),
            ram_bandwidth_gbs=target.get("ram_bandwidth_gbs"))
            for variant in variants]
        chosen, mode, rule = None, None, None
        for key in ("fits", "experts_in_ram", "partial"):
            fitting = [report for report in reports if report.get(key)]
            if fitting:
                chosen, rule = preferred_report(fitting, reports, agreement)
                mode = key
                break
        loads = llama_cpp.loads_architecture(model.get("architecture"),
                                             target.get("build"))
        entry = {"target": target["name"], "file": None, "quantization": None,
                 "mode": mode, "tokens_per_second": None, "loads": loads}
        if chosen is None:
            smallest = min(reports, key=lambda item: item["model_bytes"])
            entry["reason"] = text(
                "model.pick.none", target=target["name"],
                quantization=quantization_label(smallest["file"]),
                total=units.gib(smallest["model_bytes"] + smallest["kv_bytes"]
                                + smallest["fixed_bytes"]),
                room=units.gib((max(0, target["vram_mb"] - target["overhead_mb"])
                                + (target.get("ram_mb") or 0)) * 1024 * 1024))
        else:
            experts = int(chosen["model_bytes"] * (chosen.get("expert_fraction") or 0))
            label = quantization_label(chosen["file"])
            entry.update({
                "file": chosen["file"], "quantization": label,
                "model_bytes": chosen["model_bytes"],
                "tokens_per_second": (
                    chosen["experts_tps"] if mode == "experts_in_ram"
                    else hardware.estimate_tokens_per_second(
                        chosen["bytes_per_token"], target.get("bandwidth_gbs"))
                    if mode == "fits" else None),
                "reason": text(
                    {"fits": "model.pick.card", "experts_in_ram": "model.pick.experts",
                     "partial": "model.pick.partial"}[mode],
                    quantization=label, target=target["name"],
                    weights=units.gib(chosen["model_bytes"]),
                    shared=units.gib(chosen["model_bytes"] - experts),
                    experts=units.gib(experts),
                    cache=units.gib(chosen["kv_bytes"] + chosen["fixed_bytes"]),
                    context=chosen["context"],
                    available=units.gib(max(0, target["vram_mb"] - target["overhead_mb"])
                                        * 1024 * 1024)),
            })
            if rule == "table":
                entry["reason"] += " " + text(
                    "model.pick.rule_table", quantization=label,
                    share=agreement[label.casefold()],
                    reference=reference or text("model.pick.rule_reference"),
                    floor=AGREEMENT_FLOOR_PERCENT)
            elif rule == "ceiling" and any(
                    report["model_bytes"] > chosen["model_bytes"]
                    for report in fitting):
                entry["reason"] += " " + text("model.pick.rule_ceiling")
            # Said only of a whole-card choice whose next size up really does
            # not fit: a larger file may still run with its experts in RAM or
            # split, and since the rule can stop below the largest that fits,
            # "does not fit" would otherwise be false.
            larger = [report for report in reports
                      if report["model_bytes"] > chosen["model_bytes"]]
            next_up = min(larger, key=lambda item: item["model_bytes"]) if larger else None
            if next_up and mode == "fits" and not next_up.get("fits"):
                entry["reason"] += " " + text(
                    "model.pick.larger",
                    quantization=quantization_label(next_up["file"]))
        if loads is False:
            entry["reason"] += " " + text(
                "model.pick.old_runtime", architecture=model.get("architecture"),
                build=target.get("build"),
                first=llama_cpp.ARCHITECTURE_FIRST_BUILD[model["architecture"]])
        choices.append(entry)
    return choices


def origin(model):
    """Where a row's authority comes from: curation, a public score, or nothing.

    The user reads a list of suggestions and has no way to tell which rows this
    program stands behind. Saying it on each row is what keeps a live search
    result from borrowing the standing of a reviewed one.

    A row measured on this machine outranks a curated one, because curation is
    somebody's judgement and a measurement is a number anybody can re-run.
    """
    if local_measurement(model):
        return "measured"
    if model.get("curated"):
        return "curated"
    return "scored" if model.get("scores") else "discovered"


def origin_label(model, translate=None):
    translate = translate or text
    return translate("model.origin." + origin(model))


def discover_models(catalog_path, search=None, limit=6,
                    urlopen_fn=urllib.request.urlopen, timeout=DEFAULT_TIMEOUT,
                    include_derived=False, memory_bytes=None, targets=None):
    """Discover and resolve live candidates while preserving search order.

    Without a search, the best-scoring leaderboard models whose Q4_K_M could
    fit `memory_bytes` come first, then what Hugging Face lists as GGUF. A
    leaderboard that cannot be reached leaves the GGUF list, with the cause in
    the errors.

    A search names a model somebody is looking for, and the question after
    "is it there" is "where does it run". So a search, or any call passing
    `targets`, gives each model `targets`: the precision chosen for each place
    it could run (`default_targets`, this machine and each Kaggle card) with
    the reason. It costs a HEAD per precision, which is why the unsearched
    lists the setup screens draw do not pay it.
    """
    errors = []
    leaders = []
    if not search:
        evidence, errors = leaderboard_evidence(urlopen_fn, timeout)
        ranked = sorted(evidence.values(), key=lambda entry: -max(entry["scores"].values()))
        leaders = [entry for entry in ranked
                   if not memory_bytes or not entry["num_parameters"]
                   or entry["num_parameters"] * Q4_K_M_BYTES_PER_PARAMETER <= memory_bytes
                   ][:LEADERBOARD_CANDIDATES]
    query = {"filter": "gguf", "limit": str(limit)}
    if search:
        query["search"] = search
    try:
        payload = _json_request(
            HF_API + "?" + urllib.parse.urlencode(query),
            timeout=timeout, urlopen_fn=urlopen_fn,
        )
        if not isinstance(payload, list):
            raise DiscoveryError(text("model.discovery.error.search_json"))
    except DiscoveryError:
        if search or not leaders:
            raise
        payload = []
    resolved = {}
    repos = [_model_id(item) for item in payload if isinstance(item, dict)]
    repos = [repo for repo in repos if repo]
    with ThreadPoolExecutor(max_workers=6) as executor:
        pending = {
            executor.submit(
                _resolve_upstream, entry, catalog_path, urlopen_fn, timeout,
            ): entry["model_id"]
            for entry in leaders
        }
        pending.update({
            executor.submit(
                resolve_hf_model, repo, catalog_path=catalog_path,
                urlopen_fn=urlopen_fn, timeout=timeout,
            ): repo
            for repo in repos
        })
        for future in as_completed(pending):
            key = pending[future]
            try:
                resolved[key] = future.result()
            except DiscoveryError as error:
                errors.append(f"{key}: {error}")
    leader_ids = {entry["model_id"] for entry in leaders}
    order = [entry["model_id"] for entry in leaders] + repos
    seen = set()
    models = []
    for key in order:
        model = resolved.get(key)
        if model is None or model["repo"].casefold() in seen:
            continue
        if (key in leader_ids and memory_bytes
                and model["model_bytes"] > memory_bytes):
            # The parameter count a leaderboard row declares can be wrong
            # (Ornith-1.0-35B says 1.5 million), so the real file decides.
            errors.append(text("model.discovery.error.too_big", repo=model["repo"],
                               size=units.gib(model["model_bytes"])))
            continue
        seen.add(model["repo"].casefold())
        repo = model["repo"]
        if model.get("derived") and not include_derived:
            errors.append(text(
                "model.discovery.error.derived", repo=repo,
                upstream=model.get("derived_from") or "?"))
            continue
        models.append(model)
    if targets is None and search:
        targets = default_targets()
    for model in models if targets else ():
        model["targets"] = choose_quantizations(
            model, targets, urlopen_fn=urlopen_fn, timeout=timeout)
    return models, errors


def fit_report(model, vram_mb, overhead_mb=hardware.DEFAULT_OVERHEAD_MB,
               context=DEFAULT_CONTEXT, ram_mb=None, bandwidth_gbs=None,
               ram_bandwidth_gbs=None):
    kv_bytes = hardware.kv_cache_bytes(
        model["n_layers"], model["n_kv_heads"], model["head_dim"], context,
    )
    # Resident and context-independent: the recurrent layers of a hybrid model.
    # Zero for every dense model, which is every model that does not say
    # otherwise, so this term appears in the arithmetic without appearing on
    # any screen it does not belong on.
    fixed_bytes = int(model.get("recurrent_bytes") or 0)
    result = dict(model)
    result.update({
        "kv_bytes": kv_bytes,
        "fixed_bytes": fixed_bytes,
        "context": context,
        "vram_mb": vram_mb,
        "overhead_mb": overhead_mb,
        "fits": hardware.fits(
            model["model_bytes"], kv_bytes, vram_mb, overhead_mb=overhead_mb,
            fixed_bytes=fixed_bytes,
        ),
        "bytes_per_token": bytes_per_token(model),
    })
    # Local screens only pass `ram_mb`: a borrowed Kaggle GPU is not helped by
    # this machine's RAM. Both local engines split a model that is too big for
    # the card, so "No" there read as "cannot run", which was false.
    result["partial"] = bool(ram_mb) and not result["fits"] and hardware.fits(
        model["model_bytes"], kv_bytes, vram_mb + ram_mb,
        overhead_mb=overhead_mb, fixed_bytes=fixed_bytes)
    # A mixture of experts has a second way past the card, the one Magnitude
    # builds on and llama.cpp offers as --n-cpu-moe: the experts stay in RAM
    # and only the part every token reads sits on the card. Then the card has
    # to hold the shared weights, the cache and the reserve, and RAM the
    # experts. Speed follows the same arithmetic as everywhere else, with the
    # experts' share of each token crossing the RAM bus instead of the card's.
    experts = int(model["model_bytes"] * (model.get("expert_fraction") or 0.0))
    result["experts_in_ram"] = bool(
        ram_mb and experts and not result["fits"]
        and experts <= ram_mb * 1024 * 1024
        and hardware.fits(model["model_bytes"] - experts, kv_bytes, vram_mb,
                          overhead_mb=overhead_mb, fixed_bytes=fixed_bytes))
    result["experts_tps"] = None
    if result["experts_in_ram"] and bandwidth_gbs and ram_bandwidth_gbs:
        visits = model.get("layer_visits") or 1.0
        shared = (model["model_bytes"] - experts) * visits
        read = experts * model.get("active_ratio", 1.0) * visits
        seconds = (shared / (bandwidth_gbs * 1e9 * hardware.DEFAULT_MBU)
                   + read / (ram_bandwidth_gbs * 1e9 * hardware.DEFAULT_MBU))
        result["experts_tps"] = 1 / seconds
    return result


def fit_cell(report, translate=None):
    """The card column: Yes, part on CPU, or No."""
    translate = translate or text
    if report["fits"]:
        return translate("model.fit.yes_cell")
    if report.get("experts_in_ram"):
        return translate("model.fit.experts_cell")
    if report.get("partial"):
        return translate("model.fit.partial_cell")
    return translate("model.fit.no_cell")


def format_fit(report, translate=None, state_key="model.discovery.fit",
               fit_yes_key="model.discovery.fit_yes",
               fit_no_key="model.discovery.fit_no"):
    translate = translate or text
    available = max(0, report["vram_mb"] - report["overhead_mb"]) * 1024 ** 2
    return translate(
        state_key,
        fits=translate(fit_yes_key) if report["fits"] else translate(fit_no_key),
        weights=units.gib(report["model_bytes"]),
        kv=units.gib(report["kv_bytes"]),
        # The total is what the fit verdict was computed from, including the
        # recurrent state of a hybrid model. A total that does not add up to
        # the verdict beside it is how a screen argues with itself.
        total=units.gib(report["model_bytes"] + report["kv_bytes"]
                        + int(report.get("fixed_bytes") or 0)),
        available=units.gib(available),
    )


def benchmark_line(model):
    """The evidence behind a model, printed once the choice has been made.

    Both halves are printed when both exist, and each keeps its own owner. The
    line used to carry only the public score, which meant a model measured here
    and scored nowhere read as "no public score" and nothing else, hiding the
    only evidence anybody can re-run.
    """
    lines = []
    measured = model.get("measured_here")
    if measured:
        lines.append(text(
            "model.discovery.measured_line",
            humaneval=measured["humaneval"],
            tps=units.tps(measured["tokens_per_second"]),
            gpu=measured["gpu"],
            date=measured["date"],
            tools=text("model.score.measured_tools_yes"
                       if measured.get("native_tool_call")
                       else "model.score.measured_tools_no"),
            report=measured["report"]))
    lines.append(text("model.discovery.score",
                      score=model.get("benchmark") or no_public_score()))
    return "\n".join(lines)


def carried_measurement(catalog, resolved_file):
    """The catalogue's local measurement, but only for the file it measured.

    A catalogue row names a repository and a precision, and live resolution
    turns that into one file. Nothing guarantees the file it picks today is the
    file the benchmark ran on: a repository can gain a second file matching the
    same precision, and then the row would carry a measurement of a different
    artifact, which is the derivative-score mistake wearing a local disguise.
    So the file name recorded by the run has to match, or the measurement is
    dropped and the row goes back to having no number.
    """
    measured = (catalog or {}).get("measured_here")
    if not measured:
        return None
    if resolved_file and measured.get("file") != resolved_file:
        return None
    return measured


def machine(vram_mb=None, gpu_count=None, bandwidth_gbs=None, name=None):
    """The hardware a row is drawn against.

    Passed explicitly because the answer changes per screen: choosing a model
    to run here means this card, and choosing one to run on a borrowed kernel
    means that kernel's card. Quoting a GTX 1650's throughput on a screen where
    the model will run on a T4 is worse than quoting nothing.
    """
    if vram_mb is None or gpu_count is None:
        local = hardware.summarise(hardware.detect().get("gpus"))
        vram_mb = local["vram_mb"]
        gpu_count = local["gpu_count"]
        if bandwidth_gbs is None:
            bandwidth_gbs = local["bandwidth_gbs"]
        if name is None:
            name = local["name"]
    return {"vram_mb": vram_mb or 0, "gpu_count": gpu_count or 0,
            "bandwidth_gbs": bandwidth_gbs, "name": name}


def local_measurement(model):
    """The report for this exact file, whether the row is resolved or curated."""
    return model.get("measured_here") or (
        model.get("catalog") or {}).get("measured_here")


def throughput_cell(model, machine_profile, fits=None):
    """Tokens per second as a bare number, or a dash.

    No word inside the cell. A column of numbers each carrying "measured" or
    "estimated" is the prose the table exists to remove, so the origin is said
    once, in the legend under it.

    The dash is not a formatting choice: when `gpu_bandwidth` has no figure for
    this card there is nothing to compute from, and a plausible invented number
    reads on screen exactly like a measured one.

    `fits=False` is the same refusal for a different reason. The estimate is
    bytes per token over the bus of the card that holds the weights, so it only
    describes a model the card holds: a 9.4 GiB model on a 4 GiB card was
    reading 243 tok/s on this screen, next to a cell saying it does not fit.
    What it would really do depends on how much spills to system RAM, which
    nothing here knows.
    """
    measured = local_measurement(model)
    if measured:
        return units.tps_short(measured["tokens_per_second"])
    if fits is False and model.get("experts_tps"):
        return units.tps_short(model["experts_tps"])
    bandwidth = (machine_profile or {}).get("bandwidth_gbs")
    if fits is False or not bandwidth or not model.get("model_bytes"):
        return EMPTY_CELL
    estimate = hardware.estimate_tokens_per_second(
        bytes_per_token(model), bandwidth)
    return units.tps_short(estimate) if estimate else EMPTY_CELL


# What a benchmark is called, as against the key this program files it under.
# `swebench_verified` is a field name; on a row it costs seventeen columns to
# say what "SWE-bench" says. Verified is the plain name because it is the main
# set; Lite and Pro keep their qualifier, because the three do not share a
# scale and a row that dropped it would compare numbers that cannot be
# compared. A ruler with no entry here keeps its key, which is ugly and honest,
# rather than being renamed to something nobody published.
RULER_LABELS = {
    "aa_intelligence": "Intelligence Index",
    "aa_terminal_bench": "Terminal-Bench",
    "aa_frontiercode": "FrontierCode",
    "swebench_verified": "SWE-bench",
    "swebench_lite": "SWE-bench Lite",
    "swebench_pro": "SWE-bench Pro",
    "aider_polyglot": "Aider",
    "livecodebench_v6": "LiveCodeBench",
    "gpqa_diamond": "GPQA",
}


def ranking_cell(model, translate=None):
    """The strongest public ranking this model has, short, with its owner.

    Never a number on its own. A score belongs to whoever published it and to
    the weights they ran it on, and a quantized GGUF that inherited a figure
    from the model it was made from was measured by nobody.
    """
    translate = translate or text
    measured = local_measurement(model)
    if measured:
        return translate("model.row.rank.measured",
                         humaneval=measured["humaneval"])
    scores = model.get("scores") or {}
    if not scores:
        return ""
    ruler, value = next(iter(scores.items()))
    owner = model.get("benchmark_owner")
    if owner:
        return translate("model.row.rank.public.owned",
                         ruler=RULER_LABELS.get(ruler, ruler), score=value,
                         owner=owner)
    return translate("model.row.rank.public",
                     ruler=RULER_LABELS.get(ruler, ruler), score=value)


def _row_name(model):
    """Name and precision, with the precision written exactly once.

    A weight file is normally named after its own quantization, so pasting the
    precision next to that file name produced rows reading
    "LFM2-1.2B-Tool-Q4_K_M Q4_K_M". The suffix comes off the name, and the
    precision stays as its own field where every row carries it in the same
    place and the eye can compare down the column.
    """
    name = str(model.get("name") or "")
    quantization = model.get("quantization")
    if quantization:
        trimmed = re.sub(
            r"[-_. ]*" + re.escape(quantization) + r"$", "", name, flags=re.I)
        # A file called just "Q4_K_M" has no name apart from its precision, so
        # the cell is the precision once. Falling back to the untrimmed name
        # here is what produced "Q4_K_M Q4_K_M".
        return f"{trimmed} {quantization}" if trimmed else quantization
    return name


def resolved_row_name(model):
    """A resolved GGUF named the way a person names it, not the way it is got.

    `name` on a resolved model is "org/repo-GGUF, file-stem", which is the path
    it is downloaded by. On a row that spends forty columns repeating the
    organisation, the word GGUF and the precision that already has its own
    column, and it pushes every other field off the screen.
    """
    repo = str(model.get("repo") or "")
    leaf = re.sub(r"[-_.]?gguf$", "", repo.split("/")[-1], flags=re.I)
    if not leaf:
        return _row_name(model)
    return _row_name({
        "name": leaf,
        "quantization": quantization_label(model.get("file") or ""),
    })


# The columns, in order, and the only order any screen draws them in.
MODEL_COLUMNS = ("name", "size", "fit", "tps", "rankings", "state")
EMPTY_CELL = "-"


def model_row(model, machine_profile=None, translate=None, fit=None, state=None,
              fits=None):
    """One model as its cells, never as a finished line.

    Returning fields rather than text is what lets the header be written once
    at the top instead of repeated inside every row. The old line ran to 240
    characters because each row spelled out in prose what a column heading says
    once: which card it fits in, what the number means, whether it is installed.

    No screen assembles this into text. `model_table` does, for the whole list
    at once, because a column width is a property of the list and not of a row.
    """
    translate = translate or text
    machine_profile = machine_profile or machine()
    return {
        "name": _row_name(model),
        # A model whose size nobody resolved has no size, and "0.0 GiB" is not
        # a smaller way of saying that: it is a number, and it reads like one.
        "size": translate(
            "model.row.size",
            size=units.gib_short(model["model_bytes"]),
        ) if model.get("model_bytes") else EMPTY_CELL,
        "fit": fit or EMPTY_CELL,
        # `fits` is the yes/no behind the fit cell, which is text a screen chose
        # and cannot be read back. The throughput needs the answer, not the
        # wording: an estimate is only about a model the card actually holds.
        "tps": throughput_cell(model, machine_profile, fits),
        "rankings": ranking_cell(model, translate) or EMPTY_CELL,
        "state": EMPTY_CELL if state is None else state,
        # Read by model_table for the legend, never drawn as a column.
        "measured": bool(local_measurement(model)),
    }


# What a driver calls a card and what a person calls it differ by a marketing
# prefix. The prefix is the same on every card the machine has, so it
# distinguishes nothing and only widens the column it heads.
GPU_PREFIXES = re.compile(
    r"^(nvidia|amd|intel|advanced micro devices)\b[\s.,]*"
    r"(geforce|radeon|corporation|\(r\)|\(tm\))?[\s.,]*", re.I)


def machine_label(machine_profile, translate=None):
    """What to call this hardware in a column heading.

    The card's name goes at the top once, which is what stops every row from
    having to explain which machine its "fits" refers to. It is trimmed to the
    part that names the part: "NVIDIA GeForce GTX 1650" heads a column 23
    characters wide, and 15 of those say nothing a reader did not already know.
    """
    translate = translate or text
    name = (machine_profile or {}).get("name")
    if not name:
        return translate("model.table.no_gpu")
    trimmed = GPU_PREFIXES.sub("", str(name)).strip()
    return trimmed or str(name)


def model_table(rows, machine_profile=None, translate=None, state_header=None,
                columns=MODEL_COLUMNS, fit_header=None, legend=None):
    """Header and rows as aligned text, with widths taken from the whole list.

    The header is drawn here, by the same code and from the same widths as the
    rows. Drawn anywhere else it would agree with them today and drift apart at
    the first field that changes width.

    Returns {"header": str, "rows": [str], "legend": str}. The legend is where
    the origin of the throughput column lives, because the cell itself is a
    bare number: a "measured" or "estimated" word repeated down a column is the
    prose this table exists to remove.

    `fit_header` and `legend` exist for the one list that is not drawn against a
    single card: the Kaggle catalogue assigns each model to the smallest
    accelerator that holds it, so the card is a property of the row and cannot
    head the column. Each row is still built against its own accelerator, which
    is what keeps a P100's throughput off a row that will run on a T4.
    """
    translate = translate or text
    if fit_header is None or legend is None:
        machine_profile = machine_profile or machine()
    headings = {
        "name": translate("model.table.name"),
        "size": translate("model.table.size"),
        "fit": fit_header or machine_label(machine_profile, translate),
        "tps": translate("model.table.tps"),
        "rankings": translate("model.table.rankings"),
        "state": state_header or translate("model.table.state"),
    }
    # A column whose every row says the same thing is a word repeated down the
    # page, which is the prose this table exists to remove. It is dropped and
    # said once in the note above the table instead.
    uniform = {}
    drawn = []
    for key in columns:
        values = {str(row.get(key, "")) for row in rows}
        # Two rows are the least that can repeat anything. With one row every
        # column is trivially "identical on every row", and collapsing them all
        # turned the table into a legend listing each field of the only model
        # in it, which is the opposite of what this does.
        if len(rows) > 1 and len(values) == 1 and key not in ("name", "size"):
            uniform[headings[key]] = values.pop()
            continue
        drawn.append(key)
    columns = tuple(drawn)
    widths = {
        key: max([len(headings[key])] + [len(str(row.get(key, ""))) for row in rows])
        for key in columns
    }

    def draw(values):
        # The last column is not padded: trailing spaces on a selectable row
        # widen it for no reason and show up as a highlight running past the
        # text when the cursor lands on it.
        cells = [str(values.get(key, "")).ljust(widths[key])
                 for key in columns[:-1]]
        cells.append(str(values.get(columns[-1], "")))
        return "  ".join(cells).rstrip()

    if legend is None:
        measured = [row["name"] for row in rows if row.get("measured")]
        if measured:
            legend = translate("model.table.legend.measured",
                               models=", ".join(measured),
                               gpu=machine_label(machine_profile, translate))
        elif (machine_profile or {}).get("bandwidth_gbs"):
            legend = translate("model.table.legend.estimated",
                               gpu=machine_label(machine_profile, translate))
        else:
            # No published bandwidth for this card, so every cell in the column
            # is a dash. Saying why beats a column of dashes nobody explains.
            legend = translate("model.table.legend.none",
                               gpu=machine_label(machine_profile, translate))
    if uniform:
        # A collapsed column whose value is the empty cell read as "RANKINGS -"
        # in a sentence, which is a dash where a reader expects a word. The
        # column is still named, because "none of these has one" is the answer
        # to a question somebody is asking on this screen, but it is said in
        # words rather than in the table's punctuation.
        legend = "\n".join([
            translate("model.table.uniform",
                      fields=", ".join(
                          f"{name} {translate('model.table.uniform.absent')}"
                          if value == EMPTY_CELL else f"{name} {value}"
                          for name, value in uniform.items())),
            legend,
        ])
    return {"header": draw(headings), "rows": [draw(row) for row in rows],
            "legend": legend, "uniform": uniform}


def matched_ruler(model, task):
    """The first ruler of this task the model has a score on, or None."""
    scores = model.get("scores") or {}
    for ruler in TASK_RULERS.get(task, ()):
        if ruler in scores:
            return ruler
    return None


def order_for_task(models, task):
    """Put scored models first without disturbing the remaining curation.

    Scores are only ever compared inside one ruler. Numbers from different
    benchmarks do not share a scale: 61.7 on SWE-bench Pro is a stronger result
    than 53.6 on SWE-bench Verified, so ranking one above the other by the digit
    alone would demote the better model while looking rigorous. Models sharing a
    ruler are ordered by that ruler; everything else keeps the curated order,
    which is the order a human chose and the only defensible tie-break.
    """
    if not TASK_RULERS.get(task):
        return list(models)
    groups = {}
    for position, model in enumerate(models):
        groups.setdefault(matched_ruler(model, task), []).append((position, model))
    ordered = []
    for ruler, members in sorted(
            (item for item in groups.items() if item[0]),
            key=lambda item: item[1][0][0]):
        # The row shows a model's first score, so the score that placed it
        # goes first: a list ordered by Terminal-Bench whose column shows the
        # Intelligence Index puts two equal-looking numbers in a strict order.
        ordered.extend(
            {**model, "scores": {ruler: model["scores"][ruler],
                                 **model["scores"]}}
            for _position, model in sorted(
                members, key=lambda entry: -float(entry[1]["scores"][ruler]))
        )
    ordered.extend(model for _position, model in groups.get(None, []))
    return ordered


def local_vram():
    local = hardware.summarise(hardware.detect().get("gpus"))
    return local["vram_mb"], local["gpu_count"]


def rank_against_machine(models, translate=None):
    """Resolved models ranked against this machine, with the table drawn.

    Returns (models, rows, header, legend), the models in the same order as the
    rows. What the user is asking on every one of these screens is "what can I
    run", so the answer is drawn against their card, and a model that does not
    fit still appears saying so: hiding it would make the list look like the
    whole of Hugging Face fits in this GPU.

    Shared rather than copied because the screens that ask this question have to
    answer it the same way. The local engine's download screen had no list at
    all, so it asked for an exact repository reference and nothing else, which
    is a question only somebody who already knows the answer can answer.
    """
    translate = translate or text

    # The whole summary, not just the two fields the fit needs: the bandwidth
    # and the card's name are what put a throughput in the tok/s column and the
    # card at the head of the fit column, and dropping them leaves a table that
    # still draws, with two columns silently emptied.
    local = hardware.summarise(hardware.detect().get("gpus"))
    vram_mb, gpu_count = local["vram_mb"], local["gpu_count"]
    overhead_mb = hardware.overhead_mb(gpu_count)
    ranked = []
    for item in models:
        complete = all(key in item for key in
                       ("model_bytes", "n_layers", "n_kv_heads", "head_dim"))
        if not complete:
            # Nothing to compute a fit from, so there is no answer to carry into
            # the throughput either.
            ranked.append((dict(item, fits=False), EMPTY_CELL, None))
            continue
        report = fit_report(item, vram_mb, overhead_mb=overhead_mb,
                            ram_mb=hardware.ram_available_mb(),
                            bandwidth_gbs=local["bandwidth_gbs"],
                            ram_bandwidth_gbs=hardware.ram_bandwidth_gbs())
        if not gpu_count:
            # No card, so nothing was computed against one. The column heading
            # says CPU already, and a yes here would be a claim about this
            # machine's RAM that nobody made.
            ranked.append((report, EMPTY_CELL, None))
            continue
        ranked.append((report, fit_cell(report, translate), report["fits"]))
    ranked.sort(key=lambda entry: (not entry[0]["fits"],
                                   not entry[0].get("partial")))
    row_machine = machine(**local)
    table = model_table(
        [model_row(dict(report, name=resolved_row_name(report)), row_machine,
                   translate=translate, fit=label, fits=fits,
                   # What stands behind a live search result is the question
                   # these screens exist to answer, so it takes the last column,
                   # where nothing is installed and "installed" would say
                   # nothing.
                   state=origin_label(report, translate))
         for report, label, fits in ranked],
        row_machine, translate=translate,
        state_header=translate("model.table.origin"))
    return ([report for report, _label, _fits in ranked], table["rows"],
            table["header"] if ranked else "",
            table["legend"] if ranked else "")


def live_candidates(catalog_path, translate=None, urlopen_fn=urllib.request.urlopen,
                    search=None, limit=6, memory_bytes=None):
    """rank_against_machine over what Hugging Face is publishing right now.

    Returns (models, rows, header, legend, errors).
    """
    try:
        models, errors = discover_models(
            catalog_path, search=search, limit=limit, urlopen_fn=urlopen_fn,
            memory_bytes=memory_bytes)
    except DiscoveryError as error:
        return [], [], "", "", [str(error)]
    return (*rank_against_machine(models, translate), errors)


def ollama_reference(model):
    """The name Ollama pulls this exact file by.

    Hugging Face answers 400 to a shortened precision (`Q4_K` for `Q4_K_M`), so
    the label is the whole one, the same the screen showed.
    """
    return f"hf.co/{model['repo']}:{quantization_label(model['file'])}"
