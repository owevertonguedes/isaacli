"""Read geometry out of a GGUF file header, without loading the weights.

A model served by llama.cpp is a file on disk, not an entry a running server
reports. Everything the fit calculation needs (layer count, KV head count, head
dimension, trained context) is declared in the header, so the answer to "does
this fit in my GPU" is one bounded read away and needs no network and no server.

Every read here is bounded by the size of the file being read. A truncated or
hostile file must fail with a reason, never make this allocate a length it just
read out of that same file.
"""
import re
import struct
from pathlib import Path

import debug
import hardware

MAGIC = b"GGUF"
# Versions 1 and 2 exist but differ in how counts are encoded, and no shipping
# quantization has produced them for years. Refusing by name beats silently
# misreading a header with the wrong struct layout.
SUPPORTED_VERSIONS = (3,)

# Fixed-width metadata value types, as the GGUF specification numbers them.
_SCALAR_TYPES = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_STRING_TYPE = 8
_ARRAY_TYPE = 9

# The tokenizer vocabulary is the one array in the header big enough to matter,
# it is hundreds of thousands of strings, and nothing here uses it. Skipping it
# by name turns a multi-second read into an instant one.
_SKIPPED_PREFIXES = ("tokenizer.",)
# The one tokenizer key that is not vocabulary and that decides whether a file
# can be served at all: llama-server --jinja renders the chat template out of
# the GGUF, and a file that carries none cannot format a conversation. Knowing
# that before offering the model is the difference between a screen that says
# so and a server that starts and answers nonsense.
_KEPT_KEYS = ("tokenizer.chat_template",)

# How much of the file to hold in memory while stepping over one of those
# arrays. This bounds nothing the user can observe: it is the read size that
# keeps the walk from costing a system call per token, and the walk itself is
# still bounded by the file size like every other read here.
_SKIP_BLOCK_BYTES = 1 << 20
# llama-server's default micro-batch, which a sliding-window cache holds on top
# of its window.
SERVER_MICRO_BATCH = 512


class GGUFError(RuntimeError):
    """The file is not a GGUF header this program can read."""


class _Reader:
    """A file cursor that refuses any length the file itself cannot hold."""

    def __init__(self, handle, size):
        self.handle = handle
        self.size = size

    def take(self, count):
        if count < 0 or count > self.size:
            raise GGUFError(f"declared length {count} exceeds the file size")
        chunk = self.handle.read(count)
        if len(chunk) != count:
            raise GGUFError("header ends before the value it declared")
        return chunk

    def scalar(self, fmt, width):
        return struct.unpack(fmt, self.take(width))[0]

    def string(self):
        return self.take(self.scalar("<Q", 8)).decode("utf-8", "replace")

    def value(self, value_type):
        if value_type == _STRING_TYPE:
            return self.string()
        if value_type == _ARRAY_TYPE:
            element_type = self.scalar("<I", 4)
            count = self.scalar("<Q", 8)
            # One element occupies at least one byte, so a count past the file
            # size is a corrupt header rather than a very long array.
            if count > self.size:
                raise GGUFError(f"array of {count} elements exceeds the file size")
            return [self.value(element_type) for _ in range(count)]
        if value_type not in _SCALAR_TYPES:
            raise GGUFError(f"unknown metadata value type {value_type}")
        return self.scalar(*_SCALAR_TYPES[value_type])

    def jump(self, count):
        """Step over bytes without allocating them.

        The vocabulary is the bulk of a header, hundreds of thousands of
        strings, and materialising it to throw it away is what made reading ten
        files take seconds instead of milliseconds. The bound is still the file
        size, and the seek is checked against the end so a truncated array
        cannot pass as a skipped one.
        """
        if count < 0 or count > self.size:
            raise GGUFError(f"declared length {count} exceeds the file size")
        position = self.handle.seek(count, 1)
        if position > self.size:
            raise GGUFError("header ends before the value it declared")

    def skip_string_array(self, count):
        """Walk a string array in memory instead of one read call per element.

        A vocabulary is a length-prefixed string per token, so stepping over it
        means reading every one of those lengths. Doing that against the file
        object costs two calls per token and dominated the whole read; doing it
        against a block already in memory is arithmetic. The block is refilled
        from the file, so the walk is still bounded by the file itself.
        """
        block = b""
        offset = 0
        available = 0
        for _ in range(count):
            while offset + 8 > available:
                block = block[offset:]
                offset = 0
                more = self.handle.read(_SKIP_BLOCK_BYTES)
                if not more:
                    raise GGUFError("header ends before the value it declared")
                block += more
                available = len(block)
            length = int.from_bytes(block[offset:offset + 8], "little")
            if length > self.size:
                raise GGUFError(f"declared length {length} exceeds the file size")
            offset += 8
            if offset + length <= available:
                offset += length
                continue
            # The string runs past what is buffered, so give the remainder back
            # to the file cursor and let the next refill start after it.
            self.jump(length - (available - offset))
            block = b""
            offset = 0
            available = 0
        # Only the bytes actually walked were consumed; the rest of the last
        # block belongs to whatever key comes next.
        if available > offset:
            self.handle.seek(offset - available, 1)

    def skip_value(self, value_type):
        """Consume a value without building it, for keys nothing here reads."""
        if value_type == _STRING_TYPE:
            self.jump(self.scalar("<Q", 8))
            return
        if value_type == _ARRAY_TYPE:
            element_type = self.scalar("<I", 4)
            count = self.scalar("<Q", 8)
            if count > self.size:
                raise GGUFError(f"array of {count} elements exceeds the file size")
            if element_type in _SCALAR_TYPES:
                self.jump(_SCALAR_TYPES[element_type][1] * count)
                return
            if element_type == _STRING_TYPE:
                self.skip_string_array(count)
                return
            for _ in range(count):
                self.skip_value(element_type)
            return
        if value_type not in _SCALAR_TYPES:
            raise GGUFError(f"unknown metadata value type {value_type}")
        self.jump(_SCALAR_TYPES[value_type][1])


def read_metadata(path):
    """Return the header's metadata keys, minus the tokenizer vocabulary."""
    path = Path(path)
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            return read_header(handle, size)
    except OSError as error:
        raise GGUFError(str(error)) from error


def read_header(handle, size, tensors=False):
    """The header of a GGUF read from any seekable handle over `size` bytes.

    `size` is the size of the whole file, not of what the handle holds: a
    header fetched over HTTP is the first megabytes of a file of gigabytes, and
    every length is still checked against the file it came from. A handle that
    ends early fails with "header ends before the value it declared".

    With `tensors`, the tensor directory is read too and `tensor_bytes` maps
    each tensor name to its size on disk, taken from the offsets the file
    itself declares. That is what tells the experts of a mixture of experts
    apart from the part every token reads, without a table of quantization
    block sizes that would age with every new type.
    """
    try:
        reader = _Reader(handle, size)
        if reader.take(4) != MAGIC:
            raise GGUFError("the file does not start with the GGUF magic")
        version = reader.scalar("<I", 4)
        if version not in SUPPORTED_VERSIONS:
            raise GGUFError(f"GGUF version {version} is not supported")
        tensor_count = reader.scalar("<Q", 8)
        kv_count = reader.scalar("<Q", 8)
        if kv_count > size:
            raise GGUFError(f"{kv_count} metadata keys exceed the file size")
        if tensor_count > size:
            raise GGUFError(f"{tensor_count} tensors exceed the file size")
        metadata = {}
        for _ in range(kv_count):
            key = reader.string()
            value_type = reader.scalar("<I", 4)
            if key.startswith(_SKIPPED_PREFIXES) and key not in _KEPT_KEYS:
                reader.skip_value(value_type)
                continue
            metadata[key] = reader.value(value_type)
        header = {"version": version, "tensor_count": tensor_count,
                  "metadata": metadata}
        if tensors:
            # Only the experts' share of the file comes from here, and the
            # keys above are the geometry. A directory this cannot walk costs
            # that share, never the model: an estimate without it bills the
            # experts the old way, and the file is still listed and fitted.
            try:
                header["tensor_bytes"] = _tensor_bytes(reader, tensor_count,
                                                       metadata, size)
            except GGUFError as error:
                debug.note("gguf.read_header", f"tensor directory unread: {error}")
                header["tensor_bytes"] = {}
    except GGUFError:
        raise
    except OSError as error:
        raise GGUFError(str(error)) from error
    except struct.error as error:
        raise GGUFError(f"truncated header: {error}") from error
    return header


def _tensor_bytes(reader, tensor_count, metadata, size):
    """Each tensor's size, from the offsets in the tensor directory."""
    entries = []
    for _ in range(tensor_count):
        name = reader.string()
        dimensions = reader.scalar("<I", 4)
        if dimensions > 8:
            raise GGUFError(f"tensor {name} declares {dimensions} dimensions")
        reader.jump(8 * dimensions + 4)
        entries.append((reader.scalar("<Q", 8), name))
    alignment = metadata.get("general.alignment")
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0:
        alignment = 32
    data_start = -(-reader.handle.tell() // alignment) * alignment
    entries.sort()
    sizes = {}
    for index, (offset, name) in enumerate(entries):
        end = (entries[index + 1][0] if index + 1 < len(entries)
               else size - data_start)
        if end < offset:
            raise GGUFError(f"tensor {name} ends before it starts")
        sizes[name] = end - offset
    return sizes


# The most of a remote file read to find its header. Inkling-2-Mini declares
# 744 tensors after a 200k-token vocabulary, and its directory ends at
# 11979954 bytes (read 2026-12-16), so this leaves room for a vocabulary twice
# as large. The limit is on what is fetched, not on what is kept: a header that
# does not end inside it fails with the reason instead of fetching more.
REMOTE_HEADER_BYTES = 32 * 1024 * 1024


def read_remote_header(url, urlopen_fn, timeout, user_agent,
                       limit=REMOTE_HEADER_BYTES):
    """The header and tensor directory of a GGUF on a web server.

    One ranged GET for the first `limit` bytes. The file size comes from the
    Content-Range the server answers with, because every length in the header
    is checked against it.
    """
    import io
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, headers={
        "Range": f"bytes=0-{limit - 1}", "User-Agent": user_agent})
    try:
        with urlopen_fn(request, timeout=timeout) as response:
            span = response.headers.get("Content-Range") or ""
            body = response.read(limit)
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        raise GGUFError(f"could not read the header from {url}: {error}") from error
    total = span.rpartition("/")[2]
    if not total.isdigit():
        raise GGUFError(f"{url} did not answer a byte range")
    return read_header(io.BytesIO(body), int(total), tensors=True)


def _first_int(value):
    """Collapse a scalar-or-array metadata value to one positive integer."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, list):
        positive = [item for item in value
                    if isinstance(item, int) and not isinstance(item, bool)
                    and item > 0]
        # A hybrid model declares this per layer and writes 0 where the layer
        # keeps no cache. Every attention layer in such a file carries the same
        # head count, so the distinct positive value is the answer; more than
        # one would mean a geometry this cannot describe with a single number.
        if len(set(positive)) == 1:
            return positive[0]
    return None


def _attention_layers(value, block_count):
    """How many layers actually hold a KV cache.

    A dense model answers block_count. A hybrid model that alternates attention
    with convolution or recurrence declares head_count_kv per layer and writes 0
    for the layers that cache nothing; counting those as attention layers would
    overstate the cache, on this machine by three times for LFM2.
    """
    if isinstance(value, list):
        caching = sum(
            1 for item in value
            if isinstance(item, int) and not isinstance(item, bool) and item > 0
        )
        if caching:
            return caching
    return block_count


def _recurrent_bytes(key, recurrent_layers, embedding_length):
    """The fixed state of the layers that keep no KV cache, or None.

    None is not zero, exactly as in `_recurrent_bytes` in model_discovery.py.
    Zero would say those layers cost nothing, which is the optimistic half of
    this correction, and the optimistic half is the one that saves a profile
    that will not load. None says the file is hybrid and this program cannot
    size it from the header, and the caller answers that by declining the
    discount rather than by guessing.

    Only the short-convolution shape can be sized from a GGUF header today,
    because it is the only one whose dimensions this program has both read out
    of a header and checked against what llama.cpp allocated. A hybrid file
    written by any other architecture reaches the None branch on purpose.
    """
    if recurrent_layers <= 0:
        return 0
    conv_kernel = _first_int(key("shortconv.l_cache"))
    if conv_kernel and embedding_length:
        return hardware.shortconv_state_bytes(
            recurrent_layers, conv_kernel, embedding_length)
    # Gated linear attention (qwen35). The header names the config.json fields
    # differently: group_count is the key heads, time_step_rank the value
    # heads, state_size the head dim, inner_size the value heads times their
    # dim. For Ornith-1.5-9B this gives 210763776 bytes, and llama.cpp declared
    # `llama_memory_recurrent: size = 201.00 MiB`, the same number.
    key_heads = _first_int(key("ssm.group_count"))
    value_heads = _first_int(key("ssm.time_step_rank"))
    state = _first_int(key("ssm.state_size"))
    inner = _first_int(key("ssm.inner_size"))
    conv = _first_int(key("ssm.conv_kernel"))
    if (key_heads and value_heads and state and inner and conv
            and inner % value_heads == 0):
        return hardware.recurrent_state_bytes(
            recurrent_layers, key_heads, value_heads, state,
            inner // value_heads, conv)
    return None


def geometry(path):
    """Describe one GGUF file the way the fit calculation needs it.

    Returns None for the keys it cannot establish rather than guessing: a model
    whose geometry is unreadable has to say so on screen, which is the honest
    thing to say about a file nobody can measure.
    """
    path = Path(path)
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            header = read_header(handle, size, tensors=True)
    except OSError as error:
        raise GGUFError(str(error)) from error
    return header_geometry(header, path.stem)


def whole_model(path):
    """Every tensor of a model and its size, across shards, plus its geometry.

    A split model keeps its description in the first file and may keep most of
    its bytes in the others.
    """
    path = Path(path)
    split = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", path.name)
    files = [path] if not split else [
        path.with_name(f"{split[1]}-{number:05}-of-{split[2]}.gguf")
        for number in range(1, int(split[2]) + 1)]
    tensors = {}
    for file in files:
        try:
            with file.open("rb") as handle:
                header = read_header(handle, file.stat().st_size, tensors=True)
        except OSError as error:
            raise GGUFError(str(error)) from error
        tensors.update(header.get("tensor_bytes") or {})
    return tensors, geometry(path)


def header_geometry(header, name):
    """`geometry` for a header already read, local or fetched over HTTP."""
    metadata = header["metadata"]
    architecture = metadata.get("general.architecture")
    if not isinstance(architecture, str) or not architecture:
        raise GGUFError("the header declares no architecture")

    def key(name):
        return metadata.get(f"{architecture}.{name}")

    block_count = _first_int(key("block_count"))
    head_count = _first_int(key("attention.head_count"))
    raw_kv_heads = key("attention.head_count_kv")
    n_kv_heads = _first_int(raw_kv_heads)
    if n_kv_heads is None and head_count is not None:
        # No separate KV head count means every head keeps its own cache.
        n_kv_heads = head_count
    embedding_length = _first_int(key("embedding_length"))

    # key_length is the dimension the cache actually stores. It is written only
    # when it differs from the even split, so the split is the fallback, not a
    # guess: a model with partial rope (phi3 here) still caches the full head.
    head_dim = _first_int(key("attention.key_length"))
    if head_dim is None and embedding_length and head_count:
        head_dim, remainder = divmod(embedding_length, head_count)
        if remainder:
            head_dim = None

    # A multi-token-prediction head is written as extra blocks that llama.cpp
    # loads and never runs, and it keeps no cache. Ornith-1.5-9B declares 33
    # blocks with one of these; llama.cpp reported 8 cached layers of 32.
    nextn = _first_int(key("nextn_predict_layers")) or 0
    if block_count and 0 < nextn < block_count:
        block_count -= nextn
    n_layers = (_attention_layers(raw_kv_heads, block_count)
                if block_count else None)
    interval = _first_int(key("full_attention_interval"))
    if n_layers == block_count and block_count and interval:
        # The other way a hybrid says it, the same field its config.json uses.
        n_layers = max(1, block_count // interval)
    recurrent_bytes = 0
    if n_layers and block_count:
        recurrent_bytes = _recurrent_bytes(
            key, block_count - n_layers, embedding_length)
        if recurrent_bytes is None:
            # Hybrid, and the header does not say enough to size the layers the
            # discount just dropped. Billing every block for KV cache leaves the
            # model estimated the way it was before any of this existed, which
            # is pessimistic and therefore safe; taking the discount here would
            # drop the cache of those layers and add nothing back.
            debug.note("gguf.geometry",
                       f"{architecture} declares {block_count - n_layers} "
                       "layers with no KV cache but not the dimensions to size "
                       "their state; billing every layer for KV cache instead "
                       "of taking the discount")
            n_layers, recurrent_bytes = block_count, 0

    # A looped model runs a core of its layers more than once per token with
    # the same weights, and llama.cpp gives every visit its own cache slot:
    # "each cache slot keeps its own KV and conv state", in
    # src/models/inkling2-loop.cpp at b13362, with block + (passes - 1) *
    # (end - start) slots. Inkling-2-Mini declares 24 blocks, a core of 6 to
    # 18 and 3 passes, which is 48 slots: billing 24 would be half the cache.
    slots = block_count
    passes = _first_int(key("loop.count"))
    start = _first_int(key("loop.start"))
    end = _first_int(key("loop.end"))
    if (block_count and passes and start is not None and end
            and 0 <= start < end <= block_count):
        slots = block_count + (passes - 1) * (end - start)
        if n_layers == block_count:
            n_layers = slots

    def physical(slot):
        if slot < (block_count or 0):
            return slot
        return start + (slot - block_count) % (end - start)

    # A sliding-window layer keeps only its window, however long the context:
    # llama.cpp sizes that cache as the window times the slots the server runs
    # plus one micro-batch, padded to 256 cells (llama-kv-cache-iswa.cpp at
    # b13362). Only a header that lists the pattern layer by layer is read this
    # way; any other shape keeps every layer billed for the whole context.
    pattern = key("attention.sliding_window_pattern")
    window = _first_int(key("attention.sliding_window"))
    if (n_layers == slots and slots and window and n_kv_heads and head_dim
            and isinstance(pattern, list) and len(pattern) == block_count
            and all(isinstance(item, bool) for item in pattern)):
        sliding = sum(1 for slot in range(slots) if pattern[physical(slot)])
        cells = -(-(window * hardware.DEFAULT_PARALLEL_SEQUENCES
                    + SERVER_MICRO_BATCH) // 256) * 256
        n_layers = slots - sliding
        recurrent_bytes += hardware.kv_cache_bytes(
            sliding, n_kv_heads, head_dim, cells)

    # Inkling 2 keeps a short convolution of K, V, the attention output and the
    # FFN output in every slot: 2 * n_embd_k_gqa + 2 * n_embd channels
    # (src/models/inkling2.cpp at b13362), sized the way LFM2's state is.
    conv_kernel = _first_int(key("shortconv.l_cache"))
    if (architecture.startswith("inkling2") and conv_kernel and slots
            and n_kv_heads and head_dim and embedding_length):
        recurrent_bytes += hardware.shortconv_state_bytes(
            slots, conv_kernel, 2 * n_kv_heads * head_dim + 2 * embedding_length)

    expert_bytes = sum(size for tensor, size in
                       (header.get("tensor_bytes") or {}).items()
                       if "_exps." in tensor)

    return {
        "architecture": architecture,
        "cache_slots": slots,
        "expert_bytes": expert_bytes,
        # The file name is what the user sees in their own folder, so it is the
        # name. general.name is kept beside it because it is not always a name:
        # LFM2.5 ships with a hex digest there, and showing that would make the
        # list unreadable for the one model the machine can actually run.
        "name": name,
        "declared_name": (metadata.get("general.name")
                          if isinstance(metadata.get("general.name"), str) else None),
        "n_layers": n_layers,
        "recurrent_bytes": recurrent_bytes,
        "block_count": block_count,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "context_length": _first_int(key("context_length")),
        "expert_count": _first_int(key("expert_count")),
        "expert_used_count": _first_int(key("expert_used_count")),
        "chat_template": bool(metadata.get("tokenizer.chat_template")),
        "tensor_count": header["tensor_count"],
    }
