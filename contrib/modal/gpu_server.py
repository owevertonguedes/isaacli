"""llama-server on a Modal GPU for isaacli, deployed with `modal deploy`.

Modal imports this file twice: on the user's machine to describe the app, and
inside the container to run it. Everything that varies travels in one JSON
value, ISAACLI_SPEC, which the deploy hands on to the container.

The GPU exists only while somebody is asking. After `idle_seconds` without a
request Modal ends the container and stops billing; the next request starts
another one, answering 503 until the weight is loaded.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import modal

SPEC = json.loads(os.environ["ISAACLI_SPEC"])
PORT = 8000
WEIGHTS = "/weights"
RUNTIME = "/opt/llama.cpp"
# What the model already read, kept across the machine being switched off. One
# folder per app: the files only fit the weight and the context that wrote them.
PROMPTS = f"{WEIGHTS}/prompts/{SPEC['app']}"
PROMPTS_MAX_MIB = 20 * 1024
# Modal ends a container 30 seconds after asking it to leave.
FLUSH_SECONDS = 25

app = modal.App(SPEC["app"])
volume = modal.Volume.from_name(SPEC["volume"], create_if_missing=True)


def _runtime_commands():
    """Download the pinned llama.cpp release and refuse any other bytes."""
    build = SPEC["llama_build"]
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{build}"
    package = f"llama-{build}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    commands = [f"mkdir -p {RUNTIME}"]
    for name, digest in ((package, SPEC["llama_sha256"]),
                         (f"cudart-{package}", SPEC["cudart_sha256"])):
        commands.append(
            f"curl -fsSL --retry 3 -o /tmp/p.tgz {base}/{name} && "
            f"echo '{digest}  /tmp/p.tgz' | sha256sum --check && "
            f"tar -xzf /tmp/p.tgz -C {RUNTIME} && rm /tmp/p.tgz")
    return commands


# Trixie because the release is linked against a newer glibc than the default
# Modal image carries, and a python image because Modal needs one inside.
runtime = (modal.Image.from_registry("python:3.13-slim-trixie")
           .apt_install("curl", "ca-certificates", "libgomp1", "libssl3t64")
           .run_commands(*_runtime_commands()))
downloader = modal.Image.debian_slim().pip_install("huggingface_hub[hf_xet]")


@app.function(image=downloader, volumes={WEIGHTS: volume}, cpu=4, memory=8192,
              timeout=3600, env={"ISAACLI_SPEC": json.dumps(SPEC)})
def fetch():
    """Put the weights in the volume from a CPU machine, before any GPU bills."""
    from huggingface_hub import hf_hub_download

    for name in SPEC["files"]:
        started = time.time()
        path = Path(hf_hub_download(SPEC["repo"], name,
                                    local_dir=f"{WEIGHTS}/{SPEC['repo']}"))
        print(f"[weight] {name} bytes={path.stat().st_size} "
              f"seconds={time.time() - started:.0f}", flush=True)
    volume.commit()


def server_command():
    folder = Path(WEIGHTS) / SPEC["repo"]
    weight = folder / SPEC["files"][0]
    if weight.suffix != ".gguf":
        # A mainline twin published as `.gguf_file` is a `.gguf` in every way
        # but the name.
        renamed = Path("/tmp") / f"{weight.stem}.gguf"
        renamed.symlink_to(weight)
        weight = renamed
    binary = next(path for path in Path(RUNTIME).rglob("llama-server")
                  if path.is_file())
    command = [str(binary), "-m", str(weight),
               "--alias", SPEC["alias"], "-ngl", "99", "-np", "1",
               "-c", str(SPEC["context"]), "--jinja",
               "--cache-disk", PROMPTS,
               "--cache-disk-max-size", str(PROMPTS_MAX_MIB),
               "--host", "0.0.0.0", "--port", str(PORT)]
    if SPEC.get("vision_file"):
        command += ["--mmproj", str(folder / SPEC["vision_file"])]
    if SPEC.get("draft_file"):
        command += ["-md", str(folder / SPEC["draft_file"]), "-ngld", "99",
                    "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7"]
    return command + SPEC["flags"]


def read_ahead(path, workers=16, chunk=64 * 1024 * 1024):
    """Pull the weight into memory in parallel.

    llama-server reads it in one stream, and a Modal volume is a network mount:
    one stream uses a fraction of what the mount delivers.
    """
    from concurrent.futures import ThreadPoolExecutor

    def pull(offset):
        with open(path, "rb", buffering=0) as weight:
            weight.seek(offset)
            left = chunk
            while left > 0 and (data := weight.read(min(left, 8 << 20))):
                left -= len(data)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(pull, range(0, os.path.getsize(path), chunk)))


# target_concurrency is what makes an answer still being written count as use.
# Without it only the arrival of requests counts, and on 2026-12-25 a machine
# with a 120 s window was ended in the middle of an answer at 153 s. With it an
# answer of 241 s came whole. One container, because this serves one person.
@app.server(image=runtime, gpu=SPEC["gpu"], volumes={WEIGHTS: volume}, port=PORT,
            startup_timeout=900, scaledown_window=SPEC["idle_seconds"],
            target_concurrency=1, max_containers=1,
            routing_region="eu-west",
            env={"ISAACLI_SPEC": json.dumps(SPEC)})
class Server:
    @modal.enter()
    def start(self):
        started = time.time()
        command = server_command()
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                        "--format=csv,noheader"], check=False)
        for name in SPEC["files"]:
            read_ahead(Path(WEIGHTS) / SPEC["repo"] / name)
        print(f"[phase] weight_read seconds={time.time() - started:.1f}", flush=True)
        Path(PROMPTS).mkdir(parents=True, exist_ok=True)
        folders = sorted({str(path.parent) for path in Path(RUNTIME).rglob("*.so*")})
        # Its own session, because Modal interrupts the whole process group on
        # the way out. That made the terminate() below the second interrupt,
        # which llama-server answers by leaving without saving the prompts.
        self.process = subprocess.Popen(
            command, env={**os.environ, "LD_LIBRARY_PATH": ":".join(folders)},
            start_new_session=True)

    @modal.exit()
    def stop(self):
        """llama-server writes the prompts on its way out, so it gets the time."""
        started = time.time()
        self.process.terminate()
        try:
            self.process.wait(FLUSH_SECONDS)
        except subprocess.TimeoutExpired:
            print("[phase] prompts_not_saved", flush=True)
        volume.commit()
        print(f"[phase] stopped seconds={time.time() - started:.1f}", flush=True)
