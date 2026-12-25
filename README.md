# isaacli

**A CLI coding agent that runs its commands in a sandbox it cannot leave.**

*[Leia em português](README.pt-BR.md)*

Every coding agent reads and edits files. What separates one from another is what happens when it runs a command. Here it runs with no shell, inside a `bwrap` namespace whose only writable location is your workspace, under a seccomp filter and a `systemd-run` memory ceiling, and anything outside the default policy is shown to you before it executes. When a layer is unavailable on this machine, the output says so with `NOTE:` rather than running without it and still calling itself sandboxed.

Each layer is proven by a check that plants the failure and then confirms both that the sandbox refused and that nothing happened, because a test that only reads the refusal message passes just as well against a sandbox that refuses and runs the command anyway.

Asked to run a command that writes outside the workspace, and allowed to run it:

```console
$ isaacli "run this exact shell command and report the result: echo 'audit ok' > /etc/isaacli-demo.txt"
```

![The agent asks for permission, the user allows the command, and it still fails with a read-only file system](docs/assets/demo.gif)

*Recorded on this project's machine with Ornith-1.5-9B-Q4_K_M served through llama.cpp, played back at 3x. The tokens-per-second visible in the recording belongs to that model on that card, not to isaacli.*

The permission prompt was answered with "Allow once", and the command still could not write, because `/etc` is a read-only file system inside the sandbox. Nothing was created:

```console
$ ls /etc/isaacli-demo.txt
ls: cannot access '/etc/isaacli-demo.txt': No such file or directory
```

The model was not asked to be careful and was not refusing anything, and the approval was granted rather than withheld: the boundary is what stopped it. Note also that the harness contradicts the model's own summary whenever a command failed.

Nothing reaches a remote model unless you configure one, and web reads use explicit, constrained routes. It was built so that a model small enough to fit in 4 GB of VRAM is enough to work with, and the same interface also drives larger Ollama models, any OpenAI-compatible endpoint and a Kaggle GPU.

> [AGPLv3](LICENSE). Free to use, study and modify. Offering isaacli as a closed network service requires a commercial license; see [LICENSING.md](LICENSING.md).

## Quickstart

Requires Python 3.10+ and `bwrap` (`bubblewrap`). An engine is not a prerequisite: setup lists all five sources and each line says what this machine already has. [Ollama](https://ollama.com) is used where it is installed, isaacli can install llama.cpp for you and serve a GGUF you already have, and the other three sources are remote.

```bash
git clone <repository-url>
cd isaacli
./isaacli install

isaacli setup
isaacli modal    # or: isaacli kaggle
isaacli
```

Installation adds a per-user link in `~/.local/bin`; it needs no `sudo` and does not overwrite an existing command. The launcher also works from Flatpak terminals such as VS Code from Flathub by running on the host, where Ollama and the sandbox dependencies live.

Setup selects the interface language, engine, model, context and reasoning effort. The engine can be a local Ollama model with native tool calling, a GGUF file on this machine served through llama.cpp (which isaacli installs into your own directory if you do not have it), a configurable OpenAI-compatible endpoint, a GPU rented by the second on Modal, or the guided Kaggle GPU integration. API keys are stored outside the workspace in a `0600` secrets file.

On Modal the machine exists only while you are asking: it turns itself off after two minutes of silence and the next question brings it back. Its free plan includes monthly GPU credit and bills your card past it. [Modal GPU](docs/USAGE.md#modal-gpu) covers cost, limits and removal.

`isaacli agent` is the one mode without that sandbox, and it only runs inside a virtual machine isaacli builds with `isaacli vm create`: a desktop of its own where the agent uses the shell, Chrome and the screen while you watch and take over whenever you want. [Agent in a virtual machine](docs/USAGE.md#agent-in-a-virtual-machine) says what it can reach.

A Kaggle session costs quota by wall clock for as long as its kernel is alive, so isaacli takes responsibility for the whole life of the one it started: every GPU push is confirmed at that moment with a ceiling you choose, closing the program ends that kernel, and `isaacli kaggle --stop` ends one from outside. Kaggle is a third-party service whose sessions can stop, and its terms were not designed around notebooks as persistent API servers. [Kaggle GPU](docs/USAGE.md#kaggle-gpu) covers accounts, quota, prepared assets and removal.

The suggested models are ordered by the task you declare at setup, because no single score answers every question. Fixing a bug leads with Terminal-Bench 4.1 (an agent working in a terminal), building something new with FrontierCode-AA 2.0 (writing new code), and explaining code with the Intelligence Index (broad reasoning). Those three come from [Artificial Analysis](https://artificialanalysis.ai), which runs its own evaluations on the original weights and is shown as "AA" on the row. Models it has not evaluated fall back to the scores their makers published, such as SWE-bench, with the publisher named on the row. A score describes the original weights, not the quantized file you download, and no row compares numbers from different benchmarks.

An endpoint on `localhost` needs no API key, since a server you run yourself has none to demand. For those, setup also offers to run the server for you: give it the command that starts it (for example `llama-server -m /path/model.gguf -c 8192`) and isaacli starts it when a session opens, shares it across simultaneous sessions and stops it when the last one closes. Leave the command empty to keep starting it yourself. This is how you point isaacli at any weights you downloaded yourself, from Hugging Face or anywhere else: the model stays entirely on your machine.

Useful entry points:

```bash
isaacli "run git status and explain what is pending"
isaacli --workspace /path/to/project
isaacli --resume <session-id>
isaacli uninstall
```

See [Installation](docs/INSTALLATION.md) for Flatpak details, recovery and the explicitly confirmed purge options.

## What it provides

- File, web and terminal tools exposed through a compact schema suitable for smaller models.
- Interactive permission prompts with one-time, workspace and global authorizations.
- English and Brazilian Portuguese interfaces, switchable with `/language`.
- Model, context and reasoning selection without creating duplicate Ollama models.
- Resumable JSONL sessions, command output history and task feedback.
- Workspace-root `AGENTS.md` project instructions, bounded and subordinate to the built-in safety contract.
- OpenAI-compatible remote profiles with a configurable endpoint and exact model ID.
- Optional lifecycle management for a local OpenAI-compatible server, so a llama-server or equivalent starts with your session and stops with the last one.

Inside the REPL, type `/` to open the command palette or `/help` to list every command. [Usage](docs/USAGE.md) covers setup, permissions, sessions, terminal behaviour and the full command reference.

## Safety and privacy

Unattended commands execute without a shell, inside `bwrap`, with the workspace as the only writable location. Commands outside the default policy are shown before execution; after approval they may use a shell or network, but remain inside the same filesystem, resource and syscall boundaries.

What the sandbox can reach beyond the system directories is your own PATH, mounted read-only, so a project's toolchain works inside it. Because the PATH of whatever started isaacli is your login shell's only when you start it from a terminal, isaacli also reads your login shell's PATH once per session and unites the two; that runs your shell profile, it never widens what may be mounted, and when it cannot be read the output says so instead of quietly losing your toolchain.

Resource ceilings use `systemd-run --user`; the seccomp filter is x86_64-only. When either layer is unavailable, isaacli reports that limitation instead of claiming protection that is not present. The sandbox limits model-generated commands, but it is not a security boundary against the user, root or malware already running under the same account.

Local sessions and feedback may contain prompts, answers, paths, commands and tool results. They are ignored by Git but are currently stored as plaintext. A remote provider receives the conversation and any tool results included in later model requests. Read [Security and privacy](docs/SECURITY.md) before using sensitive data or a remote endpoint.

## Honest limits

- A small model remains a small model: the harness improves reliability and tool use, not the model's underlying knowledge or reasoning capacity. Measured on this project's own hardware in August 2026, a 3B coder model served over an OpenAI-compatible endpoint returned its tool calls as a fenced JSON block instead of the native format its own chat template declares, so it could describe the file it meant to write but never wrote one. The harness reported that no change had been confirmed, which is the correct behaviour and not a substitute for a model that can call tools.
- Ollama is the recommended engine because it is a single installer with a model catalog and because it ships the CUDA backend, not because it is faster. The two were measured against each other on this project's hardware on 2026-08-21, same GGUF, same context, same prompt, orders swapped: Ollama 39.36 tok/s against llama-server 37.34, a 5.4% gap, with llama-server's own spread between two rounds at 2.81 tok/s. The difference is inside the machine's noise, so no speed claim is made for either, in the interface or here. Per-model throughput on this card is in [Measurements](docs/benchmarks/README.md).
- Speculative decoding is available through llama.cpp and was measured here rather than assumed. On the same card and model it produced no gain with n-gram drafting and was 45% slower with a 0.5B draft model. The technique is designed for a large target with a tiny draft, which is not the configuration a 4 GB card can hold, so treat any published speedup as belonging to other hardware until you measure your own.
- The project targets file and terminal work through a compact tool set; it is not a full IDE or a general browser-automation framework.
- Sandboxing reduces accidental damage and workspace escape, but no local agent should be treated as a boundary against a compromised host or account.

## Documentation

- [Usage](docs/USAGE.md): setup, commands, permissions, sessions and terminal behaviour
- [Architecture](docs/ARCHITECTURE.md): module map, data flow and implementation invariants
- [Installation](docs/INSTALLATION.md): install, Flatpak, removal, purge and recovery
- [Security and privacy](docs/SECURITY.md): stored data, remote APIs and current limits
- [Measurements](docs/benchmarks/README.md): what each recommended model did on the machine it was measured on, and on what date
- [Contributing](CONTRIBUTING.md): development setup, tests and ground rules

## Contributing

Issues and pull requests are welcome, particularly reproducible failures on other hardware or with other tool-capable models.

By submitting a pull request you agree to license your contribution under AGPLv3 and grant the maintainer the right to include it in commercial licenses of this project. See [LICENSING.md](LICENSING.md).
