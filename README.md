# isaacli

**A CLI coding agent that runs its commands in a sandbox it cannot leave, built to be useful with a model that fits in 4 GB of VRAM.**

*[Leia em português](README.pt-BR.md)*

Every coding agent reads and edits files. What separates one from another is what happens when it runs a command. Here the user allows a command that writes outside the workspace, and it still cannot:

![The agent asks for permission, the user allows the command, and it still fails with a read-only file system](docs/assets/demo.gif)

*Recorded with Qwen4-35B-A3B at two bits (UD-IQ2_XS), served through llama.cpp on a GTX 1650 with 4 GB of VRAM and 16 GB of RAM, played back at 2x. The tokens per second belong to that model on that machine, not to isaacli.*

The permission was given and the command did run: `/etc` is read-only inside the sandbox, so nothing was written. The harness also contradicts the model's own summary whenever a command failed.

## Quickstart

Linux, Python 3.10+ and `bwrap` (the `bubblewrap` package).

```bash
git clone https://github.com/owevertonguedes/isaacli.git
cd isaacli
./isaacli install   # a link in ~/.local/bin, no sudo
isaacli setup       # language, engine, model and context
isaacli
```

You do not need a model server beforehand: setup shows what this machine already has and what fits on it. Inside, type `/` for the command palette or `/help` for the list.

```bash
isaacli "run git status and explain what is pending"
isaacli --workspace /path/to/project
isaacli --resume <session-id>
isaacli uninstall
```

## Where the model runs

| Engine | What isaacli does |
| --- | --- |
| [Ollama](docs/USAGE.md#local-models-through-ollama) | uses the one you have and downloads the model you choose |
| [llama.cpp](docs/INSTALLATION.md#llamacpp-lifecycle) | installs it in your own directory, or uses yours, and serves a GGUF file |
| [OpenAI-compatible API](docs/USAGE.md#openai-compatible-apis) | takes any endpoint and model ID; one on `localhost` needs no key |
| [Modal](docs/USAGE.md#modal-gpu) | rents a GPU by the second, off while you are not asking; can charge your card past the free credit |

Nothing reaches a remote model unless you configure one.

## What it does

- Edits files, runs commands and reads web pages through a small set of tools that small models can handle.
- Asks before anything outside the default policy: once, for this workspace, or always.
- Keeps sessions you can resume, and follows the `AGENTS.md` of your project.
- Suggests models by the task you declare, with the source of each score on the row.
- Speaks English and Brazilian Portuguese.
- Gives an agent a computer of its own: [`isaacli vm`](docs/USAGE.md#agent-in-a-virtual-machine) builds a virtual machine where it uses the shell, Chrome and the screen while you watch and take over whenever you want.

## Safety

Commands run inside `bwrap`, with the workspace as the only writable place in your files, under a seccomp filter and memory, process and CPU ceilings. When a layer is missing on your machine the output says so with `NOTE:`. Each one is proven by a check that plants the failure and confirms that nothing happened, not by reading the refusal message.

It limits what a model can do by accident. It is not a barrier against a compromised machine or account, sessions are stored as plain text, and a remote engine receives the conversation. `isaacli agent` has no sandbox, which is why it only starts inside that virtual machine. [Security and privacy](docs/SECURITY.md) has the details.

## Limits

- A small model remains a small model: isaacli makes its tool use more reliable, not its knowledge larger.
- Linux is where it is developed and tested.
- It is not an IDE.

## Documentation

- [Usage](docs/USAGE.md): engines, commands, permissions, sessions and the virtual machine
- [Installation](docs/INSTALLATION.md): install, Flatpak, removal and recovery
- [Security and privacy](docs/SECURITY.md): what the sandbox reaches, stored data and current limits
- [Measurements](docs/benchmarks/README.md): what each model did, on which machine and on what date
- [Architecture](docs/ARCHITECTURE.md): modules, data flow and invariants
- [Contributing](CONTRIBUTING.md): development setup, tests and ground rules

## Contributing

Tried it? [Start a discussion](https://github.com/owevertonguedes/isaacli/discussions) or [open an issue](https://github.com/owevertonguedes/isaacli/issues/new) with your card, your model and what happened, even if it all worked. Failures on other hardware are the most useful thing you can send.

[AGPLv3](LICENSE): free to use, study and modify. Offering isaacli as a closed network service requires a commercial license, and a pull request grants the right to include it in one; see [LICENSING.md](LICENSING.md).
