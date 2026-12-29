# Using isaacli

Detail that would bloat the [README](../README.md): the setup flow, the REPL
commands, the permission model and how sessions are resumed.

## Installation and removal

From a fresh clone, install the per-user command and run setup:

```bash
./isaacli install
isaacli setup
```

Installation creates only `~/.local/bin/isaacli`, a symlink to the clone. It
does not need `sudo`, never overwrites another command and transparently runs on
the host when invoked from a Flatpak terminal such as VS Code from Flathub.

Removal has three deliberately separate levels:

| Command | Removed | Preserved |
| --- | --- | --- |
| `isaacli uninstall` | the per-user command | configuration, secrets, sessions, Ollama and the clone |
| `isaacli uninstall --purge` | command, configuration, API keys, permissions, sessions, feedback and runtime state | Ollama, its models and the clone |
| `isaacli uninstall --purge --ollama` | everything above plus a recognised official Linux Ollama installation, its service, models and user data | the clone |
| `isaacli uninstall --purge --kaggle` | everything in purge plus a Kaggle CLI installed by isaacli and Kaggle authentication files | existing third-party Kaggle installations, remote kernels and the clone |
| `isaacli uninstall --purge --modal` | everything in purge plus the Modal CLI installed by isaacli and, if you confirm, the servers, weights and key isaacli created in the account | a Modal CLI or sign-in you already had, anything else in the account and the clone |
| `isaacli uninstall --purge --llamacpp` | everything in purge plus a llama.cpp installed by isaacli | a llama.cpp you installed yourself, model weights, Ollama and the clone |

The two purge forms require the exact confirmation displayed by the command.
Purge refuses to run while another isaacli session is active. Ollama removal
also refuses package-managed or otherwise unrecognised installations, which
must be removed through the package manager that owns them.

## Agent in a virtual machine

`isaacli agent` works like a person at a computer: it runs any command, installs programs, browses in Chrome and, with a model that sees images, looks at the screen and uses the mouse and the keyboard. Those tools have no sandbox around them, so they only exist inside a virtual machine that isaacli builds. Anywhere else the command refuses to start, and the ordinary `isaacli` keeps its sandbox and its approvals.

```bash
isaacli vm create     # build it, once: Ubuntu 26.04 LTS with Xfce and Chrome
isaacli vm            # open its window in Virtual Machine Manager
```

isaacli opens by itself in a terminal on that desktop. You type there, watch what it does, and can take the mouse and the keyboard at any moment: to log in somewhere, to correct something, or to do a step yourself. Ctrl+C interrupts it.

| Command | What it does |
|---|---|
| `isaacli vm create [profile]` | builds the machine; needs libvirt (`virsh`), `virt-install`, `virt-manager` and `xorriso` |
| `isaacli vm update [profile]` | changes the model it uses until the next `isaacli vm`; nothing else needs an update, because `isaacli vm` always brings in the isaacli you typed it in and the model that one uses |
| `isaacli vm shell [command]` | a shell inside, or one command |
| `isaacli vm stop` | shuts it down |
| `isaacli vm reset` | goes back to how it was built, losing what was done since |
| `isaacli vm remove` | deletes it, its disk and its key |

What the machine can reach is limited on purpose. It has the internet, but not your router, the other devices at home or this computer, and no folder is shared. One model profile and the single key it uses are copied in; every other key and cloud login stays outside. The agent has administrator rights in there, so treat that key, and any account you log into in its Chrome, as something it can use. It is told to stop and ask before paying, publishing or sending, which is an instruction to a model and not a barrier.

No amount of memory is fixed: at every start `isaacli vm` works it out from this computer and from what is free on it at that moment, and says how much it gave. It may grow up to half of the memory here, or up to three quarters when you passed a graphics card to it, and it always leaves an eighth, or 1.5 GB if that is more, for the programs already open. Below 2.5 GB it is not turned on, and the message says how much has to be free. Turned on from another program, it gets those 2.5 GB. Its disk grows with use up to 60 GB. 

The model is the one your isaacli uses. One reached over the internet, such as one from `isaacli modal`, needs only its key. One that runs on this computer goes in with its server and its weights, copied once, when you passed a graphics card to the machine and isaacli installed both. In any other case the machine keeps the model it had, and says so.

## Modal GPU

Run `isaacli modal` to serve a model from a GPU rented by the second on [Modal](https://modal.com). The command finds your Modal CLI or offers one only isaacli uses, signs in, asks for the card, the model and the context, and shows the hourly price before creating anything. It then stores the weight in your account from a machine without GPU, publishes a private llama-server and saves a profile.

The address never changes, so the profile stays good. The machine turns itself off after 120 seconds without a question and the next question turns it on again; isaacli waits for it and says so. On 2026-12-25 an L40S answered 20 to 25 seconds after being asked to start, with a 26 GB weight. How long Modal takes to find a free card varies: an L4 requested the same day had not arrived after three minutes, and is not offered. What the model already read is saved when the machine turns off and loaded when it returns: with a 7,012-token prompt, 7,007 came from that copy. Two sessions can use it at once; their questions are answered in turn. A model that publishes an image projector is served with it.

Modal's free plan includes US$30 of compute a month and asks for a payment card. Past the credit it charges that card up to the limit in [Usage & billing](https://modal.com/settings/usage), so set that limit first. The credit does not cover Modal's own per-token Model APIs, which is why isaacli publishes a server instead of using one.

`isaacli modal --stop` takes the servers down and forgets their profiles; the weights stay stored, so publishing again is quick. The server is [gpu_server.py](../contrib/modal/gpu_server.py).

## Kaggle GPU

> **Read this before using it.** On 2026-12-09 Kaggle [announced](https://www.kaggle.com/discussions/product-feedback/766456) that LLM endpoints are not an appropriate use of its free compute, and its staff added on 2026-12-15 that doing nothing but hosting an LLM can get an account banned. That is what this command does. The same post says demand has outgrown capacity, so a session can wait in the queue for days. The command still exists and answers when typed, but no menu offers it.

Run `isaacli kaggle` when the model should run on Kaggle. The command:

1. detects an existing Kaggle CLI or offers one isolated per-user installation;
2. registers any number of Kaggle accounts, keeps each API credential in the isaacli secret store and asks which account to use;
3. reports every registered account's remaining accelerator quota and every visible active kernel in the selected account;
4. refuses a push while another visible kernel is active;
5. offers curated GGUF models that fit the two-GPU target, with links to their model cards;
6. checks whether the selected account already holds the weight as a private dataset; when it does not, it states how much the launch will download and offers to prepare it once without GPU quota;
7. asks for explicit confirmation, pushes a private GPU kernel and follows `kaggle kernels logs -f` until the tunnel URL appears;
8. stores the generated API key in `secrets.json` and a generic `openai_compatible` profile in `config.json`.

Kaggle's own CLI has no command that stops a running kernel, only one that deletes it, so `isaacli kaggle --stop` is how a session this program started is ended: it lists the whole selected account, which reaches a kernel with no local record too, and deletes what you confirm. The direct Kaggle page is printed before and after URL discovery as well, so the web interface remains available. Every push uses a unique slug, so an older version cannot be hidden behind a newer version of the same slug.

Closing a REPL session ends the kernel it opened. Finishing a single request does not: the kernel stays up and the next invocation reuses it, because a kernel can take tens of minutes between the push and its URL and paying that per question makes the whole path unusable from a script. What stops a kernel nobody comes back to is the kernel itself, through the ceiling agreed at launch and through the silence timeout it is given.

The versioned GPU notebook is [gpu-server.py.tmpl](../contrib/kaggle/gpu-server.py.tmpl). It downloads the official llama.cpp build for Linux and CUDA from its GitHub release, pinned by SHA-256, so nothing is compiled. A prepared weight is always derived from the authenticated Kaggle username and is private by default; when it is absent, the same notebook downloads it from Hugging Face. A catalogue entry can also name a draft model, which proposes tokens for the main one to confirm, and the sampling its maker recommends. It is never started by opening an isaacli session.

`isaacli kaggle --prepare-assets` runs only the preparation half: it picks an account and a model, reports whether that account already holds the weight, and otherwise has a private CPU kernel download it and publish it as a private dataset. This requests no accelerator, spends no GPU quota and never sends the weight through this machine. Nothing is pushed to a GPU and no endpoint is saved.

A recorded kernel that Kaggle no longer runs is forgotten on the next run, together with the profile it created, because a tunnel URL is minted per session and never comes back. A profile that was repointed somewhere else is left alone.

`isaacli kaggle --flow-validation-cpu` exists only to validate orchestration without using GPU quota. Its separate template starts a tiny OpenAI-compatible probe and exits after five minutes. It does not download, load or run a model, and it is never selected by the normal command.

## Setup

`isaacli setup` walks through language, engine, model, context size and
reasoning effort. The first interactive run opens it automatically when no
profile exists.

### How the suggested models are ordered

The suggested models are ordered by the task you declare at setup, because no single score answers every question. Fixing a bug leads with Terminal-Bench 4.1 (an agent working in a terminal), building something new with FrontierCode-AA 2.0 (writing new code), and explaining code with the Intelligence Index (broad reasoning). Those three come from [Artificial Analysis](https://artificialanalysis.ai), which runs its own evaluations on the original weights and is shown as "AA" on the row. Models it has not evaluated fall back to the scores their makers published, such as SWE-bench, with the publisher named on the row. A score describes the original weights, not the quantized file you download, and no row compares numbers from different benchmarks.

### Local models through Ollama

Installed tags are read live from the Ollama API. The model menu has two
sections:

- a small curated recommendation list, ordered by the task you declare, which is
  data in `tool_harness/model_catalog.json`, not model-specific branches in the
  code;
- everything the local server reports as installed.

Models already shown as recommendations are not repeated in the second section,
and legacy aliases known to be context-only copies are collapsed into their base
model. Long lists scroll inside the selector instead of overflowing the
terminal.

A recommended tag that is not registered in Ollama shows as not installed and is
downloaded only after confirmation. Capabilities and the context limit are
detected from Ollama rather than assigned from the catalog, so a model without
the `tools` capability is refused instead of being configured into a state where
it cannot work.

Context and reasoning are separate settings. Context is stored in the profile
and sent per request, so choosing 16K or 32K does not create duplicate Ollama
models. Manual context accepts friendly values such as `12K`; the safe minimum
is `8K`.

### OpenAI-compatible APIs

The same setup can create a generic API profile. It asks for a provider label,
base endpoint, exact model ID, API key and reasoning mode. No provider or model
is compiled into the adapter. Groq, for example, is just base endpoint
`https://api.groq.com/openai/v1` with model `openai/gpt-oss-20b`.

The key is stored in `~/.config/isaacli/secrets.json` with mode `0600`, never in
the workspace, the session log or the regular `config.json`.

Different providers accept different `reasoning_effort` values and none of them
declare that in a standard way. Rather than keep a per-model table, isaacli
treats the provider's own HTTP 400 rejection as the source of truth: it retries
without the parameter, tells you, and saves the correction to the profile so the
extra round trip does not repeat.

### Keeping read prompts on disk

A local model reads the system prompt and the project instructions again every time its server starts, which on a small card can take minutes. When the installed llama.cpp has the option, the local GGUF setup asks whether to keep on disk what the model already read, through llama-server's own `--cache-disk`. The default answer is no.

The files hold your prompts as plain text. They live in `~/.cache/isaacli/prompts`, in a folder only your user can open, limited to a twentieth of the disk that was free at setup, and `isaacli uninstall --purge` removes them. llama.cpp marks the option as experimental.

### A model larger than the card

What does not fit on the card stays in system RAM, mapped from the file. llama-server also uses RAM to remember old conversations, up to 8 GiB, and on a small machine that pushes the model out of memory: every word is then read from disk again. When it starts a local server, isaacli works out how much RAM is left after the weights and holds that memory to half of it. A machine with room to spare is left alone, and `--cache-ram` or `--ctx-checkpoints` written by you in the profile's command are kept as they are. When not even one conversation would fit, prompts are not kept on disk for that start, and isaacli says so. `--debug` shows the numbers.

### Local servers you run yourself

A base endpoint on `localhost`, `127.0.0.1` or `::1` needs no API key: a server
running on your own machine has none to demand. Press Enter at the key prompt.

For those endpoints setup also offers to manage the server's lifecycle. Give it
the command that starts your server and isaacli starts it when you open a
session, shares one server across simultaneous sessions and stops it when the
last session closes, exactly as it already does for Ollama:

```
Command (Enter to skip): llama-server -m /models/qwen2.5-coder-7b-q4.gguf -c 8192
```

Leave it empty to keep starting the server yourself; isaacli will then only
check whether the endpoint is already up. A server that was already running when
isaacli started belongs to you and is never stopped by isaacli.

The stored profile carries the command as a plain list, so you can also write or
edit it directly in `~/.config/isaacli/config.json`:

```json
"autostart": {
  "cmd": ["llama-server", "-m", "/models/qwen2.5-coder-7b-q4.gguf", "-c", "8192"],
  "health_url": "http://127.0.0.1:8080/v1/models"
}
```

Ollama remains the recommended engine, because it is one installer with a model
catalog, it already manages its own lifecycle, and it ships the CUDA backend
while the llama.cpp build isaacli installs on Linux is Vulkan. A direct llama-server is
offered as an alternative, not as a promise of more speed: measured against each
other on this project's hardware on 2026-08-21, same GGUF and same context with
the orders swapped, Ollama did 39.36 tok/s against llama-server's 37.34, and
llama-server's own spread between two rounds was 2.81. That is inside the
machine's noise, so neither is presented as faster.

Two things measured here in August 2026 are worth knowing before you pick a
model for this path. A 3B coder model reached 36.9 tok/s at Q4_K_M on a GTX 1650
through llama.cpp's Vulkan backend, the figure in `docs/benchmarks/`, and it did
not emit native tool calls at
all: it returned them as a fenced JSON block, so the harness had nothing to
execute. Speculative decoding on the same setup gave no gain with n-gram
drafting and was 45% slower with a 0.5B draft model. Both numbers belong to that
card and that build; measure your own before relying on either.

### Debugging

`isaacli --debug` reports what the normal flow absorbs on purpose. An expected
answer, such as a server that is not listening yet or one still loading the
model, is one line naming the cause; a traceback is kept for the exceptions
nobody predicted, such as an error body that turned out to be unreadable. It changes nothing about what runs or what is
returned; it only stops those causes from being invisible. `ISAACLI_DEBUG=1`
does the same for the paths that run before arguments are parsed. Each site
reports the same cause once per run, and stops after ten different ones, saying so.

### Advanced: build-model.sh

The `build-model.sh` flow remains available for automation. It reads
`BASE_MODEL`, `MODEL_NAME`, `NUM_CTX` and `TEMPERATURE` from the environment and
refuses a base that does not advertise the `tools` capability.

```bash
BASE_MODEL=granite4:micro NUM_CTX=16384 ./scripts/build-model.sh
```

## Commands

| Command | What it does |
| --- | --- |
| `/help` | list the commands |
| `/setup` | configure or repair the engine without closing isaacli |
| `/status` | session, workspace, model and token usage |
| `/tools` | which tools and terminal binaries are allowed |
| `/skills` | the skills this session can use, and where to put yours |
| `/<skill> [request]` | ask for one skill by name |
| `/sessions` | saved CLI sessions |
| `/history` | this session's full conversation |
| `/show [n\|last]` | show one action in full: a command's output, an edit, a file that was read, a thought |
| `/log` | path of this session's JSONL file |
| `/feedback` | how to rate the session or task |
| `/good`, `/bad`, `/score 0-10` | rate the last task |
| `/workspace [path]` | show or change the working folder |
| `/model [profile\|name]` | select model, reasoning effort and context |
| `/permissions` | list or clear persistent authorizations |
| `/mode` | switch the permission mode |
| `/language` | change the interface language (saved) |
| `/clear` | clear the conversation context |
| `/new` | end the current session and start another |
| `/exit` | quit |

`/bom`, `/ruim` and `/nota` still work as aliases for `/good`, `/bad` and
`/score`.

### Workspace instructions

When a session starts, isaacli reads `<workspace>/AGENTS.md` before the first
turn. Version 1 uses that exact filename at the workspace root: it does not walk
parent directories and does not treat `CLAUDE.md` as an alias. The file must be
UTF-8, regular, and remain inside the workspace after symlinks are resolved. A
missing file is normal; an invalid or unreadable one produces a warning and does
not block the session.

Size is a budget rather than a single limit. Up to 32768 bytes the file goes in
whole. Past that, whole sections are dropped to fit and the warning names which
ones, so you learn what the model did not see instead of guessing. A file past
the general read ceiling of 200000 bytes is refused outright, because deciding
which sections to keep would cost more memory than the instructions are worth.

The contents are project conventions, not part of isaacli's safety policy. They
are placed after the built-in tool, approval and sandbox rules and cannot
replace them. Instructions are snapshotted at session start. `/workspace`,
`/new` and `--resume` load the current file; `/clear` keeps the current session's
snapshot. isaacli does not store a separate automatic copy in the JSONL session
log, although model answers and tool results can repeat text from the file.

### Skills

A skill is a folder with a `SKILL.md`: a guide for one kind of task, in the open format of [agentskills.io](https://agentskills.io/specification). One written for another agent can be used here, unless it counts on tools only that agent has. The model starts each session knowing only the name and the description of each skill, and reads the rest when a request matches. You can also ask for one by name: `/release-notes since v1.2`.

| Folder | For |
| --- | --- |
| `~/.config/isaacli/skills/<name>/` | yours, in every project |
| `<project>/.agents/skills/<name>/` | one project, for everyone who works on it |

When two have the same name, yours wins over the project's. A minimal one:

```markdown
---
name: release-notes
description: Write the notes of a release. Use when the user asks for release notes or a changelog.
---

1. Run `git log --oneline` since the last tag.
2. Group the commits into what is new, what was fixed and what breaks.
3. Write one line for each, in the words of who uses the program.
```

`name` has to be the name of the folder. A small model follows a short list of steps better than a long text, and the `description` is what makes it choose the skill, so say there when to use it. A folder that is not a valid skill is named, with the reason, when the session starts and in `/skills`.

Other files in the folder are read by the model on demand. Inside the sandbox a script of a skill in your home folder cannot be run from where it is, because the sandbox does not show that folder: put it in the project. In the virtual machine it runs normally, and `isaacli vm` takes your skills in each time it opens. A skill of a project is text somebody else wrote: like `AGENTS.md`, it guides the model and cannot change the sandbox or the approvals.

None comes with isaacli. A skill costs time on every request that uses it, so compare the same request with it and without it before you keep one. `isaacli uninstall --purge` deletes the ones you wrote in `~/.config/isaacli/` along with the rest of that folder.

Typing `/` on an empty prompt opens the command palette. Results filter while
you type; arrow keys select and `Tab` inserts. The palette
needs `prompt_toolkit`; when this Python does not have it, isaacli installs a copy
into its own data directory and restarts. If that fails it says so, and GNU
Readline `Tab` completion is the fallback. `Alt+Enter` inserts a
line break without sending the message.

## Pictures

With a model that sees images, put the picture's path in your message: type it, drag the file into the terminal, or press Ctrl+V to paste one you copied (this needs `wl-paste` or `xclip`). Up to three go in one message, and isaacli says which ones it attached. A picture wider than 1280 pixels is sent smaller when Pillow is installed, and as it is when it is not. A pasted picture is kept in isaacli's data folder, so that a resumed session still has it, and `isaacli uninstall --purge` deletes it. With a model that does not see images, isaacli tells you instead of sending the request.

## Permissions

Terminal commands are always shown before execution.

- **Safe mode** (default) runs read-only commands automatically. Anything that
  could change the workspace stops and offers four choices: allow once, always
  allow in this workspace, always allow globally, or deny.
- **Authorized-only mode** (`Shift+Tab`, or `/mode`) asks even for reads, so only
  rules you already saved run without a prompt.

When the command is destructive or hard to undo (`rm`, `git push`, `git reset`,
force flags and the like) the prompt says so explicitly. The point is to keep
approval from becoming a reflex: a prompt you always answer the same way stops
being a decision.

`/permissions` lists the saved rules and can clear the workspace or global set.

A saved rule covers the program, not what one line adds to it. `find -delete`, a
push that forces or deletes, a read told to write a file (`git diff --output`),
and any line with a pipe, a redirection or a second command ask every time, even
with a rule for `find`, `git push` or `ls`. An operator inside quotes is text, so
`grep "a|b" file` is still a single command.

Approval is the decision, not a suggestion. The allowlist decides what runs
*without asking*; it is not a list of things you are forbidden to do. Say yes and
the command runs: `git clone`, `push --force`, `gh pr create`, `find -delete`, a
program that is not on the list at all. It is your machine and your repository.

A line with `|`, `&&`, `;` or `>` runs too once you approve it: it goes to
`sh -c` inside the same jail, with exactly the string you read on screen. It just
never runs on its own, since a shell is how a model would smuggle `curl | sh`
past a review that never happened.

One thing approval cannot change, because it is not a rule of ours: **writing
outside the working directory**. That is `bwrap`, the kernel. No answer at the
prompt widens it, with or without a shell.

Same for the resources a command may consume: every command runs under a
memory, process-count and CPU ceiling (`systemd-run --user --scope`), and
approval does not raise it either. A runaway command dies of its own weight
instead of eating the machine; if `systemd-run` is not installed, or
there is no user session for it (cron, a container), only memory is guarded, per
process and by ending the command when the machine runs short, and the output
says so with a `NOTE:`.

Same for the syscalls a command may make: every command runs under a seccomp
filter that denies mounts, `unshare`/`setns`, module loading, `kexec`, the
kernel keyring, `bpf`, `userfaultfd` and `ptrace`. Approval does not lift it
either. It stops short of being airtight, and says so: `clone3` can still reach
a user namespace, because seccomp cannot inspect the arguments it passes behind
a pointer. The filter is x86_64-only; on another architecture the output says
so with a `NOTE:` instead of quietly leaving the layer out.

The approval prompt says when a command is destructive, which is the whole point
of it existing: the lever is yours, and you should see what you are pulling.

## Web access

Public web content is read through `fetch_url`, a general read-only tool for
pages, documentation, shared links and HTTP APIs. It accepts only HTTP(S),
rejects local, private and reserved destinations, ignores proxy configuration
and caps the download size. A long page comes in parts sized for the model's window, and the model can ask for
the next part or only for the lines with certain words.

`isaacli browser` downloads a browser of isaacli's own (Chromium, about 470 MB), and from the next session on it takes the place of `fetch_url`. The model can then search the web, open pages that need JavaScript, follow links and use a site. It has none of your logins, runs in a `bwrap` box without your home folder, and is given only a proxy that refuses this computer and your home network ([what that does and does not cover](SECURITY.md#what-the-browser-can-reach)). Reading and following a link do not ask. Typing into a page and pressing a button do, with the same four choices as a command. Some sites refuse automated browsers, and then the model says so. `isaacli browser remove` takes everything away.

Commands that run on their own are offline: nothing you were not shown reaches
the network. `curl` is off the default allowlist, so `fetch_url` remains the
normal way to read the web. Read-only `gh` views and searches are the separate
option for structured or authenticated GitHub access. `gh` mutations do not run
unasked, since they change a server the sandbox cannot roll back, but you can
approve them like anything else.

## Sessions

Every new session is a JSONL log under
`$XDG_DATA_HOME/isaacli/cli_sessions/`, defaulting to
`~/.local/share/isaacli/cli_sessions/`. Sessions left inside the package by
older releases remain listed and resumable in place. On exit, isaacli prints
the exact `--resume` command on its own copyable line.

A resumed run restores the workspace, model, messages and tool results into a
*new* session log, and redraws recent messages, tool calls, results and
permission decisions in the terminal. The original JSONL is never modified.

New session IDs are full UUIDv4 values. Older date-based IDs, and logs written
before the internal field names were translated to English, remain resumable.

`/clear` resets only the conversation context. `/new` closes the current session
log and starts a fresh one with a new ID, recording the link between them.

### Long conversations

A model reads at most what fits in its window. When a conversation gets close to that, isaacli shows the numbers and asks before it compacts. Requests already finished go first and are replaced by what you asked, the steps taken and the answer. If the request being worked on also has to give up something it read, the model first writes its own notes on it, and those stay. That is how a task with more material than the window holds can still reach its end. Everything remains whole in the saved session.

One request may take 40 steps before it stops unfinished; `--max-steps` changes that, and "continue" goes on from there.

## Terminal behaviour

The REPL runs on the main screen and clears it on start, so the shell that
launched isaacli is not left one wheel turn above the first message. From there
the conversation is plain output in the terminal's own scrollback: the wheel
scrolls it from the first message to the last, and the text stays selectable and
copyable. `/history` reprints the whole transcript the same way.

Arrow keys at the prompt navigate previously submitted messages, and only that.

Mouse reporting is never enabled: turning it on would break the terminal's own
text selection. The alternate screen is used by full-screen menus only, never by
the REPL: it has no scrollback, and terminals translate the wheel into arrow keys
while it is active.

Each thing the agent does is one line: what it read, the command it ran, the file
it edited with removed lines in red and added ones in green. Long results are
folded, with the number of lines left out. `Ctrl+O` at the prompt opens
everything the last request did, in full, on a screen that `q` closes; `/show 3`
prints one action. Nothing is lost by folding: the
session file has everything the model received. A command output too long for
the window is cut before that, and both say where.

While a response streams, one transient line reports approximate live
tokens/second and the end of what the model is thinking. Each thought then stays
as one line. When a model puts its entire answer there and leaves the visible
response empty, the text is recovered rather than lost.
After each response, Ollama's exact evaluation duration is used when available.

Keys received while the agent is busy are discarded instead of leaking escape
sequences into the output. Leaving a menu redraws the recent conversation
instead of returning to a cleared screen; leaving the CLI restores the shell
exactly as it was.

Assistant responses render common Markdown in the terminal (headings, emphasis,
inline and fenced code, lists, checkboxes, quotes and links), while session logs
keep the original text unchanged. Control sequences in model output are stripped
before they reach the terminal.

## Multiple sessions

Several isaacli sessions share one Ollama server started by the CLI. Closing one
session keeps that server available to the others; the last registered session
stops it. An Ollama server that was started outside isaacli belongs to you and
is never stopped automatically.
