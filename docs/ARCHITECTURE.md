# isaacli: current architecture

This document is the technical entry point for people and for AI agents. It
describes the code that exists; it is not a promise that the current
organisation is the desired one.

## Read this first

Read in this order before changing the project:

1. `AGENTS.md`, when present in the development environment;
2. this document;
3. the current diff (`git diff`) and the Git state;
4. only the modules related to the task;
5. the matching tests in `tests/check_*.py`.

Old logs and sessions are historical evidence, not current state. Re-verify
processes, configuration, installed models and test results live.

Read [SECURITY.md](SECURITY.md) before changing persistence, logs or remote
providers. Read [INSTALLATION.md](INSTALLATION.md) before changing the launcher,
install or any removal path.

## Main flow

```text
isaacli (launcher)
  -> tool_harness/cli.py (arguments, REPL and session)
     -> workspace_instructions.py (bounded workspace-root AGENTS.md loader)
     -> skills.py (guides the model reads when a task needs one)
     -> setup_ollama.py (models, context, effort and API keys)
     -> cli_kaggle.py (Kaggle CLI lifecycle, explicit kernel push and URL discovery)
     -> cli_modal.py (Modal CLI, server deploy and removal)
     -> cli_vm.py (the virtual machine `isaacli agent` runs in)
     -> agent.py (loop: messages -> model -> tool calls -> model)
        -> tools.py (schemas and tools)
           -> computer.py (only inside that machine: shell, screen and browser)
           -> execution.py (no-shell command, allowlist, approval and bwrap)
              -> seccomp_filter.py (the BPF filter bwrap loads)
     -> terminal_ui.py (alternate screen and selectors)
     -> i18n.py + locales/ (every string the user reads)
```

The root launcher only finds Python and hands execution to the harness. The
workspace chosen by the user becomes the boundary for the file tools and the
executor. Configuration, secrets and sessions live outside the workspace being
worked on.

## Module map

| File | Responsibility | Note |
| --- | --- | --- |
| `tool_harness/cli.py` | arguments, REPL, `/` commands, sessions, presentation, permissions and the Ollama lifecycle | The largest coupling point, and the first target for a responsibility inventory. |
| `tool_harness/pydeps.py` | installs the library behind the `/` menu into isaacli's data directory when the running Python lacks it | Pure-Python packages only: the directory is shared by every Python version. |
| `tool_harness/cli_actions.py` | how the agent's work looks in the conversation: one line per action, edits in red and green, the rest folded | Folding is presentation only: the model and the session file get everything, a `NOTE:` of the harness is never folded, and a command is shown whole before it is approved. |
| `tool_harness/terminal_ui.py` | alternate screen, menus, busy prompt | Must not enable mouse reporting: that breaks the terminal's native selection and copy. |
| `tool_harness/setup_ollama.py` | shared engine selection, local setup, local models, context, reasoning and OpenAI-compatible API | Kaggle entries delegate to `cli_kaggle.run_kaggle`; context must not create `16k`/`32k` Ollama copies. |
| `tool_harness/agent.py` | Ollama/API calls, streaming, normalisation and the tool loop | Ollama uses `/api/chat`; remote APIs use `/chat/completions`. |
| `tool_harness/workspace_instructions.py` | loads the selected workspace's root `AGENTS.md` as bounded untrusted project text | It never walks above the workspace, loads `CLAUDE.md` or persists a copy. Built-in tool, approval, sandbox and safety rules stay first. |
| `tool_harness/skills.py` | finds the skills of the person and of the project, and gives the model their names, then their text through `use_skill` | A project's skill never replaces one of the person, and no path leaves the folder of a skill. Names and descriptions are paid on every request, so they have a share of the window. |
| `tool_harness/reading.py` | a long page in parts, or only the lines with certain words | Shared by `fetch_url` and the browser. What was left out is always said, with how to reach it. |
| `tool_harness/tools.py` | schemas and implementations of the agent's tools | `fetch_url` is the general web reader; unapproved terminal commands stay offline in the sandbox. |
| `tool_harness/execution.py` | classification, approval and confined execution of programs | Never add a shell, pipes or redirection as a UI shortcut. Never add a veto the user cannot see: once a command is approved, only the kernel says no. What the jail can reach outside the system directories is decided by `_toolchain_mounts` from the user's own PATH, always read-only; every refusal has a reason in `_mountable` and reaches `--debug`. The one directory PATH cannot declare is the user's Python site-packages (`_user_site_packages`), without which a `pip install --user` tool has a launcher on the PATH and no package to import. That PATH is the union of the process PATH and a login-shell snapshot read once per session (`_login_shell_path`), never one substituted for the other, because the PATH of whoever launched isaacli is the login shell's only from a terminal; the snapshot obeys the same refusals and its absence is reported, never silent. |
| `tool_harness/seccomp_filter.py` | assembles the seccomp-BPF program `execution.py` hands to `bwrap` | Pure Python, no `libseccomp` dependency and no committed blob, so the deny-list stays reviewable. Syscall numbers are x86_64's; `build_filter()` returns `None` elsewhere instead of guessing. |
| `tool_harness/gguf.py` | reads geometry out of a GGUF header without loading the weights | Every read is bounded by the size of the file being read. A hybrid model declares `head_count_kv` per layer with zeros where a layer caches nothing; counting all blocks as attention layers overstates the KV cache threefold. |
| `tool_harness/local_models.py` | weights already on this machine: folders the user names, what isaacli downloaded, and what Ollama holds | Ollama's blob store is read and never written. Its weights are reused by symlink under `models/from-ollama/`, kept apart from `models/downloaded/` so removing one can never take the other. |
| `tool_harness/llama_cpp.py` | installing, recognising and removing a llama.cpp this program put here, and building the server invocation | Backend follows the PCI vendor read from `/sys/class/drm`, not `nvidia-smi` alone. The ownership record is written only after `--list-devices` answers. It also owns `context_ceiling`, so the context is decided here rather than frozen in a launch script. |
| `tool_harness/setup_llamacpp.py` | the local engine's screens: install, model, device, context, profile | Saves an `openai_compatible` profile with an autostart whose every number was measured on this machine. Screens make no claim about speed. |
| `tool_harness/config.py` | public config and local secrets | API keys live in `secrets.json` with mode `0600`, outside Git. |
| `tool_harness/launch.py` | the `isaacli` command of a copy installed by pip, pipx or uv | The wheel keeps the layout of a clone under `site-packages/isaacli/`. `config.packaged()` is what tells the two apart. |
| `tool_harness/installation.py` | per-user launcher install, uninstall and explicitly confirmed purge | It never removes a launcher owned by another checkout or an unrecognised Ollama installation. |
| `tool_harness/cli_kaggle.py` | installs a private Kaggle CLI, stores and manually selects multiple accounts, reports per-account quota, prepares the weight as a private account-owned dataset, pushes a generated kernel, discovers the tunnel and saves a profile | Setup, `isaacli kaggle`, `/model` and `/kaggle` call this one flow. Every Kaggle command receives the selected `KAGGLE_CONFIG_DIR`; kernels and assets stay scoped to that account. |
| `tool_harness/cli_modal.py` | installs a private Modal CLI, stores the weight, deploys `contrib/modal/gpu_server.py`, saves a profile with a fixed address, takes the servers down | It only stops or deletes apps named `isaacli-*`, the `isaacli-weights` volume and its own proxy key. Waiting for a machine that is off is `agent._urlopen_api` retrying a 503, and only from `*.modal.direct`. |
| `tool_harness/computer.py` | the tools of `isaacli agent`: unconfined shell, screen, mouse, keyboard and Chrome over CDP | `enable` refuses unless `/etc/isaacli-vm` exists and `systemd-detect-virt --vm` agrees. The virtual machine is the containment, so nothing here may be registered outside it. An element of a page keeps its number while the document lives, so an action answers with what changed and not with the whole page. The tab in front comes from Chrome's own list, because every tab calls itself visible to Playwright. Playwright runs in its own thread, because its event loop would break the input line. |
| `tool_harness/browser.py` | the optional browser of the ordinary `isaacli`: install, the confined program, the proxy that is its only way out, and what asks first | It gives `computer.py` a page through `open_page` and registers only the `browser_*` tools. The proxy connects to the address it checked, never to the name again. |
| `tool_harness/pictures.py` | finds the pictures named in a request, reads the clipboard, and turns a picture into what the model receives | Only the newest pictures stay in the conversation, because each one is paid on every request. |
| `tool_harness/cli_vm.py` | builds, opens, updates, resets and removes the virtual machine from `contrib/vm/` | Opening it copies this checkout in first, with the skills of the person and, when the machine can run it, the model this isaacli uses; each version has its own folder in there, so one already open keeps its files. Its memory is worked out at every start from this computer and what is free on it. One name for everything it creates. No shared folder, one profile, its key and its local model copied in, and the `isaacli-no-lan` filter keeps the guest off the home network and off this computer. |
| `tool_harness/i18n.py`, `locales/` | every user-facing string, in English and Portuguese | A new key has to exist in both catalogs, with the same placeholders. |
| `tool_harness/model_catalog.json` | reviewed Ollama and Kaggle candidates with public evidence, measurements taken here and exact GGUF metadata; the offline seed | It does not represent installed models. The model screens also read the SWE-bench Verified and SWE-bench Pro leaderboards on Hugging Face live (`model_discovery.leaderboard_evidence`), so a new model reaches the list without a catalog edit; a catalog entry stays the authority for the model it names. |

## Language boundary

There are two audiences and they get different treatment:

- **Text the user reads** goes through `i18n.py` and lives in
  `locales/{en,pt-BR}.json`. Nothing user-facing is hardcoded in a module.
- **Text the model reads** (system prompts, tool names, tool descriptions,
  tool results and sandbox refusals) is always English, regardless of the
  interface language. It is a contract with the model, not a preference of the
  person at the keyboard. The system prompt separately instructs the model to
  answer in the user's language.

Identifiers, comments and docstrings are English throughout.

`cli.py` keeps one translator per process (`set_language`/`t`), because the CLI
is a single session and threading a `Translator` through every helper would be
ceremony without a second reader.

## Local state and data

The inventory below describes current paths. Its privacy guarantees and known
gaps are documented in [SECURITY.md](SECURITY.md); installation ownership,
recovery and destructive validation live in
[INSTALLATION.md](INSTALLATION.md).

- Configuration: `~/.config/isaacli/config.json` (or `XDG_CONFIG_HOME`).
- Secrets: `~/.config/isaacli/secrets.json`.
- Sessions: `$XDG_DATA_HOME/isaacli/cli_sessions/*.jsonl`, defaulting to
  `~/.local/share/isaacli/cli_sessions/*.jsonl`.
- Feedback: `$XDG_DATA_HOME/isaacli/feedback/*.jsonl`, defaulting to
  `~/.local/share/isaacli/feedback/*.jsonl`.
- Managed-Ollama coordination: the user's runtime directory, or `/tmp`.

New sessions use UUIDv4. Older date-based IDs are still accepted for resuming,
and `_load_session` also reads logs written before the JSONL field names were
translated, so sessions recorded by earlier versions do not silently rebuild as
empty. Session logs left in the package directory by older releases remain
visible and resumable in place.

`isaacli install` creates only a per-user symlink in `~/.local/bin`. A normal
`uninstall` removes only that symlink; `uninstall --purge` also removes the
configuration, secrets, sessions, feedback and stale runtime coordination after
an explicit confirmation. `--purge --ollama` is the deliberately stronger Linux
route for someone who installed Ollama solely for Isaac: it additionally removes
an installation recognised as coming from Ollama's official script, including
its service, models and user data. It refuses unrecognised layouts and never
touches the clone. The official script may choose either `/usr/local` or `/usr`;
the latter is accepted only with both official-layout artifacts and no RPM/DEB
ownership. A known custom `OLLAMA_MODELS` path in the environment or systemd
unit/drop-in blocks automatic removal instead of making a false full-cleanup
claim. Strong purge validates the Isaac ownership/session state and completes
the Ollama removal before deleting the launcher and Isaac data, so a refused or
failed system teardown leaves a usable recovery route. Purge also refuses to
start while a live Isaac session is
registered, so it cannot remove the engine underneath another process.

`uninstall --purge --llamacpp` is the same shape for the local engine: it removes
a llama.cpp only when `llamacpp-install.json` records that isaacli put it there,
refuses a path outside the directory isaacli installs into, refuses an executable
the package manager owns, and refuses anything whose removal would need
administrator rights, because needing `sudo` is proof isaacli did not install it.
Model weights are never removed by it.

`uninstall --purge --kaggle` is the sibling strong purge. It removes Kaggle only when `kaggle-install.json` records that isaacli created the isolated per-user environment and launcher. A package-managed or changed executable is refused. Kaggle authentication files are removed only after the strong purge warning. Existing third-party Kaggle installations and remote kernels are preserved.

Context on this path is chosen the same way the local setup chooses it, from the same rungs, with one difference in what the ceiling means. On Ollama the ceiling is what the model was trained for and asking for more costs nothing; here it is borrowed accelerator memory, and going over it kills the kernel while allocating the cache, after the load has been paid for out of a weekly budget. So only the rungs that fit are offered, a typed value above the ceiling is refused with the reason, and the chosen number reaches the kernel's `-c` and the profile's `num_ctx` from a single accessor, since a profile promising more than llama-server was started with fails at the end of a long turn.

The normal `isaacli kaggle` path renders the GPU template in `contrib/kaggle/` with the exact GGUF dataset attached when the account has one. The kernel fetches the llama.cpp release named by `LLAMA_CPP_BUILD`, refuses a file whose SHA-256 is not the pinned one, and downloads the weight only when it is not attached. Before offering a push, it checks recorded isaacli kernels: a live kernel with a successfully responding saved API endpoint reactivates its existing profile, while a kernel Kaggle no longer runs is forgotten along with the profile it created, since its tunnel URL was minted for a session that is over. Ownership bounds that: only records belonging to the selected account are considered, and a profile is dropped only while it still holds the exact URL that record created it with. The `--prepare-assets` switch runs the preparation half on its own, which is the half that spends no GPU quota, so the weight dataset can be built without starting a GPU launch to reach it. The download and the publication both happen inside a private CPU kernel, and the weight never passes through this machine. The separate `--flow-validation-cpu` switch renders a short CPU-only OpenAI-compatible probe for validating push, tunnel discovery, reachability and profile persistence without spending GPU quota. It cannot run a model and is never the default.

Ending a session and finishing a request are two different events, and the way
out separates them. Closing the REPL is somebody saying they are done, so the
last window to leave deletes the kernel; a record's `holders` list is what
decides which window is the last. Finishing a single request says nothing of the
sort: it drops this process from `holders`, claims no ending, and leaves the
record and its tunnel URL adoptable, so the next invocation reuses the kernel
through the same probe-and-hold path. Both ways out stop this window's heartbeat.
Treating them alike deleted a kernel that had taken thirty minutes to publish its
URL, over one question. The quota brake survives it because the brake is not one
thing: the ceiling agreed at launch and the kernel's own silence timeout both act
without anybody being alive, and `isaacli kaggle --stop` reaches the whole
account, including a kernel with no local record.

The resume command uses `isaacli` when this installation is on `PATH`;
otherwise it prints the absolute launcher that is actually executable.

## Terminal and shutdown

The REPL runs on the main screen. The conversation is plain output in the
terminal's own scrollback: the wheel scrolls it from the first message to the
last, and the text stays selectable and copyable. ↑/↓ at the prompt belong to
the typed-message history and to nothing else.

The alternate buffer must not come back to the REPL. It has no scrollback, and
terminals translate the wheel into ↑/↓ while it is active, so the wheel took
over the prompt's message history. Only full-screen menus use it, and leaving it
restores the conversation on its own, with no redraw.

Mouse reporting is never enabled either. An earlier version drove a scrollable
viewport with the wheel; it was removed because DEC 1007 turns the wheel and ↑
into the same sequence, and enabling reporting at all costs the terminal's
native selection. Do not reintroduce it.

Returning from a full-screen menu announces the outcome (`redraw_session`) and
prints nothing else: reprinting the transcript would duplicate it in the
scrollback.

Keys received during startup are discarded before the first prompt. During
generation, input is not echoed and is flushed at the end. `Ctrl+C` at the
prompt ends the REPL; repeated signals during cleanup are ignored until the
Ollama coordination finishes.

An Ollama started by isaacli is shared between isaacli sessions. The last
registered session stops only the server isaacli itself started. A pre-existing
server belongs to the user and must not be terminated by the app.

The same lifecycle is available to any local OpenAI-compatible server. An
`openai_compatible` profile may carry `"autostart": {"cmd": [...], "health_url":
"..."}`; when present, isaacli starts that server on demand, shares it across
sessions and stops it with the last one, exactly as it does for Ollama. Each
server gets its own lock and state file, keyed by profile, so two managed
servers can never read each other's client list and stop a process that still
has users. The health probe for these servers treats an HTTP answer as
reachable, including a 4xx: they do not share Ollama's `/api/version` shape, and
`GET /models` answering at all is the proof that matters. The gateway codes are
the exception. A llama-server that is still reading its model file answers 503,
and counting that as ready hands the user's first turn to a server that then
refuses it, so 502, 503 and 504 mean not ready rather than up.

The startup budget does not carry over from Ollama either. Ollama's daemon
answers immediately and loads the model on demand, while these servers read the
whole model before answering anything; a 2 GB model measurably takes longer than
Ollama's ten seconds. The budget is `AUTOSTART_TIMEOUT`, and a profile can raise
it for a large model on slow storage.

A key is required for a remote endpoint and optional for a loopback one, in the
request path as well as in setup. Enforcing it only at setup left the local path
accepted at configuration time and refused at request time. With no key, no
`Authorization` header is sent at all: an empty bearer value is worse than none,
because some servers reject the malformed header outright.

The guided setup only offers autostart for a loopback endpoint, because there
is nothing to start on a machine that is not this one. For the same reason a
loopback endpoint does not require an API key: a server the user runs has no
key to demand, and requiring one closed the local-first path entirely. Anything
reachable over the network still requires one.

## Model contracts

- Ollama: native chat API, tools required, `options.num_ctx` per call.
- Local OpenAI-compatible server (llama-server and equivalents): same contract
  as a remote API, with a lifecycle isaacli can manage end to end. Neither
  local engine is advertised as faster than the other: the one measurement this
  project has puts them inside each other's noise, and no throughput claim
  reaches the interface without a measurement on the user's hardware.
  What the llama.cpp path offers instead is reach and control. It serves a GGUF
  file directly, so a weight in a folder is a model the program can list; it
  reuses by link what Ollama already downloaded rather than fetching the same
  gigabytes twice; and it decides the context itself against the card it just
  measured, instead of inheriting a value frozen into a launch script nobody
  reads.
- The engine screen is built from what the machine has, never from a fixed
  menu. A machine without Ollama is not offered Ollama; a machine with it keeps
  it, and nothing about an existing profile is migrated. `setup` and `/model`
  build that list through the same two functions, `_detect_engines` and
  `model_source_entries`, because an engine reachable from one screen and not
  the other is half a feature.
- Remote API: OpenAI-compatible Chat Completions with streaming and function
  calling. `reasoning_effort` is optional and can be turned off.
- Providers with their own incompatible native formats will need explicit
  adapters; do not scatter provider-name conditionals through the REPL.

The `/model` menu separates source, model, context and effort. Kaggle appears
only for who already has a Kaggle profile, because Kaggle forbids serving a
model, and delegates to the same explicit setup used by the top-level command. Recommended is not a synonym for installed:
Ollama installations come from its live server, while Kaggle candidates come
from the curated JSON and only appear when `hardware.fits` accepts their exact
weights and 16K KV cache for the selected accelerator.

When a provider rejects `reasoning_effort`, that rejection is the source of
truth: the agent retries without the parameter, stops sending it for the rest of
the turn, and signals the caller so `cli._persist_adjusted_thinking` can write
the correction to the profile. There is no per-model table.

Compatible API rate limits follow the same direction: successful response
headers provide the remaining quota and reset window, and the adapter uses the
provider's reported usage to estimate whether the next tool-loop request fits.
It waits before crossing that boundary when possible; a 429 with `retry-after`
or an equivalent error body remains the fallback. Provider names, plans, models
and numeric limits do not belong in the adapter.

For an explicit mutation request, a textual answer is not evidence of a change.
Until a changing tool has been called, the first text-only answer is discarded
and the model gets one explicit corrective attempt. Read-only exploration does
not satisfy that contract, the correction never loops, and a second text-only
answer is surfaced honestly as a clarification or failure.

The explicit-request detector is only a fast path for common phrasing; it is
not treated as a complete natural-language parser. Every read-only tool result
also carries an English model-facing reminder that inspection changed nothing
and that a persistent outcome requires a changing tool. This catches uncommon
wording without growing parallel verb lists for every interface language or
adding a separate intent-classification inference to every turn. A changing
call counts as confirmed only when its result reports success: a denied command,
non-zero exit or file-tool error remains an attempted change and receives a
model-facing failure reminder instead.

Successful file mutations return bounded objective evidence to the normal
post-tool model step: created/updated state, UTF-8 byte counts and a unified
diff (or an explicit no-line-difference marker). The evidence covers `write_file`, `append_file`,
`replace_between` and `replace_text`, is explicitly marked when truncated, and
only describes the resulting bytes; it never claims that the user's broader
request is complete. `replace_text` is the exact, unambiguous option: it refuses
absent or repeated old text without modifying the file, while whole-file and
section replacement remain available for deliberately broad work. Tool
arguments are validated against the same schema sent to the model, so a missing
required field produces a precise corrective result before Python dispatch.

Mutation requests stream from the first inference even while a tentative text
answer is hidden pending a successful changing tool. A separate progress
callback observes reasoning, answer and tool-argument chunks without displaying
their content, so the transient indicator can show an approximate live rate
during tool selection too. Ollama's exact generated-token count remains a
request-final metric and is used for the final rate.

The reasoning of one step goes back to the model in the next, to Ollama and to local servers only, because a provider on the internet may refuse the field. It counts against the window, and when the window fills the older reasoning leaves before any tool result is summarised.

Generation metrics are only comparable when context, prompt and tools are
equivalent too. A short benchmark at `num_ctx=4096` does not represent the cost
of an agent session at `num_ctx=32768` with history and tool schemas: beyond
generation, the model has to process that whole prefix, and a larger KV cache
may stop fitting entirely in the GPU.

## Safety invariants any reorganisation must preserve

- everything below holds for `isaacli`. `isaacli agent` replaces `run_command`
  with a real shell and has a different boundary, the virtual machine, so its
  tools must stay impossible to register anywhere else;
- one program per execution, with no shell;
- the workspace as the boundary for files and commands;
- approval before unauthorised mutations, and an explicit warning when the
  command is destructive, so approval does not become a reflex;
- with no terminal to ask on, the command is refused and the answer says so,
  naming the absence rather than a person. Refusing is right, because approval
  cannot be obtained from nobody; calling it a decision by the user was a bug,
  measured in CI on 2026-09-08, where a model was told three times that its user
  had refused a commit nobody was ever asked about. Ctrl+C at the prompt IS the
  user answering and keeps that wording. Headless runs get their approvals from
  saved permission rules, decided before the run;
- approval is the decision, not a suggestion. Exactly one thing may still refuse
  after the user says yes: the kernel (`bwrap`, nothing writable outside the
  workspace). The allowlist, the `gh` routes, the force-push flags, the network
  and the no-shell parser are all defaults for what the user did not look at, and
  every one of them steps aside on approval, an approved line with operators
  running through `sh -c` inside the same jail. Adding a second veto is a
  regression: whoever forked this owns their machine, and a rule that says "no,
  not even if you insist" only pushes them to a plain terminal with no sandbox at
  all. `git clone`, `push --force` and chained commands all paid for this;
- a cgroup ceiling on every command, via `systemd-run --user --scope` wrapping
  the `bwrap` line: `MemoryMax` together with `MemorySwapMax=0` (the first
  alone is not a limit while swap exists), `TasksMax` against fork bombs, and
  `CPUQuota`. This does not step aside on approval, same as `bwrap`: it is the
  kernel's cgroup controller, not policy. When `systemd-run` is missing, or
  has no user session to talk to (cron, a container), the command still runs
  under a weaker guard: `RLIMIT_DATA` on each process, `oom_score_adj` at its
  maximum so the kernel ends it first, and a watch on `MemAvailable` that kills
  it before the machine runs out. There is no process or CPU ceiling then, and a
  `NOTE:` appended to the output says so; the docs and the tests must never claim the ceiling exists on a machine
  where it silently does not. The exact values come from measurements on this
  project's own hardware;
- a seccomp-BPF filter on every command, passed to `bwrap` through
  `--add-seccomp-fd` and assembled in `tool_harness/seccomp_filter.py`. It denies
  nested namespaces and mounts, module and `kexec` control, the kernel keyring,
  NUMA and page migration, `bpf`, `userfaultfd`, `ptrace` and
  `perf_event_open`. The namespace group is the one that earned the work:
  measured here, a process inside the jail could call `unshare(CLONE_NEWUSER)`
  successfully, and a new user namespace carries a full capability set inside
  itself. Like the cgroup ceiling, it does not step aside on approval. It is
  x86_64-only, because the syscall numbers are, and degrades to a `NOTE:` on
  any other architecture rather than applying the wrong number table. Checking
  the arch is not sufficient by itself and the filter does not pretend it is:
  x32 reports the same arch and sets a bit in the syscall number, so any number
  carrying that bit is killed before the deny-list is consulted. Without that
  guard the entire list is one bit away from being skipped. It knowingly leaves
  `clone3` alone: seccomp cannot read the flags behind its struct pointer, and
  denying it would break threads in `python3` and `pytest`, so "no nested user
  namespaces" is not a claim this project makes;
- the toolchain the jail can reach is decided by the user's PATH and by nothing
  else, and "the user's PATH" means the union of the PATH isaacli was started
  with and a snapshot of the login shell's, read once per session with a time
  ceiling. Neither replaces the other: reading only the process PATH made the
  jail depend on whether isaacli was opened from a terminal or from an icon, and
  reading only the login shell would evict what a `direnv` or a `nix develop`
  put in front. Running the user's shell profile to decide this is deliberate
  and bounded to that one source: the profile is the user's own and already runs
  in every terminal they open, and no PATH from a config file, a third-party
  variable or a repository is ever consulted. Directories from the snapshot pass
  the same `_mountable` refusals as any other, and failing to read it keeps the
  process PATH and appends a one-time `NOTE:` with the reason instead of going
  quiet;
- no exposure of API keys in config, logs or output;
- public URLs validated against local and private destinations;
- child processes tied to the right lifecycle, and idempotent cleanup;
- model text sanitised before it reaches the terminal.

## Verification

```bash
./scripts/check.sh --strict
git diff --check
```

One command, the same one CI runs. It finds `tests/check_*.py` by glob, so a new
check joins the suite by being written and no list of file names is kept
anywhere, here included: a hand-written list existed once, four checks fell out
of it while they still existed and still passed, and that is how a suite gets
smaller without anybody deciding to shrink it. `ls tests/check_*.py` answers
which ones exist and cannot be out of date.

Two things keep that honest. `EXPECTED_CHECKS` in `scripts/check.sh` is a floor
and fails the run when fewer files than that were accounted for, so deleting,
renaming or losing one in a merge is caught; it is raised in the same commit that
adds a check. `--strict` turns a check that skipped part of itself into a
failure, because a check that quietly runs half of what it claims passes on less
than it says.

Everything that is a test lives under `tests/`: the fast checks at the top level,
and the ones that need a container or a real model under `tests/integration/`.
`scripts/` holds development utilities that are not tests. Two checks sit outside
`check.sh` on purpose. `tests/check_commit_workflow.py` drives a real model
through `isaacli` and runs in its own workflow,
`.github/workflows/live-model.yml`, nightly and on demand, because a model
download and minutes of CPU inference must not stand between a commit and its
green tick. `tests/integration/test-install-lifecycle.sh` builds a disposable
systemd container to exercise install and purge without touching the developer's
HOME.

The checks are standalone scripts, not pytest modules: they run their assertions
at import time. That is why they are named `check_*` and not `test_*`: pytest
collection alone would execute them.

Run `check_execution.py` outside a nested sandbox: `bwrap` needs to create its
own loopback interface.

`check_cli.py` points `XDG_CONFIG_HOME` at a temporary directory before
importing the CLI, so the suite neither reads nor writes the real
`~/.config/isaacli/config.json`.

## Next step: organisation

The next session should start with an inventory, not by moving files blindly.
The visible debt is that `cli.py` concentrates presentation, application,
sessions, commands and lifecycle. A reorganisation should define testable
boundaries for at least:

- internal commands;
- sessions and persistence;
- providers/models;
- terminal presentation and input;
- process lifecycle;
- permission policy.

Before each move, record imports and consumers, keep a compatibility layer when
needed, and run the suite. Do not mix a mechanical reorganisation with a
behaviour change in the same step.
