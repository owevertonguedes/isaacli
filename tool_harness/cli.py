#!/usr/bin/env python3
"""isaacli's raw CLI.

Usage:
    isaacli
    isaacli "run git status and tell me what is pending"
    isaacli --workspace /path/to/project

The process runs in the foreground. Closing the terminal takes this Python down;
commands run by Isaac are born in their own process group and with
bwrap --die-with-parent.
"""
import argparse
import json
import os
import re
import shutil
import textwrap
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pydeps

pydeps.activate()

try:
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.shortcuts import CompleteStyle, PromptSession
except ImportError:  # pragma: no cover - optional dependency
    PromptSession = None
    CompleteStyle = None
    FormattedText = None
    KeyBindings = None

import agent
import computer
import config
import context_budget
import debug
import terminal_ui
import tools
import units
import workspace_instructions
from cli_i18n import set_language, t
from cli_permissions import (
    _command_rule, _destructive_command, _safe_read_command,
)
from cli_presentation import (
    APP_VERSION, _color, _colored_prompt, _format_markdown_terminal,
    _print_welcome, _terminal_safe_text, say, wrap_text,
)
from cli_sessions import (
    SessionsMixin, _build_history, _load_session,
    _new_session_id, _resume_command, _workspace_transition,
    feedback_dir, sessions_dir,
)
from cli_commands import (
    COMMANDS, CommandsMixin, _CommandCompleter, _install_autocomplete,
)
from cli_ollama import (
    OllamaMixin, _close_without_interruption, _install_signals,
    _pid_identity, _without_interruption,
)
from cli_kaggle import (
    ensure_profile_session as _kaggle_ensure_session,
    release_profile_session as _kaggle_release_session,
    stop_profile_session as _kaggle_stop_session,
    uninstall_managed_kaggle as _uninstall_managed_kaggle,
)
from cli_config import ConfigMixin
from cli_providers import ProvidersMixin
from installation import (
    install_launcher as _install_launcher,
    uninstall_launcher as _uninstall_launcher,
    uninstall_managed_llamacpp as _uninstall_managed_llamacpp,
    uninstall_official_ollama as _uninstall_official_ollama,
)

MAX_PREVIEW_CHARS = 1800
MAX_PREVIEW_LINES = 28


def _announce_rate_limit(seconds, attempt):
    """Show the provider's own wait so a paused turn does not look like a freeze."""
    # \r\033[2K: the progress line is redrawn in place and has no newline of its
    # own, so writing over it is what keeps the notice on a line of its own.
    print("\r\033[2K" + wrap_text(_color(
        t("cli.api.rate_limit_wait", seconds=f"{seconds:.0f}",
          attempt=attempt, total=agent.RATE_LIMIT_RETRIES), "warn")), flush=True)


agent.RATE_LIMIT_NOTICE = _announce_rate_limit


def _announce_rate_limit_preemptive(seconds):
    """Show a provider-directed pause taken before the next request can fail."""
    print("\r\033[2K" + wrap_text(_color(
        t("cli.api.rate_limit_preemptive", seconds=f"{seconds:.0f}"), "warn")),
        flush=True,
    )


agent.RATE_LIMIT_PREEMPTIVE_NOTICE = _announce_rate_limit_preemptive


def _announce_cold_start(waited, said={}):
    """Say once that a machine is starting, and again each minute it takes.

    A minute is already past a normal start, so what the later lines report is
    the provider looking for a free card.
    """
    minute = int(waited // 60)
    if (waited < agent.COLD_START_POLL or waited < said.get("waited", 0)
            or minute != said.get("minute")):
        key = "cli.api.cold_start" if minute == 0 else "cli.api.cold_start_slow"
        print("\r\033[2K" + wrap_text(_color(t(key, minutes=minute), "warn")),
              flush=True)
    said.update(waited=waited, minute=minute)


agent.COLD_START_NOTICE = _announce_cold_start


_MUTATION_ACTION = (
    r"(?:apag(?:ue|ar)|delet(?:e|ar)|remov(?:a|er)|exclu(?:a|ir)|"
    r"cri(?:e|ar)|edit(?:e|ar)|alter(?:e|ar)|modifi(?:que|car)|"
    r"escrev(?:a|er)|salv(?:e|ar)|atualiz(?:e|ar)|implement(?:e|ar)|"
    r"adicion(?:e|ar)|corrij(?:a|ir)|faça|delete|remove|create|edit|"
    r"modify|write|save|update|implement|add|fix)"
)
_MUTATION_REQUEST = re.compile(
    rf"(?:^|[\n.!?:]\s*)(?:please\s+|por\s+favor[, ]+)?{_MUTATION_ACTION}\b|"
    rf"\b(?:can|could|would)\s+you\s+{_MUTATION_ACTION}\b|"
    rf"\b(?:quero|preciso|gostaria)\s+que\s+(?:você\s+|voce\s+)?"
    rf"{_MUTATION_ACTION}\b|"
    rf"\b(?:você|voce|vamos|pode|poderia)\b[^\n.!?]{{0,80}}\b"
    rf"{_MUTATION_ACTION}\b",
    re.IGNORECASE,
)


# The confined command, and the one that is a real shell inside the machine.
COMMAND_TOOLS = {"run_command", "shell"}


def _asks_for_mutation(request):
    return bool(_MUTATION_REQUEST.search(request))


def _changing_tool_call(name, args):
    if name in agent.CHANGING_TOOLS or name in computer.ACTING:
        return True
    if name != "run_command":
        return False
    try:
        data = json.loads(args) if isinstance(args, str) else (args or {})
    except json.JSONDecodeError:
        return False
    return not _safe_read_command(data.get("cmd", ""))


def _changing_tool_succeeded(name, _args, result):
    if name in COMMAND_TOOLS:
        return _exit_code(result) == 0
    return (name in agent.CHANGING_TOOLS or name in computer.ACTING) and (
        result.startswith("OK:"))


def _exit_code(result):
    m = re.search(r"\(exit code: (-?\d+)\)(?:\nNOTE: .*)*$", result.strip())
    return int(m.group(1)) if m else None


def _preview(text):
    lines = text.splitlines()
    cut_lines = len(lines) > MAX_PREVIEW_LINES
    if cut_lines:
        lines = lines[:MAX_PREVIEW_LINES]
    out = "\n".join(lines)
    cut_chars = len(out) > MAX_PREVIEW_CHARS
    if cut_chars:
        out = out[:MAX_PREVIEW_CHARS].rstrip()
    return out, cut_lines or cut_chars


_PROMPT_SESSION = None


def _prompt_session():
    global _PROMPT_SESSION
    if _PROMPT_SESSION is None:
        keys = KeyBindings()

        @keys.add("s-tab")
        def _toggle_permissions(event):
            event.app.exit(result="/mode")

        @keys.add("escape", "enter")
        def _line_break(event):
            event.current_buffer.insert_text("\n")

        _PROMPT_SESSION = PromptSession(
            completer=_CommandCompleter(),
            complete_while_typing=False,
            complete_style=CompleteStyle.COLUMN,
            reserve_space_for_menu=12,
            key_bindings=keys,
            enable_history_search=True,
        )

        def _update_palette(buffer):
            text = buffer.document.text_before_cursor
            if text.startswith("/") and not any(c.isspace() for c in text):
                buffer.start_completion(select_first=False)
            elif buffer.complete_state is not None:
                buffer.cancel_completion()

        _PROMPT_SESSION.default_buffer.on_text_changed += _update_palette
    return _PROMPT_SESSION


def _read_input():
    if PromptSession is not None and terminal_ui.interactive():
        prompt = FormattedText([("ansibrightcyan bold", "❯ ")])
        return _prompt_session().prompt(prompt)
    return input(_colored_prompt("❯ "))


# Distinguishes "never assigned" from "assigned None", because a profile
# that declares no window is a real state and must not trigger a reload.
_WINDOW_UNSET = object()


class IsaacCLI(SessionsMixin, CommandsMixin, ConfigMixin, OllamaMixin,
               ProvidersMixin):
    def __init__(self, model, workspace, max_steps, autostart_ollama=True,
                 thinking=None, num_ctx=None, config_file=None, provider=None,
                 temperature=None, max_output_tokens=None,
                 workspace_instructions_snapshot=None):
        self.model = model
        self.thinking = thinking
        self.num_ctx = num_ctx  # declares the window; see the property below
        # A profile that says temperature and is never read is a setting that
        # silently does nothing, which is worse than not offering it. `None`
        # means the profile did not choose, and the agent's own default holds.
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.config_file = config_file
        try:
            data = config.load(config_file)
        except ValueError:
            data = {}
        language = data.get("language")
        # On unless the user turned it off. Off does not mean overflowing in
        # silence: it means the numbers are said and the endpoint's own refusal
        # is what happens next, with its cause already on screen.
        self.manage_context = data.get("context_management", True) is not False
        # The reasoning is always kept in the session file; this only decides
        # whether it is also printed, dimmed, while the model thinks.
        self.show_thinking = data.get("show_thinking", True) is not False
        self._thought_buffer = []
        self._thinking_printed = False
        self.tr = set_language(language)
        self.provider = provider or {"provider": "ollama"}
        # The Kaggle profile whose kernel this run is responsible for ending.
        # It is a name and not a flag because `/kaggle` can create one mid
        # session, and that kernel is just as much ours to stop.
        self.kaggle_profile = None
        self.workspace = Path(workspace).expanduser().resolve()
        self.max_steps = max_steps
        self.autostart_ollama = autostart_ollama
        self.ollama_proc = None
        self._ollama_registered = False
        self._runtime_pid = os.getpid()
        self._runtime_start = _pid_identity(self._runtime_pid)
        self.history = []
        self.session_id = _new_session_id()
        self.session_path = sessions_dir() / f"{self.session_id}.jsonl"
        self.feedback_path = feedback_dir() / f"{self.session_id}.jsonl"
        self.turns = 0
        self.failures = 0
        self.commands = []
        self.total_usage = {"prompt_eval_count": 0, "eval_count": 0,
                            "total_duration": 0, "eval_duration": 0}
        self.last_answer = ""
        self.ratings = 0
        self.permission_mode = "safe"
        self._working_visible = False
        self._assistant_label_pending = True
        self._generation_start = None
        self._turn_start = None
        self._generation_chunks = 0
        self._generation_status_at = 0.0
        self._token_buffer = []
        self._first_token_at = None
        self._stream_started = False
        self._output_block = False
        self.resume_transcript = []
        self.workspace_instructions = None
        self._pending_workspace_instruction_warning = ""
        self.set_workspace(
            self.workspace, reset=True,
            instructions=workspace_instructions_snapshot,
        )
        self._log("meta", event="start", pid=os.getpid(), model=self.model,
                  workspace=str(self.workspace))

    # The window is declared the moment the profile names one, and never later.
    #
    # It used to be declared inside `agent.run`, which is after the workspace
    # instructions have already been read, and every input cap is a share of
    # this window. With no window declared, that read falls back to its
    # absolute ceiling of 32 KiB, which is about this machine's memory and has
    # nothing to say about the model's window. Measured on 2026-08-23: an
    # `AGENTS.md` of 21.082 characters went in whole and occupied 6.023 of the
    # 8.192 tokens of the profile's window, so the very first "oi" left with
    # 8.398 tokens and the endpoint refused it. Nothing the user had typed was
    # to blame, and nothing in the conversation could be compacted to fix it.
    #
    # A property rather than a call at each site because seven places assign
    # `num_ctx`, and a rule that has to be remembered in seven places is a rule
    # that will be missed in the eighth.
    @property
    def num_ctx(self):
        return self._num_ctx

    @num_ctx.setter
    def num_ctx(self, value):
        previous = getattr(self, "_num_ctx", _WINDOW_UNSET)
        self._num_ctx = value
        context_budget.set_window(value)
        if previous is not _WINDOW_UNSET and previous != value and getattr(
                self, "workspace", None):
            # The instructions already in the prompt were sized against the old
            # window. Switching to a smaller model without re-reading them would
            # carry the larger file into the smaller window.
            self._load_workspace_instructions(self.workspace)
            if self.history:
                self.history[0] = _build_history(
                    self.workspace, self.workspace_instructions)[0]

    def _load_workspace_instructions(self, root, instructions=None):
        """Read the workspace AGENTS.md under the window in force right now."""
        self.workspace_instructions = (
            instructions
            or workspace_instructions.load_workspace_instructions(root)
        )
        self._pending_workspace_instruction_warning = ""
        if self.workspace_instructions.warning_key:
            self._pending_workspace_instruction_warning = t(
                self.workspace_instructions.warning_wrapper,
                path=root / workspace_instructions.INSTRUCTIONS_NAME,
                reason=t(self.workspace_instructions.warning_key,
                         **self.workspace_instructions.warning_values),
            )

    def set_workspace(self, path, reset=False, instructions=None):
        new = Path(path).expanduser().resolve()
        if not new.exists():
            raise FileNotFoundError(t("cli.workspace.missing", path=new))
        if not new.is_dir():
            raise NotADirectoryError(t("cli.workspace.not_dir", path=new))
        self.workspace = new
        tools.SANDBOX_ROOT = new
        self._load_workspace_instructions(new, instructions)
        if reset or not self.history:
            self.history = _build_history(new, self.workspace_instructions)
        else:
            self.history[0] = _build_history(new, self.workspace_instructions)[0]
            self.history.append(_workspace_transition(new))
            self._log("meta", event="workspace", workspace=str(new))

    def _show_workspace_instruction_warning(self):
        if not self._pending_workspace_instruction_warning:
            return
        say(self._pending_workspace_instruction_warning, "warn")
        self._pending_workspace_instruction_warning = ""

    def _context_numbers(self, report):
        """The state of the window, saying which part of it was measured."""
        say(t("cli.context.approaching", used=report["used"],
              budget=report["budget"], num_ctx=report["num_ctx"]), "warn")
        if report["estimated"] and report["measured"]:
            say(t("cli.context.parts", measured=report["measured"],
                    estimated=report["estimated"]))
        elif not report["measured"]:
            say(t("cli.context.all_estimated"))

    def _context_pressure(self, report):
        """Offer to compact while everything is still there to decide about.

        The version of this that shipped first dropped the oldest results and
        printed a line afterwards. By the time anyone read it the content was
        gone and there had been no moment in which they could have chosen
        otherwise. The offer comes first now, or it is not an offer.
        """
        self._context_numbers(report)
        say(t("cli.context.explain", count=report["compactable"]))
        try:
            index = terminal_ui.select_inline(
                [t("cli.context.compact"), t("cli.context.keep")],
                input_fn=input, initial=0,
                prompt=t("cli.context.prompt"),
                # The line left on screen has to name the decision that was
                # made. Borrowing the permission screen's label answered a
                # question about the window with the word "Permission", which
                # only shows on a real terminal: the fallback branch of
                # select_inline never draws it, so no check could have seen it.
                chosen_label=t("cli.context.chosen", option="{option}"),
            )
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        return index == 0

    def _context_note(self, report, summaries):
        """What actually happened, after it happened, and how to get it back."""
        if not summaries:
            self._context_numbers(report)
            if not report["compactable"]:
                # Saying "the conversation is large" about a conversation
                # holding one word sends the reader looking in the wrong place.
                # What is large is the part of every request that is always
                # there, and only the profile's window or that file can change
                # it, so the note names both.
                say(t("cli.context.nothing_to_compact",
                        instructions=workspace_instructions.INSTRUCTIONS_NAME))
                return
            if report.get("outcome") == "no_shrink":
                # Answering "compact" and reading "context management is off"
                # names the wrong cause and sends the reader to a setting that
                # is not the problem.
                say(t("cli.context.no_shrink"))
                return
            say(t("cli.context.unmanaged"))
            return
        say(t("cli.context.compacted", count=len(summaries)))
        say(t("cli.context.recoverable", command=_resume_command(self.session_id)))

    def _thinking(self, chunk):
        if not chunk:
            return
        self._thought_buffer.append(chunk)
        if not self.show_thinking:
            return
        if self._working_visible:
            print("\r\033[2K", end="", flush=True)
            self._working_visible = False
        print(_color(_terminal_safe_text(chunk), "dim"), end="", flush=True)
        self._thinking_printed = True

    def _close_thinking(self):
        """End the printed reasoning on its own line and keep its text."""
        if self._thinking_printed:
            print(flush=True)
            self._thinking_printed = False
        if self._thought_buffer:
            self._log("thinking", content="".join(self._thought_buffer))
            self._thought_buffer = []

    def _show_working(self):
        self._close_thinking()
        continuing = self._working_visible
        if continuing:
            print("\r\033[2K", end="", flush=True)
        self._assistant_label_pending = True
        self._generation_start = time.monotonic()
        self._generation_chunks = 0
        self._generation_status_at = 0.0
        self._token_buffer = []
        self._first_token_at = None
        self._stream_started = False
        if not continuing:
            print()
        self._output_block = False
        # Not wrapped, unlike the rest of the program's prose: this is the live
        # status line, and the only thing that erases it is the `\r\033[2K`
        # above, which clears one line. Broken in two it would leave the top
        # half sitting in the middle of the answer.
        print(_color(t("cli.working.waiting"), "dim"), end="", flush=True)
        self._working_visible = True

    def _flush_tokens(self):
        self._close_thinking()
        if not self._token_buffer:
            return False
        text = "".join(self._token_buffer)
        self._token_buffer = []
        if self._working_visible:
            print("\r\033[2K", end="", flush=True)
            self._working_visible = False
        # The label sits on the same line as the first words, so the wrapping
        # has to know those columns are already spent.
        offset = 0
        if self._assistant_label_pending:
            print(_color("isaac:", "assistant"), end=" ", flush=True)
            self._assistant_label_pending = False
            offset = len("isaac: ")
        print(_format_markdown_terminal(text, first_offset=offset),
              end="", flush=True)
        self._stream_started = True
        self._output_block = True
        return True

    def _clear_working(self):
        if self._flush_tokens():
            return
        if self._working_visible:
            print("\r\033[2K", end="", flush=True)
            self._working_visible = False

    def _print_rate(self, elapsed):
        rate = max(self._generation_chunks - 1, 1) / elapsed
        print(
            "\r\033[2K" + _color(t("cli.working.rate", rate=units.tps(rate)), "dim"),
            end="", flush=True,
        )

    def _token(self, chunk):
        if not chunk:
            return
        self._token_buffer.append(chunk)
        # We keep the whole step buffered so we do not break Markdown markers
        # (for example ** and ```) that can arrive split across several tokens.

    def _generation_progress(self, chunk):
        """Show an approximate live rate for every kind of generated output.

        Every kind includes the reasoning stream: `agent` hands a thought to
        this same callback before deciding whether it is also visible text, so
        the rate keeps moving while a thinking model has printed nothing, and
        nothing here ever writes the chunk itself.
        """
        if not chunk or not self._working_visible:
            return
        now = time.monotonic()
        if self._first_token_at is None:
            self._first_token_at = now
        # Ollama reports the exact eval_count only when a request finishes. A
        # streamed piece is often one token for text but may contain a complete
        # tool argument object, so bytes/4 is a better live approximation than
        # counting callbacks. The UI marks this number with an approximation.
        self._generation_chunks += max(1, len(chunk.encode("utf-8")) // 4)
        elapsed = now - self._first_token_at
        if elapsed >= 0.25 and now - self._generation_status_at >= 0.25:
            self._print_rate(elapsed)
            self._generation_status_at = now

    def _tool_before(self, name, args):
        self._clear_working()
        if self._output_block:
            print()
        try:
            data = json.loads(args) if isinstance(args, str) else (args or {})
        except json.JSONDecodeError:
            data = {}
        if name in COMMAND_TOOLS:
            cmd = data.get("cmd", args)
            print(_color(f"$ {cmd}", "tool"), flush=True)
            self._output_block = True
            self._log("tool_start", name=name, cmd=cmd)
            # The machine is what contains `shell`, so it is not asked about.
            return self._approve_and_run(cmd) if name == "run_command" else None
        summary = json.dumps(data, ensure_ascii=False) if data else str(args)
        print(_color(f"[{name}] → {summary[:180]}", "tool"), flush=True)
        self._output_block = True
        self._log("tool_start", name=name, args=data or args)
        return None

    def _approve_and_run(self, cmd):
        """Apply the human policy before handing the command to bwrap."""
        import execution

        rule = _command_rule(cmd)
        # Validate before offering a choice: asking about a command that stays
        # refused whatever the answer would be theatre. After the network fix and
        # the removal of the post-approval vetoes, what is left here is what
        # approval genuinely cannot change: shell operators, which have no shell
        # to interpret them, and unreadable quoting.
        try:
            execution.review(cmd, authorized=True)
        except execution.Denied as e:
            return f"$ {cmd}\nDENIED: {e}\n(exit code: 126)"
        try:
            data = config.load(self.config_file)
        except ValueError:
            data = config.empty_config()
        # A saved rule names a program, and so does the list of reads. Neither
        # speaks for what THIS line adds to it: `find -delete`, a forced push,
        # a second command after `&&`. Those are asked about every time.
        own_reason = execution.line_needs_approval(cmd)
        plain = not own_reason
        saved = plain and rule in config.permission_rules(data, self.workspace)
        automatic = (plain and self.permission_mode == "safe"
                     and _safe_read_command(cmd))
        if saved or automatic:
            return execution.run_command(cmd, authorized=saved)

        say(_color(t("cli.permission.required"), "warn"))
        say(t("cli.permission.scope_note"))
        if _destructive_command(cmd):
            say(_color(t("cli.permission.dangerous"), "bad"))
        # Whether a human was actually asked. Only the two escapes below can
        # make it false, and it is what separates a refusal from an absence.
        asked = True
        try:
            index = terminal_ui.select_inline(
                [
                    t("cli.permission.once"),
                    t("cli.permission.always_workspace", rule=rule),
                    t("cli.permission.always_global", rule=rule),
                    t("cli.permission.deny"),
                ],
                shortcuts={"w": 1, "g": 2, "n": 3}, input_fn=input, initial=0,
                prompt=t("cli.permission.prompt"),
                chosen_label=t("cli.permission.chosen", option="{option}"),
            )
        except EOFError:
            # There is no terminal to ask on, so nobody was asked. Refusing is
            # still right, and it used to be reported as "DENIED BY USER",
            # naming a decision a user never made. Measured on 2026-09-08 in
            # CI, where check_commit_workflow.py drives isaacli through
            # subprocess with no tty: the model was told three times that the
            # user had refused `git commit`, reasoned correctly from a false
            # premise, and reported the work as blocked. Which of the two it is
            # decides what the reader does next, so the two are told apart.
            asked = False
            index = 3
            print()
        except KeyboardInterrupt:
            # Ctrl+C at the prompt IS the user, answering.
            asked = True
            index = 3
            print()
        if index == 3:
            if not asked:
                self._log("permission", cmd=cmd, rule=rule,
                          decision="no-terminal")
                return (
                    f"$ {cmd}\nNOT AUTHORIZED: this command needs approval and "
                    "there is no terminal to ask on, so nobody was asked. It "
                    "was not run and no user refused it. Approval for it has to "
                    "exist before the run: a saved permission rule, or a "
                    "session started from a terminal."
                    + (f" No saved rule covers this line: {own_reason}"
                       if own_reason else "") + "\n(exit code: 126)")
            self._log("permission", cmd=cmd, rule=rule, decision="denied")
            return (f"$ {cmd}\nDENIED BY USER: the command was not authorized.\n"
                    "(exit code: 126)")
        if index in (1, 2) and rule:
            try:
                # Read again: another window may have saved while this one asked.
                data = config.load(self.config_file)
                config.add_permission(
                    data, rule, workspace=self.workspace if index == 1 else None,
                )
                config.save(data, self.config_file)
            except ValueError as e:
                # Allowed this once. Saving would replace the unreadable file,
                # profiles included, with one that holds only this rule.
                say(t("cli.config.error", error=e))
        decision = {0: "once", 1: "workspace", 2: "global"}[index]
        self._log("permission", cmd=cmd, rule=rule, decision=decision)
        return execution.run_command(cmd, authorized=True)

    def _tool_after(self, name, args, result, via):
        if name in COMMAND_TOOLS:
            try:
                data = json.loads(args) if isinstance(args, str) else (args or {})
            except json.JSONDecodeError:
                data = {}
            cmd = data.get("cmd", args)
            code = _exit_code(result)
            item = {
                "id": len(self.commands) + 1,
                "cmd": cmd,
                "code": code,
                "result": result,
                "denied": "DENIED BY USER:" in result,
            }
            self.commands.append(item)
            if code is not None and code != 0 and not item["denied"]:
                self.failures += 1
            if item["denied"]:
                status, color = t("cli.command.denied"), "warn"
            elif code == 0:
                status, color = t("cli.command.ok"), "tool"
            else:
                status = (t("cli.command.failed", code=code) if code is not None
                          else t("cli.command.no_code"))
                color = "bad"
            say(_color(t("cli.command.status", id=item["id"], status=status), color),
                flush=True)
            text, truncated = _preview(result)
            print(text, flush=True)
            if truncated:
                say(_color(t("cli.command.truncated", id=item["id"]), "dim"), flush=True)
            # `via` says how the call was obtained (native tool_call, or the
            # schema-constrained correction). It stays out of the screen on
            # purpose and lives in the log, which is where the question "which
            # tools does this model actually pick" gets answered later.
            self._log("tool_result", name=name, cmd=cmd, code=code, result=result,
                      via=via)
        else:
            text, truncated = _preview(result)
            print(_color(f"[{name}] ← {text}", "tool"), flush=True)
            if truncated:
                say(_color(t("cli.command.truncated_log"), "dim"), flush=True)
            self._log("tool_result", name=name, result=result, via=via)
        self._output_block = True
        self._assistant_label_pending = True

    def ask(self, request):
        self._show_workspace_instruction_warning()
        if not self.ensure_ollama(warn=True):
            if self.provider.get("provider") == "ollama":
                say(t("cli.error.ollama_unavailable"))
                error = "ollama_unavailable"
            elif self.provider.get("autostart"):
                # Blaming the credential here sends the user to /setup to fix
                # something that is not broken. The endpoint is configured; the
                # server it points at did not come up.
                say(t("cli.error.local_server_unavailable",
                        name=self.provider.get("provider_name") or "the local server"))
                error = "local_server_unavailable"
            else:
                say(t("cli.error.api_unavailable"))
                error = "api_unavailable"
            self._log("error", error=error)
            return 1
        self._log("user", content=request)
        asked_for_mutation = _asks_for_mutation(request) and not computer.active
        if computer.active:
            # The model may have been changed since the last question.
            could_see = computer.vision
            computer.enable(self.provider.get("vision"))
            if computer.vision != could_see:
                self.history[0] = _build_history(
                    self.workspace, self.workspace_instructions)[0]
            if not computer.vision:
                for message in self.history:
                    message.pop("_image", None)
        commands_before = len(self.commands)
        self._turn_start = time.monotonic()
        try:
            with terminal_ui.busy_input():
                r = agent.run(
                    request,
                    self.model,
                    max_steps=self.max_steps,
                    verbose=False,
                    on_token=self._token,
                    on_progress=self._generation_progress,
                    on_tool_before=self._tool_before,
                    on_tool=self._tool_after,
                    on_working=self._show_working,
                    on_thinking=self._thinking,
                    history=self.history,
                    thinking=self.thinking,
                    num_ctx=self.num_ctx,
                    on_context_note=self._context_note,
                    # Somebody at the terminal decides for themselves. A run
                    # nobody is watching, which is what the measurement scripts
                    # are, has nobody to ask and compacts to survive.
                    on_context_pressure=(self._context_pressure
                                         if terminal_ui.interactive() else None),
                    manage_context=self.manage_context,
                    max_output_tokens=self.max_output_tokens,
                    provider=self.provider,
                    **({} if self.temperature is None
                       else {"temperature": self.temperature}),
                    require_change=asked_for_mutation,
                    is_changing_tool=_changing_tool_call,
                    changing_tool_succeeded=_changing_tool_succeeded,
                )
        except agent.ConstrainedOutputError as e:
            self._clear_working()
            cause = t(f"cli.error.constrained_output.{e.reason}")
            say(t("cli.error.constrained_output", cause=cause))
            self._log("error", error=f"constrained_output:{e.reason}")
            return 1
        except RuntimeError as e:
            self._clear_working()
            say(t("cli.error.generic", error=e))
            self._log("error", error=str(e))
            return 1
        except urllib.error.URLError as e:
            self._clear_working()
            if self.provider.get("provider") != "ollama":
                say(t("cli.error.api_no_response", error=e))
            elif self.ensure_ollama(warn=True):
                say("\n" + t("cli.error.ollama_started"))
            else:
                say("\n" + t("cli.error.ollama_no_response", error=e))
            self._log("error", error=str(e))
            return 1
        except KeyboardInterrupt:
            self._clear_working()
            say("\n" + t("cli.error.interrupted"))
            self._log("error", error="interrupted")
            return 130

        self._clear_working()
        final = (r or {}).get("final") or ""
        calls = (r or {}).get("calls") or []
        # Tool calls are observable work, but they are not a final answer. An
        # empty response after a tool failure or denial must not become exit 0
        # merely because a call was attempted.
        empty_answer = not final
        self.last_answer = final
        usage = (r or {}).get("usage") or {}
        for key in self.total_usage:
            self.total_usage[key] += int(usage.get(key) or 0)
        self.turns += 1
        if final and not final.endswith("\n"):
            print()
        if (r or {}).get("thinking_adjusted") and self.thinking not in (None, False):
            self.thinking = None
            persisted = self._persist_adjusted_thinking()
            key = ("thinking.rejected.persisted" if persisted
                   else "thinking.rejected.session_only")
            say(_color(t(key), "warn"))
        if empty_answer and (r or {}).get("step_limit"):
            # Running out of steps is not an empty answer and not a freeze: the
            # model was still working when the ceiling arrived, and the way
            # forward is a smaller request or a higher ceiling.
            say(t("cli.error.step_limit",
                    steps=(r or {}).get("step_limit")), "warn")
        elif empty_answer and (r or {}).get("cut_off"):
            say(_color(t("cli.error.empty_answer_cut_off"), "bad"))
        elif empty_answer:
            say(_color(t("cli.error.empty_answer"), "bad"))
        eval_count = int(usage.get("eval_count") or 0)
        eval_duration = int(usage.get("eval_duration") or 0) / 1_000_000_000
        measured_time = eval_duration or max(
            time.monotonic() - (self._turn_start or time.monotonic()), 0.001,
        )
        if eval_count:
            approx = "" if eval_duration else "≈ "
            print()
            say(_color(t("cli.generation.rate", approx=approx,
                         rate=units.tps(eval_count / measured_time),
                         count=eval_count), "dim"))
        new_commands = self.commands[commands_before:]
        denied_change = bool(new_commands and new_commands[-1].get("denied"))
        if (asked_for_mutation
                and not int((r or {}).get("successful_changes") or 0)
                and not denied_change):
            say(_color(t("cli.note.no_mutation"), "warn"))
        if (new_commands and not new_commands[-1].get("denied")
                and new_commands[-1].get("code") not in (None, 0)):
            say(_color(t("cli.note.command_failed",
                         code=new_commands[-1]["code"]), "warn"))
        self._log("assistant_final", content=final, usage=usage,
                  calls=len(calls), steps=(r or {}).get("steps"))
        self.feedback_reminder(bool(new_commands))
        print()
        return 1 if empty_answer else 0

    def repl(self):
        # No alternate buffer: the conversation belongs to the terminal's own
        # scrollback, so the wheel scrolls it from start to end. In the
        # alternate buffer there is no scrollback and terminals translate the
        # wheel into ↑/↓, which stole the prompt's message history.
        code = self._repl_screen()
        print()
        say(_color(t("cli.resume.hint"), "dim"))
        print(_resume_command(self.session_id))
        print()
        return code

    def _initialize_repl(self):
        _install_autocomplete()
        # The session opens on a screen of its own. Scrolling up from here has to
        # reach the first message of the conversation, not the shell that ran the
        # launcher.
        terminal_ui.clear()
        _print_welcome(self.model, self._engine_label(), self.workspace,
                       self.session_id)
        self._show_workspace_instruction_warning()
        # Under the panel, not above it: the panel says which engine this is,
        # and the line about starting it only makes sense after that.
        self.prewarm_engine()
        print()

        if self.resume_transcript:
            limit = 20
            items = self.resume_transcript[-limit:]
            omitted = len(self.resume_transcript) - len(items)
            say(_color(t("cli.history.resumed"), "dim"))
            if omitted:
                say(_color(t("cli.history.resumed_omitted", count=omitted), "dim"))
            for role, content in items:
                if role == "thinking":
                    text = content if len(content) <= 2000 else content[:2000] + "…"
                    print("\n" + _color(_terminal_safe_text(text), "dim"))
                elif role in ("user", "assistant"):
                    text = content if len(content) <= 2000 else content[:2000] + "…"
                    label = "❯" if role == "user" else "isaac:"
                    color = "prompt" if role == "user" else "assistant"
                    visible = (_format_markdown_terminal(text)
                               if role == "assistant" else _terminal_safe_text(text))
                    print("\n" + _color(label, color), visible)
                elif role == "tool_start":
                    name = content.get("name") or "unknown"
                    if name == "run_command":
                        cmd = content.get("cmd") or (content.get("args") or {}).get("cmd", "")
                        print("\n" + _color(f"$ {cmd}", "tool"))
                    else:
                        args = json.dumps(content.get("args") or {}, ensure_ascii=False)
                        print("\n" + _color(f"[{name}] → {args[:500]}", "tool"))
                elif role == "permission":
                    decisions = {
                        "once": t("cli.permission.decision.once"),
                        "workspace": t("cli.permission.decision.workspace"),
                        "global": t("cli.permission.decision.global"),
                        "denied": t("cli.permission.decision.denied"),
                        # values recorded before the rename
                        "uma_vez": t("cli.permission.decision.once"),
                        "recusado": t("cli.permission.decision.denied"),
                    }
                    decision = decisions.get(content.get("decision"),
                                             content.get("decision")
                                             or t("cli.history.unknown"))
                    say(_color(t("cli.permission.label", decision=decision), "dim"))
                elif role == "tool_result":
                    name = content.get("name") or "unknown"
                    result = content.get("result") or ""
                    text = result if len(result) <= 2000 else result[:2000] + "…"
                    if name == "run_command":
                        code = content.get("code")
                        status = (t("cli.command.ok") if code == 0
                                  else t("cli.command.exit_code", code=code))
                        say(_color(t("cli.history.command_status", status=status), "tool"))
                        print(text)
                    else:
                        print(_color(f"[{name}] ← {text}", "tool"))
            say("\n" + _color(t("cli.history.resumed_end"), "dim") + "\n")

    def _repl_screen(self):
        # From before the Ollama autostart until the final draw, stdin stays with
        # no echo and is flushed when the first prompt opens. That closes the race
        # with keys typed while the application is still loading.
        with terminal_ui.busy_input():
            self._initialize_repl()
        while True:
            try:
                text = _read_input().strip()
            except EOFError:
                print()
                self._log("meta", event="eof")
                return 0
            except KeyboardInterrupt:
                print()
                self._log("meta", event="ctrl_c_exit")
                return 130
            if not text:
                continue
            try:
                if self.internal_command(text):
                    continue
            except EOFError:
                self._log("meta", event="exit")
                return 0
            self.ask(text)


_COMMAND_SUBCOMMANDS = {"setup", "install", "uninstall", "kaggle", "modal", "vm",
                        "agent"}
# A task on a whole computer is many small steps: look, act, look again.
AGENT_MAX_STEPS = 150


def _color_command(command):
    """Colour a literal invocation like "isaacli uninstall --purge" the same
    way argparse colours "positional arguments:"/"options:" entries: the
    subcommand word like a positional argument, each flag like an option."""
    words = []
    for word in command.split(" "):
        if word in _COMMAND_SUBCOMMANDS:
            words.append(_color(word, "help_positional"))
        elif word.startswith("--"):
            words.append(_color(word, "help_flag"))
        else:
            words.append(word)
    return " ".join(words)


def _commands_epilog():
    """Build the --help epilog so the hidden setup/install/uninstall commands
    get the same coloured, aligned-column look argparse gives "options:",
    instead of reading as flat, unstyled text next to it."""
    header = _color(t("cli.args.commands_header"), "help_header")
    rows = [row.split("|", 1) for row in t("cli.args.commands").split("\n")]
    width = max(len(command) for command, _ in rows) + 3
    # This is the first thing anybody sees of the program, and every row of it
    # ran past 80 columns, the longest at 132. A terminal that narrow wraps them
    # itself, at whatever character lands there, which breaks the column the
    # alignment exists to make. Wrapping deliberately keeps the column.
    available = max(shutil.get_terminal_size((80, 24)).columns, 40)
    body = max(available - width - 2, 24)
    lines = []
    for command, description in rows:
        wrapped = textwrap.wrap(description.strip(), body) or [""]
        pad = " " * (width - len(command))
        lines.append(f"  {_color_command(command)}{pad}{wrapped[0]}")
        lines.extend(f"  {' ' * width}{piece}" for piece in wrapped[1:])
    return "\n".join([t("cli.args.epilog"), "", header, *lines])


class _IsaacArgumentParser(argparse.ArgumentParser):
    """A mistyped command (e.g. "--uninstall" instead of "uninstall") should
    not just say "unrecognized arguments" and leave the user guessing; show
    the same command list --help shows, so the typo is obvious next to it."""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(file=sys.stderr)
        print(_commands_epilog(), file=sys.stderr)
        print(file=sys.stderr)
        self.exit(2, f"{self.prog}: error: {message}\n")


def _offer_remote_cleanup(input_fn=input, which_fn=shutil.which, run_fn=None,
                          config_file=None):
    """Show what this program left on Kaggle and offer to delete it there too.

    Removing the launcher and the local credential leaves the kernels and
    private datasets isaacli created sitting in the account, and a kernel left
    behind can still be spending quota. Deleting is destructive and it is a
    third party account, so the list goes on screen and the answer is typed.
    """
    import cli_kaggle

    executable = which_fn("kaggle")
    if not executable:
        return {}
    run_fn = subprocess.run if run_fn is None else run_fn
    try:
        leftovers = cli_kaggle.remote_leftovers(executable, config_file, run_fn)
    except (OSError, RuntimeError) as error:
        say(t("cli.uninstall.kaggle.remote_failed", error=error))
        return {}
    if not leftovers:
        return {}
    say(t("cli.uninstall.kaggle.remote_found"))
    for username, items in leftovers.items():
        for ref in items["kernels"] + items["datasets"]:
            print(f"  {username}: {ref}")
    say(t("cli.uninstall.kaggle.remote_explain"))
    try:
        answer = input_fn(wrap_text(t("cli.uninstall.kaggle.remote_confirm")))
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().lower() != t("cli.uninstall.confirm_yes"):
        say(t("cli.uninstall.kaggle.remote_kept"))
        return {}
    removed, failed = cli_kaggle.delete_remote_leftovers(
        executable, leftovers, config_file, run_fn)
    for ref in removed:
        say(t("cli.uninstall.kaggle.remote_removed", ref=ref))
    for ref, error in failed:
        say(t("cli.uninstall.kaggle.remote_failed_one", ref=ref, error=error))
    return leftovers


def _print_commands_help(usage_message):
    print(usage_message)
    print()
    print(_commands_epilog())


def _ensure_command_menu(install_fn=pydeps.install, restart_fn=pydeps.restart):
    """Put back the library behind the `/` menu when this Python lacks it."""
    if PromptSession is not None or not terminal_ui.interactive():
        return
    if os.environ.get(pydeps.RESTARTED):
        say(t("cli.pydeps.failed", error="prompt_toolkit"))
        return
    say(t("cli.pydeps.installing"))
    error = install_fn()
    if error is not None:
        say(t("cli.pydeps.failed", error=error))
        return
    restart_fn()


def main(argv=None):
    _install_signals()
    arguments = list(sys.argv[1:] if argv is None else argv)
    # --debug applies to the whole program, not to one parser. The commands
    # below match their flags exactly, so leaving it in the list made
    # `isaacli kaggle --debug` print the usage message instead of running with
    # reporting on, and there was no way to ask for it other than the
    # environment variable. Pulling it out first makes it work everywhere.
    debug_requested = "--debug" in arguments
    if debug_requested:
        arguments = [argument for argument in arguments if argument != "--debug"]
    debug.enable(debug_requested or debug.enabled_from_environment())

    # The language has to be known before the first line reaches the screen.
    # Usage, --help and the argparse error epilog all run before the old load
    # site, which is how a Portuguese session got its usage message in English.
    try:
        config_data = config.load()
    except ValueError as e:
        say(t("cli.config.warning", error=e))
        config_data = config.empty_config()
    set_language(config_data.get("language"))

    if arguments and arguments[0] == "vm":
        import cli_vm
        return cli_vm.run(arguments[1:])
    agent_requested = bool(arguments and arguments[0] == "agent")
    if agent_requested:
        reason = computer.refusal()
        if reason:
            say(t(reason))
            return 1
        # Before a saved conversation is loaded, since its instructions depend
        # on which tools exist.
        computer.enable(False)
        arguments = arguments[1:]
    setup_requested = bool(arguments and arguments[0] == "setup")
    install_requested = bool(arguments and arguments[0] == "install")
    uninstall_requested = bool(arguments and arguments[0] == "uninstall")
    kaggle_requested = bool(arguments and arguments[0] == "kaggle")
    kaggle_cpu_validation = (
        kaggle_requested and arguments[1:] == ["--flow-validation-cpu"]
    )
    kaggle_prepare_assets = (
        kaggle_requested and arguments[1:] == ["--prepare-assets"]
    )
    kaggle_stop = (
        kaggle_requested and arguments[1:] == ["--stop"]
    )
    modal_requested = bool(arguments and arguments[0] == "modal")
    modal_stop = modal_requested and arguments[1:] == ["--stop"]
    purge_requested = uninstall_requested and arguments[1:] == ["--purge"]
    ollama_purge_requested = (
        uninstall_requested and arguments[1:] == ["--purge", "--ollama"]
    )
    kaggle_purge_requested = (
        uninstall_requested and arguments[1:] == ["--purge", "--kaggle"]
    )
    modal_purge_requested = (
        uninstall_requested and arguments[1:] == ["--purge", "--modal"]
    )
    # Each third-party dependency gets its own explicit flag rather than being
    # swept up by --purge. Removing somebody's llama.cpp because they asked to
    # forget their sessions would be the kind of surprise this ladder exists to
    # prevent.
    llamacpp_purge_requested = (
        uninstall_requested and arguments[1:] == ["--purge", "--llamacpp"]
    )
    if setup_requested:
        if len(arguments) > 1:
            _print_commands_help(t("cli.setup.usage"))
            return 2
        arguments = []
    elif install_requested:
        if len(arguments) > 1:
            _print_commands_help(t("cli.install.usage"))
            return 2
        arguments = []
    elif kaggle_requested:
        if len(arguments) > 1 and not (
                kaggle_cpu_validation or kaggle_prepare_assets or kaggle_stop):
            _print_commands_help(t("cli.kaggle.usage"))
            return 2
        arguments = []
    elif modal_requested:
        if len(arguments) > 1 and not modal_stop:
            _print_commands_help(t("cli.modal.usage"))
            return 2
        arguments = []
    elif uninstall_requested:
        if len(arguments) > 1 and not (
            purge_requested or ollama_purge_requested or kaggle_purge_requested
            or llamacpp_purge_requested or modal_purge_requested
        ):
            _print_commands_help(t("cli.uninstall.usage"))
            return 2
        arguments = []

    ap = _IsaacArgumentParser(
        prog="isaacli",
        epilog=_commands_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"Isaac CLI v{APP_VERSION}")
    ap.add_argument("request", nargs="*", help=t("cli.args.request"))
    ap.add_argument("--model", dest="model", default=None)
    ap.add_argument("--resume", metavar="ID", help=t("cli.args.resume"))
    ap.add_argument("--workspace", "--dir", default=os.getcwd())
    # The step-limit message tells the user to raise the ceiling with this
    # exact flag, so hiding it from --help made the program contradict itself.
    ap.add_argument("--max-steps", type=int,
                    default=AGENT_MAX_STEPS if agent_requested else 12,
                    help=t("cli.args.max_steps"))
    # Registered so --help documents it; the value is already applied above,
    # because the flag was removed from the list before any parsing.
    ap.add_argument("--debug", action="store_true", help=t("cli.args.debug"))
    args = ap.parse_args(arguments)

    resumed = None
    if args.resume:
        if args.request:
            say(t("cli.resume.no_request"))
            return 2
        try:
            resumed = _load_session(args.resume)
        except ValueError as e:
            say(t("cli.error.generic", error=e))
            return 2

    if install_requested:
        return _install_launcher()
    if kaggle_requested:
        import setup_ollama
        if kaggle_stop:
            import cli_kaggle
            return cli_kaggle.run_stop_kernels()
        if kaggle_prepare_assets:
            return setup_ollama.run_prepare_assets()
        return setup_ollama.run_kaggle(validation_cpu=kaggle_cpu_validation)
    if modal_requested:
        if modal_stop:
            import cli_modal
            return cli_modal.run_stop()
        import setup_ollama
        return setup_ollama.run_modal()
    if uninstall_requested:
        if (purge_requested or ollama_purge_requested or kaggle_purge_requested
                or llamacpp_purge_requested or modal_purge_requested):
            warning_key = (
                "cli.uninstall.ollama.warning" if ollama_purge_requested else
                "cli.uninstall.kaggle.warning" if kaggle_purge_requested else
                "cli.uninstall.llamacpp.warning" if llamacpp_purge_requested else
                "cli.uninstall.modal.warning" if modal_purge_requested else
                "cli.uninstall.purge_warning"
            )
            say(t(warning_key))
            import cli_vm
            if cli_vm.exists():
                say(t("cli.vm.purge_note"))
            try:
                confirmation = input(wrap_text(t("cli.uninstall.confirm")))
            except (EOFError, KeyboardInterrupt):
                say("\n" + t("cli.uninstall.cancelled"))
                return 130
            if confirmation.strip().lower() != t("cli.uninstall.confirm_yes"):
                say(t("cli.uninstall.cancelled"))
                return 130
        if ollama_purge_requested:
            # Validate ownership and live-session state before touching Ollama.
            # This also leaves the launcher and local data available when the
            # system installation is unknown or custom model storage is known.
            uninstall_code = _uninstall_launcher(purge=True, check_only=True)
            if uninstall_code != 0:
                return uninstall_code
            ollama_code = _uninstall_official_ollama()
            if ollama_code != 0:
                return ollama_code
        if kaggle_purge_requested:
            uninstall_code = _uninstall_launcher(purge=True, check_only=True)
            if uninstall_code != 0:
                return uninstall_code
            # Reaching the account has to happen before the credential is
            # deleted, and refusing it must not stop the local cleanup: what
            # happens to somebody's Kaggle account is their decision, and a
            # forgotten kernel there can still be spending quota.
            _offer_remote_cleanup()
            kaggle_code = _uninstall_managed_kaggle(remove_credentials=True)
            if kaggle_code != 0:
                return kaggle_code
        if llamacpp_purge_requested:
            uninstall_code = _uninstall_launcher(purge=True, check_only=True)
            if uninstall_code != 0:
                return uninstall_code
            llamacpp_code = _uninstall_managed_llamacpp()
            if llamacpp_code != 0:
                return llamacpp_code
        if modal_purge_requested:
            uninstall_code = _uninstall_launcher(purge=True, check_only=True)
            if uninstall_code != 0:
                return uninstall_code
            import cli_modal
            modal_code = cli_modal.uninstall()
            if modal_code != 0:
                return modal_code
        return _uninstall_launcher(
            purge=purge_requested or ollama_purge_requested or kaggle_purge_requested
            or llamacpp_purge_requested or modal_purge_requested,
        )
    if not args.request:
        _ensure_command_menu()
    _profile_name, default_profile = config.profile(config_data)
    needs_setup = (
        setup_requested
        or (
            args.model is None
            and not os.environ.get("ISAACLI_MODEL")
            and default_profile is None
            and resumed is None
            and sys.stdin.isatty()
        )
    )
    if needs_setup:
        import setup_ollama
        code = setup_ollama.run_setup()
        if code == 0:
            config_data = config.load()
            set_language(config_data.get("language"))
            _profile_name, default_profile = config.profile(config_data)
        elif code == 130:
            return 130
        elif setup_requested:
            # Never hide a failure/cancellation by opening another model.
            return code
        elif default_profile is None:
            # Without a profile there is no safe engine to open; the message
            # below asks for another try instead of picking a model for the user.
            config_data = config.empty_config()
            default_profile = None
    # A saved Kaggle profile points at a tunnel that only exists while its
    # kernel does. Reaching it before the first question is what turns "the
    # model answered HTTP 530" into a sentence about the kernel being over.
    kaggle_profile = None
    if (default_profile is not None and args.model is None
            and not os.environ.get("ISAACLI_MODEL")):
        state = _kaggle_ensure_session(_profile_name)
        if state in ("relaunched", "declined", "failed"):
            config_data = config.load()
            _profile_name, default_profile = config.profile(config_data)
        if state in ("live", "relaunched"):
            kaggle_profile = _profile_name
    model = (
        args.model
        or os.environ.get("ISAACLI_MODEL")
        or (resumed or {}).get("model")
        or (default_profile or {}).get("model")
    )
    if not model:
        say(t("cli.model.none_configured"))
        return 2
    if (args.model is None and not os.environ.get("ISAACLI_MODEL")
            and resumed is None and default_profile
            and default_profile.get("model") == model):
        model_profile = default_profile
    else:
        _profile_name, model_profile = config.profile_for_model(config_data, model)
    thinking = (model_profile or {}).get("thinking")
    if agent_requested:
        computer.enable((model_profile or {}).get("vision"))

    workspace = resumed["workspace"] if resumed else args.workspace
    cli = IsaacCLI(
        model, workspace, args.max_steps, thinking=thinking,
        num_ctx=(model_profile or {}).get("num_ctx"),
        temperature=(model_profile or {}).get("temperature"),
        max_output_tokens=(model_profile or {}).get("max_output_tokens"),
        workspace_instructions_snapshot=(resumed or {}).get("workspace_instructions"),
    )
    cli.provider = cli._provider_from_profile(model_profile)
    cli.profile_name = _profile_name
    cli.kaggle_profile = kaggle_profile
    if resumed:
        cli.history = resumed["history"]
        cli.resume_transcript = resumed["transcript"]
        cli._log("meta", event="resume", source=resumed["id"],
                 source_log=str(resumed["path"]))
    try:
        if args.request:
            return cli.ask(" ".join(args.request))
        return cli.repl()
    finally:
        _close_without_interruption(cli)
        # Ollama is left running because starting it again is free; a Kaggle
        # kernel is not. It spends quota by wall clock until it is deleted, so
        # the program that started it ends it, here, on every way out that runs
        # a `finally`, including SIGHUP and SIGTERM.
        #
        # Closing the REPL says "I am done". Finishing a single request says
        # nothing of the sort, and until now both left through this same line.
        # So one question deleted a kernel that had taken thirty minutes to come
        # up, and asking a second question paid those thirty minutes again,
        # which made this path unusable for a script and for the ordinary way of
        # asking one thing at a time. A single request now steps out of the
        # record instead, leaving it adoptable by the next invocation; the
        # kernel's own ceiling and its silence switch are what stop it, and
        # neither of them needs a window to be open.
        #
        # And not interruptible either way: a Ctrl+C landing here would leave
        # the record in a state nobody owns, which is exactly what this is for.
        leave = (_kaggle_release_session if args.request
                 else _kaggle_stop_session)
        _without_interruption(lambda: leave(cli.kaggle_profile))


def entrypoint(argv=None):
    """Run the CLI without ever exposing a Ctrl+C traceback to the user."""
    try:
        return main(argv)
    except KeyboardInterrupt:
        say("\n" + t("cli.error.interrupted"))
        return 130
    except EOFError:
        # A screen asked a question and stdin had already closed: a script, a
        # pipe, `< /dev/null`. That is a missing answer, not a crash, and a
        # traceback here buried the question that went unanswered.
        say("\n" + t("cli.error.no_input"))
        return 1


if __name__ == "__main__":
    sys.exit(entrypoint())
