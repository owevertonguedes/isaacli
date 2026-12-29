"""How the agent's work looks in the conversation: one line per action.

The screen carries what was done and how it ended. What an action produced is
folded, never dropped: Ctrl+O and /show give it back, and the session file has
it either way. What the model reads is decided elsewhere and does not change.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys

import browser
import debug
from cli_i18n import t
from cli_presentation import (
    _color, _format_markdown_terminal, _terminal_columns, _terminal_safe_text,
    say, wrap_text,
)

# The confined command, and the one that is a real shell inside the machine.
COMMAND_TOOLS = {"run_command", "shell"}
EDIT_TOOLS = {"write_file", "append_file", "replace_between", "replace_text"}
# What only looks around: one dim line each, stacked with no gap between them.
QUIET_TOOLS = {"read_file", "list_dir", "fetch_url", "browser_open",
               "browser_read", "use_skill", "thinking"}
LINES_OK, LINES_FAILED, LINES_EDIT, LINES_OTHER = 3, 8, 12, 1
# Redirected output has no Ctrl+O, so it keeps more before folding.
LINES_REDIRECTED = 28


def _exit_code(result):
    m = re.search(r"\(exit code: (-?\d+)\)(?:\nNOTE: .*)*$", result.strip())
    return int(m.group(1)) if m else None


def _arguments(args):
    """A call's arguments as a dict; what is not an object is the tool's to refuse."""
    try:
        data = json.loads(args) if isinstance(args, str) else args
    except json.JSONDecodeError:
        data = None
    return data if isinstance(data, dict) else {}


def _visible_controls(text):
    """Show control characters instead of obeying or hiding them.

    The command is what the user approves, so the screen may not differ from it.
    """
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]",
                  lambda m: repr(m.group())[1:-1], str(text))


def action_title(name, data):
    """The action in full, as the user would name it."""
    target = _visible_controls(data.get("path") or data.get("url") or ".")
    if name in COMMAND_TOOLS:
        return "$ " + _visible_controls(data.get("cmd") or "")
    if name == "thinking":
        return t("cli.action.thought")
    if name == "read_file":
        return t("cli.action.read", target=target)
    if name == "list_dir":
        return t("cli.action.list", target=target)
    if name in ("fetch_url", "browser_open"):
        return t("cli.action.fetch", target=target)
    if name in ("browser_click", "browser_type"):
        element = browser.subject(data) or f"[{data.get('element')}]"
        return t("cli.action.click" if name == "browser_click" else "cli.action.type",
                 target=_visible_controls(element))
    if name == "use_skill":
        return t("cli.action.skill", target=_visible_controls(
            "/".join(filter(None, (str(data.get("name") or ""), str(data.get("file") or ""))))))
    if name == "write_file":
        return t("cli.action.write", target=target)
    if name in EDIT_TOOLS:
        return t("cli.action.edit", target=target)
    args = json.dumps(data, ensure_ascii=False) if data else ""
    return _visible_controls(f"{name} {args}".strip())


def edit_rows(result):
    """The change as numbered, coloured lines, or None when none was reported."""
    _, found, evidence = result.partition("\nCHANGE EVIDENCE")
    if not found:
        return None
    # The rest of the heading and the byte counts, which are for the model.
    lines = evidence.split("\n")[2:]
    if len(lines) > 1 and lines[0].startswith("--- a/") and lines[1].startswith("+++ b/"):
        lines = lines[2:]
    rows, old, new = [], None, None
    for line in lines:
        hunk = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if hunk:
            if old is not None:
                rows.append(("   ⋮", "dim"))
            old, new = int(hunk.group(1)), int(hunk.group(2))
        elif old is None or line[:1] not in ("-", "+", " "):
            rows.append((line, "dim"))
        elif line[0] == "-":
            rows.append((f"{old:>4} - {line[1:]}", "removed"))
            old += 1
        else:
            added = line[0] == "+"
            rows.append((f"{new:>4} {line[0]} {line[1:]}", "added" if added else "dim"))
            new += 1
            old += not added
    return rows


def action_rows(name, data, result):
    """(what it produced, what the harness has to say about it), as styled lines."""
    result = str(result)
    notes = []
    if name in COMMAND_TOOLS:
        result = result.removeprefix(f"$ {data.get('cmd')}").strip("\n")
        if _exit_code(result) is not None:
            result, _, after = result.rpartition("(exit code: ")
            notes = [(line, "warn") for line in after.split("\n")[1:]]
        # Only one stream spoke, so there is nothing to tell apart.
        result = result.removeprefix("--- stderr ---\n")
    result = _terminal_safe_text(result).expandtabs(4).strip("\n")
    rows = edit_rows(result) if name in EDIT_TOOLS else None
    if rows is None:
        rows = [(line, "dim") for line in result.split("\n")] if result.strip() else []
    return rows, notes


def _title_room():
    """Columns an action's title may take, leaving some for how it ended."""
    return max(_terminal_columns() - 24, 16)


def _bullet(name):
    return "✻" if name == "thinking" else "●"


def _paint(text, style):
    return _color(text, style) if style else text


class ActionsMixin:
    def _reset_actions(self):
        self.actions = []
        self._turn_actions = 0
        self._open_action = None
        self._action_note = None
        self._last_action = None

    # --- one action on the screen -------------------------------------------------

    def _action_line(self, title, style, bullet="●", suffix="", quiet=False):
        """One action on exactly one row, so that it can be redrawn in place."""
        first, *rest = title.split("\n")
        if sys.stdout.isatty():
            room = _title_room()
            if rest or len(first) > room:
                first = first[:room - 1].rstrip() + "…"
        else:
            first = title
        return (_paint(bullet, style) + " " + (_color(first, "dim") if quiet else first)
                + suffix)

    def _begin_action(self, name, data):
        """Print what is about to happen and leave the row open for how it ends."""
        self._end_action_line()
        quiet = name in QUIET_TOOLS
        # A thought stays with what it led to, and looking around is one block.
        joined = self._last_action == "thinking" or (
            quiet and self._last_action in QUIET_TOOLS)
        if self._output_block:
            if not joined:
                print()
        elif joined and sys.stdout.isatty():
            # The live status line left a blank row above the cursor.
            print("\033[1A", end="")
        title = action_title(name, data)
        print(self._action_line(title, "dim", _bullet(name), quiet=quiet),
              end="", flush=True)
        self._open_action = self._action_title = title
        self._output_block = True
        self._last_action = name

    def _end_action_line(self):
        """Leave the open row as it is, because something else needs the screen."""
        if self._open_action is not None:
            print(flush=True)
            self._open_action = None

    def _finish_action(self, name, data, result, suffix=""):
        """Close the row with how the action ended, and show the start of the rest."""
        quiet = name in QUIET_TOOLS
        code = _exit_code(result) if name in COMMAND_TOOLS else None
        denied = name in COMMAND_TOOLS and "DENIED BY USER:" in result
        failed = (code != 0 if name in COMMAND_TOOLS else
                  name != "thinking" and result.startswith(("ERROR", "DENIED")))
        action = {"id": len(self.actions) + 1, "name": name, "data": data,
                  "result": result}
        self.actions.append(action)
        rows, notes = action_rows(name, data, result)

        if not failed and name in ("read_file", "fetch_url") and not result.startswith(
                "... SHOWING BYTES"):
            suffix = " · " + (t("cli.action.line") if len(rows) == 1
                              else t("cli.action.lines", count=len(rows)))
        added = sum(style == "added" for _text, style in rows)
        removed = sum(style == "removed" for _text, style in rows)
        if (added or removed) and "\n... DIFF TRUNCATED" not in result:
            suffix = " " + _color(f"+{added}", "added") + " " + _color(f"-{removed}", "removed")
        elif suffix:
            suffix = _color(suffix, "dim")

        # As it was when it began: a click may have left the page it was on.
        title = getattr(self, "_action_title", None) or action_title(name, data)
        self._action_title = None
        style = ("warn" if denied else "bad" if failed else "dim" if quiet else "added")
        if self._open_action is None or sys.stdout.isatty():
            print(("\r\033[2K" if self._open_action is not None else "")
                  + self._action_line(title, style, _bullet(name), suffix, quiet), flush=True)
        else:
            print(suffix, flush=True)
        self._open_action = None

        lead = []
        if self._action_note:
            lead.append((self._action_note, "dim"))
            self._action_note = None
        if denied:
            lead.append((t("cli.command.denied"), "warn"))
            rows = []
        elif failed and name in COMMAND_TOOLS:
            lead.append((t("cli.command.failed", code=code) if code is not None
                         else t("cli.command.no_code"), "bad"))
        elif name in COMMAND_TOOLS and not rows:
            lead.append((t("cli.action.no_output"), "dim"))
        elif quiet and not failed:
            rows = []
        limit = (LINES_FAILED if failed else LINES_OK if name in COMMAND_TOOLS
                 else LINES_EDIT if name in EDIT_TOOLS else LINES_OTHER)
        self._print_rows(action, lead, rows, notes, limit, failed)
        self._output_block = True
        self._last_action = None if failed else name
        self._assistant_label_pending = True
        return code, denied

    def _print_rows(self, action, lead, rows, notes, limit, failed):
        on_screen = sys.stdout.isatty()
        width = max(_terminal_columns() - 5, 16) if on_screen else None
        limit = limit if on_screen else LINES_REDIRECTED
        if width and len(rows) == 1:
            # One sentence is read, not scanned: broken by word instead of cut.
            text, style = rows[0]
            rows = [(line, style) for line in wrap_text(text, width).split("\n")]
        hidden = len(rows) - limit if len(rows) > limit + 1 else 0
        if hidden:
            # A failure explains itself at the end, everything else at the start.
            rows = rows[-limit:] if failed else rows[:limit]
        if width:
            rows = [(text if len(text) <= width else text[:width - 1] + "…", style)
                    for text, style in rows]
        hint = []
        if hidden:
            hint = [(t("cli.action.hidden", count=hidden,
                       how=self._how_to_unfold(action["id"])), "dim")]
        body = lead + (hint + rows if failed else rows + hint)
        # A notice of the harness is about containment or cause: never folded.
        body += [(line, style) for text, style in notes
                 for line in wrap_text(text, width).split("\n")]
        for index, (text, style) in enumerate(body):
            print(_color("  └ " if index == 0 else "    ", "dim") + _paint(text, style),
                  flush=True)

    def _how_to_unfold(self, number):
        if not getattr(self, "_at_prompt", False):
            return t("cli.action.in_log")
        return "ctrl+o" if self._can_unfold_by_key else f"/show {number}"

    # --- what the agent says ------------------------------------------------------

    def _print_answer(self, text, label=True):
        """The answer hangs under its own bullet, so its edges are easy to find."""
        if self._output_block and label and self._last_action != "thinking":
            print()
        text = text.rstrip("\n")
        if not sys.stdout.isatty():
            print(("● " if label else "") + _format_markdown_terminal(text),
                  flush=True)
        else:
            body = _format_markdown_terminal(text, width=_terminal_columns() - 2)
            print((_color("●", "bold") + " " if label else "")
                  + re.sub(r"\n(?=[^\n])", "\n  ", body), flush=True)
        self._output_block = True
        self._last_action = None

    def _print_thought(self, text, seconds=None):
        self._begin_action("thinking", {})
        suffix = f" · {seconds:.0f}s" if seconds and seconds >= 1 else ""
        self._finish_action("thinking", {}, text, suffix=suffix)

    # --- getting the rest back ----------------------------------------------------

    def _full_action(self, action):
        name, data = action["name"], action["data"]
        rows, notes = action_rows(name, data, action["result"])
        lines = [_color(f"#{action['id']} ", "dim")
                 + _color(action_title(name, data), "bold")]
        code = _exit_code(action["result"]) if name in COMMAND_TOOLS else None
        if code:
            rows.append((t("cli.command.failed", code=code), "bad"))
        # Only prose is wrapped: a broken command or path cannot be copied. Painted
        # after that, row by row, because `less` drops the style at each new one.
        lines += [_paint(row, style) for text, style in rows + notes
                  for row in (wrap_text(text).split("\n") if name == "thinking"
                              else [text])]
        return "\n".join(lines)

    def unfold_last_turn(self):
        """Everything the last request did, in full, on a screen that closes with q."""
        actions = self.actions[self._turn_actions:] or self.actions
        if not actions:
            say(t("cli.show.none"))
            return
        text = "\n\n".join(self._full_action(action) for action in actions) + "\n"
        pager = shutil.which("less") if sys.stdout.isatty() else None
        if pager:
            # LESSSECURE: a viewer, with no shell and no editor behind its keys.
            environment = {**os.environ, "LESS": "", "LESSSECURE": "1",
                           "LESSCHARSET": "utf-8"}
            try:
                done = subprocess.run([pager, "-R", "-Ps" + t("cli.show.pager")],
                                      input=text.encode("utf-8", "replace"),
                                      env=environment)
                if done.returncode in (0, 2):
                    return
                debug.note(f"less ended with {done.returncode}; printing instead")
            except (OSError, KeyboardInterrupt) as error:
                debug.note(f"less did not run ({error!r}); printing instead")
        print(text)

    def show_command(self, which):
        if not self.actions:
            say(t("cli.show.none"))
            return
        number = len(self.actions)
        if which != "last":
            try:
                number = int(which)
            except ValueError:
                say(t("cli.show.usage"))
                return
        if not 1 <= number <= len(self.actions):
            say(t("cli.show.missing", number=number))
            return
        print(self._full_action(self.actions[number - 1]))

    # --- the approval question, erased once it is answered -------------------------

    def _open_question(self, lines):
        """Print the question under the action and return how many rows it took."""
        if self._open_action is not None:
            print()
        print("\n".join(lines), flush=True)
        columns = _terminal_columns()
        plain = [re.sub(r"\033\[[0-9;]*m", "", row)
                 for line in lines for row in line.split("\n")]
        return sum(max(1, math.ceil(len(row) / columns)) for row in plain)

    def _erase_question(self, rows):
        """Give the screen back: the decision shows in what comes after it."""
        if not sys.stdout.isatty():
            self._open_action = None
            return
        # One more for the row the menu leaves behind, one for the action's own.
        up = rows + 1 + (self._open_action is not None)
        print(f"\033[{up}A\r\033[J", end="", flush=True)
