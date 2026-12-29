"""Minimal agent loop against the local Ollama.

Usage:
    python3 agent.py "write a file hello.txt containing 'hi'" [--model qwen2.5-coder:3b]

What it does, in a cycle:
  1. sends history + tool schema to the model
  2. if the model asked for a tool, actually runs it on disk (inside the sandbox)
  3. returns the result to the model and repeats, until it answers in text or
     hits the step limit
"""
import argparse
import json
import math
import os
import re
import time
import urllib.request
import urllib.error
import urllib.parse

import computer
import config
import context_budget
import debug
import tools

# APIs behind Cloudflare (e.g. Groq) block urllib's default User-Agent
# ("Python-urllib/x.y") with HTTP 403 (error code 1010), treating it as a bot.
USER_AGENT = "isaacli/0.1"


# Honours OLLAMA_HOST, the same variable the ollama CLI reads, so pointing the
# harness at another host does not require editing code. Accepts it with or
# without a scheme, because the CLI accepts both.
def _ollama_url():
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/") + "/api/chat"


URL = _ollama_url()

# --- The "snap-on piece": knowledge injected at boot, without touching weights.
TOOLS_KNOWLEDGE = """You are an assistant that operates on files through tools.

RULES:
- To read, write or list files you MUST call the matching tool.
- NEVER invent the contents of a file: read it with read_file before stating what is inside.
- write_file ERASES all previous content. To only add something at the end, use append_file.
- Before using write_file on a file that already exists, read it first with read_file.
- Call ONE tool at a time and wait for the result before the next one.
- When the task is done, reply in short text saying what you did.
- All paths are relative to the working directory. Do not use absolute paths.
"""


def _normalize_msg(msg):
    """Convert Ollama's native response into the shape the loop already uses."""
    for tc in msg.get("tool_calls") or []:
        f = tc.get("function") or {}
        if not tc.get("id"):
            tc["id"] = f"call_{f.get('name', 'tool')}"
        if not isinstance(f.get("arguments"), str):
            f["arguments"] = json.dumps(f.get("arguments") or {})
    return msg


def _usage(data):
    return {
        "prompt_eval_count": int(data.get("prompt_eval_count") or 0),
        "eval_count": int(data.get("eval_count") or 0),
        "total_duration": int(data.get("total_duration") or 0),
        "eval_duration": int(data.get("eval_duration") or 0),
    }


def _usage_openai(data):
    """Token counts of an OpenAI-compatible reply, timed when the server says.

    llama.cpp adds `timings` beside `usage`. Without its generation time the
    rate on screen was divided by the whole turn, prompt reading included, and
    a model writing at 48 tok/s was shown at 28.
    """
    usage = data.get("usage") or {}
    timings = data.get("timings")
    milliseconds = timings.get("predicted_ms") if isinstance(timings, dict) else 0
    return {
        "prompt_eval_count": int(usage.get("prompt_tokens") or 0),
        "eval_count": int(usage.get("completion_tokens") or 0),
        "total_duration": 0,
        "eval_duration": int(float(milliseconds or 0) * 1_000_000),
    }


def _add_usage(total, item):
    for key in ("prompt_eval_count", "eval_count", "total_duration", "eval_duration"):
        total[key] = total.get(key, 0) + int((item or {}).get(key) or 0)


# No tokenizer ships with this program and none is needed for the part of the
# conversation that has already been sent: the server answers exactly how many
# tokens that was, in prompt_eval_count, after every call. This ratio is only
# ever applied to what has been added since that answer, and every number it
# produces is reported as the estimated part. It is worth being explicit about
# the direction of its error: on source code the real ratio is smaller than 3.5,
# so this undershoots, and a warning built on it alone would arrive after the
# request had already been refused.
CHARS_PER_TOKEN = context_budget.CHARS_PER_TOKEN
# How much of the window the request may occupy. The rest is the answer, and a
# request that fills the window leaves the model no room to reply.
CONTEXT_INPUT_SHARE = 0.75
# How much of the window a compaction leaves occupied. Every compaction changes
# the conversation near its start, so a local server reads all of it again:
# stopping at half the window did that about 18 times in four hours, a third of
# the time. Replaying those conversations with this share and the shorter
# summary below read a third fewer tokens again, for 9% more results summarised.
# Lower than this saves little more and forgets more, most of all in a small
# window.
COMPACTED_SHARE = 0.4
# How much of a call's arguments its summary repeats. The call itself stays in
# the conversation, whole, right above it.
SUMMARY_ARGUMENTS = 80
COMPACTED_PREFIX = "... ISAACLI COMPACTED THIS RESULT"
# Asked before a result the current request still needs leaves the window. Without
# it a task that reads more than the window holds never ends: a model given 14
# transcripts read them for 30 minutes, over and over, and condensed two.
NOTES_REQUEST = (
    "[isaacli, not the user] This conversation is full and the oldest tool results "
    "above are about to leave it. Write down what the current request needs from "
    "them: facts, names, numbers, and which file or page each came from. Then list "
    "what is already done and what is left. Leave out what an earlier note already "
    "says. At most 400 words, as plain text, without calling a tool.")
NOTES_PREFIX = "\nYOUR NOTES from everything read until here (do not read it again for this):\n"
# The answer above, and the little thinking that comes before it.
NOTES_SHARE = 0.1


# What one screen costs the window: measured 2026-12-25 on Muse Glimmer 1.5 with
# a 1280x800 picture, 1.1 thousand tokens.
IMAGE_TOKENS = 1100
# An older screen shows a desktop that no longer exists.
IMAGES_KEPT = 3


def _images(msg):
    """The pictures of one message: a tool takes one, a person may send several."""
    held = msg.get("_image") or []
    return [held] if isinstance(held, str) else held


def _forget_older_images(messages):
    """Only the last few pictures are ever sent, so only those are kept."""
    room = IMAGES_KEPT
    for msg in reversed(messages):
        held = _images(msg)
        if len(held) > room:
            msg["_image"] = held[len(held) - room:]
        room -= len(_images(msg))


def estimate_tokens(messages):
    """A cheap upper hand on how much of the window these messages occupy."""
    chars = 0
    for msg in messages:
        chars += len(msg.get("content") or "") + len(msg.get("_thinking") or "")
        chars += len(_images(msg)) * IMAGE_TOKENS * CHARS_PER_TOKEN
        for tc in msg.get("tool_calls") or []:
            arguments = (tc.get("function") or {}).get("arguments")
            chars += len(arguments if isinstance(arguments, str)
                         else json.dumps(arguments or {}))
    return int(chars / CHARS_PER_TOKEN)


def _compactable(msg):
    """A tool result that has not been compacted yet is the only thing that goes.

    The system prompt is the contract, the user's request is the task, and the
    assistant's own tool_calls have to keep matching their results or the
    protocol breaks. A tool result is the one thing that can be fetched again.
    """
    return (msg.get("role") == "tool"
            and not (msg.get("content") or "").startswith(COMPACTED_PREFIX))


def _requests(messages):
    """(start, end) of each request, from the oldest. The last is the current one.

    One that never got its final answer is not over: "continue" after the step
    limit is the same work, and what it had found out is still needed.
    """
    spans, start, end = [], len(messages), 0
    for position, msg in enumerate(messages):
        if msg.get("role") == "user" and (end or start == len(messages)):
            if end:
                spans.append((start, end))
            start, end = position, 0
        elif msg.get("role") == "assistant":
            # Up to the answer: a note of the program after it is not part of it.
            final = msg.get("content") and not msg.get("tool_calls")
            end = position + 1 if final and position > start else 0
    return spans + [(start, len(messages))]


def _finished_requests(messages):
    """The requests before the current one that still have their steps."""
    return [(start, end) for start, end in _requests(messages)[:-1]
            if any(msg.get("tool_calls") for msg in messages[start:end])]


# How many steps of a finished request its note names, the last ones.
NOTED_STEPS = 20


def _folded(request):
    """A finished request without its steps: what was asked, done and answered.

    Results alone are not what fills a long conversation. The pages the model
    wrote are in its own calls, which nothing summarised, so the window stayed
    over its line for good: every step compacted what had just been read, before
    the model saw it, and the server read the whole conversation again.
    The note goes in the request and not in the answer, because a model copies
    the shape of its own earlier answers.
    """
    answered = _answered_calls(request)
    steps = []
    for msg in request:
        if id(msg) not in answered:
            continue
        call, result = answered[id(msg)], msg.get("content") or ""
        try:
            arguments = json.loads(call["arguments"])
        except json.JSONDecodeError:
            arguments = {}
        target = next((str(arguments[key]) for key in ("path", "cmd", "url")
                       if arguments.get(key)), "") if isinstance(arguments, dict) else ""
        if len(target) > SUMMARY_ARGUMENTS:
            target = target[:SUMMARY_ARGUMENTS] + "..."
        failed = _failed(result) or (result.startswith(COMPACTED_PREFIX)
                                     and ") FAILED and returned " in result)
        steps.append(f"{call['name']}({target})" + (" failed" if failed else ""))
    left_out = len(steps) - NOTED_STEPS
    note = (f"[isaacli: this request is finished, and its {len(steps)} steps left the "
            f"conversation to make room. They were: "
            + (f"{left_out} earlier ones; " if left_out > 0 else "")
            + "; ".join(steps[-NOTED_STEPS:])
            + ". What they wrote is on disk. Repeat a step to see its result again.]")
    asked = [msg.get("content") or "" for msg in request if msg.get("role") == "user"]
    return [{"role": "user", "content": "\n\n".join([*asked, note])},
            {"role": "assistant", "content": request[-1]["content"]}]


def context_report(messages, num_ctx, measured=0, measured_upto=0):
    """Where this conversation stands against its window, measured where it can be.

    `measured` is the prompt_eval_count the server returned for the request it
    last answered, and `measured_upto` is how many of these messages that
    request carried. Everything after that has never been counted by anyone, so
    it is estimated and reported separately: a number that mixes a measurement
    with a guess and does not say which is which is a guess.
    """
    counted = int(measured or 0)
    rest = messages[measured_upto:] if counted else messages
    estimated = estimate_tokens(rest)
    used = counted + estimated
    budget = int(num_ctx * CONTEXT_INPUT_SHARE) if num_ctx else 0
    # The largest single thing one step can add is one tool result, and the cap
    # on that is already derived from this same window.
    headroom = context_budget.tokens_for("read", num_ctx) if num_ctx else 0
    return {
        "num_ctx": num_ctx or 0,
        "used": used,
        "measured": counted,
        "estimated": estimated,
        "budget": budget,
        "headroom": headroom,
        # Two different harms, and they were being measured against one ceiling.
        # Going over `budget` squeezes the answer: the request is still accepted
        # and the turn survives, it just has less room to reply in. Going over
        # `num_ctx` is what the endpoint refuses, and that is what loses
        # everything the model did in this turn.
        "over": bool(num_ctx) and used > budget,
        # So the reserve for one more tool result belongs against the window,
        # not against the budget. Held against the budget it warned at half the
        # window, which on a 6.730 token profile left 1.042 tokens of
        # conversation after the fixed part of every request and fired on the
        # first file written. Against the window it warns where the next step
        # could actually be refused. The two lines coincide today only because
        # CONTEXT_INPUT_SHARE and the read share happen to sum to one; they
        # answer different questions and are kept apart for when they do not.
        "approaching": bool(num_ctx) and used + headroom > num_ctx,
        "compactable": (sum(1 for msg in messages if _compactable(msg))
                        + len(_finished_requests(messages))),
    }


def _answered_calls(messages):
    """The call each tool result answers, by the identity of the result.

    In the order they came: a server that numbers its calls again in every
    answer gives the same id to many of them.
    """
    waiting, answered = {}, {}
    for msg in messages:
        for tc in msg.get("tool_calls") or []:
            function = tc.get("function") or {}
            arguments = function.get("arguments")
            waiting.setdefault(tc.get("id"), []).append({
                "name": function.get("name") or "",
                "arguments": arguments if isinstance(arguments, str)
                else json.dumps(arguments or {}),
            })
        if msg.get("role") == "tool" and waiting.get(msg.get("tool_call_id")):
            answered[id(msg)] = waiting[msg.get("tool_call_id")].pop(0)
    return answered


def _failed(result):
    code = re.search(r"\(exit code: (\d+)\)\s*$", result)
    return result.startswith("ERROR") or bool(code and code[1] != "0")


def _summarise_result(msg, answered, num_ctx):
    """What takes the place of a result: a summary, never a hole.

    Telling the model only that something was removed leaves it unable to decide
    whether reading that file again is worth one of its remaining steps. Naming
    the call, its arguments and the size that went is enough to decide, costs
    nothing to produce, and cannot summarise anything wrongly, which a model
    written summary of the same bytes could.
    """
    call = answered.get(id(msg)) or {}
    content = msg.get("content") or ""
    stripped = content.strip()
    opening = stripped.splitlines()[0][:120] if stripped else ""
    arguments = call.get("arguments") or ""
    if len(arguments) > SUMMARY_ARGUMENTS:
        arguments = arguments[:SUMMARY_ARGUMENTS] + "..."
    return (
        f"{COMPACTED_PREFIX}: {call.get('name') or 'a tool'}({arguments}) "
        f"{'FAILED and ' if _failed(content) else ''}returned {len(content)} characters, too many for the {num_ctx} token "
        f"window. It began: {opening} ... Nothing on disk changed. Run the "
        f"same call again if you need something that no note has.")


def fit_to_context(messages, num_ctx, on_pressure=None, on_note=None,
                   measured=0, measured_upto=0, manage=True, take_notes=None):
    """Offer to compact before the window overflows, and never take without asking.

    Without something here, one `read_file` of a large source file ends the turn:
    the endpoint refuses the whole request and everything the model had done up
    to there is lost. That is not a model failing the task, it is the harness
    handing it more bytes than the window it was given, and it killed the first
    Part B case of task 036 after 56 seconds.

    What replaced that was worse in the way that matters most here: it dropped
    the oldest results and said so afterwards, so by the time the user read the
    line the content was already gone and there had been no moment in which they
    could have decided anything. Nothing here is silent and nothing here is
    hidden. `on_pressure` receives the numbers while everything is still intact
    and answers whether to compact; without it there is nobody to ask, which is
    the measurement scripts, and then it compacts and the log names what went.

    `take_notes` receives the messages as they were and answers with the model's
    notes on them, asked only when the request being worked on loses a result.
    """
    if not num_ctx:
        return []
    # As the server last saw them, so that it does not read them again to write
    # the notes. What came after that has not been used yet, and stays.
    last = max((position for position, msg in enumerate(messages)
                if msg.get("role") == "assistant"), default=0)
    before = [dict(msg) for msg in messages[:last]] if take_notes else None
    newest = estimate_tokens(messages[last:])
    report = context_report(messages, num_ctx, measured, measured_upto)
    if manage and (report["over"] or report["approaching"]):
        # Older thoughts go first and without a question: they are not part of
        # the work, and the newest one is what the next step continues from.
        # All at once, because every change here is read again by the server.
        counted = dropped = 0
        for position in [position for position, msg in enumerate(messages)
                         if msg.get("_thinking")][:-1]:
            size = len(messages[position].pop("_thinking"))
            dropped += size
            counted += size if position < measured_upto else 0
        if dropped:
            debug.note("agent.fit_to_context",
                       f"dropped {dropped} characters of older reasoning")
            report = context_report(
                messages, num_ctx,
                max(0, int(measured or 0) - int(counted / CHARS_PER_TOKEN)),
                measured_upto)
    if not (report["over"] or report["approaching"]):
        return []
    if not manage:
        # Turned off means failing with the cause said out loud, never
        # overflowing in silence and never quietly shrinking the conversation.
        debug.note("agent.fit_to_context",
                   f"context management is off: {report['used']} tokens against a "
                   f"budget of {report['budget']} in a {num_ctx} token window")
        if on_note:
            on_note(dict(report, outcome="unmanaged"), [])
        return []
    if not report["compactable"]:
        # Asking a question whose only answer changes nothing is worse than not
        # asking: the screen said "0 results can be compacted" and still offered
        # to compact, so answering yes led straight to the same refusal. When
        # there is nothing to compact the pressure is the fixed part of the
        # prompt, and the fix is a larger window or smaller project
        # instructions, neither of which this screen can do.
        debug.note("agent.fit_to_context",
                   f"{report['used']} tokens against a budget of "
                   f"{report['budget']} with nothing compactable: the pressure "
                   "is the system prompt, the tool schema and the workspace "
                   "instructions, not the conversation")
        if on_note:
            on_note(dict(report, outcome="nothing_compactable"), [])
        return []
    if on_pressure is not None and not on_pressure(report):
        debug.note("agent.fit_to_context", "compaction was offered and declined")
        return []
    answered = _answered_calls(messages)
    used, summaries = report["used"], []
    # Stopping at `budget` is what made the offer do nothing: it is the line
    # that triggered the check, so the loop found it already satisfied and broke
    # on its first pass, and the user was asked, answered yes, and not one
    # result was touched. Compaction has to land below the line that fired, not
    # on it, or the same warning is waiting on the very next step. The distance
    # below it is the room one more tool result needs, which is the same number
    # the trigger reserves, so nothing new is chosen here.
    #
    # Oldest use first: the results of finished requests, then the rest of those
    # requests, and only then what the current one is working with. A result
    # newer than the model's last message has not been read by it yet, so those
    # are only touched when nothing else ended the pressure, and only as far as
    # that takes.
    needed = report["budget"] - report["headroom"]
    target = min(needed, int(num_ctx * COMPACTED_SHARE))

    def summarise(positions, limit):
        nonlocal used
        for msg in [messages[position] for position in positions]:
            if used <= limit:
                break
            if not _compactable(msg):
                continue
            content = msg.get("content") or ""
            before = int(len(content) / CHARS_PER_TOKEN)
            summary = _summarise_result(msg, answered, num_ctx)
            # A summary longer than what it replaces buys nothing and costs the
            # window. Leaving the result whole is the honest outcome, and it stays
            # compactable so nothing here pretends the work was done.
            if len(summary) >= len(content):
                continue
            msg["content"] = summary
            used -= len(_images(msg)) * IMAGE_TOKENS
            msg.pop("_image", None)
            # The measured base still counts what this message used to be, so the
            # saving is subtracted from it rather than the whole thing recounted
            # from characters, which would throw the one real number away.
            used -= before - int(len(summary) / CHARS_PER_TOKEN)
            summaries.append(summary)

    def current():
        return _requests(messages)[-1][0]

    summarise(range(current()), target)
    moved = 0
    for start, end in _finished_requests(messages):
        if used <= target:
            break
        start, end = start - moved, end - moved
        folded = _folded(messages[start:end])
        saved = estimate_tokens(messages[start:end]) - estimate_tokens(folded)
        if saved <= 0:
            continue
        used -= saved
        moved += end - start - len(folded)
        messages[start:end] = folded
        summaries.append(folded[0]["content"])
    unread = max((position for position, msg in enumerate(messages)
                  if msg.get("role") == "assistant"), default=-1)
    already = {id(msg) for msg in messages if not _compactable(msg)}
    summarise(range(current(), unread + 1), target)
    lost = [msg for msg in messages[current():unread + 1]
            if id(msg) not in already and not _compactable(msg)]
    summarise(range(max(current(), unread + 1), len(messages)), needed)
    if lost and take_notes:
        # A server refuses a request that leaves no room for its answer.
        room = (report["used"] - newest + estimate_tokens([{"content": NOTES_REQUEST}])
                + num_ctx * NOTES_SHARE) <= num_ctx
        if not room:
            debug.note("agent.fit_to_context", "no room left to ask for notes")
        notes = take_notes(before) if room else ""
        # Known limit: notes only add up, about 800 tokens for each 60 KB read. When
        # they alone fill the window the task is back to reading again; merging
        # the older ones is the way out if tasks that long turn up.
        size = estimate_tokens([{"content": NOTES_PREFIX + notes}])
        if notes and used + size <= report["budget"]:
            lost[-1]["content"] += NOTES_PREFIX + notes
            used += size
            debug.note("agent.fit_to_context", f"the model's notes: {notes}")
        elif notes:
            debug.note("agent.fit_to_context",
                       f"{size} tokens of notes do not fit: {used} in use")
    if summaries:
        debug.note("agent.fit_to_context",
                   f"compacted {len(summaries)} part(s) to fit {target} "
                   f"tokens of a {num_ctx} token window: "
                   + "; ".join(summary.split(" returned ")[0] for summary in summaries))
    else:
        # Accepted and nothing shrank. Silence here is what let the previous
        # defect run unseen: the screen said the offer was taken and the next
        # step warned again with the same numbers.
        debug.note("agent.fit_to_context",
                   f"compaction was accepted but nothing shrank: {used} tokens "
                   f"against a target of {target}, every compactable result "
                   "already smaller than the summary that would replace it")
    if on_note:
        on_note(dict(report, outcome="compacted" if summaries else "no_shrink"),
                summaries)
    return summaries


def _messages_for_ollama(messages):
    """Native Ollama expects tool_calls.function.arguments as an object, not a string."""
    out = json.loads(json.dumps(messages))
    for msg in out:
        if msg.get("_thinking"):
            msg["thinking"] = msg["_thinking"]
        for key in list(msg):
            if key.startswith("_"):
                del msg[key]
        for tc in msg.get("tool_calls") or []:
            f = tc.get("function") or {}
            args = f.get("arguments")
            if isinstance(args, str):
                try:
                    f["arguments"] = json.loads(args)
                except json.JSONDecodeError:
                    f["arguments"] = {}
    return out


def _messages_for_openai(messages, base_url=None):
    out = json.loads(json.dumps(messages))
    # Only a local server gets the thoughts back: a provider on the internet may
    # refuse the field. The model's own template decides what it does with them.
    if config.is_local_endpoint(base_url):
        for msg in out:
            if msg.get("_thinking"):
                msg["reasoning_content"] = msg["_thinking"]
    _forget_older_images(out)
    for msg in out:
        if _images(msg):
            msg["content"] = [
                {"type": "text", "text": msg.get("content") or ""},
                *({"type": "image_url", "image_url": {"url": url}}
                  for url in _images(msg))]
    for msg in out:
        for key in list(msg):
            if key.startswith("_"):
                del msg[key]
    return out


def _api_request(payload, api_key, base_url):
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    # A server the user runs has no key to validate. Sending "Bearer " with an
    # empty value is worse than sending nothing: some servers reject the
    # malformed header outright.
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )


def _api_body(e):
    """Read the error body once: an HTTPError only yields it on the first read."""
    body = getattr(e, "_isaac_body", None)
    if body is None:
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:
            debug.swallowed("agent._api_body")
            body = ""
        try:
            e._isaac_body = body
        except AttributeError:
            pass
    return body


def _api_error(e):
    detail = _api_body(e)
    if not detail:
        return str(e)
    try:
        data = json.loads(detail)
        message = (data.get("error") or {}).get("message") or detail[:500]
    except Exception:
        message = detail[:500]
    return re.sub(r"(?i)(api[_ -]?key\s*[=:]?\s*)\S+", r"\1[hidden]", message)


# A compatible provider may answer 429 to a turn that is merely large and say
# how long the wait is. Losing the turn over a wait the provider itself measured
# in seconds is worse than waiting it out.
RATE_LIMIT_RETRIES = 3
RATE_LIMIT_MAX_WAIT = 90.0
# Set by the CLI so the wait shows up on screen instead of looking like a freeze.
RATE_LIMIT_NOTICE = None
RATE_LIMIT_PREEMPTIVE_NOTICE = None
# A Modal server with no machine up refuses the request with 503 and starts one
# because of it. The refusal is the machine arriving, so the same request goes
# again until it is there. Any other host's 503 is still an error.
COLD_START_HOST_SUFFIX = ".modal.direct"
COLD_START_MAX_WAIT = 900.0
COLD_START_POLL = 2.0
# Called with the seconds waited so far, before every new try.
COLD_START_NOTICE = None
_RATE_LIMITS = {}


def _duration_seconds(value):
    """Parse provider reset durations such as 7.66s or 2m59.56s."""
    text = str(value or "").strip().lower()
    if not text:
        return None
    matches = list(re.finditer(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m|h)", text))
    if not matches or re.sub(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m|h)", "", text).strip():
        return None
    units = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(match.group(1)) * units[match.group(2)] for match in matches)


def _rate_limit_scope(payload, base_url):
    return (base_url.rstrip("/"), str(payload.get("model") or ""))


def _payload_chars(payload):
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _header_number(headers, name, integer=False):
    if not headers:
        return None
    value = headers.get(name)
    try:
        return int(value) if integer else float(value)
    except (TypeError, ValueError):
        return None


def _remember_rate_limit_headers(response, payload, base_url):
    """Remember generic quota headers from a successful compatible API call."""
    headers = getattr(response, "headers", None)
    remaining_tokens = _header_number(headers, "x-ratelimit-remaining-tokens", integer=True)
    remaining_requests = _header_number(headers, "x-ratelimit-remaining-requests", integer=True)
    reset_tokens = _duration_seconds(headers.get("x-ratelimit-reset-tokens")) if headers else None
    reset_requests = _duration_seconds(headers.get("x-ratelimit-reset-requests")) if headers else None
    if all(value is None for value in (
        remaining_tokens, remaining_requests, reset_tokens, reset_requests,
    )):
        return
    state = _RATE_LIMITS.setdefault(_rate_limit_scope(payload, base_url), {})
    now = time.monotonic()
    state.update({
        "remaining_tokens": remaining_tokens,
        "remaining_requests": remaining_requests,
        "reset_tokens_at": now + reset_tokens if reset_tokens is not None else None,
        "reset_requests_at": now + reset_requests if reset_requests is not None else None,
        "payload_chars": _payload_chars(payload),
    })


def _remember_rate_limit_usage(payload, base_url, usage):
    """Calibrate the next request estimate from usage reported by the provider."""
    prompt = int((usage or {}).get("prompt_tokens") or 0)
    completion = int((usage or {}).get("completion_tokens") or 0)
    if prompt <= 0:
        return
    state = _RATE_LIMITS.get(_rate_limit_scope(payload, base_url))
    if not state:
        return
    chars = _payload_chars(payload)
    state["chars_per_prompt_token"] = chars / prompt
    state["last_completion_tokens"] = completion


def _wait_for_rate_limit_capacity(payload, base_url):
    """Wait before crossing a quota advertised by the provider itself."""
    state = _RATE_LIMITS.get(_rate_limit_scope(payload, base_url))
    if not state:
        return
    delays = []
    now = time.monotonic()
    ratio = state.get("chars_per_prompt_token")
    remaining_tokens = state.get("remaining_tokens")
    if ratio and remaining_tokens is not None:
        estimated = math.ceil(_payload_chars(payload) / ratio)
        estimated += int(state.get("last_completion_tokens") or 0)
        if estimated >= remaining_tokens and state.get("reset_tokens_at") is not None:
            delays.append(state["reset_tokens_at"] - now)
    if (state.get("remaining_requests") is not None
            and state["remaining_requests"] <= 0
            and state.get("reset_requests_at") is not None):
        delays.append(state["reset_requests_at"] - now)
    delay = max(delays, default=0)
    if delay <= 0:
        return
    if delay > RATE_LIMIT_MAX_WAIT:
        return
    if RATE_LIMIT_PREEMPTIVE_NOTICE:
        RATE_LIMIT_PREEMPTIVE_NOTICE(delay)
    time.sleep(delay + 1)
    # The remembered counters describe the old window. The next response will
    # replace them with the provider's current view.
    _RATE_LIMITS.pop(_rate_limit_scope(payload, base_url), None)


def _rate_limit_wait(e):
    header = (e.headers.get("retry-after") if e.headers else None) or ""
    try:
        return float(header.strip())
    except ValueError:
        pass
    body = _api_body(e)
    seconds = re.search(r"try again in\s*([0-9.]+)\s*(ms|s)\b", body, re.I)
    if not seconds:
        return None
    value = float(seconds.group(1))
    return value / 1000 if seconds.group(2).lower() == "ms" else value


def _urlopen_api(payload, api_key, base_url, timeout=600):
    _wait_for_rate_limit_capacity(payload, base_url)
    host = urllib.parse.urlsplit(str(base_url)).hostname or ""
    started = time.monotonic()
    attempt = 1
    while True:
        try:
            response = urllib.request.urlopen(
                _api_request(payload, api_key, base_url), timeout=timeout)
            _remember_rate_limit_headers(response, payload, base_url)
            return response
        except urllib.error.HTTPError as e:
            waited = time.monotonic() - started
            if (e.code == 503 and host.endswith(COLD_START_HOST_SUFFIX)
                    and waited < COLD_START_MAX_WAIT):
                if COLD_START_NOTICE:
                    COLD_START_NOTICE(waited)
                time.sleep(COLD_START_POLL)
                continue
            delay = _rate_limit_wait(e) if e.code == 429 else None
            if (delay is None or delay > RATE_LIMIT_MAX_WAIT
                    or attempt == RATE_LIMIT_RETRIES):
                raise
            if RATE_LIMIT_NOTICE:
                RATE_LIMIT_NOTICE(delay, attempt)
            # A whole second of margin: the announced window is the provider's
            # estimate, and coming back early spends another 429.
            time.sleep(delay + 1)
            attempt += 1


def _reasoning_effort_rejected(error_text):
    # Each OpenAI-compatible provider accepts a different set of values for
    # reasoning_effort (e.g. Groq accepts low/medium/high for some models and
    # only none/default for others), and /models does not declare that in a way
    # that is standard across providers. Instead of maintaining a per-model
    # table, we treat the provider's own HTTP 400 rejection as the source of
    # truth and retry without the parameter.
    return "reasoning_effort" in error_text.lower()


def call_api(model, messages, use_tools=True, temperature=0.0,
             tools_schema=None, thinking=None, api_key=None, base_url=None,
             response_format=None, seed=None, max_output_tokens=None):
    if not base_url:
        raise RuntimeError("API endpoint missing; use /setup")
    if not api_key and not config.is_local_endpoint(base_url):
        raise RuntimeError("API key missing; use /setup")
    payload = {"model": model, "messages": _messages_for_openai(messages, base_url),
               "temperature": temperature, "stream": False}
    if max_output_tokens:
        payload["max_tokens"] = int(max_output_tokens)
    if seed is not None:
        payload["seed"] = int(seed)
    if response_format:
        # Constraining the decoding and offering the tools at the same time asks
        # the server for two different output shapes. The caller that passes a
        # response_format wants the object, not a native call.
        payload["response_format"] = response_format
    elif use_tools:
        payload.update({"tools": tools_schema or tools.SCHEMA,
                        "tool_choice": "auto", "parallel_tool_calls": False})
    if thinking in ("low", "medium", "high"):
        payload["reasoning_effort"] = thinking
    thinking_rejected = False
    try:
        with _urlopen_api(payload, api_key, base_url) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        detail = _api_error(e)
        if payload.get("reasoning_effort") and _reasoning_effort_rejected(detail):
            payload.pop("reasoning_effort")
            thinking_rejected = True
            try:
                with _urlopen_api(payload, api_key, base_url) as r:
                    data = json.load(r)
            except urllib.error.HTTPError as e2:
                raise RuntimeError(f"API: {_api_error(e2)}") from e2
        else:
            raise RuntimeError(f"API: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"API: could not connect to the endpoint: {e.reason}") from e
    msg = _normalize_msg(data["choices"][0]["message"])
    usage = data.get("usage") or {}
    _remember_rate_limit_usage(payload, base_url, usage)
    msg["_usage"] = _usage_openai(data)
    msg["_thinking_rejected"] = thinking_rejected
    msg["_finish_reason"] = data["choices"][0].get("finish_reason")
    return msg


def _raise_stream_error(data):
    """An answer that fails halfway says so inside the stream, under HTTP 200.

    Skipped, a card that ran out of memory reached the screen as a model that
    "ended with no visible answer", which blames the wrong one.
    """
    error = data.get("error") if isinstance(data, dict) else None
    if error:
        said = error.get("message") if isinstance(error, dict) else None
        raise RuntimeError(f"API: {said or error}")


def _raise_cut_stream(ended):
    """An answer that was finished says so, and one that was cut does not.

    When the machine behind the endpoint goes away the connection just closes,
    which reads exactly like the end of the answer. Taken as one, the screen
    blamed the model for saying nothing, or showed half an answer as whole.
    """
    if not ended:
        raise RuntimeError("API: the connection closed before the answer ended; "
                           "the server may have stopped or restarted")


def call_stream_api(model, messages, use_tools=True, temperature=0.0,
                    on_token=None, tools_schema=None, thinking=None,
                    api_key=None, base_url=None, on_progress=None, seed=None,
                    max_output_tokens=None, on_thinking=None, on_reading=None):
    if not base_url:
        raise RuntimeError("API endpoint missing; use /setup")
    if not api_key and not config.is_local_endpoint(base_url):
        raise RuntimeError("API key missing; use /setup")
    payload = {"model": model, "messages": _messages_for_openai(messages, base_url),
               "temperature": temperature, "stream": True,
               "stream_options": {"include_usage": True}}
    if on_reading and config.is_local_endpoint(base_url):
        # A llama.cpp extension. On a computer of one's own, reading the
        # conversation takes long enough to look like nothing is happening.
        payload["return_progress"] = True
    if max_output_tokens:
        payload["max_tokens"] = int(max_output_tokens)
    if seed is not None:
        payload["seed"] = int(seed)
    if use_tools:
        payload.update({"tools": tools_schema or tools.SCHEMA,
                        "tool_choice": "auto", "parallel_tool_calls": False})
    if thinking in ("low", "medium", "high"):
        payload["reasoning_effort"] = thinking
    content, thoughts, tc_acc = [], [], {}
    usage = {"prompt_eval_count": 0, "eval_count": 0, "total_duration": 0}
    thinking_rejected = False
    finish_reason = None
    ended = False
    try:
        response = _urlopen_api(payload, api_key, base_url)
    except urllib.error.HTTPError as e:
        detail = _api_error(e)
        if payload.get("reasoning_effort") and _reasoning_effort_rejected(detail):
            payload.pop("reasoning_effort")
            thinking_rejected = True
            try:
                response = _urlopen_api(payload, api_key, base_url)
            except urllib.error.HTTPError as e2:
                raise RuntimeError(f"API: {_api_error(e2)}") from e2
        else:
            raise RuntimeError(f"API: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"API: could not connect to the endpoint: {e.reason}") from e
    with response as r:
        for line in r:
            text = line.decode("utf-8", errors="replace").strip()
            if not text.startswith("data:"):
                continue
            text = text[5:].strip()
            if text == "[DONE]":
                ended = True
                break
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            _raise_stream_error(data)
            if data.get("usage"):
                usage = _usage_openai(data)
            reading = data.get("prompt_progress")
            if on_reading and isinstance(reading, dict) and reading.get("total"):
                on_reading(int(reading.get("processed") or 0), int(reading["total"]))
            choices = data.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            finish_reason = choices[0].get("finish_reason") or finish_reason
            # llama.cpp names the reasoning stream reasoning_content; some
            # OpenAI-compatible servers call it reasoning.
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(thought, str) and thought:
                thoughts.append(thought)
                if on_progress:
                    on_progress(thought)
                if on_thinking:
                    on_thinking(thought)
            chunk = delta.get("content")
            if chunk:
                content.append(chunk)
                if on_progress:
                    on_progress(chunk)
                if on_token:
                    on_token(chunk)
            for tc in delta.get("tool_calls") or []:
                i = tc.get("index", 0)
                acc = tc_acc.setdefault(i, {"id": tc.get("id") or f"tc{i}", "type": "function",
                                            "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    acc["id"] = tc["id"]
                f = tc.get("function") or {}
                raw_args = f.get("arguments")
                progress = (f.get("name") or "") + (
                    raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {})
                )
                if progress and on_progress:
                    on_progress(progress)
                acc["function"]["name"] += f.get("name") or ""
                acc["function"]["arguments"] += f.get("arguments") or ""
    # Not every compatible server sends both marks, so either one is enough.
    _raise_cut_stream(ended or finish_reason)
    _remember_rate_limit_usage(payload, base_url, {
        "prompt_tokens": usage["prompt_eval_count"],
        "completion_tokens": usage["eval_count"],
    })
    msg = {"role": "assistant", "content": "".join(content)}
    if thoughts and config.is_local_endpoint(base_url):
        msg["_thinking"] = "".join(thoughts)
    if tc_acc:
        msg["tool_calls"] = [tc_acc[i] for i in sorted(tc_acc)]
    msg["_usage"] = usage
    msg["_thinking_rejected"] = thinking_rejected
    msg["_finish_reason"] = finish_reason
    return _normalize_msg(msg)


def call(model, messages, use_tools=True, temperature=0.0, tools_schema=None,
         thinking=None, num_ctx=None, max_output_tokens=None):
    payload = {
        "model": model,
        "messages": _messages_for_ollama(messages),
        "temperature": temperature,
        "stream": False,
    }
    if use_tools:
        payload["tools"] = tools_schema or tools.SCHEMA
    if thinking is not None:
        payload["think"] = thinking
    if num_ctx:
        payload["options"] = {"num_ctx": int(num_ctx)}
    if max_output_tokens:
        payload.setdefault("options", {})["num_predict"] = int(max_output_tokens)
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.load(r)
        msg = _normalize_msg(data["message"])
        msg["_usage"] = _usage(data)
        msg["_finish_reason"] = data.get("done_reason")
        return msg


def call_stream(model, messages, use_tools=True, temperature=0.0, on_token=None,
                tools_schema=None, thinking=None, on_thinking=None, num_ctx=None,
                on_progress=None, max_output_tokens=None):
    """Like call(), but streaming: on_token(chunk) is called for every token.

    Returns the same assembled message call() would return, so the caller does
    not need to know whether it arrived as a stream or not.
    """
    payload = {"model": model, "messages": _messages_for_ollama(messages),
               "temperature": temperature, "stream": True}
    if use_tools:
        payload["tools"] = tools_schema or tools.SCHEMA
    if thinking is not None:
        payload["think"] = thinking
    if num_ctx:
        payload["options"] = {"num_ctx": int(num_ctx)}
    if max_output_tokens:
        payload.setdefault("options", {})["num_predict"] = int(max_output_tokens)
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    content = []
    thoughts = []
    tc_acc = {}  # index -> accumulated tool_call (whole name, arguments in chunks)
    usage = {"prompt_eval_count": 0, "eval_count": 0, "total_duration": 0}
    finish_reason = None
    ended = False
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                delta = data.get("message", {})
            except json.JSONDecodeError:
                continue
            _raise_stream_error(data)
            if data.get("done"):
                ended = True
                usage = _usage(data)
                finish_reason = data.get("done_reason")
            thought = delta.get("thinking")
            if thought:
                thoughts.append(thought)
                if on_progress:
                    on_progress(thought)
                if on_thinking:
                    on_thinking(thought)
            chunk = delta.get("content")
            if chunk:
                content.append(chunk)
                if on_progress:
                    on_progress(chunk)
                if on_token:
                    on_token(chunk)
            for tc in delta.get("tool_calls") or []:
                i = tc.get("index", 0)
                acc = tc_acc.setdefault(i, {"id": tc.get("id") or f"tc{i}", "type": "function",
                                            "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    acc["id"] = tc["id"]
                f = tc.get("function") or {}
                args = f.get("arguments")
                progress = (f.get("name") or "") + (
                    args if isinstance(args, str) else json.dumps(args or {})
                )
                if progress and on_progress:
                    on_progress(progress)
                if f.get("name"):
                    acc["function"]["name"] = f["name"]
                if f.get("arguments"):
                    args = f["arguments"]
                    acc["function"]["arguments"] += (
                        args if isinstance(args, str) else json.dumps(args))
    _raise_cut_stream(ended)
    text = "".join(content)
    # Some Qwen models via Ollama occasionally put the whole answer in
    # message.thinking and finish with message.content empty. Without this
    # fallback the turn looks like it generated tokens, but the user sees no
    # answer at all. Do not mix reasoning and answer when content exists, and do
    # not turn it into text if the model asked for a tool.
    if not text and not tc_acc:
        text = "".join(thoughts).strip()
        if text and on_token:
            on_token(text)
    msg = {"role": "assistant", "content": text}
    if thoughts and tc_acc:
        msg["_thinking"] = "".join(thoughts)
    if tc_acc:
        msg["tool_calls"] = [tc_acc[i] for i in sorted(tc_acc)]
    msg["_usage"] = usage
    msg["_finish_reason"] = finish_reason
    return _normalize_msg(msg)


# REMOVED: the "regex rescue", which fished the tool call out of loose text when
# the model did not emit a real tool_call.
#
# It existed because qwen2.5-coder:3b cannot call tools. The current model calls
# NATIVELY, measured, correct on the first try. That turned the rescue into
# dead code that MASKED failure: if one day the model stops emitting tool_call,
# now we find out instead of the patch hiding it. If this is ever needed again,
# the problem is the model, not the parser.
#
# It did come back as a problem (2026-08-20, Qwen2.5-Coder-3B on llama-server),
# and the answer was NOT to restore this. See "Constrained retry" below: the
# schema constrains the decoding, so nothing has to be fished out of prose.


MUTATION_RETRY = """The user asked for a change, but no changing tool has succeeded, so no change is confirmed. If the task has enough information, call exactly one appropriate tool now and continue from its result. Do not present file contents as saved unless a tool saved them. If essential information is missing, ask one concise clarification question instead."""
TOOL_CALL_RETRY = """The previous answer was a JSON object in ordinary text, not an executable tool call. If more work remains, call exactly one appropriate tool now. Do not repeat the object as prose."""
READ_ONLY_RESULT_NOTE = """NOTE: This tool only inspected state and changed nothing. Re-read the user's request before answering. If the requested outcome requires any persistent change, call an appropriate changing tool first; never describe an unsaved draft or a read result as a completed change."""
FAILED_CHANGE_NOTE = """NOTE: This changing tool did not succeed, so no change from this call is confirmed. Do not claim completion. Correct the call or explain the failure."""
CHANGING_TOOLS = {"write_file", "append_file", "replace_between", "replace_text"}

# --- Constrained retry -------------------------------------------------------
#
# This is NOT the regex rescue removed above, and the difference is the whole
# point. The rescue read loose text and guessed a call out of it, which meant
# inventing a dialect no model declares. This constrains the decoding itself:
# the server can only emit tokens the schema allows, so the output IS the
# object. Nothing is parsed out of prose.
#
# It runs only on the correction turn that already exists, the one that fires
# after the model failed to call a changing tool. Measured on 2026-08-20 with
# Qwen2.5-Coder-3B on llama-server: 0/6 tool calls unconstrained, 6/6 correct
# with the constraint plus the tool list below. The list is not decoration:
# without it the same run scored 4/6, picking append_file for "create a file".
CONSTRAINED_RETRY_HEADER = """Answer with a single JSON object describing the tool call: {"name": <tool name>, "arguments": {...}}. The available tools are:"""


class ConstrainedOutputError(RuntimeError):
    """A schema-constrained answer could not become a safe loop outcome."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def constrained_call_schema(schema):
    """A JSON schema matching one call to any tool in `schema`.

    One branch per tool, with the name pinned by `const`, so a valid document
    is always a call the harness can execute.
    """
    branches = []
    for entry in schema:
        fn = entry.get("function") or {}
        branches.append({
            "type": "object",
            "properties": {
                "name": {"const": fn.get("name")},
                "arguments": fn.get("parameters") or {"type": "object"},
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        })
    return {"anyOf": branches}


def constrained_tool_list(schema):
    lines = [CONSTRAINED_RETRY_HEADER]
    for entry in schema:
        fn = entry.get("function") or {}
        lines.append(f"- {fn.get('name')}: {fn.get('description', '')}")
    return "\n".join(lines)


def message_from_constrained(content, schema):
    """Turn the constrained answer into the same shape a native call has.

    Returns None when the answer is not a call to a tool the schema declares.
    The caller must treat that as the failure it is: the point of the
    constraint is that this cannot happen, so when it does, something upstream
    ignored the schema and the error has to stay visible.
    """
    try:
        parsed = json.loads(content or "")
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    name = parsed.get("name")
    known = {(e.get("function") or {}).get("name") for e in schema}
    if name not in known:
        return None
    arguments = parsed.get("arguments")
    if not isinstance(arguments, dict):
        return None
    return _normalize_msg({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": f"call_{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    })


def _constrained_correction(model, msgs, schema, provider, provider_kind,
                            temperature=0.0, seed=None, max_output_tokens=None):
    """The correction turn, with the output constrained to one tool call.

    Returns None when the constraint could not be applied, and says why under
    --debug. The caller then sends the correction the way it always did, so a
    provider without schema support behaves exactly as before, with its own
    failure still visible on screen.
    """
    if provider_kind != "openai_compatible":
        debug.note("agent.constrained_retry",
                   f"provider '{provider_kind}' has no measured schema support; "
                   "the correction went out unconstrained")
        return None
    prompt = msgs + [{"role": "system", "content": constrained_tool_list(schema)}]
    try:
        answer = call_api(
            model, prompt, use_tools=False,
            api_key=(provider or {}).get("api_key"),
            base_url=(provider or {}).get("base_url"),
            temperature=temperature, seed=seed,
            max_output_tokens=max_output_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "tool_call", "strict": True,
                                "schema": constrained_call_schema(schema)},
            })
    except RuntimeError:
        # The endpoint rejected the constraint (HTTP 400 on providers without
        # json_schema) or could not be reached. Either way there is nothing to
        # constrain, and the unconstrained correction below still shows the
        # user whatever fails next.
        debug.swallowed("agent._constrained_correction")
        return None
    msg = message_from_constrained(answer.get("content"), schema)
    if msg is None:
        debug.note("agent.constrained_retry.parse",
                   "the endpoint accepted response_format but the answer was not "
                   "an executable constrained outcome")
        raise ConstrainedOutputError("invalid_response")
    msg["_usage"] = answer.get("_usage")
    debug.note("agent.constrained_retry",
               "this tool call came from the schema-constrained correction, not "
               "from a native tool_call: the model did not emit one")
    return msg


def _is_json_object(content):
    """True when the whole answer is a JSON object rather than prose.

    This deliberately does not interpret keys or translate a text dialect into
    a tool call. A fresh schema-constrained request is the only route that can
    turn model output into an executable call.

    The test is on the whole answer, not on any object found inside it. A
    coding assistant talks about JSON all the time ("I created config.json with
    {"theme": "dark"}"), and treating that sentence as a smuggled call would
    throw away a legitimate final answer and push the session into tool calls
    the user never asked for. What was measured is different: the answer was
    nothing but call objects. Sometimes one, sometimes several separated by
    newlines (Qwen2.5-Coder-3B answered with four in a row on 2026-08-20), bare
    or inside a Markdown fence. So the answer counts as structured output only
    when objects account for all of it, whitespace aside.
    """
    return bool(_whole_answer_objects(content))


def _whole_answer_objects(content):
    """The JSON objects an answer is made of, or None when it is not.

    Same test as `_is_json_object` and the source of it: objects have to
    account for the whole answer, whitespace and one wrapping Markdown fence
    aside.
    """
    text = str(content or "").strip()
    if not text:
        return None
    body = _markdown_fence_body(text)
    if body is None:
        body = text
    decoder = json.JSONDecoder()
    position = 0
    objects = []
    while position < len(body):
        try:
            value, position = decoder.raw_decode(body, position)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if not isinstance(value, dict):
            return None
        objects.append(value)
        while position < len(body) and body[position].isspace():
            position += 1
    return objects or None


def _answer_is_attempted_call(content, schema):
    """True when the answer is a tool call the model failed to send as one.

    This is the language-independent half of the correction trigger, and it
    exists because the evidence never was in the user's phrasing. Reading
    intent out of the request meant a list of verbs per language: a third
    language in locales/ would silently lose the safety net, and a question
    that merely contains "create" would arm it for an answer that was only
    ever going to be prose.

    What the answer looks like says it without any of that. A model that
    missed its own dialect still names a tool that was offered and fills in
    the arguments that tool declares, which is exactly what Qwen2.5-Coder-3B
    did on 2026-08-23: a `write_file` object inside a ```json fence instead of
    inside <tool_call> tags.

    Recognising the shape is not executing it. Nothing here is turned into a
    call: the loose object is discarded and the endpoint is asked for a fresh
    one under the schema, which is the only route that produces an executable
    call.
    """
    objects = _whole_answer_objects(content)
    if not objects:
        return False
    offered = {
        (entry.get("function") or {}).get("name")
        for entry in (schema or [])
    }
    offered.discard(None)
    for value in objects:
        name = value.get("name")
        if name in offered and isinstance(value.get("arguments"), (dict, str)):
            return True
    return False


def _markdown_fence_body(text):
    """The body of a Markdown fence that wraps the whole text, else None."""
    if not text.startswith("```") or not text.endswith("```") or len(text) < 6:
        return None
    body = text[3:-3]
    newline = body.find("\n")
    if newline == -1:
        return None
    # Drop the info string ("json", "" and anything else) on the opening line.
    return body[newline + 1:].strip()


def run(request, model, max_steps=8, use_tools=True, verbose=True,
        on_token=None, on_tool=None, on_tool_before=None, history=None,
        tools_schema=None, thinking=None, on_working=None, provider=None,
        on_thinking=None, num_ctx=None, require_change=False,
        is_changing_tool=None, changing_tool_succeeded=None, on_progress=None,
        temperature=0.0, seed=None, on_context_note=None,
        on_context_pressure=None, manage_context=True, max_output_tokens=None,
        on_reading=None, images=None):
    """on_token(chunk): text streaming.
    images: data URLs of the pictures that go with the request.
    on_tool_before(name, args): BEFORE running. If it returns a string, that
      string replaces the tool execution (used by the CLI to approve/deny
      commands before they reach the executor).
    on_tool(name, args, result, via): afterwards, with the result.
    changing_tool_succeeded(name, args, result): confirms that a changing call
      completed successfully instead of merely being attempted.
    All optional."""
    if history is not None:
        msgs = history
        if not msgs:
            msgs.append({"role": "system", "content": TOOLS_KNOWLEDGE})
        msgs.append({"role": "user", "content": request})
    else:
        msgs = [
            {"role": "system", "content": TOOLS_KNOWLEDGE},
            {"role": "user", "content": request},
        ]
    if images:
        msgs[-1]["_image"] = list(images)
        _forget_older_images(msgs)
    calls = []
    total_usage = {"prompt_eval_count": 0, "eval_count": 0,
                   "total_duration": 0, "eval_duration": 0}
    thinking_adjusted = False
    changing_calls = 0
    successful_changes = 0
    correction_pending = False
    correction_sent = False
    # A normal prose answer after successful work is the stop condition. A JSON
    # object is not prose completion: it is withheld and causes one fresh
    # schema-constrained call. Returning to an unconstrained turn after each
    # tool lets a model that really finished stop, while max_steps remains the
    # hard cap for a model that keeps requesting work forever.
    # The window the endpoint was started with is the one hard number here, and
    # the tool that can overflow it in a single call reads from the same place.
    tools.set_read_budget(num_ctx)
    # What the server counted for the last request it answered, and how many of
    # these messages that request carried. Together they are the one real number
    # about where this conversation stands in its window.
    measured, measured_upto = 0, 0

    def take_notes(messages):
        asked = messages + [{"role": "user", "content": NOTES_REQUEST}]
        # The same tools and effort as every other call: the server keeps what it
        # has read only while the beginning is the same.
        same = dict(use_tools=use_tools, tools_schema=tools_schema or tools.SCHEMA,
                    thinking=thinking, temperature=temperature,
                    max_output_tokens=int(num_ctx * NOTES_SHARE))
        if (provider or {}).get("provider") == "openai_compatible":
            answer = call_api(model, asked, api_key=provider.get("api_key"),
                              base_url=provider.get("base_url"), seed=seed, **same)
        else:
            answer = call(model, asked, num_ctx=num_ctx, **same)
        _add_usage(total_usage, answer.get("_usage"))
        notes = (answer.get("content") or "").strip()
        if not notes:
            debug.note("agent.take_notes", "the model wrote no notes "
                       f"({len(answer.get('tool_calls') or [])} tool call(s) instead)")
        return notes

    for step in range(max_steps):
        if on_working:
            on_working()
        if fit_to_context(msgs, num_ctx, on_pressure=on_context_pressure,
                          on_note=on_context_note, measured=measured,
                          measured_upto=measured_upto, manage=manage_context,
                          take_notes=take_notes):
            # The count described messages that are no longer what they were,
            # so it is dropped rather than reused as if it still applied.
            measured, measured_upto = 0, 0
        provider_kind = (provider or {}).get("provider", "ollama")
        active_schema = tools_schema or tools.SCHEMA

        visible_stream = not require_change or successful_changes or correction_sent
        # Post-tool output must be validated before display. Otherwise a JSON
        # object can leak token by token before the loop knows it was not prose.
        # Withholding the text is not a reason to withhold the fact that the
        # endpoint is answering: the request still streams, only `on_token` is
        # dropped. Turning the whole stream off left the one screen the user is
        # watching frozen for the entire generation right after a successful
        # change, which reads as the program having died mid-work.
        withhold_text = bool(require_change and successful_changes)
        stream_response = bool(on_progress or (on_token and visible_stream))
        visible_token = (on_token if visible_stream and not withhold_text
                         else None)

        # Whether any of this turn's text already reached the screen. Deducing
        # that from the flags above missed the turn that wanted to stream and
        # could not: the correction path forbids streaming, so nothing was
        # written live, and a fallback keyed on the flags stayed quiet too. The
        # answer was then lost between the two.
        shown_live = False

        def query(schema, allow_stream=True):
            nonlocal shown_live
            should_stream = stream_response and allow_stream
            shown_live = bool(should_stream and visible_token)
            output_kw = ({"max_output_tokens": max_output_tokens}
                         if max_output_tokens else {})
            if provider_kind == "openai_compatible" and should_stream:
                return call_stream_api(
                    model, msgs, use_tools=use_tools, on_token=visible_token,
                    tools_schema=schema, thinking=thinking,
                    api_key=(provider or {}).get("api_key"),
                    base_url=(provider or {}).get("base_url"),
                    on_progress=on_progress, temperature=temperature, seed=seed,
                    on_thinking=on_thinking, on_reading=on_reading, **output_kw)
            if provider_kind == "openai_compatible":
                return call_api(
                    model, msgs, use_tools=use_tools, tools_schema=schema,
                    thinking=thinking, api_key=(provider or {}).get("api_key"),
                    base_url=(provider or {}).get("base_url"),
                    temperature=temperature, seed=seed, **output_kw)
            if should_stream:
                return call_stream(
                    model, msgs, use_tools=use_tools, on_token=visible_token,
                    tools_schema=schema, thinking=thinking,
                    on_thinking=on_thinking, num_ctx=num_ctx,
                    on_progress=on_progress, temperature=temperature,
                    **output_kw)
            return call(model, msgs, use_tools=use_tools,
                        tools_schema=schema, thinking=thinking, num_ctx=num_ctx,
                        temperature=temperature, **output_kw)

        call_via = "native"
        sent_upto = len(msgs)
        structured_step = correction_pending
        if structured_step:
            instruction = TOOL_CALL_RETRY if successful_changes else MUTATION_RETRY
            msgs.append({"role": "system", "content": instruction})
            constrained = _constrained_correction(
                model, msgs, active_schema, provider, provider_kind,
                temperature=temperature, seed=seed,
                max_output_tokens=max_output_tokens)
            if constrained is None:
                # Keep this non-streaming. If an unsupported provider returns a
                # JSON object as ordinary content, it must be rejected before
                # any bytes can reach the user's terminal.
                msg = query(active_schema, allow_stream=False)
            else:
                msg, call_via = constrained, "constrained"
            msgs.pop()
            correction_pending = False
            correction_sent = True
        else:
            msg = query(active_schema)
        tc = msg.get("tool_calls")
        _add_usage(total_usage, msg.get("_usage"))
        # The server just counted the request that was sent, so the estimate for
        # that stretch is thrown away and the measurement takes its place.
        counted = int((msg.get("_usage") or {}).get("prompt_eval_count") or 0)
        if counted:
            measured, measured_upto = counted, sent_upto
        if msg.pop("_thinking_rejected", False):
            thinking = None
            thinking_adjusted = True
        # "length" is the server saying the window or the output ceiling ran
        # out mid-answer. A reasoning model can spend all of it thinking and
        # end with no content, which otherwise reads as a model that chose
        # to say nothing.
        cut_off = msg.pop("_finish_reason", None) == "length"

        if not tc:
            if structured_step and _is_json_object(msg.get("content")):
                raise ConstrainedOutputError("json_as_text")
            if _answer_is_attempted_call(msg.get("content"), active_schema):
                # The evidence is in the answer, not in how the request was
                # phrased: the whole answer is a call object naming a tool that
                # was offered, with its arguments. That is a model missing its
                # own dialect, and it reads the same in every language.
                #
                # Not once per run, deliberately. A model that misses its own
                # dialect misses it again after the first tool result, and the
                # object leaking to the screen as the final answer is the very
                # failure this catches. Every correction costs a step, so the
                # step limit bounds it, and an object that comes back on the
                # correction turn itself raises instead of looping.
                correction_pending = True
                continue
            if require_change and not successful_changes and not correction_sent:
                correction_pending = True
                continue
            if require_change and _is_json_object(msg.get("content")):
                # The object is evidence that this was not legitimate prose
                # completion. Discard it and ask the endpoint to decode a fresh
                # object under the schema. We never execute or reinterpret the
                # loose object's fields.
                correction_pending = True
                continue
            msgs.append(msg)
            # Nothing streamed, the text was withheld while it streamed, or the
            # turn was not allowed to stream at all. All three mean the answer
            # has not reached the screen yet, and by here it is validated prose.
            if on_token and not shown_live and msg.get("content"):
                on_token(msg["content"])
            if verbose:
                print(f"[step {step}] FINAL ANSWER:\n{msg.get('content')}")
            return {"final": msg.get("content"), "calls": calls, "steps": step,
                    "cut_off": cut_off,
                    "usage": total_usage, "thinking_adjusted": thinking_adjusted,
                    "changing_calls": changing_calls,
                    "successful_changes": successful_changes}

        msgs.append(msg)

        for c in tc:
            name = c["function"]["name"]
            args = c["function"]["arguments"]
            if verbose:
                print(f"[step {step}] {call_via.upper()} TOOL_CALL -> {name}({args})")
            early_result = on_tool_before(name, args) if on_tool_before else None
            result = (early_result if isinstance(early_result, str)
                      else tools.execute(name, args))
            if verbose:
                print(f"           <- {result[:200]}")
            calls.append((name, args, result, call_via))
            changing = (is_changing_tool(name, args) if is_changing_tool
                        else name in CHANGING_TOOLS)
            if changing:
                changing_calls += 1
            if on_tool:
                on_tool(name, args, result, call_via)
            succeeded = False
            if changing:
                succeeded = (
                    changing_tool_succeeded(name, args, result)
                    if changing_tool_succeeded
                    else name in CHANGING_TOOLS and result.startswith("OK:")
                )
                if succeeded:
                    successful_changes += 1
            note = ("" if computer.active or (changing and succeeded) else
                    FAILED_CHANGE_NOTE if changing else READ_ONLY_RESULT_NOTE)
            model_result = result if not note else f"{result}\n\n{note}"
            answer = {"role": "tool", "tool_call_id": c.get("id", name),
                      "content": model_result}
            image = computer.take_image()
            if image:
                answer["_image"] = image
            msgs.append(answer)
            _forget_older_images(msgs)

    # The final answer is what the user reads, so it says what happened and what
    # to do about it. "(step limit reached)" read like a truncated answer or a
    # freeze, in English, on whatever screen the user had.
    return {"final": None, "step_limit": max_steps, "calls": calls,
            "steps": max_steps, "usage": total_usage,
            "thinking_adjusted": thinking_adjusted,
            "changing_calls": changing_calls,
            "successful_changes": successful_changes}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--model", default="qwen2.5-coder:3b")
    ap.add_argument("--no-tools", action="store_true",
                    help="do not send the schema (tests the prompt alone)")
    a = ap.parse_args()
    r = run(a.request, a.model, use_tools=not a.no_tools)
    print("\n=== SUMMARY ===")
    print(f"steps: {r['steps']}  calls: {len(r['calls'])}")
    for n, ar, res, via in r["calls"]:
        print(f"  [{via}] {n} {ar} -> {res[:80]}")
