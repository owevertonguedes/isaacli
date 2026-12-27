"""Surface the exceptions the normal flow deliberately absorbs.

isaacli absorbs some exceptions on purpose: probing a server that is not up
yet, reading an error body that may not be readable, asking git for a key the
host may not have configured. Absorbing them is correct. Losing them is not:
a layer that disappears in silence is worse than no layer, because we stop
looking for it.

Nothing here changes control flow. With debug off every call is a no-op; with
debug on the traceback goes to stderr and the caller still returns exactly
what it returned before. Each site reports the same cause once per run, so a
probe inside a retry loop cannot bury the terminal in forty identical
tracebacks. A different cause at the same site still shows, because a refused
key after a dropped connection is news and not a repetition.
"""
import os
import sys
import traceback

ENABLED = False
# site -> the causes it has already reported.
_reported = {}
# A loop whose text changes every time (an elapsed time, a random port) is still
# a loop, so a site stops here and says that it stopped.
MAX_CAUSES_PER_SITE = 10


def enable(active=True):
    """Turn reporting on. Also resets the memory of what was reported, so a test or a
    second run inside the same process starts from a clean slate."""
    global ENABLED
    ENABLED = bool(active)
    _reported.clear()


def enabled_from_environment():
    """ISAACLI_DEBUG covers the paths that run before argument parsing."""
    return os.environ.get("ISAACLI_DEBUG", "").strip().lower() in ("1", "true", "yes")


def _write(text):
    """Print one report. A full disk or a closed pipe loses the report, never the caller:
    this runs inside the handlers that were absorbing something else."""
    try:
        print(text, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _is_news(site, cause):
    """Whether this cause is new at this site and the site may still report."""
    if not ENABLED:
        return False
    seen = _reported.setdefault(site, set())
    if cause in seen or len(seen) > MAX_CAUSES_PER_SITE:
        return False
    seen.add(cause)
    if len(seen) > MAX_CAUSES_PER_SITE:
        _write(f"\n--- isaacli --debug: {site}: {MAX_CAUSES_PER_SITE} different "
               "causes shown, further ones from here are hidden")
        return False
    return True


def note(site, message):
    """Report something the flow did that the screen deliberately does not show.

    Same category as `swallowed`, without an exception: how a tool call was
    obtained, which strategy a step fell back on, a count that only matters to
    whoever is debugging. The screen by default shows the work and the errors
    that need action; this is neither. Same rule about repetition, so a
    note inside a loop cannot bury the terminal.
    """
    if not _is_news(site, str(message)):
        return
    _write(f"\n--- isaacli --debug: {site}: {message}")


def swallowed(site):
    """Call from inside an except block, naming the site that absorbs it."""
    if not _is_news(site, repr(sys.exc_info()[1])):
        return
    _write(f"\n--- isaacli --debug: exception absorbed at {site} ---\n"
           + traceback.format_exc().rstrip("\n"))
