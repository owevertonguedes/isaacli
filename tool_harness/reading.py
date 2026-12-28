"""Long text for a small window: one part of it at a time, or only what matches.

A page cut at the budget with no way to reach the rest is a page the model
cannot read, and it answers from what it got as if that were all of it.
"""
import context_budget


def parts(text, budget="web"):
    """How many parts this text takes under that budget, never less than one."""
    return max(1, -(-len(text) // context_budget.bytes_for(budget)))


def one_part(text, part, budget="web"):
    limit = context_budget.bytes_for(budget)
    return text[(part - 1) * limit:part * limit]


def wrong_part(part, of):
    return f"ERROR: this has {of} part(s), there is no part {part}"


def more(tool, part, of):
    """How to reach what was left out, or nothing when nothing was."""
    return "" if part >= of else (
        f"\n[... part {part} of {of}. {tool} with part={part + 1} reads on, and "
        "with find=\"words\" searches all of it ...]")


def holds(line, find):
    return all(word in line.lower() for word in find.lower().split())


def around(lines, find, budget="web"):
    """The lines with every one of these words, each with its two neighbours.

    Returns (text, whether some of it had to be left out).
    """
    limit, kept, room, last = context_budget.bytes_for(budget), [], 0, -1
    for index, line in enumerate(lines):
        if not holds(line, find):
            continue
        if kept and index - 1 > last + 1:
            kept.append("...")
        for spot in range(max(index - 1, last + 1, 0), min(index + 2, len(lines))):
            kept.append(lines[spot])
            room += len(lines[spot]) + 1
            last = spot
        if room > limit:
            break
    text = "\n".join(kept)
    return text[:limit], len(text) > limit


NOTHING = "Nothing on this page has the words {!r}. The page was searched to its end."
TOO_MANY = "\n[... there are more matches than fit here; use more specific words ...]"
