"""Command execution for isaacli, confined.

WHAT THIS PROTECTS, AND WHY IT NEEDED MORE THAN ONE LAYER
---------------------------------------------------------
`tools._safe()` confines a FILE PATH to a root. A shell command is not a path:
`rm -rf ~`, `curl | sh` and `git push` bypass that protection entirely. So there
are three layers here, and each one alone has a known hole:

1. NO SHELL FOR WHAT RUNS UNASKED. The command is split with shlex and handed
   straight to execve, so a command that never passed in front of a human has no
   pipe, no redirection, no `&&`, no `$(...)` and no glob. This kills the whole
   `curl | sh` family by construction rather than by list. Alone it is not
   enough: `python3 -c "..."` could still do anything.

2. ALLOWLIST, deliberately short. It decides what runs WITHOUT ASKING; it is not
   a ban list. It grows with use, not in anticipation. Alone it is not enough:
   an allowlist is a guessing game about dangerous arguments, and whoever writes
   the list always forgets one.

3. BWRAP, the only one that really counts, because it is the kernel saying no,
   not an `if` of ours. The whole filesystem read-only, and the working directory
   as the ONLY writable thing. Here `rm -rf /home/user` does not reach the user's
   real home.

If bwrap is not present on the machine, this module REFUSES to execute. Falling
back to the host "just to make it work" would turn the containment into theatre,
and security theatre is worse than none, because we stop looking.

CGROUP CEILINGS wrap the whole bwrap line in `systemd-run --user --scope`:
`MemoryMax` plus `MemorySwapMax=0` (measured on this machine: `MemoryMax` alone
is not a limit while swap exists, a hog survived 90s under it and swap absorbed
it; `MemorySwapMax=0` is what made it OOM-kill), `TasksMax` against a fork bomb,
and `CPUQuota`. This does not step aside on `authorized=True` either, for the
same reason bwrap does not: it is the kernel's accounting, not a policy of ours.
When `systemd-run` is missing, or has no user session to talk to (cron, a
container), the command still runs -- there is no host fallback to refuse to
here, unlike bwrap, because the command is still confined by layers 1-3 -- with
two weaker guards on memory in place of the ceiling: a limit per process, and a
watch that kills the command when the machine itself runs short. The output
carries a `NOTE:` saying so. A silent absence is worse than no limit, because we
stop looking for it. See `_cgroup_prefix` for the ceilings and the comment above it for where
the numbers come from.

A SECCOMP FILTER goes in through `--add-seccomp-fd`, denying the syscall
families no agent command has business calling: nested namespaces and mounts,
module and kexec control, the kernel keyring, NUMA and page migration, `bpf`,
`userfaultfd`, `ptrace` and `perf_event_open`. The first group is the one that
earns its place: measured on this machine, a process inside this jail could
call `unshare(CLONE_NEWUSER)` SUCCESSFULLY, and a fresh user namespace hands
back a full capability set inside itself, which is where a kernel-surface
attack starts. With the filter that call returns EPERM. Like bwrap and the
cgroup ceiling, it does not step aside on `authorized=True`. The filter is
x86_64-only and degrades to a `NOTE:`, never to silence, on another
architecture. It is assembled in `seccomp_filter.py`, which documents the deny-list
and the one hole it knowingly leaves (`clone3`).

WHAT `authorized=True` MEANS, AND WHY IT OVERRIDES EVERY `if` IN THIS FILE
--------------------------------------------------------------------------
It means a human read this exact command on screen and said yes. From that point
on, every refusal in `review()` steps aside: force-push, `gh` mutations, `find
-delete`, a program off the list, a program called by absolute path. Layer 2 and
the network are policy, and policy is a default for what the user did not look
at, never a ban on what they did.

The reason is not convenience, it is honesty about who owns the machine. Whoever
forks this runs their own repositories on their own hardware; a rule of ours that
says "no, not even if you insist" does not protect them, it just makes the agent
useless at the moment they needed it and sends them to a plain terminal, outside
any sandbox at all. And it is a veto they cannot see: the command runs, fails for
a reason unrelated to what they decided, and they end up debugging our policy
instead of their task.

Shell syntax steps aside too. An approved `ls && rm build/` runs through `sh -c`
inside the jail. The string handed to the shell is character for character the
string the user read on screen, so nothing is smuggled in; and anyone who
approved `python3 -c "..."` could already do everything a pipe does. Layer 1
guards a review that never happened, not one that did. This is also what Claude
Code and Codex do: a real shell, gated by approval and by an OS-level sandbox,
because the parser was never the thing keeping anyone safe.

What does NOT step aside, because it is the only thing here that is not an
opinion: BWRAP (layer 3), the cgroup ceiling and the seccomp filter. Approval
never widens what is writable, network or no network, shell or no shell. That is
the kernel, and it is why a shell inside this jail is not the same animal as a
shell on the host.

THE NETWORK ALSO FOLLOWS THE HUMAN DECISION. An approved command runs with
`--share-net`; otherwise `git clone` dies on "Could not resolve host", which
reads as a broken tool rather than as anyone's decision. What is never shown is
never online: commands that run automatically keep the network shut, and `git
push` plus read-only `gh` queries get it through their own narrow exception. See
`_needs_network`.

THE USER'S OWN TOOLCHAIN IS REACHABLE, READ-ONLY, AND THE CRITERION IS THEIR
PATH. An agent that cannot run `cargo test` or `yarn test` cannot verify the fix
it just wrote, and that is the difference between changing a file and fixing a
bug. Measured in task 036: `cargo: command not found` and `yarn: command not
found` on a machine that had both, while a system-installed `node` worked,
because /usr was mounted and the home was not. So the rule is "what the user can
run in their own terminal, this jail can run too, read-only", with the user's
PATH as the declaration and no list of tool names anywhere. See
`_toolchain_mounts` for the mounting and `_mountable` for every refusal.
Mounting the whole home was never on the table: it would hand the model API
keys, cloud credentials and isaacli's own configuration.

WHICH PATH, because there is more than one, and the difference was invisible.
`os.environ["PATH"]` is the PATH of whoever STARTED isaacli, and that is the
login shell's only when isaacli was started from a terminal. From a `.desktop`
file or a systemd user unit it is the system minimum, so the home toolchain
silently left the jail: measured on 2026-08-23, zero mounts against fifteen,
with `bun` answering `No such file or directory` inside where the terminal
answers `1.3.14`, and nothing anywhere reporting a problem, because nothing had
failed. So the login shell is read ONCE per session (`_login_shell_path`) and
UNITED with the process PATH, never substituted for it, since a terminal or a
`direnv` already put the right thing in front. Failing to read it is a normal
state, not an error, and it comes back as a one-time `NOTE:` rather than as
silence. This is what Claude Code does with its shell snapshots, and it is the
only place isaacli takes a PATH from outside its own process. See task 052.

THE ENVIRONMENT IS BUILT FROM NOTHING, not filtered. `--clearenv` drops
everything isaacli inherited and only the variables set explicitly below survive.
Until this was added the filesystem was closed to credentials while the
environment was wide open: measured on this machine, a key exported in the shell
that started isaacli was readable inside the jail with one `python3 -c`.

HOME is still the working directory, never the real home: no private key or HTTPS
credential of the user is mounted inside the sandbox. Authentication goes through
the ssh-agent SOCKET (`SSH_AUTH_SOCK`), which only signs challenges: there is no
operation that lets `cat`/`python3` read the private key through it.

The counterpart of all this is the approval prompt itself: it has to say when a
command is destructive (`cli._destructive_command`), because approval that became
a reflex is not a decision. The lever belongs to the user; our job is to make
sure they see what they are pulling.

PROCESS NOTE: whoever writes the jail cannot be whoever already proved they do
not respect the jail. That is why the tests in `check_execution.py` try to
actually ESCAPE (write outside, open the network, delete the home) instead of
merely confirming that the refusal message showed up.
"""
import functools
import os
import platform
import re
import shlex
import shutil
import signal
import site
import subprocess
import time
from pathlib import Path

# Not named `seccomp`: that is the module name the system `python3-seccomp`
# package installs, and shadowing it would depend on sys.path ordering.
import context_budget
import debug
import seccomp_filter

TIMEOUT_SECONDS = 60        # ceiling per command
OUTPUT_LIMIT = context_budget.CEILINGS["command_output"]  # absolute ceiling; the
# effective cut is this command's share of the window the turn runs in, taken
# before the output goes back to the model rather than after it was built.

# cgroup ceilings via `systemd-run --user --scope`. MemorySwapMax=0 is not
# decorative: MemoryMax alone is not a limit while swap exists (measured on
# this machine: a memory hog under MemoryMax alone survived 90s because swap
# absorbed it; adding
# MemorySwapMax=0 is what made it OOM-kill). TasksMax stops a fork bomb; a
# generous ceiling still blocks one because a fork bomb is exponential, not
# linear. CPUQuota leaves the rest of the machine usable while a command runs.
CGROUP_MEMORY_MAX = "4G"
CGROUP_MEMORY_SWAP_MAX = "0"
CGROUP_TASKS_MAX = "256"
CGROUP_CPU_QUOTA = "800%"

# Without the cgroup, free memory is read this often while a command runs.
MEMORY_WATCH_SECONDS = 0.2

# What a shell would act on, looked for outside quotes: an operator, a second
# line, a substitution, a variable, or a variable set for one command.
QUOTED = re.compile(r"""\\.|'[^']*'|"(?:\\.|[^"\\])*\"""", re.S)
SHELL_SYNTAX = re.compile(r"[();<>|&]+|`|\$[\w({]|\n|^\w+=")
GLOB = re.compile(r"[*?\[]|(?:^|\s)~")

# Deliberately short. Every entry needs a reason to be here.
ALLOWED = {
    "ls", "cat", "head", "tail", "wc", "grep", "find",
    "python3", "pytest", "git", "gh",
}

# Read-only git plus add/commit/push. commit is local, no risk. push is the only
# subcommand that opens the network (see `_needs_network`) -- and even then only
# for push itself, never for the other commands in the list (python3, pytest and
# so on stay 100% offline).
GIT_ALLOWED = {"status", "diff", "log", "show", "branch", "add", "commit", "push"}

# GitHub queries that do not change remote state: these are the ones that run
# without asking. Anything else (`gh api`, `gh pr create`, workflows) is shown to
# the user first and runs if they approve it.
GH_ALLOWED = {
    ("issue", "view"), ("pr", "view"), ("repo", "view"),
    ("release", "view"), ("run", "view"),
    ("auth", "status"),
    ("search", "issues"), ("search", "prs"), ("search", "repos"),
    ("search", "commits"),
}
GH_FORBIDDEN_FLAGS = {"--web", "--show-token"}

# A push that rewrites or deletes remote history destroys other people's work.
# That is why it never runs unasked, not why it is banned: it is the user's
# repository, and the approval prompt flags it as destructive. The flags are the
# ones that CANNOT do that, because git has too many spellings of the ones that
# can (`-uf`, `--force-w`, `--force-with-lease=x`, `--mirror`, `-d`) to list.
PUSH_SAFE_FLAGS = set(
    "-u --set-upstream -v --verbose -q --quiet --progress -n --dry-run "
    "--porcelain --tags --follow-tags --atomic --all".split())

# The user's public known_hosts path (server public keys only, nothing secret) --
# lets ssh validate the host without needing an interactive TTY for the "yes/no"
# on the first connection.
KNOWN_HOSTS_HOST = Path.home() / ".ssh" / "known_hosts"
GH_CONFIG_HOST = Path(os.environ.get("GH_CONFIG_DIR", Path.home() / ".config" / "gh"))


class Denied(Exception):
    """Command blocked before running. The message goes raw to the model and the screen."""


class LineDenied(Denied):
    """Refused for what this line does, whatever program it starts with."""


def _git_config(key, root):
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "config", "--get", key],
            capture_output=True, text=True, timeout=3, check=False,
        )
    except Exception:
        debug.swallowed("execution._git_config")
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def _git_identity(root):
    """The identity git would use in `root`, without exposing the real HOME.

    Asked of the repository, not of the global file: what is exported to the
    jail wins over the repository's own configuration, so a project with its own
    name and address was getting commits signed with the global ones.
    """
    name = _git_config("user.name", root) or os.environ.get("USER") or "Isaac"
    email = _git_config("user.email", root) or f"{name.lower().replace(' ', '.')}@localhost"
    return name, email


def _system_binaries():
    """Where the executables live on this distro. Fedora uses /usr plus symlinks."""
    real, links = [], []
    for path in ("/usr", "/etc"):
        if os.path.isdir(path):
            real.append(path)
    for link in ("/bin", "/sbin", "/lib", "/lib64"):
        if os.path.islink(link):
            links.append((os.readlink(link), link))
        elif os.path.isdir(link):
            real.append(link)
    return real, links


# Directory names that hold a program's own runtime files next to its `bin`.
# Used only to decide where an executable's install tree starts, never to guess
# that a tool exists.
LAUNCHER_DIRS = ("bin", "sbin", "libexec")

# The subdirectories of an install prefix that a program needs at runtime. This
# is a list of LAYOUT names, never of tool names: it says what part of a tree
# comes along, not which tools exist. The first eight are the ordinary
# prefix layout; `node_modules` is where a JavaScript CLI keeps the code it
# actually runs; `toolchains` is where rustup keeps the compilers that the
# proxies in its `bin` exec. Everything else stays out, which is what keeps a
# `src`, a `.git` or a credentials directory from riding in behind a `bin`.
RUNTIME_LAYOUT_DIRS = frozenset({
    "bin", "sbin", "lib", "lib64", "libexec", "share", "include", "etc",
    "node_modules", "toolchains",
})

# Names the jail sets itself. A variable of the user's with one of these names
# never rides along, whatever its value, so forwarding cannot overwrite the
# identity, the working directory or the search path the jail decided on.
# PYTHONPATH is on the list for the same reason PATH is: the jail computes it
# from the one directory it decided to mount for imports, and a value inherited
# from outside would point at directories that do not exist in here.
JAIL_OWNED_ENV = frozenset({
    "PATH", "PYTHONPATH", "HOME", "PWD", "SSH_AUTH_SOCK", "GIT_SSH_COMMAND",
    "GH_CONFIG_DIR", "GH_PAGER", "PAGER",
    "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL",
    "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL",
})


# The one thing PATH cannot reveal: a launcher that decides AT RUNTIME which
# real binary to exec, out of a store that is not next to it and is not on
# anyone's PATH. `~/.cargo/bin/cargo` is a rustup proxy; the compiler it runs
# lives under RUSTUP_HOME (`~/.rustup` by default). Mount the proxy alone and
# cargo starts and then says it "could not choose a version of cargo to run",
# which is the same dead end the task set out to remove.
#
# Each entry is (marker executable, variable, default home under $HOME) and
# needs all three things to earn its place: a marker that is DETECTED in a
# mounted bin directory rather than a tool name guessed at, a home that stores
# compilers and not credentials, and this comment saying why. It is deliberately
# not a list of "supported toolchains": everything else is reached by PATH.
LAUNCHER_HOMES = (
    ("rustup", "RUSTUP_HOME", ".rustup"),
)


# Not a refusal like the others: the directory is fine, it is simply reachable
# already, through /usr or through a mount an earlier PATH entry brought in. It
# still belongs on the jail's PATH, or a tool would be mounted and unreachable
# by name, which is the exact failure this whole mechanism exists to remove.
ALREADY_COVERED = "already covered by another mount"


def _xdg_base_dirs(home):
    """The XDG base directories themselves, which are never mounted.

    This is where credentials live: isaacli's own `config.json` and
    `secrets.json`, the Kaggle account folders, and whatever else the user's
    programs keep there. A SUBDIRECTORY of one of these is a different matter --
    fnm keeps its node versions under the data directory, and that is exactly
    the kind of thing this whole mechanism exists to reach -- so only the bases
    are refused, not everything under them.
    """
    bases = {
        os.environ.get("XDG_CONFIG_HOME", home / ".config"),
        os.environ.get("XDG_DATA_HOME", home / ".local" / "share"),
        os.environ.get("XDG_STATE_HOME", home / ".local" / "state"),
        os.environ.get("XDG_CACHE_HOME", home / ".cache"),
        home / ".local",
    }
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        bases.add(runtime)
    # Resolved, because the comparison is against resolved paths: a `~/.config`
    # that is itself a symlink into another disk would otherwise match nothing
    # and stop being refused.
    return {Path(os.path.realpath(base)) for base in bases}


def _mountable(path, home, xdg_bases, root, already):
    """Whether this directory may be mounted read-only into the jail.

    Every refusal here is a place the sandbox would otherwise widen past what
    "the user's toolchain" means. Returns the REASON when it refuses, so the
    caller can put it on `--debug` instead of dropping it in silence.
    """
    # Every guard below compares paths, so they all have to run on the RESOLVED
    # path: `--ro-bind` follows a symlinked source, so a PATH entry that is a
    # link to the home would otherwise pass every check here (it is not equal to
    # the home, not an XDG base) and then mount the home anyway. The caller
    # mounts what this function was given, so callers resolve first and this
    # refuses anything unresolved rather than trusting them.
    if not path.is_absolute():
        return "not an absolute path"
    if path != Path(os.path.realpath(path)):
        return "a symlink, and what it points at is judged instead"
    if not path.is_dir():
        return "not a directory"
    if path == Path("/") or path == home or path in home.parents:
        # The whole point of the task this comes from: mounting the home brings
        # API keys, cloud credentials, shell history and isaacli's own
        # configuration into the model's reach. A PATH entry pointing at the
        # home is not a toolchain, it is the home.
        return "the home directory or an ancestor of it"
    if path in xdg_bases:
        return "an XDG base directory, which is where credentials live"
    if path == root or root in path.parents or path in root.parents:
        # Already mounted, and writable. Mounting it again read-only would
        # shadow the one directory the model is supposed to be able to write.
        return "inside the workspace, which is already mounted"
    if any(path == mount or mount in path.parents for mount in already):
        return ALREADY_COVERED
    if (path / ".git").exists():
        # A git checkout is somebody's project, not a toolchain. This is not
        # hypothetical: on this machine `~/.local/bin/isaacli` is a symlink into
        # the isaacli checkout, so following it would have mounted the whole
        # repository read-only, session logs included, because a launcher
        # happens to live there. A tool installed as a symlink out of a checkout
        # stays unreachable, and says so through the not-found note.
        return "a git checkout, which is a project and not a toolchain"
    return None


def _argument_budget():
    """How many bytes of mount arguments the bwrap line may carry.

    Not an invented number: it comes from the kernel's own `ARG_MAX` on this
    machine, and only a quarter of it is spent here so the command itself, the
    environment and the rest of the jail's options keep room. It exists because
    the failure it prevents is total: a PATH long enough to overflow the
    argument list makes `Popen` raise for EVERY command, not just for the tool
    that needed the last mount.
    """
    try:
        arg_max = os.sysconf("SC_ARG_MAX")
    except (ValueError, OSError):
        debug.swallowed("execution._argument_budget")
        arg_max = 0
    if not arg_max or arg_max < 0:
        arg_max = 128 * 1024        # POSIX floor, when the system will not say
    return arg_max // 4


def _over_argument_budget(binds, budget):
    """Whether the mounts decided so far already fill the argument budget."""
    # Three arguments per mount: --ro-bind-try, source, destination.
    return sum(len(str(path)) * 2 + 16 for path in binds) >= budget


def _executables_in(directory):
    """The regular executable files directly in this directory, resolved later.

    A directory with none of them is not a place programs are run from, whatever
    the user's PATH says, and the caller refuses to mount it on that basis. A
    broken symlink, an unreadable entry or a directory that vanished answers
    "none" rather than raising, and says so on --debug.
    """
    found = []
    try:
        entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
    except OSError:
        debug.swallowed("execution._executables_in")
        return found
    for entry in entries:
        try:
            if entry.is_file() and os.access(entry.path, os.X_OK):
                found.append(entry.path)
        except OSError:
            debug.swallowed("execution._executables_in.entry")
    return found


def _install_tree(executable, home, xdg_bases, root, already):
    """The directories an executable needs, once its symlinks are resolved.

    A toolchain on PATH is almost never a plain file: `~/.local/bin/node` is a
    symlink into `~/.local/share/fnm/node-versions/v22.22.2/installation/bin/node`,
    and mounting only the directory holding the symlink gives the jail a
    dangling link. So the link is followed, and the tree the real binary lives
    in comes too.

    What comes is the directory holding the binary plus, when that directory is
    a `bin`/`sbin`/`libexec`, the SUBDIRECTORIES of its parent -- `lib`,
    `share`, `include` and whatever else that tool keeps -- and never the parent
    itself. That distinction is the point: a tool home keeps its credentials in
    a loose file at the top (`~/.cargo/credentials.toml` is the crates.io
    token), and mounting only the subdirectories leaves every such file outside.
    """
    found = []
    holder = Path(os.path.realpath(executable)).parent
    if _mountable(holder, home, xdg_bases, root, already) is None:
        found.append(holder)
    if holder.name in LAUNCHER_DIRS:
        parent = holder.parent
        if _mountable(parent, home, xdg_bases, root, already) is None:
            try:
                siblings = sorted(entry.path for entry in os.scandir(parent)
                                  if entry.is_dir()
                                  and entry.name in RUNTIME_LAYOUT_DIRS)
            except OSError:
                debug.swallowed("execution._install_tree")
                siblings = []
            for sibling in siblings:
                candidate = Path(os.path.realpath(sibling))
                if _mountable(candidate, home, xdg_bases, root,
                              already + found) is None:
                    found.append(candidate)
    return found


# How long the login shell gets to answer, and where the number comes from:
# measured on this machine on 2026-08-23, `bash -lc` with the user's real
# profile answered in 0.19s. The ceiling is deliberately about twenty-five times
# that, because it is not a performance budget, it is the guard against a
# profile that blocks forever (a prompt, a `read`, a network call in a dotfile)
# taking the whole session's first command with it. Going past it is not an
# error, it is the failure path: the process PATH is kept and the note says so.
LOGIN_SHELL_TIMEOUT_SECONDS = 5.0

# The profile prints whatever the user's dotfiles print: banners, fortunes, a
# version check. So the answer is not "the shell's stdout", it is the last line
# carrying this marker, and everything else on the way is noise that goes to
# --debug. Without it a `neofetch` in `.bashrc` would become the PATH.
LOGIN_SHELL_MARKER = "__isaacli_path__"
LOGIN_SHELL_SCRIPT = f'printf "\\n{LOGIN_SHELL_MARKER}%s\\n" "$PATH"'

# Where a mounted directory came from, for --debug. Not decoration: the whole
# defect this mechanism exists to fix was invisible because nothing said which
# PATH was being read.
FROM_PROCESS = "the PATH isaacli was started with"
FROM_SNAPSHOT = "the login shell's PATH"

# Resolved once per session and reused, which is what the industry does: Claude
# Code reads the login shell once at startup and freezes the result in
# `~/.claude/shell-snapshots/`. Re-reading it per command would run the user's
# profile dozens of times per session.
_PATH_SNAPSHOT = None           # None = not resolved yet; else (dirs, failure)
_SNAPSHOT_NOTE_SHOWN = False


def reset_path_snapshot():
    """Forget the session's snapshot, so the next command resolves PATH again.

    Exists because the snapshot is deliberately session-wide: without a way to
    drop it, a check could only ever measure the first environment it saw. The
    checks are its only callers, and that is the whole of it: nothing in the
    program drops the snapshot, because nothing in a session changes the login
    shell it was read from.
    """
    global _PATH_SNAPSHOT, _SNAPSHOT_NOTE_SHOWN
    _PATH_SNAPSHOT = None
    _SNAPSHOT_NOTE_SHOWN = False


def _login_shell():
    """The shell to ask, or (None, reason).

    `$SHELL` first, because that is the shell whose profile actually defines
    this user's PATH, and only then the usual fallbacks. Each candidate is
    checked for being an absolute, executable file rather than trusted: `$SHELL`
    is inherited, and a launcher can hand over a stale or empty one.
    """
    candidates = [os.environ.get("SHELL"), shutil.which("bash"), "/bin/sh"]
    tried = []
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_absolute():
            tried.append(f"{candidate} (not an absolute path)")
            continue
        try:
            usable = path.is_file() and os.access(path, os.X_OK)
        except OSError:
            debug.swallowed("execution._login_shell")
            usable = False
        if usable:
            return str(path), None
        tried.append(f"{candidate} (not an executable file)")
    return None, f"no usable login shell: {'; '.join(tried) or 'none offered'}"


def _read_login_shell_path():
    """Run the user's login shell once and return (dirs, failure reason).

    THIS EXECUTES THE USER'S PROFILE, and that is the deliberate trade decided
    in task 052. The reason it is acceptable is the same reason it is acceptable
    in Claude Code, whose shell snapshots were read on this machine to settle the
    question: the profile is the user's own, it runs with their privileges, and
    it already runs in every terminal they open. It is NOT
    acceptable to extend this to a PATH coming from anywhere else -- a config
    file, an environment variable set by a third party, a repository -- and this
    function is the only place a PATH is ever obtained from outside the process.

    Nothing here is fatal. A shell that is missing, refuses `-lc`, hangs, or
    prints no marker is a NORMAL state: it returns a reason, the caller keeps
    the process PATH, and the reason reaches the user through the note in
    `_path_snapshot_note` instead of disappearing.
    """
    shell, refusal = _login_shell()
    if shell is None:
        return [], refusal
    proc = None
    try:
        proc = subprocess.Popen(
            [shell, "-lc", LOGIN_SHELL_SCRIPT],
            stdin=subprocess.DEVNULL,     # a profile that reads must not hang
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            # Its own process group, so the kill below reaches whatever the
            # profile spawned and not just the shell: a `wait` without a `kill`
            # is how a timeout turns into a hung process.
            start_new_session=True,
        )
        out, err = proc.communicate(timeout=LOGIN_SHELL_TIMEOUT_SECONDS)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.communicate(timeout=5)
        except (OSError, subprocess.SubprocessError):
            debug.swallowed("execution._read_login_shell_path.kill")
        return [], (f"{shell} -lc did not answer within "
                    f"{LOGIN_SHELL_TIMEOUT_SECONDS:g}s")
    except OSError as e:
        debug.swallowed("execution._read_login_shell_path")
        return [], f"{shell} could not be started ({e})"

    marked = [line for line in out.splitlines()
              if line.startswith(LOGIN_SHELL_MARKER)]
    if not marked:
        return [], (f"{shell} -lc printed no PATH (exit code {code})")
    value = marked[-1][len(LOGIN_SHELL_MARKER):]
    dirs = [entry for entry in value.split(os.pathsep) if entry]
    if not dirs:
        return [], f"{shell} -lc reported an empty PATH"
    debug.note("execution.login_shell",
               f"read the PATH from {shell} -lc: {len(dirs)} directories"
               f"{' | its stderr: ' + err.strip() if err.strip() else ''}")
    return dirs, None


def _login_shell_path():
    """The snapshot, read at most once per session. Returns (dirs, failure)."""
    global _PATH_SNAPSHOT
    if _PATH_SNAPSHOT is None:
        _PATH_SNAPSHOT = _read_login_shell_path()
    return _PATH_SNAPSHOT


def _process_path_entries():
    """The PATH of the process that started isaacli, in order, without blanks."""
    return [entry for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry]


def _path_entries():
    """Every directory the jail may reach, in order, each with where it came from.

    UNION, never replacement, and the process PATH goes FIRST. Whoever started
    isaacli from a terminal already has the right PATH, and a `direnv` or a
    `nix develop` that put a project toolchain in front of the login one must
    keep that precedence: the snapshot only adds back what a launcher dropped.

    An empty element means the current directory in POSIX PATH semantics, and a
    relative one means a directory under it. The jail has no business mounting
    whatever directory isaacli happens to be running in, and both would be made
    absolute by `os.path.realpath` before any guard in `_mountable` could object
    to them, so both are dropped here and named on `--debug`.
    """
    ordered = []
    seen = set()
    dropped = []
    snapshot, _failure = _login_shell_path()
    for entry, origin in ([(entry, FROM_PROCESS) for entry in _process_path_entries()]
                          + [(entry, FROM_SNAPSHOT) for entry in snapshot]):
        if entry in seen:
            continue
        seen.add(entry)
        if not os.path.isabs(entry):
            dropped.append(f"{entry} (a relative PATH entry, which would mean a "
                           f"directory under isaacli's own working directory; "
                           f"from {origin})")
            continue
        ordered.append((entry, origin))
    if dropped:
        debug.note("execution.path_entries",
                   f"dropped before the mount policy: {'; '.join(dropped)}")
    return ordered


def _search_path():
    """The PATH string the jail will actually have, for `shutil.which` to search.

    The not-found note used to search only `os.environ["PATH"]`, which stopped
    being the truth the moment the snapshot started adding directories: it would
    have told the model a tool was "not on the PATH" while the jail was mounting
    the very directory holding it.
    """
    return os.pathsep.join(entry for entry, _origin in _path_entries())


def _path_looks_like_a_launcher(home):
    """Whether the process PATH holds nothing of the user's own.

    This is the shape a `.desktop` file or a systemd user unit hands over, and
    it is the case where losing the snapshot actually costs the user their
    toolchain. When the process PATH already reaches into the home, a snapshot
    that could not be read changes nothing anyone would notice, and a note about
    it would be noise on every session with an unusual shell.
    """
    for entry in _process_path_entries():
        try:
            resolved = Path(os.path.realpath(entry))
        except OSError:
            debug.swallowed("execution._path_looks_like_a_launcher")
            continue
        if home == resolved or home in resolved.parents:
            return False
    return True


def _path_snapshot_note():
    """One NOTE, once per session, when the toolchain may be out of reach.

    This is option 2 of task 052 turned into the FAILURE PATH of option 3. The
    defect being fixed is not that the toolchain is missing, it is that it went
    missing IN SILENCE: mounting nothing looks exactly like mounting everything
    from the outside, and the user only ever found out by watching the same
    repository work from a terminal and fail from an icon.

    Deliberately quiet in the case that is merely unusual: it speaks only when
    the login shell could not be read AND the process PATH holds nothing of the
    user's own, which is the combination that actually costs them the toolchain.
    """
    global _SNAPSHOT_NOTE_SHOWN
    _dirs, failure = _login_shell_path()
    if failure is None or _SNAPSHOT_NOTE_SHOWN:
        return []
    try:
        home = Path(os.path.realpath(Path.home()))
    except (OSError, RuntimeError):
        debug.swallowed("execution._path_snapshot_note")
        return []
    if not _path_looks_like_a_launcher(home):
        debug.note("execution.snapshot_note",
                   f"the login shell PATH could not be read ({failure}), and no "
                   f"note was shown because the process PATH already reaches "
                   f"the user's home")
        return []
    _SNAPSHOT_NOTE_SHOWN = True
    return [
        f"NOTE: isaacli was started with a PATH that holds no directory of the "
        f"user's own, which is what a desktop launcher or a systemd user unit "
        f"hands over, and the user's login shell could not be read to recover "
        f"the rest ({failure}). Tools installed under the home (cargo, bun, "
        f"fnm/node, uv, pyenv) are therefore NOT reachable inside the sandbox, "
        f"even though they work in the user's terminal. Say so if a tool is "
        f"missing: starting isaacli from a terminal fixes it. Do not conclude "
        f"the machine does not have the tool."
    ]


def _user_site_packages():
    """Where `pip install --user` puts the modules this interpreter imports.

    PATH cannot reveal this one. A Python tool installed for the user is two
    separate things in two separate places: a launcher in `~/.local/bin`, which
    the PATH walk above already mounts, and the package itself under
    `~/.local/lib/pythonX.Y/site-packages`, which is on nobody's PATH and holds
    no executable, so every rule in `_toolchain_mounts` correctly declines it.
    The result was a launcher that starts and then cannot import itself.

    Measured on 2026-09-08, with the module installed for the user and readable
    in the user's own terminal:

        $ python3 -c "import aiohttp; print(aiohttp.__version__)"
        ModuleNotFoundError: No module named 'aiohttp'

    That is the criterion of this whole module ("what the user can run in their
    own terminal, this jail can run too") failing, and it is why the check that
    runs pytest under the seccomp filter could only ever be skipped: install
    pytest and the assertion went red, on the mount policy rather than on the
    filter it was written to test.

    The declaration is Python's own, `site.getusersitepackages()`, not a path
    spelled out here: the version component moves with every interpreter
    upgrade. It is the interpreter isaacli itself runs under, which is the
    system `python3` the jail resolves; a pyenv or uv interpreter that came in
    from PATH carries its own site-packages inside the install tree already
    mounted behind it.

    Returns the directory, or None when there is none to mount.
    """
    try:
        user_site = site.getusersitepackages()
    except Exception:
        # Not a shape anyone has seen; a virtualenv without the user site
        # configured is the plausible one. It costs the mount, not the jail.
        debug.swallowed("execution._user_site_packages")
        return None
    if not user_site:
        return None
    # `getusersitepackages` answers with a string on every interpreter here, but
    # it is documented to be able to answer with a list of them.
    if isinstance(user_site, (list, tuple)):
        user_site = user_site[0] if user_site else ""
    if not user_site:
        return None
    resolved = Path(os.path.realpath(user_site))
    return resolved if resolved.is_dir() else None


def _toolchain_mounts(root):
    """Read-only mounts that let the jail run the toolchain the user has.

    THE CRITERION, and it is the whole policy: what the user can run in their
    own terminal, this jail can run too, read-only -- and nothing else of the
    home comes with it. The declaration is the user's own PATH, because that is
    the one place where "the tools I use" is already written down, by rustup, by
    fnm, by pyenv, by bun, by the user's own dotfiles. Nothing is guessed from a
    list of tool names, so a toolchain nobody here has heard of works the same
    way, and nothing is mounted because a name matched.

    Without this, an agent cannot run the test of the project it just edited,
    which is what separates "I changed a file" from "I fixed the bug". Measured
    in task 036: `cargo: command not found` and `yarn: command not found` on a
    machine that had both, while the system-installed `node` worked, so the
    behaviour already varied with where the tool happened to live.

    What it costs, stated plainly: the model can READ the executables and
    runtime files of every tool on the user's PATH. It cannot write to them
    (`--ro-bind`), and it cannot reach the home, the XDG base directories, the
    user's projects, `.ssh`, or a loose file at the top of a tool home. The
    residual risk is a user who puts a directory holding secrets on their own
    PATH; the refusals in `_mountable` cover the shapes that actually occur, and
    everything refused is named on `--debug` rather than dropped silently.

    Returns (binds, path_dirs, env_pass).
    """
    # Resolved for the same reason the PATH entries are: every guard compares
    # paths, and a home reached through a symlink would match none of them.
    home = Path(os.path.realpath(Path.home()))
    xdg_bases = _xdg_base_dirs(home)
    binds, path_dirs, mounted, refused, origins = [], [], [], [], []
    forced_env = {}
    # What `build_bwrap` already mounts: /usr, /etc and the /bin, /lib, /sbin
    # symlinks into them. Kept separate from `mounted` because it decides
    # COVERAGE, not forwarding: a system directory is reachable without us, and
    # re-binding it would be noise at best and a shadowed symlink at worst.
    real, links = _system_binaries()
    system = [Path(path) for path in real] + [Path(link) for _, link in links]
    budget = _argument_budget()

    for entry, origin in _path_entries():
        # Resolved before anything is decided about it: the guards compare
        # paths, and a symlink would slip past comparisons that the target
        # fails. The resolved path is also what goes on the jail's PATH, since
        # the link itself does not exist in there.
        directory = Path(os.path.realpath(entry))
        refusal = _mountable(directory, home, xdg_bases, root, system + mounted)
        if refusal == ALREADY_COVERED:
            if str(directory) not in path_dirs:
                path_dirs.append(str(directory))
            continue
        if refusal is not None:
            # Aggregated into a single note below: `debug.note` has a ceiling of
            # causes per site, so one call per refusal could hide the last ones,
            # which is the silence this project refuses.
            refused.append(f"{directory} ({refusal}; from {origin})")
            continue
        # A directory earns its mount by holding executables. This is the guard
        # that a list of forbidden places would never have got right: caught by
        # the mount-policy check with `~/.ssh` on the PATH, which every refusal
        # above happily allowed, since it is not the home, not an XDG base and
        # not a checkout. A directory of private keys holds no executable, and a
        # toolchain directory holds nothing else.
        executables = _executables_in(directory)
        if not executables:
            refused.append(f"{directory} (no executable in it, so it is not a "
                           f"toolchain directory; from {origin})")
            continue
        if _over_argument_budget(binds, budget):
            refused.append(f"{directory} (the bwrap argument list would go past "
                           f"the kernel's limit; from {origin})")
            break
        binds.append(directory)
        mounted.append(directory)
        path_dirs.append(str(directory))
        origins.append(f"{directory} <- {origin}")
        for marker, variable, default in LAUNCHER_HOMES:
            probe = directory / marker
            try:
                if not (probe.is_file() and os.access(probe, os.X_OK)):
                    continue
            except OSError:
                debug.swallowed("execution._toolchain_mounts.launcher")
                continue
            store = Path(os.path.realpath(
                os.environ.get(variable) or (home / default)))
            refusal = _mountable(store, home, xdg_bases, root, system + mounted)
            if refusal is not None:
                refused.append(f"{store} ({refusal})")
                continue
            binds.append(store)
            mounted.append(store)
            # Set explicitly, not merely forwarded: HOME inside the jail is the
            # workspace, so the launcher's default of $HOME/<default> would
            # point at a directory that does not exist in here.
            forced_env[variable] = str(store)
        # Follow those executables into their install trees, which is what makes
        # a symlinked toolchain work instead of arriving as a dangling link.
        for item in executables:
            if _over_argument_budget(binds, budget):
                refused.append("further install trees (the bwrap argument list "
                               "would go past the kernel's limit)")
                break
            for tree in _install_tree(item, home, xdg_bases, root,
                                      system + mounted):
                binds.append(tree)
                mounted.append(tree)

    # The one import directory PATH cannot declare. Mounted last so that every
    # `_mountable` guard sees the toolchain mounts already decided, and refused
    # by the same rules as everything else rather than by an exception for it.
    user_site = _user_site_packages()
    python_path = None
    if user_site is None:
        refused.append("the user site-packages directory (there is none)")
    else:
        refusal = _mountable(user_site, home, xdg_bases, root, system + mounted)
        if refusal == ALREADY_COVERED:
            # Reachable already, but still has to be NAMED: HOME inside the jail
            # is the workspace, so the interpreter computes a user site that
            # does not exist and never adds this one to sys.path on its own.
            python_path = str(user_site)
        elif refusal is not None:
            refused.append(f"{user_site} ({refusal}; the user site-packages "
                           f"directory)")
        elif _over_argument_budget(binds, budget):
            refused.append("the user site-packages directory (the bwrap "
                           "argument list would go past the kernel's limit)")
        else:
            binds.append(user_site)
            mounted.append(user_site)
            python_path = str(user_site)

    # A variable rides along only when its value IS one of the directories we
    # just mounted. That is what makes forwarding safe without a list of names:
    # `RUSTUP_HOME` pointing at a mounted toolchain gets through, and a secret
    # never can, because a secret is not the path of a directory in this jail.
    mounted_paths = {str(path) for path in mounted}
    env_pass = dict(forced_env)
    for name, value in os.environ.items():
        if name in JAIL_OWNED_ENV:
            continue
        if value in mounted_paths:
            env_pass[name] = value
    if python_path is not None:
        # Set after the forwarding loop, and PYTHONPATH is jail-owned, so this
        # is the only thing that can decide it.
        env_pass["PYTHONPATH"] = python_path

    snapshot_dirs, snapshot_failure = _login_shell_path()
    snapshot_state = (snapshot_failure if snapshot_failure
                      else f"{len(snapshot_dirs)} directories read")
    # A PATH directory carries the origin that put it there; a directory pulled
    # in behind one (an install tree, a launcher home) carries the PATH entry it
    # came with, which is the only honest answer for it.
    # The user site-packages directory came from the interpreter, not from a
    # PATH entry, so it is named on its own rather than counted among the trees
    # carried in behind an executable.
    from_path = {origin.split(" <- ")[0] for origin in origins}
    from_path.add(python_path)
    carried = [str(path) for path in binds if str(path) not in from_path]
    debug.note("execution.toolchain",
               f"login shell PATH: {snapshot_state}"
               f" | user site-packages: {python_path or 'nothing'}"
               f" | mounted read-only, each with where the directory came from: "
               f"{'; '.join(origins) or 'nothing'}"
               f" | mounted behind them (install trees, launcher homes): "
               f"{', '.join(carried) or 'nothing'}"
               f" | forwarded: {', '.join(sorted(env_pass)) or 'nothing'}"
               f" | refused: {'; '.join(refused) or 'nothing'}")
    return binds, path_dirs, env_pass


def review(cmd, authorized=False):
    """Decide whether the command may run. Returns the already-split argument list.

    With `authorized=False` this answers "may it run WITHOUT asking?". With
    `authorized=True` the human already answered, and only what is structurally
    impossible (shell operators) is still refused. See the module docstring.

    Raises Denied with the REASON. It never refuses silently: a small model that
    gets silence retries the same thing; a model that gets a reason corrects it.
    Every reason here says that approval is the way through, so the model asks
    the user instead of giving up or inventing a workaround.
    """
    if not cmd or not cmd.strip():
        raise Denied("empty command")

    # punctuation_chars=True splits shell operators into their own tokens instead
    # of leaving them glued on ('ls;' used to become a "program" called 'ls;').
    # That matters so the check below is per TOKEN and not on the raw string:
    # looking for ';' in the whole string would refuse
    # `python3 -c "import time; time.sleep(1)"`, which is legitimate and has no
    # shell to interpret that ';' anyway. Refusing a good command is as bad as
    # accepting a bad one: the model only sees "it didn't work" and retries the
    # exact same thing.
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        # A `#` inside a word is part of it (`foo#bar`, `#egg=`). Left to its
        # default, the reader dropped the rest of the line without a word.
        lex.commenters = ""
        parts = list(lex)
    except ValueError as e:
        raise Denied(f"could not read the command (unclosed quotes?): {e}")
    if not parts:
        raise Denied("empty command")

    # Shell syntax outside quotes. Handing it to execve as literal arguments
    # would silently run something other than what was asked (`2>&1` became three
    # arguments, a second line became more of them), so unapproved it is refused.
    # Quoted, it is text the program is looking for, and there is no shell here
    # to act on it.
    bare = QUOTED.sub("x", cmd.strip())
    shell_syntax = SHELL_SYNTAX.search(bare)
    if shell_syntax and not authorized:
        raise LineDenied(
            f"{shell_syntax[0]!r} does not run without asking: commands run "
            f"without a shell, so there is no pipe, redirection or chaining. "
            f"Send one command per call, or ask the user, who can approve this "
            f"line as it is.")
    # An approved pattern is one the user expects to see expanded. git reads its
    # own patterns and gh has none, only addresses with a `?` in them.
    if authorized and (shell_syntax or "`" in cmd or "$(" in cmd or (
            parts[0] not in ("git", "gh") and GLOB.search(bare))):
        # Approved: the user read this exact line, operators included, and said
        # yes. Handing it to `sh -c` INSIDE the jail is what they asked for, and
        # it hides nothing: the string that runs is the string they read. The
        # no-shell layer exists to stop the MODEL from smuggling `curl | sh` past
        # a review that never happened; it was never meant to overrule a review
        # that did. bwrap does not move: the shell is confined like anything else.
        return ["sh", "-c", cmd]

    program = parts[0]
    if "/" in program and not authorized:
        raise Denied(
            f"call the program by name ('{Path(program).name}'), not by "
            f"path ('{program}').")
    if program not in ALLOWED and not authorized:
        raise Denied(
            f"'{program}' does not run without asking. Ask the user: they can "
            f"approve it. Runs unasked: {', '.join(sorted(ALLOWED))}")

    # `find` has flags that execute another program (`-exec sh -c ...` would
    # bring the shell back in through the window) and one that deletes files.
    # bwrap would still hold the damage inside the working directory, but "inside
    # the working directory" is exactly where isaac's work lives.
    if program == "find" and not authorized:
        for flag in ("-exec", "-execdir", "-delete", "-ok", "-okdir",
                     "-fprintf", "-fls", "-fprint", "-fprint0"):
            if flag in parts:
                raise LineDenied(
                    f"'find {flag}' does not run without asking, because it "
                    f"acts instead of searching. Ask the user: they can approve "
                    f"it, or run a plain find and act with another command.")

    if program == "git":
        sub = git_subcommand(parts)
        if sub is None and not authorized:
            raise LineDenied(
                "name the git subcommand first (e.g. git status). Before it "
                "only -C DIR and --no-pager run without asking; for any other "
                "option ask the user, who can approve this line as it is.")
        if not authorized and any(
                part.split("=")[0] == "--output" for part in parts):
            raise LineDenied(
                "'--output' does not run without asking, because it writes over "
                "a file instead of showing the result. Ask the user: they can "
                "approve it, or run it without --output and read the answer.")
        if sub not in GIT_ALLOWED and not authorized:
            raise Denied(
                f"'git {sub}' does not run without asking. Ask the user: they "
                f"can approve it. Runs unasked: {', '.join(sorted(GIT_ALLOWED))}")
        if sub == "push" and not authorized and _push_needs_asking(parts):
            raise LineDenied(
                "only a plain push runs without asking. This one can rewrite or "
                "delete remote history, go to an address that is not a "
                "configured remote, or uses a flag that was not reviewed. Ask "
                "the user: they can approve it. A normal push (git push origin "
                "BRANCH) is allowed.")

    if program == "gh" and not authorized:
        route = gh_route(parts)
        if route is None:
            raise LineDenied(
                "name the gh command first (e.g. gh pr view 1 --repo OWNER/REPO), "
                "and send gh api with nothing but the address. Any other form "
                "is asked about every time: the user can approve this line as "
                "it is.")
        if route not in GH_ALLOWED:
            allowed = ", ".join(" ".join(item) for item in sorted(GH_ALLOWED))
            raise Denied(
                "this gh operation is not read-only, so it does not run on its "
                "own. Ask the user: they can approve it. "
                f"Queries that need no approval: {allowed}")
        # `--show-token=true`, and the short forms, alone or bundled (`-at`).
        forbidden_flags = {
            part for part in parts[3:]
            if part.split("=")[0] in GH_FORBIDDEN_FLAGS
            or re.match(r"-[a-z]*[tw]", part)}
        if forbidden_flags:
            raise LineDenied(
                "gh flag not allowed in this query: "
                + ", ".join(sorted(forbidden_flags)))

    return parts


def git_subcommand(parts):
    """What a git line runs, or None when an option before it hides that.

    The first word without a dash is not it: in `git -C diff clean -fdx` that
    word is a folder, and the line was taken for a `git diff`.
    """
    rest = parts[1:]
    while rest and rest[0].startswith("-"):
        if rest[0] == "-C":
            rest = rest[2:]
        elif rest[0] == "--no-pager":
            rest = rest[1:]
        else:
            return None
    return rest[0] if rest else None


def gh_route(parts):
    """The two words that say what a gh line does, or None when they do not.

    An option before them takes one of the two places: `gh pr -R foo view 1` and
    `gh pr -R foo merge 1` both read as `gh pr foo`, and a rule saved for the
    first let the second run. `gh api` names an address, and only its options
    say whether the address is read or deleted.
    """
    route = tuple(parts[1:3])
    if any(word.startswith("-") for word in route):
        return None
    if route[:1] == ("api",) and len(parts) > 3:
        return None
    return route


def line_needs_approval(cmd):
    """Why a saved rule for the program is not enough for this line, or ""."""
    try:
        review(cmd)
    except LineDenied as error:
        return str(error)
    except Denied:
        pass
    return ""


def _push_needs_asking(parts):
    """Whether a push is anything but a plain one to a configured remote.

    A refspec forces with a leading `+` and deletes with a leading `:`, no flag
    involved. A remote written as a URL or a path sends the repository somewhere
    the user never configured.
    """
    if any(p.startswith("-") and p not in PUSH_SAFE_FLAGS for p in parts[1:]):
        return True
    remote, *refspecs = [p for p in parts[1:] if not p.startswith("-")][1:] or [""]
    return (":" in remote or "/" in remote
            or any(ref.startswith(("+", ":")) for ref in refspecs))


def _needs_network(parts, authorized=False):
    """Network for what the user approved, plus push and reviewed gh queries.

    `authorized` is only true when the human saw this exact command and said yes
    (once, or through a rule they saved themselves). Keeping the network shut
    after that turns the approval into a trap: `git clone`, `pip install` or
    `curl` are approved, run, and then fail with "Could not resolve host", an
    error that has nothing to do with the decision that was made. A veto the
    user cannot see is not containment.

    Commands that run WITHOUT being shown (the automatic read-only ones) stay
    offline: nothing the user did not look at reaches the network.
    """
    if authorized:
        return True
    return (len(parts) >= 2 and parts[0] == "git" and parts[1] == "push") or (
        parts and parts[0] == "gh"
    )


@functools.lru_cache(maxsize=1)
def _user_scope_works(systemd_run):
    """Whether `systemd-run` can really open a scope, asked once per session.

    Installed is not enough: under cron or in a container there is no user
    session to ask, and every command died on that instead of running.
    """
    try:
        probe = subprocess.run(
            [systemd_run, "--user", "--scope", "--quiet", "--", "true"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            errors="replace", timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        debug.note("execution._user_scope_works", str(error))
        return False
    if probe.returncode != 0:
        debug.note("execution._user_scope_works", probe.stderr.strip())
    return probe.returncode == 0


def _process_limit_prefix():
    """What holds memory when there is no cgroup: a ceiling on each process, and
    the kernel told to end this command before anything else of the user's.

    RLIMIT_DATA and not RLIMIT_AS: node and Go reserve far more address space
    than they use, and would not even start under a limit on that.
    """
    number, unit = CGROUP_MEMORY_MAX[:-1], CGROUP_MEMORY_MAX[-1]
    kib = int(number) * {"M": 1024, "G": 1024 ** 2}[unit]
    return ["sh", "-c",
            f'ulimit -d {kib}; echo 1000 > /proc/self/oom_score_adj; exec "$@"',
            "sh"]


def _memory_kib():
    """(MemTotal, MemAvailable) of this machine, in KiB."""
    fields = dict(line.split(":", 1) for line in
                  Path("/proc/meminfo").read_text(encoding="ascii").splitlines())
    return tuple(int(fields[name].split()[0]) for name in ("MemTotal", "MemAvailable"))


def _wait_watching_memory(proc):
    """`communicate`, ending the command if the whole machine runs short.

    A limit per process says nothing about a command that starts twenty of
    them, nor about files written to the /tmp in memory. What freezes a machine
    is its free memory reaching zero, so that is what is read. The floor is a
    tenth of the memory, or half of what was free if there was less to begin with.

    Returns (stdout, stderr, whether the command was ended for this).
    """
    total, available = _memory_kib()
    floor = min(total // 10, available // 2)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    ended = False
    while True:
        try:
            return (*proc.communicate(timeout=MEMORY_WATCH_SECONDS), ended)
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                raise
        if not ended and _memory_kib()[1] < floor:
            ended = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass   # it finished between the reading and the signal


def _cgroup_prefix():
    """`systemd-run --user --scope` prefix that puts memory/pid/cpu ceilings on
    the whole bwrap tree, or None when this machine cannot apply them.

    A limit that is silently absent is worse than no limit, because we stop
    looking: the caller is expected to say so when this returns None, not to
    pretend the ceiling is there.
    """
    systemd_run = shutil.which("systemd-run")
    if not systemd_run or not _user_scope_works(systemd_run):
        return None
    return [
        systemd_run, "--user", "--scope", "--quiet",
        "-p", f"MemoryMax={CGROUP_MEMORY_MAX}",
        "-p", f"MemorySwapMax={CGROUP_MEMORY_SWAP_MAX}",
        "-p", f"TasksMax={CGROUP_TASKS_MAX}",
        "-p", f"CPUQuota={CGROUP_CPU_QUOTA}",
        "--",
    ]


def _seccomp_fd():
    """A readable, inheritable FD holding the compiled BPF filter, or None.

    bwrap wants the program on a descriptor, not a path, so the blob goes into
    a pipe: 720 bytes is far below the pipe buffer, so writing it and closing
    the write end cannot deadlock. The caller owns the returned FD and must
    close it once the child has been spawned.

    None means `seccomp_filter.build_filter()` declined (a non-x86_64 host, where the
    syscall numbers would mean something else). The caller says so in the
    output rather than letting the layer vanish quietly.
    """
    program = seccomp_filter.build_filter()
    if program is None:
        return None
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, program)
    finally:
        os.close(write_fd)
    os.set_inheritable(read_fd, True)
    return read_fd


def build_bwrap(argv, root, network=False, seccomp_fd=None):
    """Build the bwrap line: nothing writable except the working directory.

    network=True reopens the network with --share-net for `git push` or already
    reviewed gh queries. Push gets the ssh-agent socket and known_hosts; gh gets
    only its configuration on a read-only mount. HOME is still the working
    directory, without exposing credentials to `cat`/`python3`.

    seccomp_fd, when given, is a descriptor holding the compiled BPF filter
    (see `_seccomp_fd`). It must be inheritable and still open when the child
    is spawned, or bwrap fails to read it.
    """
    real, links = _system_binaries()
    git_name, git_email = _git_identity(root)
    # --clearenv FIRST, and before every --setenv below, which is the order
    # bwrap needs: it drops the whole inherited environment and keeps only what
    # is set after it. Without this the jail inherited isaacli's own environment,
    # measured on this machine: a variable exported in the shell that started
    # isaacli (an OPENAI_API_KEY, a cloud token) was readable inside with a plain
    # `python3 -c "import os"`. The filesystem was already closed to credentials
    # and the environment was not, so the environment is now built here from
    # nothing rather than filtered afterwards.
    line = [shutil.which("bwrap"), "--clearenv"]
    for path in real:
        line += ["--ro-bind", path, path]
    for target, link in links:
        line += ["--symlink", target, link]
    path_env = "/usr/bin:/bin"
    if argv and argv[0] == "gh":
        gh_exe = shutil.which("gh")
        if gh_exe:
            line += ["--ro-bind", gh_exe, gh_exe]
            path_env = f"{Path(gh_exe).parent}:{path_env}"
    # The user's own toolchain, read-only. AFTER the tmpfs over /tmp, so a mount
    # is never wiped by it, and BEFORE the workspace bind, which must stay the
    # one writable thing. `--ro-bind-try` and not `--ro-bind`: a directory that
    # vanished between planning and exec must not take the whole jail down with
    # it, and its absence is not silent, it comes back as the "not reachable
    # from inside the sandbox" note on the command that needed it.
    toolchain_binds, toolchain_path, toolchain_env = _toolchain_mounts(root)
    # Appended, never prepended: the system directories keep resolving the
    # allowlisted names, so `python3` cannot silently become some other python
    # because a shim directory came first on the user's PATH. Entries already on
    # the line are dropped rather than repeated, since /usr/bin is normally on
    # the user's PATH too.
    already_on_path = path_env.split(os.pathsep)
    extra = [directory for directory in toolchain_path
             if directory not in already_on_path]
    if extra:
        path_env = os.pathsep.join([path_env, *extra])
    line += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for path in toolchain_binds:
        line += ["--ro-bind-try", str(path), str(path)]
    for name, value in sorted(toolchain_env.items()):
        line += ["--setenv", name, value]
    line += [
        # The working directory at the SAME path as outside: that way what the
        # model sees here matches what it sees through the other tools.
        "--bind", str(root), str(root),
        "--chdir", str(root),
        "--setenv", "HOME", str(root),
        "--setenv", "PATH", path_env,
        "--setenv", "GIT_AUTHOR_NAME", git_name,
        "--setenv", "GIT_AUTHOR_EMAIL", git_email,
        "--setenv", "GIT_COMMITTER_NAME", git_name,
        "--setenv", "GIT_COMMITTER_EMAIL", git_email,
        "--unshare-all",        # no network, nothing, by default
        "--die-with-parent",    # closing the CLI takes the command down with it
        "--new-session",        # no inherited tty (avoids TIOCSTI injection)
    ]
    if seccomp_fd is not None:
        # --add-seccomp-fd composes with whatever bwrap installs itself,
        # instead of --seccomp, which replaces it.
        line += ["--add-seccomp-fd", str(seccomp_fd)]
    if network:
        for directory in ("/run", "/run/systemd", "/run/NetworkManager"):
            line += ["--dir", directory]
        for path in (
            "/run/systemd/resolve",
            "/run/NetworkManager/resolv.conf",
            "/run/NetworkManager/no-stub-resolv.conf",
        ):
            if Path(path).exists():
                line += ["--ro-bind", path, path]
        line += ["--share-net"]   # only undoes --unshare-net; the rest stays isolated
        if argv and argv[0] == "gh" and GH_CONFIG_HOST.is_dir():
            target = "/tmp/gh-config"
            line += ["--ro-bind", str(GH_CONFIG_HOST), target,
                     "--setenv", "GH_CONFIG_DIR", target,
                     "--setenv", "GH_PAGER", "cat",
                     "--setenv", "PAGER", "cat"]
        if len(argv) >= 2 and argv[0] == "git" and argv[1] == "push":
            sock = os.environ.get("SSH_AUTH_SOCK")
            if sock and Path(sock).exists():
                line += ["--bind", sock, sock, "--setenv", "SSH_AUTH_SOCK", sock]
            if KNOWN_HOSTS_HOST.exists():
                target = "/tmp/.known_hosts_ro"
                line += ["--ro-bind", str(KNOWN_HOSTS_HOST), target,
                         "--setenv", "GIT_SSH_COMMAND",
                         f"ssh -o UserKnownHostsFile={target} -o StrictHostKeyChecking=yes"]
    line += ["--", *argv]
    return line


# How the two layers below report a program they could not start. bwrap execs
# the program itself and dies with `bwrap: execvp cargo: No such file or
# directory` and exit code 1 (NOT 127, measured on this machine, which is why
# nothing here keys off the exit code); an approved line goes through `sh -c`,
# and the shell says `sh: line 1: cargo: command not found`, or `sh: 1: cargo:
# not found` on dash.
MISSING_PROGRAMS_REPORTED = 3
NOT_FOUND_PATTERNS = (
    re.compile(r"^bwrap: execvp (?P<name>\S+): No such file or directory", re.M),
    re.compile(r"^[^\n:]*: ?(?:line )?\d*:? ?(?P<name>[^\s:]+): (?:command )?not found",
               re.M),
)


# `git push` or `gh` as a program of its own inside a longer line: at the start,
# or after an operator, a newline or an opening bracket.
CREDENTIAL_IN_LINE = re.compile(r"(?:^|[;&|(`\n])\s*(git\s+push|gh)(?=\s|$)")


def _credential_note(argv):
    """Why a push inside a shell line had no key to authenticate with.

    The line gets none on purpose: every other program on it would be able to
    use the same key. Without the reason, the failure reads as a broken key.
    """
    if argv[:2] != ["sh", "-c"] or len(argv) != 3:
        return []
    found = CREDENTIAL_IN_LINE.search(QUOTED.sub("x", argv[2]))
    if not found:
        return []
    return [f"NOTE: '{found[1]}' had no access to the user's credentials here, "
            f"because on a line with other programs every one of them would have "
            f"it too. If it failed to authenticate, send that command alone, in "
            f"a call of its own."]


def _missing_programs(err: str):
    """Names the sandbox could not start, in the order they were reported.

    Bounded, because the input is a command's stderr and a loop can print
    `foo: command not found` a hundred thousand times: without the bound each
    line would cost a PATH search and a line of note, turning one bad script
    into a slow command and an output made of nothing else. Three is enough to
    explain what is missing; the raw stderr above it is still complete.
    """
    names = []
    for pattern in NOT_FOUND_PATTERNS:
        for match in pattern.finditer(err):
            name = match.group("name")
            if name and name not in names:
                names.append(name)
                if len(names) >= MISSING_PROGRAMS_REPORTED:
                    return names
    return names


def _missing_program_note(err: str):
    """Say what the PATH says, and nothing about the machine.

    `command not found` on its own is a lie by omission: the model reads it as
    "this machine does not have the tool" and rewrites the task around the
    absence. Measured in task 036, where the model was told `cargo: command not
    found` and `yarn: command not found` and concluded the tools did not exist.

    The correction has a limit that the first version of this note walked
    straight past. All this function consults is `shutil.which`, which searches
    ONE thing: the PATH the jail was built from -- the process PATH plus the
    login shell snapshot, exactly the set `_path_entries` mounted from. So the
    note may claim about that PATH and about nothing else. Saying "not installed on this
    machine" was false in exactly the two cases that opened the task: measured
    on 2026-08-23, cargo was installed under a project tree of its own and
    yarn 1.22.22 sat in three npx caches, with neither on the PATH. That is the same category of error the
    note exists to remove, made by the note itself, so both branches below
    speak only of the PATH.

    English on purpose, like every other text the model reads.
    """
    lines = []
    search_path = _search_path()
    for name in _missing_programs(err):
        host_path = shutil.which(name, path=search_path)
        if host_path:
            lines.append(
                f"NOTE: '{name}' IS on the PATH isaacli resolved, at "
                f"{host_path}, and still could not be started inside the sandbox, "
                f"which mounts the system directories and the directories on that "
                f"PATH read-only. Something about that directory was refused (run "
                f"isaacli with --debug to see which refusal). This is a sandbox "
                f"limit and not a missing tool: say so and ask the user, who can "
                f"approve another route. Do not work around it silently.")
        else:
            lines.append(
                f"NOTE: '{name}' is not on any directory of the PATH isaacli "
                f"resolved (the PATH it was started with, plus the user's login "
                f"shell PATH), so it cannot be started here, and whether it is "
                f"installed somewhere else on this machine is NOT known: that PATH "
                f"is all this program looked at. Report it as absent from the PATH, "
                f"never as absent from the machine, and tell the user, who can put "
                f"it on their PATH before starting isaacli. Retrying the same "
                f"command will not change this.")
    return lines


def run_command(cmd: str, authorized=False) -> str:
    """Run a confined command and return the RAW output.

    Raw on purpose: stdout, stderr and exit code, without summarising and without
    "cleaning up". The model needs the real error to fix it: a chewed-over
    message hides exactly the line that says what to do.
    """
    import tools  # late: SANDBOX_ROOT changes when the user switches folders

    if shutil.which("bwrap") is None:
        return ("DENIED: bwrap is not installed, and without it there is no "
                "containment. I will not run a command directly on the host.\n"
                "Install it with: sudo dnf install bubblewrap")

    try:
        argv = review(cmd, authorized=authorized)
    except Denied as e:
        return f"$ {cmd}\nDENIED: {e}\n(exit code: 126)"

    root = Path(tools.SANDBOX_ROOT).resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return f"ERROR: working directory is not accessible ({e})"

    cgroup_prefix = _cgroup_prefix()
    filter_fd = _seccomp_fd()

    proc = None
    ended_for_memory = False
    try:
        # Inside the try, so the finally below closes the descriptor even if
        # building the line raises: otherwise a session leaks one FD per
        # command until it runs out of them.
        line = build_bwrap(argv, root,
                           network=_needs_network(argv, authorized=authorized),
                           seccomp_fd=filter_fd)
        line = (cgroup_prefix or _process_limit_prefix()) + line
        proc = subprocess.Popen(
            line,
            # Nobody is typing for the command: with ours, a bare `cat` waited for
            # the timeout or ate the next question.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            # A Latin-1 file is still a file: strict decoding ended the program.
            text=True, encoding="utf-8", errors="replace",
            start_new_session=True,   # own group: lets us kill child and grandchild
            # The FD survives the systemd-run scope in between, verified on
            # this machine; without this it would be closed before bwrap.
            pass_fds=() if filter_fd is None else (filter_fd,),
        )
        if cgroup_prefix:
            out, err = proc.communicate(timeout=TIMEOUT_SECONDS)
        else:
            out, err, ended_for_memory = _wait_watching_memory(proc)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.communicate(timeout=5)
        except Exception:
            pass
        return (f"$ {cmd}\n"
                f"TIMED OUT: it went past {TIMEOUT_SECONDS}s and was killed.")
    except OSError as e:
        return f"ERROR: could not run the command ({e})"
    finally:
        # The child has its own copy; holding this one open would leak a
        # descriptor per command for the life of the session.
        if filter_fd is not None:
            os.close(filter_fd)

    parts = [f"$ {cmd}"]
    if out.strip():
        parts.append(out.rstrip("\n"))
    if err.strip():
        parts.append("--- stderr ---")
        parts.append(err.rstrip("\n"))
    body = "\n".join(parts)
    limit = context_budget.bytes_for("command_output")
    if len(body) > limit:
        # The middle goes: an error is at the end, and the start says what ran.
        half = limit // 2
        body = (f"{body[:half]}\n… (truncated {len(body) - 2 * half} characters) …\n"
                f"{body[-half:]}")
    # After the cut, never inside it: what follows is how the command ended.
    parts = [body, f"(exit code: {code})"]
    # Before the layer notices, because this one is about the command the user
    # just ran, not about the machine's configuration.
    if code != 0:
        parts.extend(_missing_program_note(err))
    parts.extend(_credential_note(argv))
    # A layer that went missing, in the same category as the two below: the jail
    # ran without the user's toolchain within reach. Once per session, because
    # it is about how isaacli was started and not about this command.
    parts.extend(_path_snapshot_note())
    if ended_for_memory:
        parts.append(
            "NOTE: this machine was running out of free memory, so the command "
            "was killed before it could freeze it. Running it again as it is will "
            "end the same way: make it use less memory.")
    if cgroup_prefix is None:
        reason = ("could not open a user session (there is none under cron or in "
                  "a container)" if shutil.which("systemd-run") else "is not installed")
        parts.append(
            f"NOTE: systemd-run {reason}, so this command ran without the "
            f"process and CPU ceilings, and with a weaker one on memory: "
            f"{CGROUP_MEMORY_MAX} for each process, and an end to the command if "
            f"the machine runs short.")
    if filter_fd is None:
        parts.append(
            f"NOTE: the seccomp filter is x86_64-only and this machine is "
            f"{platform.machine()}, so this command ran without it. The other "
            f"sandbox layers still applied.")
    return "\n".join(parts)


SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_command",
        "description": (
            "Run ONE terminal command, confined to the working directory, and "
            "return the raw output (stdout, stderr and exit code). "
            "Send ONE program per call: there is no shell, so a pipe, '>', '&&' "
            "or ';' does not run on its own (the user can approve such a line, "
            "but do not reach for one when separate calls do the job). "
            "Safe read-only commands run automatically; anything else is "
            "shown to the user and runs after they approve it. Runs without "
            "asking: " + ", ".join(sorted(ALLOWED)) +
            f" (git: {', '.join(sorted(GIT_ALLOWED))}; the commit identity comes "
            "from the host's global git config, so 'git config' is neither needed "
            "nor useful). Any OTHER command can still run: propose it and the "
            "user decides. A refusal that says the user can approve it is an "
            "invitation to ask them, not a dead end: do not silently give up and "
            "do not look for a workaround. Commands that run automatically have "
            "no network; approved ones do, so 'git clone' works once approved. "
            "You cannot write outside the working directory, ever. Use this to "
            "check what you did: list files, count lines, run a test, see the "
            "diff, commit and push."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string",
                        "description": "the command, e.g. 'ls -la' or 'wc -l file.py'"}
            },
            "required": ["cmd"],
        },
    },
}
