"""R7 for open branches: lines that a branch added to the old engine/CMakeLists.txt go into the module files.

The branch's file is compared with the one it started from (BASE), command by command. Each added command is rewritten
to the new paths and appended to the module file of the paths it names (`<module>/module.cmake`, the deepest one that
exists) or of the target it extends, inside the if() blocks it stood in; one without a module goes before the cuid loop
of engine/CMakeLists.txt. Commands the branch removed or changed cannot be carried over (the module files hold BASE's
version): they are listed for a human, with every command and where it went.
"""

import collections
import difflib
import posixpath
import re
import subprocess
from pathlib import Path

from tools.migrate.rewrite import CMAKE_TOKEN, Context, rewrite_cmake

MAIN = "engine/CMakeLists.txt"
LOCAL_VARS = (None, "CMAKE_CURRENT_SOURCE_DIR")
CUID_LOOP = "if(TARGET tona_gpu)\n"
HEAD = re.compile(r"\s*(\w+)\(\s*([^\s)]*)")


def show(rev: str, path: str) -> list[str]:
    out = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True, check=True)
    return out.stdout.splitlines(keepends=True)


def statements(lines: list[str]) -> list[str]:
    """The file as whole commands (a command with its comment lines above it), so a diff never cuts one in half. Each
    command carries the `if()` blocks around it as a prefix line (`\0` separated), so that two equal commands under
    different conditions differ and an added one keeps its condition."""
    out, cur, depth, guards = [], [], 0, []
    for line in lines:
        cur.append(line)
        code = line.split("#", 1)[0] if '"' not in line else line
        depth += code.count("(") - code.count(")")
        if depth > 0 or not code.strip():
            continue
        text = "".join(cur)
        cmd = (head(text) or ("", ""))[0].lower()
        if cmd == "if":
            guards.append(text.strip().splitlines()[-1].strip())
        elif cmd in ("else", "elseif") and guards:
            guards[-1] = guards[-1].split("\n")[0] + "\nelse()"
        elif cmd == "endif" and guards:
            guards.pop()
        else:
            out.append("\0".join(guards) + "\0\0" + text)
        cur, depth = [], 0
    if cur:
        out.append("\0\0" + "".join(cur))
    return out


def unwrap(statement: str) -> tuple[list[str], str]:
    guards, _, text = statement.partition("\0\0")
    return [g for g in guards.split("\0") if g], text


def guarded(guards: list[str], text: str) -> str:
    """The command inside the if() blocks it stood in (an else branch: the condition, then else())."""
    opening = "".join(g + "\n" for g in guards)
    return opening + text + "endif()\n" * len(guards)


def head(statement: str) -> tuple[str, str] | None:
    """Command and first argument (`add_library`, `tona_chat_lib`): what makes two versions the same command."""
    statement = statement.rpartition("\0\0")[2]
    code = "".join(line for line in statement.splitlines(keepends=True) if not line.lstrip().startswith("#"))
    m = HEAD.match(code)
    return (m.group(1), m.group(2)) if m else None


def changes(old: list[str], new: list[str]) -> tuple[list[list[str]], list[str]]:
    """Runs of commands the branch added, and the commands of BASE it removed or changed (first line each)."""
    a, b = statements(old), statements(new)
    runs, lost = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        heads = {head(s) for s in a[i1:i2]}
        run = []
        for s in b[j1:j2]:
            if head(s) in heads and head(s) is not None:
                lost.append(f"changed: {first_line(s)}")
            elif s.strip():
                run.append(s)
        kept = {head(s) for s in b[j1:j2]}
        lost += [f"removed: {first_line(s)}" for s in a[i1:i2] if head(s) not in kept and s.strip()]
        if run:
            runs.append(run)
    return runs, lost


def first_line(statement: str) -> str:
    statement = statement.rpartition("\0\0")[2]
    lines = [line for line in statement.strip().splitlines() if not line.lstrip().startswith("#")]
    return (lines or statement.strip().splitlines())[0][:100]


def module_of(paths: list[str], modules: set[str]) -> str:
    """The module file that owns most of the paths (engine-relative), else engine/CMakeLists.txt."""
    votes = collections.Counter()
    for p in paths:
        d = posixpath.dirname(p)
        while d and f"engine/{d}/module.cmake" not in modules:
            d = posixpath.dirname(d)
        if d:
            votes[f"engine/{d}/module.cmake"] += 1
    return votes.most_common(1)[0][0] if votes else MAIN


def localize(block: str, target: str, new_paths: set[str]) -> tuple[str, list[str]]:
    """Paths of a block written for engine/ as a module file names them: own files through ${CMAKE_CURRENT_LIST_DIR},
    others through ${PROJECT_SOURCE_DIR} (include() keeps engine/ as the source directory)."""
    home = posixpath.dirname(target).removeprefix("engine").lstrip("/")
    found = []

    def repl(m: re.Match[str]) -> str:
        tok, pre, var = m.group("tok"), m.group("pre"), m.group("var")
        if var not in LOCAL_VARS or (pre and not var) or f"engine/{tok.rstrip('/')}" not in new_paths:
            return m.group(0)
        found.append(tok.rstrip("/"))
        if target == MAIN:
            return m.group(0)
        if home and tok.startswith(home + "/"):
            return "${CMAKE_CURRENT_LIST_DIR}/" + tok[len(home) + 1 :]
        return "${PROJECT_SOURCE_DIR}/" + tok

    return CMAKE_TOKEN.sub(repl, block), found


def split(base: str, branch: str, ctx: Context) -> list[str]:
    """Appends the branch's blocks to the module files; returns the report lines."""
    added, lost = changes(show(base, MAIN), show(branch, MAIN))
    new_paths = {ctx.new_target(k) for k in ctx.known} | {ctx.dir_target(d) for d in ctx.dirs}
    modules = {p for p in new_paths if p.endswith("/module.cmake")} | {
        str(p) for p in Path("engine").glob("**/module.cmake")
    }
    report = [f"carry over by hand ({line.split(':', 1)[0]} by the branch):{line.split(':', 1)[1]}" for line in lost]
    for run in added:
        target = MAIN
        for statement in run:
            guards, body = unwrap(statement)
            text = rewrite_cmake(body, MAIN, MAIN, ctx)
            _, paths = localize(text, MAIN, new_paths)
            # a command that names no path goes where its target was created, else with the command before it
            target = module_of(paths, modules) if paths else creator(head(text), modules) or target
            text, _ = localize(text, target, new_paths)
            append(target, guarded(guards, text if text.endswith("\n") else text + "\n"))
            report.append(f"appended to {target}: {first_line(text)[:80]}")
    return report


def creator(found: tuple[str, str] | None, modules: set[str]) -> str | None:
    if not found:
        return None
    made = re.compile(r"add_(?:library|executable)\(\s*" + re.escape(found[1]) + r"\b")
    for f in sorted(modules | {MAIN}):
        if Path(f).is_file() and made.search(Path(f).read_text(encoding="utf-8")):
            return f
    return None


def append(target: str, text: str) -> None:
    """At the end of a module file; in engine/CMakeLists.txt before the cuid loop, which must see every HIP source."""
    path = Path(target)
    old = path.read_text(encoding="utf-8")
    cut = old.find(CUID_LOOP) if target == MAIN else -1
    path.write_text(old + text if cut < 0 else old[:cut] + text + "\n" + old[cut:], encoding="utf-8")
