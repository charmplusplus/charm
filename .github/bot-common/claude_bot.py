"""Code shared by the Claude bots in .github: read-only tools and the model loop.

.github/design-qa/answer.py and .github/fc-check/check.py import this module.
It calls the Messages API directly, not through Claude Code: the API refuses
Claude Code's requests on an organization that has only promotional credit.

The tools read checkouts registered in ROOTS (name -> directory) and run
read-only gh commands. The caller fills ROOTS, builds the tool list with
make_tools(), and runs ask().
"""

import fnmatch
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

MAX_RESULT_CHARS = 30000
# USD per million tokens for claude-opus-5-5; cache writes use the 5-minute TTL.
PRICE = {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0}

ROOTS: dict[str, Path] = {}

GH_ALLOWED = {("issue", "view"), ("issue", "list"), ("pr", "view"), ("pr", "list"),
              ("pr", "diff"), ("search", "issues"), ("search", "prs")}
GIT_ALLOWED = {"log", "show", "blame"}

BUDGET_MESSAGE = ("Not run: the budget for this question is used up. "
                  "Answer now with what you have, and say what you could not check.")


def make_tools(root_prop: dict, git_description: str) -> list[dict]:
    """The tool definitions sent to the model. root_prop is the JSON schema of
    the "root" argument (an enum of the names in ROOTS)."""
    return [
        {
            "name": "read_file",
            "description": "Read lines of a text file. Returns them numbered.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "root": root_prop,
                    "path": {"type": "string", "description": "Path relative to the root."},
                    "start_line": {"type": "integer", "description": "First line, from 1. Default 1."},
                    "num_lines": {"type": "integer", "description": "Number of lines, at most 2000. Default 600."},
                },
                "required": ["root", "path"],
            },
        },
        {
            "name": "list_files",
            "description": "List the tracked files under a directory (recursively), optionally filtered by a glob on the file name.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "root": root_prop,
                    "path": {"type": "string", "description": "Directory relative to the root. Default the root."},
                    "name_glob": {"type": "string", "description": "For example '*.md' or 'ckrdma*'."},
                },
                "required": ["root"],
            },
        },
        {
            "name": "grep",
            "description": "Search tracked files with git grep (extended regular expressions). Returns path:line:text.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "root": root_prop,
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "A directory or file relative to the root, or a pathspec such as 'src/*.C' (* matches across directories). Default the root."},
                    "ignore_case": {"type": "boolean"},
                    "context": {"type": "integer", "description": "Lines of context around each match, at most 10. Default 0."},
                },
                "required": ["root", "pattern"],
            },
        },
        {
            "name": "git",
            "description": git_description,
            "input_schema": {
                "type": "object",
                "properties": {
                    "root": root_prop,
                    "subdir": {"type": "string", "description": "Run in this subdirectory of the root, for example contrib/reconverse for the reconverse submodule's history. Default the root."},
                    "args": {"type": "array", "items": {"type": "string"}, "description": "Arguments starting with the subcommand, for example [\"log\", \"--oneline\", \"-5\", \"--\", \"src/ck-core/ckrdma.C\"]."},
                },
                "required": ["root", "args"],
            },
        },
        {
            "name": "github",
            "description": "Run a read-only gh command: issue view, issue list, pr view, pr list, pr diff, search issues, search prs. "
            "The default repository is charmplusplus/charm; pass -R charmplusplus/reconverse or -R uiuc-hpc/lci for the others.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "args": {"type": "array", "items": {"type": "string"}, "description": "Arguments after gh, for example [\"issue\", \"view\", \"4285\", \"--comments\"]."},
                },
                "required": ["args"],
            },
        },
    ]


class ToolError(Exception):
    pass


def cap(text: str) -> str:
    if len(text) > MAX_RESULT_CHARS:
        return text[:MAX_RESULT_CHARS] + f"\n[truncated: {len(text) - MAX_RESULT_CHARS} more characters]"
    return text


def resolve(root: str, path: str = ".") -> Path:
    if root not in ROOTS:
        raise ToolError(f"unknown root {root!r}")
    base = ROOTS[root]
    target = (base / (path or ".")).resolve()
    if target != base and base not in target.parents:
        raise ToolError("path is outside the root")
    return target


def run(cmd: list[str], cwd: Path, ok_codes=(0,)) -> str:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=120)
    if p.returncode not in ok_codes:
        raise ToolError(f"exit {p.returncode}: {p.stderr.strip()[:2000]}")
    return p.stdout


def tool_read_file(root, path, start_line=1, num_lines=600):
    f = resolve(root, path)
    if f.is_dir():
        raise ToolError("that is a directory; use list_files")
    if not f.is_file():
        raise ToolError("no such file")
    start = max(1, int(start_line))
    count = min(max(1, int(num_lines)), 2000)
    lines = f.read_text(errors="replace").splitlines()
    chunk = lines[start - 1:start - 1 + count]
    out = "\n".join(f"{i:6}\t{line}" for i, line in enumerate(chunk, start))
    return out + f"\n[{len(lines)} lines in the file]"


def tool_list_files(root, path=".", name_glob=None):
    d = resolve(root, path)
    rel = os.path.relpath(d, ROOTS[root])
    files = run(["git", "ls-files", "--recurse-submodules", "--", rel], ROOTS[root]).splitlines()
    if name_glob:
        files = [f for f in files if fnmatch.fnmatch(os.path.basename(f), name_glob)]
    if len(files) > 800:
        return "\n".join(files[:800]) + f"\n[{len(files) - 800} more; narrow the path or glob]"
    return "\n".join(files) or "No files."


def tool_grep(root, pattern, path=".", ignore_case=False, context=0):
    base = ROOTS.get(root)
    if base is None:
        raise ToolError(f"unknown root {root!r}")
    if "*" not in (path or "."):
        resolve(root, path)  # reject paths that escape the root
    elif ".." in Path(path).parts or path.startswith("/"):
        raise ToolError("path is outside the root")
    cmd = ["git", "grep", "--recurse-submodules", "-n", "-I", "-E"]
    if ignore_case:
        cmd.append("-i")
    ctx = min(max(0, int(context or 0)), 10)
    if ctx:
        cmd.append(f"-C{ctx}")
    cmd += ["-e", pattern, "--", path or "."]
    out = run(cmd, base, ok_codes=(0, 1))
    return out or "No matches."


def tool_git(root, args, subdir="."):
    cwd = resolve(root, subdir)
    if not args or args[0] not in GIT_ALLOWED:
        raise ToolError(f"allowed subcommands: {sorted(GIT_ALLOWED)}")
    for a in args:
        if a.startswith("--output") or a.startswith("--ext-diff"):
            raise ToolError(f"option not allowed: {a}")
    return run(["git", "--no-pager", *args], cwd) or "(no output)"


def tool_github(args):
    if len(args) < 2 or (args[0], args[1]) not in GH_ALLOWED:
        raise ToolError(f"allowed: {sorted(' '.join(p) for p in GH_ALLOWED)}")
    if any(a in ("--web", "-w") for a in args):
        raise ToolError("--web is not allowed")
    # gh runs in the first registered root; GH_REPO in the environment names the repository.
    return run(["gh", *args], next(iter(ROOTS.values()))) or "(no output)"


TOOL_FUNCS = {"read_file": tool_read_file, "list_files": tool_list_files,
              "grep": tool_grep, "git": tool_git, "github": tool_github}


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    """Returns (result text, is_error)."""
    func = TOOL_FUNCS.get(name)
    if func is None:
        return f"unknown tool {name}", True
    if not isinstance(args, dict):
        return "tool input must be an object", True
    try:
        return cap(func(**args)), False
    except ToolError as e:
        return str(e), True
    except TypeError as e:
        return f"bad arguments: {e}", True
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"failed: {e}", True


# --- GitHub ------------------------------------------------------------------

def gh_api(method: str, path: str, payload=None):
    cmd = ["gh", "api", "-X", method, path]
    tmp = None
    if payload is not None:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(payload, tmp)
        tmp.close()
        cmd += ["--input", tmp.name]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    finally:
        if tmp:
            os.unlink(tmp.name)
    if p.returncode != 0:
        raise RuntimeError(f"gh api {method} {path}: {p.stderr.strip()}")
    return json.loads(p.stdout) if p.stdout.strip() else None


def defuse_mentions(text: str) -> str:
    """Put a zero-width space after @ outside code, so the reply notifies nobody."""
    parts = re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<![\w`])@(?=[A-Za-z0-9])", "@​", parts[i])
    return "".join(parts)


# --- The model ------------------------------------------------------------------

def cost_of(u) -> float:
    return (u["input"] * PRICE["input"] + u["output"] * PRICE["output"]
            + u["cache_read"] * PRICE["cache_read"] + u["cache_write"] * PRICE["cache_write"]) / 1e6


def ask(system: str, question_block: str, tools: list[dict], *, model: str, effort: str,
        max_tokens: int, max_turns: int, cost_limit: float,
        budget_message: str = BUDGET_MESSAGE, check_answer=None,
        usage: dict | None = None) -> tuple[str, dict]:
    """Run the tool loop until the model answers without calling a tool.

    Once the cost passes cost_limit (or one turn before max_turns), tool calls
    are answered with budget_message and the next reply must be the answer.
    check_answer(text) may return an error string; the model is then asked once
    to correct its answer. Returns (answer text, usage with "cost" and "turns").
    A usage dict passed in is filled as the run goes, so a caller can report
    the cost of a run that raised."""
    import anthropic

    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": question_block}]
    if usage is None:
        usage = {}
    usage.update({"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "turns": 0, "cost": 0.0})
    stop_asked = False
    correction_asked = False
    for turn in range(1, max_turns + 1):
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            messages=messages,
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},
        ) as stream:
            resp = stream.get_final_message()
        u = resp.usage
        usage["input"] += u.input_tokens or 0
        usage["output"] += u.output_tokens or 0
        usage["cache_read"] += u.cache_read_input_tokens or 0
        usage["cache_write"] += u.cache_creation_input_tokens or 0
        usage["turns"] = turn
        spent = usage["cost"] = cost_of(usage)
        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        print(f"turn {turn}: stop={resp.stop_reason} tools={len(tool_uses)} "
              f"in={u.input_tokens} cached={u.cache_read_input_tokens} out={u.output_tokens} "
              f"total=${spent:.2f}", flush=True)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("the model's reply hit max_tokens")
        if resp.stop_reason == "refusal" or not tool_uses:
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            if not text:
                raise RuntimeError(f"no answer text (stop reason {resp.stop_reason})")
            error = check_answer(text) if check_answer and resp.stop_reason != "refusal" else None
            if error and not correction_asked and turn < max_turns:
                print(f"  answer rejected: {error}", flush=True)
                correction_asked = True
                messages.append({"role": "user", "content":
                                 f"That answer does not have the required form: {error} "
                                 "Reply again with the corrected answer only, and call no tools."})
                stop_asked = True
                continue
            usage["cost"] = spent
            return text, usage
        if stop_asked:
            raise RuntimeError("the model kept calling tools after being asked to answer")
        last_chance = spent > cost_limit or turn >= max_turns - 1
        results = []
        for b in tool_uses:
            if last_chance:
                text, err = budget_message, True
            else:
                print(f"  {b.name} {json.dumps(b.input)[:300]}", flush=True)
                text, err = run_tool(b.name, b.input)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": text, "is_error": err})
        stop_asked = last_chance
        messages.append({"role": "user", "content": results})
    raise RuntimeError("ran out of turns")
