#!/usr/bin/env python3
"""Check a runtime-core pull request against the feature-combination policy with
Claude, and keep one comment on the pull request up to date.

.github/workflows/feature-combinations-check.yaml runs this. The policy
(doc/internals/feature-combinations.md and the "Feature combinations" section of
.github/pull_request_template.md) is read from a checkout of the BASE branch;
if the policy file is not there, the script posts nothing and exits 0. The model
gets the policy, the pull request's description and its diff, and read-only
tools over a checkout of the pull request's head (.github/bot-common/claude_bot.py,
shared with design-qa). Its answer is a status per template item; this script
renders it as one comment marked with MARKER, and updates that comment on later
runs. It never approves, requests changes, pushes, or posts anything else.

Local runs:

  # Print the prompt and the tool plan. No API call; nothing is posted.
  python3 check.py --dry-run --pr 4458 --pr-dir <checkout of the PR head> \\
      --base-dir <checkout that has the policy file>
  # The same, and render the comment from a saved answer (JSON as the model returns it).
  python3 check.py --dry-run --answer-file answer.json --pr ... --pr-dir ... --base-dir ...
  # Call the API and print the comment instead of posting it.
  ANTHROPIC_API_KEY=... python3 check.py --no-post --pr ... --pr-dir ... --base-dir ...
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bot-common"))
import claude_bot  # noqa: E402
from claude_bot import ROOTS, defuse_mentions, gh_api, make_tools  # noqa: E402

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 16000
MAX_TURNS = 25
COST_LIMIT_USD = 2.0
MAX_DIFF_CHARS = 120000

MARKER = "<!-- feature-combinations-check -->"
POLICY = "doc/internals/feature-combinations.md"
TEMPLATE = ".github/pull_request_template.md"
STATUSES = ("satisfied", "not satisfied", "not stated", "unclear", "not triggered", "not applicable")
# Always counted in the summary line; the others only when they occur.
SUMMARY_STATUSES = ("satisfied", "not satisfied", "not stated")
NOT_TRIGGERED = "not triggered"
# An item named on the left is triggered exactly when one of the items on the
# right is (names are template titles without the "(F...)" part).
TRIGGERED_BY = {
    "Supported cells": ("Cells", "Refused and rule-checked cells"),
    "Review findings": ("Cells", "Refused and rule-checked cells"),
}
FOOTER = "Automated advisory check (Claude); a reviewer decides."
RECONVERSE_REPO = "charmplusplus/reconverse"

ROOT_PROP = {
    "type": "string",
    "enum": ["pr"],
    "description": "pr: the pull request's head commit, with the reconverse submodule at contrib/reconverse.",
}
TOOLS = make_tools(ROOT_PROP, "Run git log, git show or git blame. "
                   "The history is shallow (about 50 commits of the pull request's branch).")

# Runtime-core paths, as the template defines them (reconverse paths are relative to reconverse).
CORE_CHARM = re.compile(r"^src/(ck-core|ck-ldb|conv-[^/]+)/")
UTIL_CHARM = re.compile(r"^src/util/")
CORE_RECONVERSE = re.compile(r"^src/")
# Per-message and per-step files listed in F6.
F6_CHARM = re.compile(r"^src/ck-core/(ck\.C|cklocation\.C|ckarray|ckreduction|ckrdma)|^src/ck-ldb/")
F6_RECONVERSE = re.compile(r"^src/(convcore\.cpp|scheduler)")


# --- Inputs ----------------------------------------------------------------------

def template_section(text: str) -> str | None:
    m = re.search(r"^## Feature combinations[^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    return ("## Feature combinations\n" + m.group(1)).strip() if m else None


def template_items(section: str) -> list[str]:
    return [t.strip().rstrip(".").strip()
            for t in re.findall(r"^- \[[ xX]\] \*\*(.+?)\*\*", section, flags=re.M)]


def read_policy(base_dir: Path) -> tuple[str, str, list[str]] | None:
    """(policy text, template section, item titles), or None after a log line."""
    policy = base_dir / POLICY
    if not policy.is_file():
        print(f"{POLICY} is not on the base branch; nothing to check against. Posting nothing.")
        return None
    tmpl = base_dir / TEMPLATE
    section = template_section(tmpl.read_text()) if tmpl.is_file() else None
    items = template_items(section) if section else []
    if not items:
        print(f"{TEMPLATE} on the base branch has no 'Feature combinations' items. Posting nothing.")
        return None
    return policy.read_text(), section, items


def gh_text(args: list[str]) -> str:
    p = subprocess.run(["gh", *args], capture_output=True, text=True, errors="replace", timeout=180)
    if p.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:3])}: {p.stderr.strip()[:500]}")
    return p.stdout


def get_diff(repo: str, pr: int, base_sha: str, head_sha: str) -> tuple[str | None, str]:
    """The diff from the merge base to head_sha, and where it came from."""
    try:
        return gh_text(["api", "-H", "Accept: application/vnd.github.diff",
                        f"repos/{repo}/compare/{base_sha}...{head_sha}"]), "compare"
    except RuntimeError as e:
        print(f"compare diff failed: {e}", flush=True)
    try:
        return gh_text(["pr", "diff", str(pr), "-R", repo]), "gh pr diff"
    except RuntimeError as e:
        print(f"gh pr diff failed: {e}", flush=True)
    return None, "none"


def changed_files(repo: str, pr: int, diff: str | None) -> list[str]:
    if diff is not None:
        files = re.findall(r"^diff --git a/.*? b/(.*)$", diff, flags=re.M)
        return list(dict.fromkeys(files))
    out = gh_text(["api", "--paginate", f"repos/{repo}/pulls/{pr}/files?per_page=100", "--jq", ".[].filename"])
    return [line for line in out.splitlines() if line]


def submodule_bump(diff: str | None) -> tuple[str, str] | None:
    if not diff:
        return None
    m = re.search(r"^diff --git a/contrib/reconverse b/contrib/reconverse\n(.*?)(?=^diff --git |\Z)",
                  diff, flags=re.M | re.S)
    if not m:
        return None
    old = re.search(r"^-Subproject commit ([0-9a-f]{40})", m.group(1), flags=re.M)
    new = re.search(r"^\+Subproject commit ([0-9a-f]{40})", m.group(1), flags=re.M)
    return (old.group(1) if old else "", new.group(1) if new else "")


def reconverse_files(bump: tuple[str, str]) -> list[str] | None:
    old, new = bump
    if not (old and new):
        return None
    try:
        out = gh_text(["api", f"repos/{RECONVERSE_REPO}/compare/{old}...{new}", "--jq", ".files[].filename"])
    except RuntimeError as e:
        print(f"reconverse compare failed: {e}", flush=True)
        return None
    return [line for line in out.splitlines() if line]


def facts(files: list[str], rc_files: list[str] | None, bump) -> tuple[str, bool]:
    """A text block of computed facts, and whether any runtime-core file changed."""
    core = False
    lines = ["Changed files (marks: [core] runtime-core, [util: judge] src/util, "
             "of which only the runtime part is core, [F6] listed in F6):"]
    for f in files:
        marks = []
        if CORE_CHARM.match(f):
            marks.append("[core]")
            core = True
        elif UTIL_CHARM.match(f):
            marks.append("[util: judge]")
        if F6_CHARM.match(f):
            marks.append("[F6]")
        lines.append(f"- {f} {' '.join(marks)}".rstrip())
    if bump:
        lines.append(f"The reconverse submodule moves from {bump[0][:12] or '(none)'} to {bump[1][:12] or '(none)'}.")
        if rc_files is None:
            lines.append("The files changed in reconverse could not be listed; use the github tool "
                         f"(pr list -R {RECONVERSE_REPO} --search <commit>) or git log in contrib/reconverse.")
        else:
            lines.append("Files changed in reconverse between the two commits (paths in contrib/reconverse):")
            for f in rc_files:
                marks = []
                if CORE_RECONVERSE.match(f):
                    marks.append("[core]")
                    core = True
                if F6_RECONVERSE.match(f):
                    marks.append("[F6]")
                lines.append(f"- {f} {' '.join(marks)}".rstrip())
    f6 = any(F6_CHARM.match(f) for f in files) or any(F6_RECONVERSE.match(f) for f in rc_files or [])
    lines.append(f"Runtime-core file changed: {'yes' if core else 'no'}.")
    lines.append(f"F6 listed file changed: {'yes' if f6 else 'no'}.")
    lines.append(f"The diff changes {POLICY}: {'yes' if POLICY in files else 'no'}.")
    return "\n".join(lines), core


def build_question(pr: int, info: dict, head_sha: str, base_ref: str, policy: str, section: str,
                   items: list[str], fact_text: str, diff: str | None, diff_source: str) -> str:
    if diff is None:
        diff_block = ("The diff could not be fetched (it may be too large). "
                      "Read the changed files listed above with read_file in the pr root.")
    elif len(diff) > MAX_DIFF_CHARS:
        diff_block = (f"```diff\n{diff[:MAX_DIFF_CHARS]}\n```\n[The diff is cut off here: "
                      f"{len(diff) - MAX_DIFF_CHARS} more characters. The changed files are listed above; "
                      "read them with read_file in the pr root.]")
    else:
        diff_block = f"```diff\n{diff}\n```"
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1))
    return "\n".join([
        f"Pull request #{pr}: {info.get('title', '')}",
        f"Author: {(info.get('user') or {}).get('login', '?')}. Head commit checked: {head_sha}. "
        f"Base branch: {base_ref}.",
        "",
        f"The policy, {POLICY}, from the base branch:",
        "<policy>", policy, "</policy>",
        "",
        f"The template section, from {TEMPLATE} on the base branch:",
        "<template>", section, "</template>",
        "",
        f"The template items, in order ({len(items)}):", numbered,
        "",
        fact_text,
        "",
        "The pull request's description:",
        "<description>", (info.get("body") or "(empty)"), "</description>",
        "",
        f"The diff (from {diff_source}):",
        diff_block,
        "",
        "Judge each template item and answer in the JSON format of your instructions.",
    ])


# --- The answer ------------------------------------------------------------------

def item_name(title: str) -> str:
    """A template title without its "(F...)" part: "Cells (F1, F3)" -> "Cells"."""
    return re.sub(r"\s*\(.*$", "", title).strip()


def check_triggers(ans: dict, items: list[str]):
    """Raises ValueError when an item of TRIGGERED_BY disagrees with the items it follows."""
    status = {item_name(t): it["status"] for t, it in zip(items, ans["items"])}
    for name, sources in TRIGGERED_BY.items():
        present = [s for s in sources if s in status]
        if name not in status or not present:
            continue
        triggered = any(status[s] != NOT_TRIGGERED for s in present)
        if triggered and status[name] == NOT_TRIGGERED:
            raise ValueError(f'"{name}" is "{NOT_TRIGGERED}", but {" or ".join(present)} is triggered; judge it.')
        if not triggered and status[name] != NOT_TRIGGERED:
            raise ValueError(f'"{name}" must be "{NOT_TRIGGERED}" when {" and ".join(present)} are.')


def parse_answer(text: str, n_items: int, items: list[str] | None = None) -> dict:
    """The model's JSON answer, checked. Raises ValueError with the reason.
    With the template's item titles, also checks the trigger rules (TRIGGERED_BY)."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    raw = m.group(1) if m else text.strip()
    try:
        ans = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"not valid JSON ({e}).")
    if not isinstance(ans, dict) or not isinstance(ans.get("items"), list):
        raise ValueError('the JSON object has no "items" list.')
    if len(ans["items"]) != n_items:
        raise ValueError(f'"items" has {len(ans["items"])} entries; the template has {n_items}.')
    for i, it in enumerate(ans["items"], 1):
        if not isinstance(it, dict) or it.get("status") not in STATUSES:
            raise ValueError(f'item {i}: "status" must be one of {", ".join(STATUSES)}.')
        if not isinstance(it.get("evidence"), str) or not it["evidence"].strip():
            raise ValueError(f'item {i}: "evidence" must be a non-empty string.')
    notes = ans.get("notes", [])
    if not isinstance(notes, list) or not all(isinstance(n, str) for n in notes):
        raise ValueError('"notes" must be a list of strings.')
    if items is not None:
        check_triggers(ans, items)
    return ans


def cell(text: str, limit: int = 400) -> str:
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit - 3] + "..."
    return defuse_mentions(text.replace("|", "\\|"))


def render_comment(ans: dict, items: list[str], head_sha: str, base_ref: str,
                   cost: float, run_link: str) -> str:
    lines = [MARKER, "### Feature-combinations check", "",
             f"Commit checked: `{head_sha}`. Policy: `{POLICY}` and the \"Feature combinations\" "
             f"section of `{TEMPLATE}`, from `{base_ref}`.", ""]
    counts = dict.fromkeys(STATUSES, 0)
    rows, skipped = [], []
    for title, it in zip(items, ans["items"]):
        counts[it["status"]] += 1
        if it["status"] == NOT_TRIGGERED:
            skipped.append(cell(title, 80))
        else:
            rows.append(f"| {cell(title, 80)} | **{it['status']}** | {cell(it['evidence'])} |")
    if rows:
        lines += ["| Item | Status | Evidence |", "|---|---|---|"] + rows
    else:
        lines.append("No item is triggered by this diff.")
    if skipped:
        lines += ["", "Not triggered by this diff: " + "; ".join(skipped) + "."]
    shown = [s for s in STATUSES if s in SUMMARY_STATUSES or (counts[s] and s != NOT_TRIGGERED)]
    lines += ["", "Summary: " + ", ".join(f"{counts[s]} {s}" for s in shown) + "."]
    notes = [n for n in ans.get("notes", []) if n.strip()][:5]
    if notes:
        lines += ["", "Notes:"] + [f"- {cell(n)}" for n in notes]
    lines += ["", f"<sub>{FOOTER} Cost of this run: about ${cost:.2f} ({MODEL}). {run_link}</sub>"]
    return "\n".join(lines)


def render_failure(head_sha: str, error: str, cost: float, run_link: str) -> str:
    return "\n".join([MARKER, "### Feature-combinations check", "",
                      f"The check could not run on commit `{head_sha}`: {cell(error, 600)}", "",
                      f"<sub>{FOOTER} Cost of this run: about ${cost:.2f} ({MODEL}). {run_link}</sub>"])


# --- The one comment ----------------------------------------------------------------

def find_comment(repo: str, pr: int, bot_login: str) -> dict | None:
    """The oldest comment by bot_login that carries MARKER, or None."""
    out = gh_text(["api", "--paginate", f"repos/{repo}/issues/{pr}/comments?per_page=100", "--jq", ".[]"])
    for line in out.splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        if (c.get("user") or {}).get("login") == bot_login and MARKER in (c.get("body") or ""):
            return c
    return None


def upsert_comment(repo: str, pr: int, body: str, bot_login: str) -> tuple[str, int]:
    """Update the marked comment, or create it. Returns ("updated" | "created", comment id)."""
    old = find_comment(repo, pr, bot_login)
    if old:
        gh_api("PATCH", f"repos/{repo}/issues/comments/{old['id']}", {"body": body})
        return "updated", old["id"]
    new = gh_api("POST", f"repos/{repo}/issues/{pr}/comments", {"body": body})
    return "created", (new or {}).get("id", 0)


# --- Main ------------------------------------------------------------------------

def print_plan(system: str, question: str, repo: str, pr: int, bot_login: str):
    print("=== System prompt (.github/fc-check/instructions.md) ===")
    print(system)
    print("=== Tool plan ===")
    print(f"model {MODEL}, effort {EFFORT}, max_tokens {MAX_TOKENS}, at most {MAX_TURNS} turns; "
          f"tool calls stop once the cost passes ${COST_LIMIT_USD:.2f}")
    for name, path in ROOTS.items():
        print(f"root {name}: {path}")
    for t in TOOLS:
        print(f"tool {t['name']}: {t['description']}")
    print("github tool allows: " + ", ".join(sorted(" ".join(p) for p in claude_bot.GH_ALLOWED)))
    print("git tool allows: " + ", ".join(sorted(claude_bot.GIT_ALLOWED)))
    try:
        c = find_comment(repo, pr, bot_login)
        print(f"comment: would {'update comment ' + str(c['id']) if c else 'create a new comment'} "
              f"(author {bot_login}, marker {MARKER})")
    except RuntimeError as e:
        print(f"comment: could not list the comments: {e}")
    print(f"=== First user message ({len(question)} characters) ===")
    print(question)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the prompt and the tool plan; no API call")
    ap.add_argument("--answer-file", help="with --dry-run: render the comment from this saved answer")
    ap.add_argument("--no-post", action="store_true", help="call the API and print the comment; do not post")
    ap.add_argument("--pr", type=int)
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "charmplusplus/charm"))
    ap.add_argument("--pr-dir", default=os.environ.get("PR_DIR"), help="checkout of the pull request's head")
    ap.add_argument("--base-dir", default=os.environ.get("BASE_DIR"), help="checkout of the base branch")
    ap.add_argument("--bot-login", default=os.environ.get("BOT_LOGIN", "github-actions[bot]"))
    a = ap.parse_args()
    local = a.dry_run or a.no_post
    repo = a.repo
    os.environ["GH_REPO"] = repo

    for name, d in (("pr", a.pr_dir), ("base", a.base_dir)):
        if not d or not Path(d).is_dir():
            sys.exit(f"directory for {name} not given or missing: {d}")
    policy = read_policy(Path(a.base_dir))
    if policy is None:
        return
    policy_text, section, items = policy
    ROOTS["pr"] = Path(a.pr_dir).resolve()

    if local:
        if not a.pr:
            sys.exit("--dry-run and --no-post need --pr")
        pr = a.pr
        info = gh_api("GET", f"repos/{repo}/pulls/{pr}")
    else:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        pr = event["pull_request"]["number"]
        info = gh_api("GET", f"repos/{repo}/pulls/{pr}")
        # The checked-out commit, which may be older than the API's current head.
        info["head"]["sha"] = event["pull_request"]["head"]["sha"]
        info["base"]["sha"] = event["pull_request"]["base"]["sha"]
    head_sha, base_sha, base_ref = info["head"]["sha"], info["base"]["sha"], info["base"]["ref"]
    if info.get("draft") and not local:
        print("The pull request is a draft. Posting nothing.")
        return

    diff, diff_source = get_diff(repo, pr, base_sha, head_sha)
    files = changed_files(repo, pr, diff)
    bump = submodule_bump(diff)
    rc_files = reconverse_files(bump) if bump else None
    fact_text, core = facts(files, rc_files, bump)
    print(f"PR #{pr} head {head_sha[:12]}: {len(files)} files, runtime-core {core}, "
          f"diff {len(diff or '')} characters from {diff_source}", flush=True)
    system = (HERE / "instructions.md").read_text()
    question = build_question(pr, info, head_sha, base_ref, policy_text, section, items,
                              fact_text, diff, diff_source)

    run_id = os.environ.get("GITHUB_RUN_ID")
    run_link = (f"[Run log]({os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}/actions/runs/{run_id})"
                if run_id else "Local run.")

    if a.dry_run:
        print_plan(system, question, repo, pr, a.bot_login)
        if a.answer_file:
            ans = parse_answer(Path(a.answer_file).read_text(), len(items), items)
            print("=== Comment rendered from the answer file ===")
            print(render_comment(ans, items, head_sha, base_ref, 0.0, run_link))
        return

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set (the secret ANTHROPIC_API_KEY_DESIGN_QA). Posting nothing.")
        return

    import anthropic

    def check(text):
        try:
            parse_answer(text, len(items), items)
            return None
        except ValueError as e:
            return str(e)

    usage: dict = {}
    try:
        answer, _ = claude_bot.ask(
            system, question, TOOLS, model=MODEL, effort=EFFORT, max_tokens=MAX_TOKENS,
            max_turns=MAX_TURNS, cost_limit=COST_LIMIT_USD, check_answer=check,
            budget_message="Not run: the budget for this check is used up. Answer now in the JSON "
                           "format with what you have, and say in notes what you could not check.",
            usage=usage)
        body = render_comment(parse_answer(answer, len(items), items), items, head_sha, base_ref,
                              usage["cost"], run_link)
        print(f"done: {usage['turns']} turns, ${usage['cost']:.2f}", flush=True)
    except anthropic.APIStatusError as e:
        msg = f"API error {e.status_code}: {e.message} (request {e.request_id})."
        print(msg, file=sys.stderr)
        if not a.no_post:
            upsert_comment(repo, pr, render_failure(head_sha, msg, usage.get("cost", 0.0), run_link),
                           a.bot_login)
        sys.exit(1)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        print(msg, file=sys.stderr)
        if not a.no_post:
            upsert_comment(repo, pr, render_failure(head_sha, msg, usage.get("cost", 0.0), run_link),
                           a.bot_login)
        raise

    if a.no_post:
        print("\n" + body)
    else:
        how, cid = upsert_comment(repo, pr, body, a.bot_login)
        print(f"comment {how}: {cid}")


if __name__ == "__main__":
    main()
