#!/usr/bin/env python3
"""Answer a /design-qa comment on a pull request with Claude, and post the reply.

.github/workflows/design-qa.yaml runs this. It calls the Messages API directly
with read-only tools (read a file, list files, grep, git log/show/blame, gh
issue and pull request reads), not through Claude Code. The tools and the
model loop are in .github/bot-common/claude_bot.py, which fc-check shares.
instructions.md next to this file is the system prompt.

Local test, which prints the answer instead of posting it:

  ANTHROPIC_API_KEY=... python3 answer.py --dry-run --pr 4284 \\
      --charm <checkout of the PR branch> --lci <LCI checkout> \\
      --notes <charm-notes checkout> --question "..."
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import anthropic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bot-common"))
from claude_bot import ROOTS, defuse_mentions, gh_api, make_tools  # noqa: E402
import claude_bot  # noqa: E402

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 32000
MAX_TURNS = 40
COST_LIMIT_USD = 4.0
REPO = "charmplusplus/charm"

ROOT_PROP = {
    "type": "string",
    "enum": ["charm", "lci", "charm-notes"],
    "description": "charm: the pull request's branch, with the reconverse "
    "submodule at contrib/reconverse. lci: the LCI sources reconverse pins. "
    "charm-notes: the practitioner notes.",
}

TOOLS = make_tools(ROOT_PROP, "Run git log, git show or git blame. "
                   "The history is shallow (about 50 commits on the charm root).")


# --- GitHub ------------------------------------------------------------------

def pr_context(pr: int) -> tuple[str, list[str]]:
    p = subprocess.run(["gh", "pr", "view", str(pr), "-R", REPO, "--json", "title,files"],
                       capture_output=True, text=True, timeout=120, check=True)
    info = json.loads(p.stdout)
    docs = [f["path"] for f in info.get("files", [])
            if f["path"].startswith("doc/") and f["path"].endswith(".md")]
    return info.get("title", ""), docs


def review_thread(pr: int, comment: dict) -> list[dict]:
    """Earlier comments in the review thread of a comment on a line of the diff."""
    root_id = comment.get("in_reply_to_id") or comment["id"]
    p = subprocess.run(["gh", "api", "--paginate", f"repos/{REPO}/pulls/{pr}/comments?per_page=100",
                        "--jq", ".[] | {id, in_reply_to_id, created_at, body, user: {login: .user.login}}"],
                       capture_output=True, text=True, timeout=120, check=True)
    comments = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
    thread = [c for c in comments
              if (c["id"] == root_id or c.get("in_reply_to_id") == root_id) and c["id"] != comment["id"]]
    thread.sort(key=lambda c: c["created_at"])
    return thread[-10:]


# --- The model ------------------------------------------------------------------

def ask(question_block: str) -> tuple[str, dict]:
    system = (HERE / "instructions.md").read_text()
    return claude_bot.ask(system, question_block, TOOLS, model=MODEL, effort=EFFORT,
                          max_tokens=MAX_TOKENS, max_turns=MAX_TURNS, cost_limit=COST_LIMIT_USD)


def build_question(pr: int, title: str, docs: list[str], author: str, body: str,
                   review: dict | None, thread: list[dict]) -> str:
    lines = [f"Pull request #{pr}: {title}",
             "Design document(s) in this pull request: " + (", ".join(docs) or "none found under doc/"),
             ""]
    if review:
        lines += [f"{author} commented on a line of the diff: {review.get('path')}, "
                  f"line {review.get('line') or review.get('original_line')}.",
                  "The diff hunk the comment is attached to:", "```diff", review.get("diff_hunk", ""), "```"]
        if thread:
            lines.append("Earlier comments in this thread, oldest first:")
            for c in thread:
                lines += [f"--- {c['user']['login']}:", c["body"][:3000]]
            lines.append("---")
    else:
        lines.append(f"{author} commented on the pull request's conversation tab. If the comment refers "
                     f"to earlier comments, read them with the github tool: pr view {pr} --comments.")
    lines += ["", "The comment:", "<comment>", body, "</comment>"]
    return "\n".join(lines)


def main():
    global REPO
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the answer; do not post")
    ap.add_argument("--pr", type=int)
    ap.add_argument("--question")
    ap.add_argument("--charm", default=os.environ.get("CHARM_DIR"))
    ap.add_argument("--lci", default=os.environ.get("LCI_DIR"))
    ap.add_argument("--notes", default=os.environ.get("NOTES_DIR"))
    a = ap.parse_args()
    for name, d in (("charm", a.charm), ("lci", a.lci), ("charm-notes", a.notes)):
        if not d or not Path(d).is_dir():
            sys.exit(f"directory for root {name} not given or missing: {d}")
        ROOTS[name] = Path(d).resolve()

    review = None
    thread: list[dict] = []
    if a.dry_run:
        if not (a.pr and a.question):
            sys.exit("--dry-run needs --pr and --question")
        pr, body, author = a.pr, a.question, "the person asking"
    else:
        REPO = os.environ["GITHUB_REPOSITORY"]
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        comment = event["comment"]
        body, author = comment["body"], comment["user"]["login"]
        if os.environ["GITHUB_EVENT_NAME"] == "pull_request_review_comment":
            pr = event["pull_request"]["number"]
            review = comment
            kind = "pulls"
        else:
            pr = event["issue"]["number"]
            kind = "issues"
        gh_api("POST", f"repos/{REPO}/{kind}/comments/{comment['id']}/reactions", {"content": "eyes"})
        if review:
            thread = review_thread(pr, comment)
    os.environ["GH_REPO"] = REPO

    run_id = os.environ.get("GITHUB_RUN_ID")
    run_link = (f"[Run log]({os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{REPO}/actions/runs/{run_id})"
                if run_id else "Local run")
    try:
        title, docs = pr_context(pr)
        answer, usage = ask(build_question(pr, title, docs, author, body, review, thread))
        reply = (defuse_mentions(answer)
                 + f"\n\n<sub>design-qa bot ({MODEL}). This answer cost about ${usage['cost']:.2f}, "
                 f"paid from a budget set aside for these questions. {run_link}</sub>")
        print(f"done: {usage['turns']} turns, ${usage['cost']:.2f}", flush=True)
    except anthropic.APIStatusError as e:
        reply = (f"The design-qa bot could not answer: API error {e.status_code}: {e.message} "
                 f"(request {e.request_id}). {run_link}")
        print(reply, file=sys.stderr)
        if not a.dry_run:
            post(review, pr, reply)
        sys.exit(1)
    except Exception as e:
        reply = f"The design-qa bot failed: {type(e).__name__}: {e}. {run_link}"
        print(reply, file=sys.stderr)
        if not a.dry_run:
            post(review, pr, reply)
        raise

    if a.dry_run:
        print("\n" + reply)
    else:
        post(review, pr, reply)


def post(review: dict | None, pr: int, body: str):
    if review:
        gh_api("POST", f"repos/{REPO}/pulls/{pr}/comments/{review['id']}/replies", {"body": body})
    else:
        gh_api("POST", f"repos/{REPO}/issues/{pr}/comments", {"body": body})


if __name__ == "__main__":
    main()
