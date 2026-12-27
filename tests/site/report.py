#!/usr/bin/env python3
"""Report a site run's failures as issues, as .github/ci/report.py does for CI.

Reads the output of tests/reconverse-site-run.sh (its RESULT and SUMMARY
lines) and files one issue per failing test directory, with the title and
label the CI report uses ("CI failure: <directory>", ci-failure), so a
directory that fails in CI and on a site has one issue.

  report.py <site> <name>=<charm tree>[=<output file>] ...

<name> says what the run was, for example cpu-2nodes or gpu-1node; the run's
output is the named file (default site-run.out in its tree), and each test's
output is where the site run script leaves it. A run is reported under the
site's name when it has no output file (it did not start), when the file has
an "update failed" or "build failed" line, when the file has no SUMMARY line
(it did not finish: job limit, node failure), and when more than MANY
directories failed. A report that cannot be posted is printed, and the exit
status is then not zero.

Environment: REPO (default charmplusplus/charm), MODE (live or dry; dry prints
and posts nothing), STATUS_ISSUE (optional: an issue that gets a summary
comment), WEEKLY_SHA (the commit to name when no run got as far as checking
one out), SLURM_JOB_ID.
"""
import collections
import json
import os
import re
import subprocess
import sys

REPO = os.environ.get("REPO", "charmplusplus/charm")
LIVE = os.environ.get("MODE") == "live"
STATUS_ISSUE = os.environ.get("STATUS_ISSUE", "")
LABEL = "ci-failure"
MORE_LABELS = ("kind:ci", "seen:run")   # added to a new issue, with LABEL
MANY = 10
RESULT = re.compile(r"^RESULT (\S+) (\S+) exit=(\S+)(?: (.*))?$")
BROKEN = re.compile(r"^(update|build) failed")
not_posted = []


def run(*args, stdin=None, cwd=None):
    # Not capture_output and text: the system python3 of a site may be 3.6.
    r = subprocess.run(args, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args[:4])}...: {r.stderr.strip()}")
    return r.stdout


def file_issue(title, body):
    """Comment on the open issue with this title, or open it. Returns its reference."""
    found = json.loads(run("gh", "issue", "list", "-R", REPO, "--label", LABEL, "--state", "open",
                           "--json", "number,title", "-L", "1000"))
    for issue in found:
        if issue["title"] == title:
            run("gh", "issue", "comment", str(issue["number"]), "-R", REPO, "--body-file", "-", stdin=body)
            return f"#{issue['number']}"
    create = ("gh", "issue", "create", "-R", REPO, "--title", title, "--body-file", "-", "--label", LABEL)
    more = [a for label in MORE_LABELS for a in ("--label", label)]
    try:
        url = run(*create, *more, stdin=body)
    except RuntimeError:
        # Without MORE_LABELS if one is missing, so the report is still filed.
        url = run(*create, stdin=body)
    return "#" + url.strip().rsplit("/", 1)[-1]


def try_post(what, body, action):
    """action()'s result; if it fails, print the report and go on with the next one."""
    try:
        return action()
    except (RuntimeError, OSError, ValueError) as e:
        not_posted.append(what)
        print(f"--- could not post \"{what}\": {e}\n{body}\n")
        return "not posted"


def post(title, body):
    """Report under this title. Returns the issue's reference."""
    if not LIVE:
        print(f"--- would report under \"{title}\":\n{body}\n")
        return title
    return try_post(title, body, lambda: file_issue(title, body))


def commit(tree):
    """The commits checked out in a run's tree, or None if they cannot be read."""
    try:
        sha = run("git", "rev-parse", "--short=9", "HEAD", cwd=tree).strip()
        sub = run("git", "rev-parse", "--short=9", "HEAD:contrib/reconverse", cwd=tree).strip()
    except (RuntimeError, OSError):
        return None
    return f"charm {sha}, reconverse {sub}"


def tail(path):
    """The end of a test's output, in a fence longer than any run of backticks in it."""
    if not os.path.exists(path):
        return ""
    with open(path, errors="replace") as f:
        text = "".join(f.readlines()[-60:])[-20000:]
    fence = "`" * max(3, max((len(m) for m in re.findall(r"`+", text)), default=0) + 1)
    return f"\nEnd of the output ({os.path.basename(path)}):\n\n{fence}\n{text}\n{fence}\n"


def main():
    site, runs = sys.argv[1], sys.argv[2:]
    commits = {}

    def head(names):
        """A report's first lines; with each named run's commit if the runs' commits differ."""
        known = set(commits.values()) - {None}
        if len(known) > 1:
            at = "; ".join(f"{n}: {commits[n] or 'clone not updated'}" for n in names)
        elif known:
            at = known.pop()
        else:
            at = f"charm {os.environ.get('WEEKLY_SHA', '')[:9] or 'unknown'}"
        return f"Site run on {site}, {at}, Slurm job {os.environ.get('SLURM_JOB_ID', 'none')}.\n\n"

    by_dir = collections.defaultdict(list)
    table, reported = [], []
    specs = []
    for spec in runs:
        name, tree, path = (spec.split("=", 2) + [""])[:3]
        path = path or os.path.join(tree, "site-run.out")
        rows, state = [], "did not start"
        if os.path.exists(path):
            state = "did not finish"
            with open(path, errors="replace") as f:
                for line in f:
                    m = RESULT.match(line.rstrip("\n"))
                    if m:
                        rows.append(m.groups())
                    elif BROKEN.match(line):
                        state = line.strip()
                    elif line.startswith("SUMMARY:"):
                        state = "finished"
        # Until the job has updated its clone, the clone is at an older commit.
        updated = state != "did not start" and not state.startswith("update failed")
        commits[name] = commit(tree) if updated else None
        specs.append((name, tree, path, rows, state))

    for name, tree, path, rows, state in specs:
        bad = [r for r in rows if r[2] != "0"]
        dirs = {r[0] for r in rows}
        # A test that could not run for lack of a device says "skipped: <why>".
        skipped = 0
        for d in dirs:
            for shape in {r[1] for r in rows if r[0] == d}:
                out = os.path.join(tree, d, f"site-{shape}.out")
                if os.path.exists(out):
                    with open(out, errors="replace") as f:
                        skipped += sum(1 for line in f if "skipped:" in line)
        table.append(f"| {name} | {state.replace('|', '/')} | {len(dirs)} | {len({r[0] for r in bad})} | {skipped} |")
        if state != "finished":
            m = BROKEN.match(state)
            what = m.group() if m else f"the run {state}"
            detail = state if m else what
            if state == "did not finish":
                detail += f"; {len(rows)} results before it stopped"
            body = head([name]) + f"Run `{name}`: {detail}. Output: `{path}` on {site}.\n"
            ref = post(f"CI failure: site {site} ({name}: {what})", body)
            reported.append(f"{name}: {what} ({ref})")
        if len({r[0] for r in bad}) > MANY:
            body = head([name]) + f"Run `{name}`: {len({r[0] for r in bad})} directories failed. Output: `{path}` on {site}.\n"
            ref = post(f"CI failure: site {site} ({name}: many directories failed)", body)
            reported.append(f"{name}: many directories failed ({ref})")
        else:
            for d, shape, code, reason in bad:
                by_dir[d].append((name, shape, code, reason or "", tree))

    for d, fails in sorted(by_dir.items()):
        names = sorted({f[0] for f in fails})
        body = head(names) + "| run | shape | exit | reason |\n|---|---|---|---|\n"
        for name, shape, code, reason, _ in fails:
            body += f"| {name} | {shape} | {code} | {reason.replace('|', '/')} |\n"
        shape, tree = fails[0][1], fails[0][4]
        body += tail(os.path.join(tree, d, "site-build.out" if shape == "build" else f"site-{shape}.out"))
        ref = post(f"CI failure: {d}", body)
        reported.append(f"{d}: {', '.join(names)} ({ref})")

    text = head(list(commits)) + "| run | state | directories | failed | skipped lines |\n|---|---|---|---|---|\n"
    text += "\n".join(table) + "\n\n"
    text += "Failures:\n" + "".join(f"- {r}\n" for r in reported) if reported else "No failures.\n"
    if LIVE and STATUS_ISSUE:
        try_post(f"summary on #{STATUS_ISSUE}", text, lambda: run(
            "gh", "issue", "comment", STATUS_ISSUE, "-R", REPO, "--body-file", "-", stdin=text))
    else:
        print(text)
    if not_posted:
        sys.exit(f"{len(not_posted)} reports could not be posted; they are printed above")


if __name__ == "__main__":
    main()
