#!/usr/bin/env python3
"""Report a site run's failures as issues, as .github/ci/report.py does for CI.

Reads the output of tests/reconverse-site-run.sh (its RESULT and SUMMARY
lines) and files one issue per failing test directory, with the title and
label the CI report uses ("CI failure: <directory>", ci-failure), so a
directory that fails in CI and on a site has one issue.

  report.py <site> <name>=<charm tree> ...

<name> says what the run was, for example cpu-2nodes or gpu-1node; the run's
output is site-run.out in its tree, and each test's output is where the site
run script leaves it. An output without a SUMMARY line is a run that did not
finish (build failure, job limit, node failure) and is reported under the
site's name, as is a run in which more than MANY directories failed.

Environment: REPO (default charmplusplus/charm), MODE (live or dry; dry prints
and posts nothing), STATUS_ISSUE (optional: an issue that gets a summary
comment), SLURM_JOB_ID.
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
MANY = 10
RESULT = re.compile(r"^RESULT (\S+) (\S+) exit=(\S+)(?: (.*))?$")


def run(*args, stdin=None, cwd=None):
    r = subprocess.run(args, input=stdin, capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f"{' '.join(args[:4])}...: {r.stderr.strip()}")
    return r.stdout


def post(title, body):
    """Comment on the open issue with this title, or open it. Returns its reference."""
    if not LIVE:
        print(f"--- would report under \"{title}\":\n{body}\n")
        return title
    found = json.loads(run("gh", "issue", "list", "-R", REPO, "--label", LABEL, "--state", "open",
                           "--json", "number,title", "-L", "1000"))
    for issue in found:
        if issue["title"] == title:
            run("gh", "issue", "comment", str(issue["number"]), "-R", REPO, "--body-file", "-", stdin=body)
            return f"#{issue['number']}"
    url = run("gh", "issue", "create", "-R", REPO, "--label", LABEL, "--title", title,
              "--body-file", "-", stdin=body).strip()
    return "#" + url.rsplit("/", 1)[-1]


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
    tree0 = runs[0].split("=", 1)[1]
    sha = run("git", "rev-parse", "--short=9", "HEAD", cwd=tree0).strip()
    sub = run("git", "rev-parse", "--short=9", "HEAD:contrib/reconverse", cwd=tree0).strip()
    head = (f"Site run on {site}, charm {sha}, reconverse {sub}, "
            f"Slurm job {os.environ.get('SLURM_JOB_ID', 'none')}.\n\n")

    by_dir = collections.defaultdict(list)
    table, reported = [], []
    for spec in runs:
        name, tree = spec.split("=", 1)
        path = os.path.join(tree, "site-run.out")
        rows, finished, first = [], False, ""
        if os.path.exists(path):
            with open(path, errors="replace") as f:
                for line in f:
                    first = first or line.strip()
                    m = RESULT.match(line.rstrip("\n"))
                    if m:
                        rows.append(m.groups())
                    finished = finished or line.startswith("SUMMARY:")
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
        state = "finished" if finished else "did not finish"
        table.append(f"| {name} | {state} | {len(dirs)} | {len({r[0] for r in bad})} | {skipped} |")
        if not finished:
            what = "the run did not finish" if rows or first else "the run did not start"
            body = head + f"Run `{name}`: {what}; {len(rows)} results before it stopped. Output: `{path}` on {site}.\n"
            ref = post(f"CI failure: site {site} ({name}: {what})", body)
            reported.append(f"{name}: {what} ({ref})")
        if len({r[0] for r in bad}) > MANY:
            body = head + f"Run `{name}`: {len({r[0] for r in bad})} directories failed. Output: `{path}` on {site}.\n"
            ref = post(f"CI failure: site {site} ({name}: many directories failed)", body)
            reported.append(f"{name}: many directories failed ({ref})")
        else:
            for d, shape, code, reason in bad:
                by_dir[d].append((name, shape, code, reason or "", tree))

    for d, fails in sorted(by_dir.items()):
        body = head + "| run | shape | exit | reason |\n|---|---|---|---|\n"
        for name, shape, code, reason, _ in fails:
            body += f"| {name} | {shape} | {code} | {reason.replace('|', '/')} |\n"
        shape, tree = fails[0][1], fails[0][4]
        body += tail(os.path.join(tree, d, "site-build.out" if shape == "build" else f"site-{shape}.out"))
        ref = post(f"CI failure: {d}", body)
        reported.append(f"{d}: {', '.join(sorted({f[0] for f in fails}))} ({ref})")

    text = head + "| run | state | directories | failed | skipped lines |\n|---|---|---|---|---|\n"
    text += "\n".join(table) + "\n\n"
    text += "Failures:\n" + "".join(f"- {r}\n" for r in reported) if reported else "No failures.\n"
    if LIVE and STATUS_ISSUE:
        run("gh", "issue", "comment", STATUS_ISSUE, "-R", REPO, "--body-file", "-", stdin=text)
    else:
        print(text)


if __name__ == "__main__":
    main()
