#!/usr/bin/env python3
"""Report the failures of a reconverse-ci.yaml run as issues.

One open issue per failing test directory (label ci-failure, title
"CI failure: <directory>"): the first failure opens it and each later one adds
a comment. A job that failed outside a test directory is reported under its
name and failed step. A scheduled run also posts a summary comment on the
issue whose number is in STATUS_ISSUE, when that is set.

  report.py <directory of downloaded ci-results-* artifacts>

Environment: GH_TOKEN, REPO, RUN_ID, RUN_ATTEMPT, SHA, EVENT, MODE (live or
dry), STATUS_ISSUE. With MODE=dry nothing is posted: the text goes to the log
and the step summary.
"""
import collections
import csv
import glob
import json
import os
import subprocess
import sys

REPO = os.environ["REPO"]
RUN_ID = os.environ["RUN_ID"]
ATTEMPT = os.environ.get("RUN_ATTEMPT", "1")
SHA = os.environ.get("SHA", "")
EVENT = os.environ.get("EVENT", "")
LIVE = os.environ.get("MODE") == "live"
STATUS_ISSUE = os.environ.get("STATUS_ISSUE", "")
LABEL = "ci-failure"
RUN_URL = f"https://github.com/{REPO}/actions/runs/{RUN_ID}"


def gh(*args, stdin=None):
    r = subprocess.run(["gh", *args], input=stdin, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"gh {' '.join(args[:4])}...: {r.stderr.strip()}")
    return r.stdout


def post(title, body, summary):
    """Comment on the open issue with this title, or open it. Returns its reference."""
    if not LIVE:
        print(f"--- would report under \"{title}\":\n{body}\n")
        summary.append(f"- would report: {title}")
        return title
    found = json.loads(gh("issue", "list", "-R", REPO, "--label", LABEL, "--state", "open",
                          "--search", f'in:title "{title}"', "--json", "number,title", "-L", "50"))
    for issue in found:
        if issue["title"] == title:
            gh("issue", "comment", str(issue["number"]), "-R", REPO, "--body-file", "-", stdin=body)
            return f"#{issue['number']}"
    url = gh("issue", "create", "-R", REPO, "--label", LABEL, "--title", title,
             "--body-file", "-", stdin=body).strip()
    return "#" + url.rsplit("/", 1)[-1]


def main():
    root = sys.argv[1]
    rows = []
    for path in glob.glob(os.path.join(root, "*", "results.tsv")):
        with open(path) as f:
            for r in csv.reader(f, delimiter="\t"):
                if len(r) == 6:
                    rows.append(dict(zip(("job", "label", "dir", "status", "rc", "secs"), r),
                                     folder=os.path.dirname(path)))
    jobs = json.loads(gh("api", "--paginate", "--slurp",
                         f"repos/{REPO}/actions/runs/{RUN_ID}/attempts/{ATTEMPT}/jobs"))
    jobs = [j for page in jobs for j in page["jobs"] if j["name"] not in ("plan", "report")]

    head = f"Run {RUN_URL} ({EVENT}), commit {SHA[:9]}.\n\n"
    summary, reported = [], []

    by_dir = collections.defaultdict(list)
    for r in rows:
        if r["status"] != "pass":
            by_dir[r["dir"]].append(r)
    for d, fails in sorted(by_dir.items()):
        body = head + "| job | step | result | seconds |\n|---|---|---|---|\n"
        for r in fails:
            body += f"| {r['job']} | {r['label']} | {r['status']} (exit code {r['rc']}) | {r['secs']} |\n"
        first = fails[0]
        log = os.path.join(first["folder"], f"{first['label']}-{d.replace('/', '_')}.log")
        if os.path.exists(log):
            with open(log, errors="replace") as f:
                tail = "".join(f.readlines()[-60:])[-20000:]
            body += f"\nEnd of the output in {first['job']}, {first['label']}:\n\n```\n{tail}\n```\n"
        ref = post(f"CI failure: {d}", body, summary)
        reported.append(f"{d}: {', '.join(sorted({r['job'] for r in fails}))} ({ref})")

    # Jobs that failed with no failing directory recorded: a build or setup
    # step, or a job that never started.
    jobs_with_rows = {r["job"] for r in rows if r["status"] != "pass"}
    for j in jobs:
        if j["conclusion"] not in ("failure", "cancelled", "timed_out") or j["name"] in jobs_with_rows:
            continue
        step = next((s["name"] for s in j.get("steps", []) if s["conclusion"] == "failure"), None)
        what = step or ("did not start" if not j.get("steps") else j["conclusion"])
        body = head + f"Job `{j['name']}`: {what}. Log: {j['html_url']}\n"
        ref = post(f"CI failure: job {j['name']} ({what})", body, summary)
        reported.append(f"job {j['name']}: {what} ({ref})")

    if EVENT == "schedule" or not LIVE:
        text = head + "| job | result | directories run | failed | minutes of builds and tests |\n|---|---|---|---|---|\n"
        for j in sorted(jobs, key=lambda j: j["name"]):
            mine = [r for r in rows if r["job"] == j["name"]]
            ran = len({(r["label"], r["dir"]) for r in mine if r["label"] != "build"})
            bad = len({(r["label"], r["dir"]) for r in mine if r["status"] != "pass"})
            mins = sum(int(r["secs"]) for r in mine) / 60
            text += f"| {j['name']} | {j['conclusion']} | {ran} | {bad} | {mins:.1f} |\n"
        text += "\n" + ("Failures:\n" + "".join(f"- {r}\n" for r in reported) if reported else "No failures.\n")
        if LIVE and STATUS_ISSUE:
            gh("issue", "comment", STATUS_ISSUE, "-R", REPO, "--body-file", "-", stdin=text)
        else:
            print(text)
            summary.insert(0, text)

    with open(os.environ.get("GITHUB_STEP_SUMMARY", "/dev/null"), "a") as f:
        f.write("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
