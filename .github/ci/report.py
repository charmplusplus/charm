#!/usr/bin/env python3
"""Report the failures of a reconverse-ci.yaml run as issues.

One open issue per failing test directory (label ci-failure, title
"CI failure: <directory>"): the first failure opens it and each later one adds
a comment. A job that failed outside a test directory, or in more than
MANY directories at once (a broken build or runner), is reported under its
name. A scheduled run also posts a summary comment on the
issue whose number is in STATUS_ISSUE, when that is set.

  report.py <directory of downloaded ci-results-* artifacts>

Environment: GH_TOKEN, REPO, RUN_ID, RUN_ATTEMPT, SHA, EVENT, MODE (live or
dry), STATUS_ISSUE. With MODE=dry nothing is posted: the text goes to the log
and the step summary.
"""
import collections
import csv
import datetime
import glob
import json
import os
import re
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
KIND = "kind:ci"   # added to a new issue, with LABEL
MANY = 10
# Steps whose failures are the directories in results.tsv.
DIR_STEPS = ("build tests", "test (", "repeat ")
RUN_URL = f"https://github.com/{REPO}/actions/runs/{RUN_ID}"


def gh(*args, stdin=None, check=True):
    r = subprocess.run(["gh", *args], input=stdin, capture_output=True, text=True)
    if r.returncode != 0 and not check:
        return None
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
                          "--json", "number,title", "-L", "1000"))
    for issue in found:
        if issue["title"] == title:
            gh("issue", "comment", str(issue["number"]), "-R", REPO, "--body-file", "-", stdin=body)
            return f"#{issue['number']}"
    # Without KIND if that label is missing, so the report is still filed.
    url = (gh("issue", "create", "-R", REPO, "--label", LABEL, "--label", KIND, "--title", title,
              "--body-file", "-", stdin=body, check=False)
           or gh("issue", "create", "-R", REPO, "--label", LABEL, "--title", title,
                 "--body-file", "-", stdin=body)).strip()
    return "#" + url.rsplit("/", 1)[-1]


def when(t):
    return datetime.datetime.fromisoformat(t.replace("Z", "+00:00")) if t else None


def minutes(a, b):
    """Minutes from time a to time b of the jobs API, or "-" when either is missing."""
    a, b = when(a), when(b)
    return f"{(b - a).total_seconds() / 60:.0f}" if a and b and b >= a else "-"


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

    again = f", attempt {ATTEMPT}" if ATTEMPT != "1" else ""
    head = f"Run {RUN_URL} ({EVENT}{again}), commit {SHA[:9]}.\n\n"
    summary, reported = [], []

    failing = [r for r in rows if r["status"] != "pass"]
    per_job = collections.Counter(r["job"] for r in failing)
    broken = {j for j, n in per_job.items() if n > MANY}
    by_dir = collections.defaultdict(list)
    for r in failing:
        if r["job"] not in broken:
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
            # A fence longer than any run of backticks in the output.
            runs = [len(m) for m in re.findall(r"`+", tail)]
            fence = "`" * max(3, max(runs, default=0) + 1)
            body += f"\nEnd of the output in {first['job']}, {first['label']}:\n\n{fence}\n{tail}\n{fence}\n"
        ref = post(f"CI failure: {d}", body, summary)
        reported.append(f"{d}: {', '.join(sorted({r['job'] for r in fails}))} ({ref})")

    # Failures that are not one directory's: a setup, build or other step,
    # or a job in which more than MANY directories failed. A job that was
    # given no runner (no steps) is not a failure of the code: in a run's
    # first attempt it gets no issue, and the table below says so;
    # ci-rerun.yaml runs such jobs again when no other job failed. With no
    # runner in a later attempt too, the job has not run at all for this
    # commit, and that is reported.
    for j in jobs:
        if j["conclusion"] not in ("failure", "cancelled", "timed_out"):
            continue
        if not j.get("steps"):
            j["conclusion"] = "no runner"
            if ATTEMPT == "1":
                continue
        steps = [s["name"] for s in j.get("steps") or [] if s["conclusion"] == "failure"]
        if j["name"] in broken:
            whats = [f"{per_job[j['name']]} directories failed"]
        else:
            whats = [s for s in steps if not s.startswith(DIR_STEPS)]
            if not steps:
                whats = [j["conclusion"]]
        for what in whats:
            body = head + f"Job `{j['name']}`: {what}. Log: {j['html_url']}\n"
            ref = post(f"CI failure: job {j['name']} ({what})", body, summary)
            reported.append(f"job {j['name']}: {what} ({ref})")

    if EVENT == "schedule" or not LIVE:
        # "job minutes" is the job's start to its end; "waited" is the time
        # the job was queued before a runner took it. A job that got no
        # runner has the time it was queued as its start, so all of its time
        # is waiting. A rerun of part of a run lists the other jobs too, with
        # their old start and end (before this attempt queued them): their
        # minutes are shown but are not in the two totals.
        text = head + ("| job | result | directories run | failed | minutes of builds and tests "
                       "| job minutes | waited |\n|---|---|---|---|---|---|---|\n")
        starts, ends, work, kept = [], [], 0.0, 0
        for j in sorted(jobs, key=lambda j: j["name"]):
            mine = [r for r in rows if r["job"] == j["name"]]
            ran = len({(r["label"], r["dir"]) for r in mine if r["label"] != "build"})
            bad = len({(r["label"], r["dir"]) for r in mine if r["status"] != "pass"})
            mins = sum(int(r["secs"]) for r in mine) / 60
            queued, start, end = (when(j.get(k)) for k in ("created_at", "started_at", "completed_at"))
            took, waited = minutes(j.get("started_at"), j.get("completed_at")), minutes(j.get("created_at"), j.get("started_at"))
            if j["conclusion"] == "no runner":
                took, waited = "-", minutes(j.get("created_at"), j.get("completed_at"))
            if queued and start and start < queued:
                kept += 1
            else:
                starts += [queued] if queued else []
                ends += [end] if end else []
                if start and end and end >= start and j["conclusion"] != "no runner":
                    work += (end - start).total_seconds() / 60
            text += f"| {j['name']} | {j['conclusion']} | {ran} | {bad} | {mins:.1f} | {took} | {waited} |\n"
        if starts and ends and max(ends) >= min(starts):
            wall = (max(ends) - min(starts)).total_seconds() / 60
            text += (f"\nFirst job queued to last job finished: {wall:.0f} minutes. "
                     f"Sum of the jobs' minutes: {work:.0f}.")
            if kept:
                text += f" Both leave out the {kept} jobs kept from an earlier attempt."
            text += "\n"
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
