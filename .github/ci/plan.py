#!/usr/bin/env python3
"""Decide what a run of reconverse-ci.yaml builds and tests.

Reads TEST_DIRS, SHORT_DIRS, EVENT, REF, REPO, CHANGED_COUNT, TIER_INPUT and
REPORT_INPUT from the environment and the changed files of a pull request,
one per line, from the file named as the argument. Writes the job outputs to $GITHUB_OUTPUT and a
summary to $GITHUB_STEP_SUMMARY. The tiers and the rules for changed files
are described in doc/internals/ci-tiers.md.
"""
import os
import sys

FULL = os.environ["TEST_DIRS"].split()
SHORT = os.environ["SHORT_DIRS"].split()
EVENT = os.environ.get("EVENT", "pull_request")

# Directories outside TEST_DIRS that a job of its own runs.
JOB_DIRS = {
    "ampi": ["tests/ampi/", "tests/campi/", "examples/ampi/",
             "tests/charm++/migratable_threads/", "tests/charm++/collide/",
             "examples/charm++/wave2d/"],
    "syncft": ["tests/charm++/memckpt_rollback/", "tests/ampi/memckpt/",
               "tests/campi/jacobi3d/", "tests/charm++/load_balancing/lbsweep/",
               "tests/charm++/load_balancing/lb_userdata_test/"],
    "mpi_interop": ["tests/charm++/mpi-interop/"],
    "shared": ["benchmarks/charm++/pingpong/"],
    "stress": ["tests/charm++/anytime_bcastred/", "tests/charm++/qd/",
               "tests/charm++/megatest/"],
    "examples": ["examples/charm++/"],
    # Only a pull request limited to tests, examples or benchmarks leaves the
    # miniapps out; a change of the miniapps/ submodule runs the PR tier.
    "miniapps": [],
}
FLAGS = list(JOB_DIRS)


def is_doc(path):
    return (path.startswith("doc/") or path.endswith((".md", ".rst"))
            or path in ("CHANGES", "LICENSE", "README"))


def test_dir_of(path):
    """The TEST_DIRS entry that holds the path, the longest if several do."""
    held = [d for d in FULL if path.startswith(d + "/")]
    return max(held, key=len) if held else None


def classify(files):
    """Returns (kind, test directories changed, flags of the jobs changed)."""
    kinds, dirs, flags = set(), set(), set()
    for path in files:
        if path == ".github/workflows/reconverse-ci.yaml" or path.startswith(".github/ci/"):
            kinds.add("ci")
        elif is_doc(path) or path.startswith((".github/", "coverage/")):
            kinds.add("skip")
        elif path.startswith(("tests/", "examples/", "benchmarks/")):
            d = test_dir_of(path)
            jobs = [f for f, prefixes in JOB_DIRS.items() if path.startswith(tuple(prefixes))]
            if d:
                dirs.add(d)
            flags.update(jobs)
            shared = os.path.basename(path) == "Makefile" or path.endswith(".mk")
            if d or jobs or not (path.startswith("tests/") or shared):
                # A source file of an example or benchmark outside these lists
                # is run by no job here.
                kinds.add("tests")
            else:
                # Shared makefiles, or a test directory no list names.
                kinds.add("other")
        elif path.startswith("src/ck-ldb/"):
            kinds.add("ldb")
        else:
            kinds.add("other")
    return kinds, dirs, flags


def main():
    missing = [d for d in SHORT if d not in FULL]
    if missing:
        sys.exit("SHORT_DIRS entries not in TEST_DIRS: " + " ".join(missing))

    tier = "pr"
    if EVENT in ("push", "schedule") or os.environ.get("TIER_INPUT") == "full":
        tier = "full"
    out = {f: True for f in FLAGS}
    out["code"] = True
    x86, other = FULL, (FULL if tier == "full" else SHORT)
    win_build = FULL
    reason = "full tier" if tier == "full" else "PR tier"
    # Issues are filed only for the default branch of the main repository.
    main = (os.environ.get("REPO") == "charmplusplus/charm"
            and os.environ.get("REF") == "refs/heads/recharm")
    report = "live" if EVENT in ("push", "schedule") and main else "off"
    if EVENT == "workflow_dispatch":
        report = os.environ.get("REPORT_INPUT") or "dry"

    if EVENT == "pull_request":
        with open(sys.argv[1]) as f:
            files = [line.strip() for line in f if line.strip()]
        kinds, dirs, flags = classify(files)
        if "ci" in kinds:
            report = "dry"
        # The files API lists at most 3000 files.
        count = int(os.environ.get("CHANGED_COUNT") or 0)
        if not files or count >= 3000 or kinds & {"ci", "other"}:
            reason = "PR tier: the change is not limited to docs, tests or src/ck-ldb"
        elif "ldb" in kinds:
            reason = "PR tier without the MPI interop and shared-library jobs: src/ck-ldb and tests only"
            out.update(mpi_interop=False, shared=False)
        elif "tests" in kinds:
            reason = "short list plus the changed test directories: tests only"
            chosen = [d for d in FULL if d in SHORT or d in dirs]
            x86 = other = win_build = chosen
            for f in FLAGS:
                out[f] = f in flags
        else:
            reason = "no build: docs, .github or coverage/ only"
            out = {k: False for k in out}

    def plus(dirs, extra):
        return dirs if extra in dirs else dirs + [extra]

    out.update(
        tier=tier,
        report=report,
        dirs_x86=" ".join(x86),
        dirs_other=" ".join(other),
        # objloads needs the tracing build, which only the arm8 job makes.
        dirs_arm8=" ".join(plus(other, "tests/charm++/objloads")),
        # rescale and shrink_expand carry out rescales only in the shrinkexpand build.
        dirs_shrinkexpand=" ".join(plus(plus(other, "tests/charm++/rescale"), "examples/charm++/shrink_expand")),
        dirs_win_build=" ".join(win_build),
    )
    with open(os.environ.get("GITHUB_OUTPUT", "/dev/stdout"), "a") as f:
        for k, v in out.items():
            if isinstance(v, bool):
                v = "true" if v else "false"
            f.write(f"{k}={v}\n")
    with open(os.environ.get("GITHUB_STEP_SUMMARY", "/dev/stderr"), "a") as f:
        f.write(f"**{reason}**\n\n")
        if out["code"]:
            f.write(f"- Linux x86_64: {len(x86)} directories\n")
            f.write(f"- other platforms: {len(other)} directories\n")
            skipped = [k for k in FLAGS if not out[k]]
            if skipped:
                f.write("- not run: " + ", ".join(skipped) + "\n")


if __name__ == "__main__":
    main()
