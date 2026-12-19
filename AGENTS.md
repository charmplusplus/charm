# Working on Charm++ with an AI coding agent

This file is read by agent tools that look for `AGENTS.md`; `CLAUDE.md`
next to it imports it for Claude Code. It says where the knowledge is, not
how to code.

## Read these first

- **The manual**, <https://charm.readthedocs.io> (source under `doc/`):
  what an application calls, what an option means, how to build and run.
- **`doc/internals/`**: how the runtime works inside, one chapter per
  subsystem, with the files in `src/` each chapter describes. Start at
  `doc/internals/README.md`. A change to a subsystem that has a chapter
  updates the chapter in the same pull request.
- **The practitioner notes**, <https://github.com/charmplusplus/charm-notes>:
  dated lessons from real runs, a syntax quick reference, machine
  profiles, and an LCI reference. The repository is a skill: clone it and
  link it as `~/.claude/skills/charm-notes` (Claude Code) or upload the
  package it builds (claude.ai). Prefer a dated note over general memory
  of Charm++ when they disagree, and say which note you relied on.

## Testing

- `tests/`, `examples/` and `benchmarks/` each have a `make test`; the
  manual's "Testing and coverage" section explains the targets.
- Every pull request runs the directories listed in `TEST_DIRS` of
  `.github/workflows/reconverse-ci.yaml` on Linux x86_64 and those in
  `SHORT_DIRS` on the other platforms; pushes to `recharm` and a nightly
  run cover `TEST_DIRS` everywhere (`doc/internals/ci-tiers.md`). A change
  to the runtime is expected to come with a test that reaches it.
- `doc/release-testing.md` lists the runs a release needs beyond CI: site
  runs on real networks, a memory-checking run and the newest compilers.
- How much of `src/` and reconverse the tests reach is measured weekly at
  <https://charmplusplus.org/charm-coverage/>; `coverage/README.md` has
  the recipe for measuring locally and the traps in reading the numbers.

## Feature combinations

Rules and the matrix of feature pairs: `doc/internals/feature-combinations.md`.
They apply to a pull request that changes `src/ck-core`, `src/ck-ldb`,
`src/conv-*` or the runtime part of `src/util`.

- The description's "Feature combinations" section starts with the
  template's line of links to the policy (sections 1, 2, 4 and 4.1, as
  full github.com URLs; a relative path does not resolve in a pull request
  description). Keep that line, so a reviewer can look up F1-F6, the cell
  ids and the status words.
- Before review, the description gives a status word for every matrix cell
  in the feature's row and column, and the pull request changes the matrix
  in the same diff. A cell left out is "not considered, unchecked".
- A review finding is classified first. In a supported cell: fix it, with a
  test that fails without the fix. Outside: one refusal (an abort whose
  message names both features, the remedy and the cell id) and an issue.
- Every added hold, hook, buffer or state split names the supported cell
  that needs it and a test that fails when it is removed.
- Protection against migration uses the `CkLocRec` migration hold; a feature
  does not add its own check at pack time.
- No timer decides protocol state, and no test orders events by a delay.
- Before fixing a corner case, check the issue's timeline for an open pull
  request that already fixes it.

## Conventions

- Comments describe the code as it is; the reasons and the history go in
  the pull request and, for a subsystem with a chapter, in `doc/internals/`.
- Prefer short comments, a line or two at the place in the code: what the
  code does, plus a reason when the code would be easy to break without
  it. History (what the code replaced, what went wrong, measurements)
  goes in the commit message and the pull request description, and the
  history of a design decision in the design documents under `doc/`. An
  explanation of a mechanism, a flow or a protocol goes in
  `doc/internals/`, updated in the same pull request, and the comment
  can point to the section. A longer comment is fine where the code
  would be hard to follow without it, for example a test that describes
  the scenario it sets up.
- The default branch is `recharm` (Charm++ on reconverse). `classic` is
  the frozen classic-Converse line and takes fixes only.
- Reconverse is the `contrib/reconverse` submodule; its own repository is
  <https://github.com/charmplusplus/reconverse>.
