## Summary


## Validation
- [ ] CI green (reconverse-ci)
- Local runs (platform, tests):
- **Runtime-core changes only:** HPC-site run by author or reviewer
  (machine + what was run — hosted CI covers loopback/TCP only, not real
  fabrics):

## Feature combinations
**Runtime-core changes only** (`src/ck-core`, `src/ck-ldb`, `src/conv-*`, reconverse `src/`); otherwise write "not runtime-core". Rules F1-F6 and the matrix are in `doc/internals/feature-combinations.md`.

- [ ] **Cells (F1, F3).** Feature, turn N, step k of m. Matrix cells added or changed, each with its status word; the matrix is updated in this diff ("none" if no cell changes). Execution contexts, each with a status word: before `_initDone`, nested scheduler, Ccd callback, threaded entry method, during `CkExit`, inline callback, after `+restart`.
- [ ] **Supported cells (F5).** Each has a test that CI runs, or a named substitute run (machine, command), and names the code whose removal makes the test fail. Shapes run: a PE or process with no elements; uneven element counts; 1 process; 3 or more processes.
- [ ] **Refused and rule-checked cells (F2, F5).** Each check has one expected-abort test, or a test that checks the refused reply's message. The message names both features, the remedy and the cell id (`[combo M24]`). The check is at startup when both features are options.
- [ ] **Holds and added mechanisms (F3, F4).** For each added hold, hook, buffer or state split: the supported cell that needs it; the test that fails when it is removed; where a hold is raised, each release event, and its warning text. No timer decides protocol state, and no test orders events by a delay.
- [ ] **Review findings (F2).** "none" if there are none; up to 3 findings may be a short list; more need a table. Each gives: finding; inside or outside the supported set; action (fix and test name, or refusal and issue number, or issue number with likelihood, ease and orthogonality as L/M/H).
- [ ] **Simple-mode cost (F6).** Listed per-message or per-step files touched: no ("no listed file"); yes, but no function on the delivery or step path changed (one line saying so, or an objdump comparison of the listed functions); or a function on that path changed, with before and after numbers: pingpong at 8 B to 4 KiB, and AtSync step time at 1, 16 and 256 elements per PE, or per GPU when GPUs are used (production build, median of 5). A difference above about 2% or the run-to-run spread, whichever is larger, is explained.

## Review notes
<!-- What a reviewer should look hardest at; known risks; deferred items. -->
