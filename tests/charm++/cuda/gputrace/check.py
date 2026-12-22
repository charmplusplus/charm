#!/usr/bin/env python3
"""check.py <trace folder> <program output> <callback>...

The +gputrace file of a run of ./gputrace: 20 kernels for each callback named,
and no other; with the known delays, each in its stage and as long as the
program saw it."""

import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for d in "../../../../bin", "../../../../src/scripts":
    if os.path.isfile(os.path.join(HERE, d, "projections_gpu_rows.py")):
        sys.path.insert(0, os.path.join(HERE, d))
sys.dont_write_bytecode = True
import projections_gpu_rows as rows

folder, output, names = sys.argv[1], sys.argv[2], sys.argv[3:]


def check(what, ok, got):
    print("  %-52s %-4s %s" % (what, "ok" if ok else "BAD", got))
    if not ok:
        sys.exit("check.py: FAILED")


trace = rows.Trace(folder + "/gputrace.sts")
process = rows.Process(trace.path(trace.gpu[0]))
logs = {pe: rows.PeLog(trace, pe) for pe in trace.logs}
rows.find_callbacks(trace, process, logs)
with open(output) as f:
    saw = [line.split()[1:] for line in f if line.startswith("SAW ")]
saw = [(n, float(a), float(b)) for n, a, b in saw if n in names]
done = sorted(process.completions, key=lambda c: c.seen)

print("%s: %s" % (folder, " ".join(names)))
check("kernels", len(process.kernels) == 20 * len(names), len(process.kernels))
check("kernels without a launching PE", all(k.pe == 0 for k in process.kernels),
      sum(k.pe != 0 for k in process.kernels))
check("callbacks", [c.callback.split("(")[0] for c in done] == [n for n, _, _ in saw],
      len(done))
check("completions without their flag's write",
      all(c.flag_start is not None for c in done),
      sum(c.flag_start is None for c in done))

worst = max(abs((b - c.done) - c.stages()[3]) for (_, _, b), c in zip(saw, done))
check("total delay against the program's, worst (us)", worst < 20, "%.1f" % worst)
# Not the worst: the first flag after CUPTI starts comes some 100 us late.
gap = statistics.median(c.done - k.end for k, c in zip(process.kernels, done))
check("from a kernel's end to its flag, median (us)", -1 < gap < 10, "%.1f" % gap)
expected = {  # notice and queue: from, to (us)
    "idleDone": ((-1, 20), (-1, 20)), "againDone": ((-1, 20), (-1, 20)),
    "busyDone": ((430, 570), (-1, 20)), "queuedDone": ((-1, 210), (700, 1010))}
for name in names:
    stages = [c.stages() for c in done if c.callback.startswith(name)]
    for i, stage in (1, "notice"), (2, "queue"):
        value = statistics.median(s[i] for s in stages)
        low, high = expected[name][i - 1]
        check("%s, median %s (us)" % (name, stage), low < value < high, "%.1f" % value)
