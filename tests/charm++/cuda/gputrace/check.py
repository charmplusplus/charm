#!/usr/bin/env python3
"""check.py <trace folder> <program output> <callback>...

The +gputrace files of a run of ./gputrace: 20 kernels for each callback named
and no other, all launched by the last PE and in its process's file, and every
completion in the order that the program made. The delays are printed only:
how long they are depends on the machine."""

import bisect
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for d in "../../../../bin", "../../../../src/scripts":
    if os.path.isfile(os.path.join(HERE, d, "projections_gpu_rows.py")):
        sys.path.insert(0, os.path.join(HERE, d))
sys.dont_write_bytecode = True
import projections_gpu_rows as rows

EACH = 20
FILLERS_AFTER = 4  # of the 5, those behind the one in which the work ends
# The program's entry methods. The runtime's own can run at any time.
OURS = ("next", "idle", "busy", "queued", "partly", "untraced", "again", "filler")

folder, output, names = sys.argv[1], sys.argv[2], sys.argv[3:]


def check(what, bad, got=""):
    """bad: a list of what is wrong, or whether it is."""
    count = len(bad) if isinstance(bad, list) else int(bad)
    print("  %-58s %-4s %s" % (what, "BAD" if count else "ok", got))
    if count:
        if isinstance(bad, list):
            print("    %d wrong, the first: %s" % (count, bad[0]))
        sys.exit("check.py: FAILED")


trace = rows.Trace(folder + "/gputrace.sts")
print("%s: %s" % (folder, " ".join(names)))
check("a file from every process", len(trace.gpu) != trace.nodes, len(trace.gpu))
processes = [rows.Process(trace.path(trace.gpu[n])) for n in sorted(trace.gpu)]
logs = {pe: rows.PeLog(trace, pe) for pe in trace.logs}
for p in processes:
    rows.find_callbacks(trace, p, logs)
with open(output) as f:
    text = f.read()
saw = [line.split()[1:] for line in text.split("\n") if line.startswith("SAW ")]
saw = [(name, float(t)) for name, t in saw if name in names]
flags = "Completion detection: event queries" not in text

process = processes[-1]
worker = process.first_pe + process.pes - 1
kernels = process.kernels
done = sorted(process.completions, key=lambda c: c.seen)
spans = [(a, b, trace.entry_names[e].split("(")[0]) for a, b, e in logs[worker].spans]
starts = [s[0] for s in spans]


def running(t):
    """(begin, end, name) of the worker PE's entry method at t."""
    i = bisect.bisect_right(starts, int(t)) - 1
    return spans[i] if i >= 0 and int(t) <= spans[i][1] else (None, None, None)


check("nothing in the other processes' files",
      [p.path for p in processes[:-1] if p.kernels or p.completions])
check("kernels", len(kernels) != EACH * len(names), len(kernels))
check("launched by PE %d" % worker, [k for k in kernels if k.pe != worker])
check("callbacks, in the program's order",
      [c.callback.split("(")[0] if c.callback else None for c in done] != [n for n, _ in saw],
      len(done))
check("completions on their kernel's device",
      [(c.device, k.device) for c, k in zip(done, kernels) if c.device != k.device])

# Work of one stream, in one clock.
after = [k.start for k in kernels[1:]] + [float("inf")]
if flags:
    check("kernel, its flag, the next kernel: in this order",
          [(k.end, c.flag_start, c.flag_end, n) for k, c, n in zip(kernels, done, after)
           if c.flag_start is None or not k.end <= c.flag_start <= c.flag_end <= n])
else:
    check("no flags: the work ends with its kernel",
          [(k.end, c.flag_start, c.done) for k, c in zip(kernels, done)
           if c.flag_start is not None or c.done != k.end])

# The PE, in the trace clock.
check("the callback found is the one that ran",
      [(c.callback, c.start, t, running(t)) for c, (name, t) in zip(done, saw)
       if c.start is None or running(t)[2] != name or not running(t)[0] <= c.start <= t])
for name, during, between in (("busyDone", "busy", 0),
                              ("queuedDone", "filler", FILLERS_AFTER)):
    mine = [c for c, (n, _) in zip(done, saw) if n == name]
    if not mine:
        continue
    ends = [c.done if c.flag_end is None else c.flag_end for c in mine]
    check("%s: the work ends in %s()" % (name, during),
          [(t, running(t)) for t in ends if running(t)[2] != during])
    check("%s: seen after that %s()" % (name, during),
          [(c.seen, running(t)) for c, t in zip(mine, ends) if c.seen < running(t)[1]])
for name in names:
    want = ["filler"] * FILLERS_AFTER if name == "queuedDone" else []
    ran = [[s[2] for s in spans if int(c.seen) <= s[0] < int(c.start) and s[2] in OURS]
           for c, (n, _) in zip(done, saw) if n == name]
    check("%s: %d of our entry methods ahead of it" % (name, len(want)),
          [r for r in ran if r != want])

for name in names:
    stages = zip(*[c.stages() for c, (n, _) in zip(done, saw) if n == name])
    print("  %-14s median delay (us, not checked): %s" % (name, ", ".join(
        "%s %s" % (what, "-" if None in s else "%.1f" % statistics.median(s))
        for what, s in zip(("flag", "notice", "queue", "total"), stages))))
