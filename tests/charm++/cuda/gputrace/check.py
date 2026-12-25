#!/usr/bin/env python3
"""check.py <trace folder> <program output> <callback>...

The +gputrace files of a run of ./gputrace: 20 kernels for each callback named
and no other, launched by the PE that the program printed and in the last
process's file, and every completion in the order that the program made. For
<callback>=kernels the PE was not tracing: its kernels must be there, and its
completions not. The delays are printed only: how long they are depends on the
machine."""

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
OURS = ("next", "idle", "busy", "queued", "partly", "untraced", "again", "unlogged",
        "filler")

folder, output = sys.argv[1:3]
every = [a.split("=")[0] for a in sys.argv[3:]]    # with kernels in the file
names = [a for a in sys.argv[3:] if "=" not in a]  # and with completions


def check(what, bad, got=""):
    """bad: a list of what is wrong, or whether it is."""
    count = len(bad) if isinstance(bad, list) else int(bad)
    print("  %-58s %-4s %s" % (what, "BAD" if count else "ok", got))
    if count:
        if isinstance(bad, list):
            print("    %d wrong, the first: %s" % (count, bad[0]))
        sys.exit("check.py: FAILED")


trace = rows.Trace(folder + "/gputrace.sts")
print("%s: %s" % (folder, " ".join(sys.argv[3:])))
check("a file from every process", len(trace.gpu) != trace.nodes, len(trace.gpu))
processes = [rows.Process(trace.path(trace.gpu[n])) for n in sorted(trace.gpu)]
logs = {pe: rows.PeLog(trace, pe) for pe in trace.logs}
for p in processes:
    rows.find_callbacks(trace, p, logs)
with open(output) as f:
    text = f.read()
saw = [line.split()[1:] for line in text.split("\n") if line.startswith("SAW ")]
saw = [(name, int(pe), float(t)) for name, pe, t in saw if name in every]
flags = "Completion detection: event queries" not in text

process = processes[-1]
kernels = process.kernels
done = sorted(process.completions, key=lambda c: c.seen)
spans = {pe: [(a, b, trace.entry_names[e].split("(")[0]) for a, b, e in logs[pe].spans]
         for pe in logs}
starts = {pe: [s[0] for s in spans[pe]] for pe in spans}


def running(pe, t):
    """(begin, end, name) of the PE's entry method at t."""
    i = bisect.bisect_right(starts[pe], int(t)) - 1
    return spans[pe][i] if i >= 0 and int(t) <= spans[pe][i][1] else (None, None, None)


check("the program ran %d of each" % EACH, len(saw) != EACH * len(every), len(saw))
check("nothing in the other processes' files",
      [p.path for p in processes[:-1] if p.kernels or p.completions])
check("kernels", len(kernels) != len(saw), sorted({k.name for k in kernels}))
check("launched by the PE of their callback",
      [(k.pe, pe) for k, (_, pe, _) in zip(kernels, saw) if k.pe != pe],
      "PE " + ", ".join(map(str, sorted({k.pe for k in kernels}))))
after = [k.start for k in kernels[1:]] + [float("inf")]
kernels, after = zip(*[(k, a) for k, a, (n, _, _) in zip(kernels, after, saw) if n in names])
saw = [s for s in saw if s[0] in names]
check("callbacks, in the program's order",
      [(c.callback.split("(")[0] if c.callback else None, c.pe) for c in done]
      != [(n, pe) for n, pe, _ in saw], len(done))
check("one pending when its PE stopped tracing, if any did",
      process.unseen != (len(names) < len(every)), process.unseen)
check("completions on their kernel's device",
      [(c.device, k.device) for c, k in zip(done, kernels) if c.device != k.device])

# Work of one stream, in one clock.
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
      [(c.callback, c.start, t, running(pe, t)) for c, (name, pe, t) in zip(done, saw)
       if c.start is None or running(pe, t)[2] != name
       or not running(pe, t)[0] <= c.start <= t])
for name, during, between in (("busyDone", "busy", 0),
                              ("queuedDone", "filler", FILLERS_AFTER)):
    mine = [c for c, s in zip(done, saw) if s[0] == name]
    if not mine:
        continue
    ends = [c.done if c.flag_end is None else c.flag_end for c in mine]
    check("%s: the work ends in %s()" % (name, during),
          [(t, running(c.pe, t)) for c, t in zip(mine, ends)
           if running(c.pe, t)[2] != during])
    check("%s: seen after that %s()" % (name, during),
          [(c.seen, running(c.pe, t)) for c, t in zip(mine, ends)
           if c.seen < running(c.pe, t)[1]])
for name in names:
    want = ["filler"] * FILLERS_AFTER if name == "queuedDone" else []
    ran = [[s[2] for s in spans[c.pe]
            if int(c.seen) <= s[0] < int(c.start) and s[2] in OURS]
           for c, (n, _, _) in zip(done, saw) if n == name]
    check("%s: %d of our entry methods ahead of it" % (name, len(want)),
          [r for r in ran if r != want])

for name in names:
    stages = zip(*[c.stages() for c, (n, _, _) in zip(done, saw) if n == name])
    print("  %-14s median delay (us, not checked): %s" % (name, ", ".join(
        "%s %s" % (what, "-" if None in s else "%.1f" % statistics.median(s))
        for what, s in zip(("flag", "notice", "queue", "total"), stages))))
