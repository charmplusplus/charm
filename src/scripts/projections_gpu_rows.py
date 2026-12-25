#!/usr/bin/env python3
"""Add the GPU kernels of a run to its Projections trace as extra rows.

Run the program with +gputrace (linked with -tracemode projections). Each
process then writes <root>.<process>.gputrace next to its .log files. This
script writes a copy of the trace, in a new directory, in which every device
has rows of its own and every kernel is an entry method of a chare "GPU" that
runs on them. Open the new .sts file in Projections.

    projections_gpu_rows.py jacobi3d.sts                 # rows + summary
    projections_gpu_rows.py jacobi3d.sts --links         # + launch arrows
    projections_gpu_rows.py jacobi3d.sts --rows stream   # a row per stream
    projections_gpu_rows.py jacobi3d.sts --summary       # numbers only
    projections_gpu_rows.py jacobi3d.sts --summary --from 3700 --to 3750
                                                         # of 50 ms of the run

Rows. Kernels of one device can overlap, a Projections row cannot show that,
so an overlapping kernel goes to the device's next row (--rows device) or
every CUDA stream gets a row (--rows stream). Projections wants the same
number of extra rows in every process and calls them "CommP"; the table this
script prints, also in <root>.gpurows, says which row is which device.

Tracing on and off. The kernels are those that started while a PE of the
process was tracing (traceBegin, traceEnd, +traceoff). The rows are empty in
between, and the shares of time in the summary leave those stretches out.

Clocks. Each process samples the CUPTI clock against its trace clock at the
start and at the end; kernel times are interpolated between the two samples.

Completion delay. For every hapiAddCallback the summary splits the time from
the end of the stream's work to the start of the callback's entry method:
  flag    the GPU writes HAPI's completion flag
  notice  until the PE's scheduler polls and sees the flag; a PE that is running
          an entry method does not poll
  queue   the callback's message waits behind others in the PE's queue
Without a flag (+gpueventquery) the end of the work is the end of the stream's
last kernel, and notice includes any memory copy after it.

--links adds a message creation where each kernel was launched, so that the
timeline draws a line from the launching entry method to the kernel, and a user
event from the end of GPU work to the start of its callback. The creations also
count as messages in every other view, which is why it is not the default.
"""

import argparse
import bisect
import collections
import copy
import gzip
import os
import re
import sys

CREATION, BEGIN_PROCESSING, END_PROCESSING = 1, 2, 3
BEGIN_COMPUTATION, END_COMPUTATION = 6, 7
BEGIN_IDLE, END_IDLE = 14, 15
USER_EVENT_PAIR = 100
WAITING_EVENT = "GPU work done, callback waiting"

# CkCallback::callbackType (ckcallback.h). The types not named here send one
# message, and a broadcast counts as one.
IGNORE, RESUME_THREAD, C_FUNCTIONS, INLINE = 1, 3, (4, 5), (10, 11, 12, 13)
SECTION = 17  # a message for every element
NO_MESSAGE = {0: "(invalid callback)", IGNORE: "(ignored)", 2: "(CkExit)",
              RESUME_THREAD: "(resumes a thread)", 4: "(C function)",
              5: "(C function)", 18: "(CCS reply)"}

Kernel = collections.namedtuple(
    "Kernel", "name device context stream start end pe launch_start launch_end")


class Completion:
    """One hapiAddCallback. Times in us of the trace clock, None if unknown."""
    __slots__ = ("pe", "device", "stream", "legacy_stream", "type", "added", "seen",
                 "sent", "flag_start", "flag_end", "done", "start", "callback")

    def stages(self):
        """flag, notice, queue, total; None for a stage that is not known."""
        flag = notice = queue = total = None
        if self.flag_start is not None:
            flag = self.flag_end - self.flag_start
        if self.done is not None:
            notice = self.seen - (self.done + (flag or 0.0))
        if self.start is not None:
            queue = self.start - self.seen
            if self.done is not None:
                total = self.start - self.done
        return flag, notice, queue, total


def fail(message):
    sys.exit("projections_gpu_rows.py: " + message)


def open_text(path, mode="r"):
    return gzip.open(path, mode + "t") if path.endswith(".gz") else open(path, mode)


def short_name(name):
    """A demangled kernel name without its parameter list."""
    name = name.strip()
    if name.endswith(")"):
        depth = 0
        for i in range(len(name) - 1, -1, -1):
            depth += {")": 1, "(": -1}.get(name[i], 0)
            if depth == 0:
                if i > 0:
                    name = name[:i]
                break
    # The .sts format has no escapes: a quote would end the name early.
    return name.replace('"', "'").strip() or "unknown"


class Clock:
    """Nanoseconds of the CUPTI clock to microseconds of the trace clock."""

    def __init__(self, samples, path):
        if not samples:
            fail(path + ": no CLOCK line, so kernels cannot be placed in time")
        self.ns0, self.us0, self.window = samples[0]
        self.slope = 1e-3
        if len(samples) > 1 and samples[-1][0] > self.ns0:
            ns1, us1, window = samples[-1]
            self.slope = (us1 - self.us0) / (ns1 - self.ns0)
            self.window = max(self.window, window)
        # What a single sample would have got wrong by the end of the run.
        self.drift_us = 0.0
        if len(samples) > 1:
            self.drift_us = (samples[-1][1] - self.us0
                             - (samples[-1][0] - self.ns0) * 1e-3)
        if abs(self.slope * 1e3 - 1) > 1e-2:
            fail("%s: the two clocks run at different speeds (%.4f); "
                 "the CLOCK lines cannot be right" % (path, self.slope * 1e3))

    def us(self, ns):
        return self.us0 + (ns - self.ns0) * self.slope


class Process:
    def __init__(self, path):
        self.path = path
        names, samples, self.kernels, end = {}, [], [], None
        raw, raw_done, raw_windows = [], [], []
        with open_text(path) as f:
            if f.readline().split() != ["GPUTRACE", "1"]:
                fail(path + ": not a .gputrace file of version 1")
            for line in f:
                tag, _, rest = line.rstrip("\n").partition(" ")
                if tag == "KERNEL":
                    raw.append(tuple(map(int, rest.split())))
                elif tag == "DONE":
                    raw_done.append(rest.split())
                elif tag == "NAME":
                    number, _, name = rest.partition(" ")
                    names[int(number)] = short_name(name)
                elif tag == "CLOCK":
                    ns, us, window = rest.split()
                    samples.append((int(ns), float(us), float(window)))
                elif tag == "WINDOW":
                    raw_windows.append(tuple(map(int, rest.split())))
                elif tag == "PROCESS":
                    self.node, self.first_pe, self.pes = map(int, rest.split())
                elif tag == "END":
                    end = tuple(map(int, rest.split()))
        if end is None:
            fail(path + ": no END line; the run stopped while writing it")
        if end[0] != len(raw):
            fail("%s: %d kernels, but its END line says %d" % (path, len(raw), end[0]))
        self.incomplete, self.dropped, self.no_launch = end[1:4]
        self.over_limit = end[5]
        if end[4] != len(raw_done):
            fail("%s: %d completions, but its END line says %d" % (
                path, len(raw_done), end[4]))
        self.clock = Clock(samples, path)
        us = self.clock.us
        # While a PE of the process was tracing.
        self.windows = merged((us(a), us(b)) for a, b in raw_windows)
        for n, dev, ctx, stream, start, stop, pe, ls, le in raw:
            launched = ls != 0
            self.kernels.append(Kernel(
                names[n], dev, ctx, stream, us(start), us(stop), pe,
                us(ls) if launched else None, us(le) if launched else None))
        self.kernels.sort(key=lambda k: (k.start, k.end))
        self.unseen = 0
        self.completions = []
        for w in raw_done:
            c = Completion()
            c.pe, c.device, c.stream, c.type = map(int, w[:4])
            c.added, c.seen, c.sent = map(float, w[4:7])
            flag = (int(w[7]), int(w[8]))
            c.legacy_stream = int(w[9]) if len(w) > 9 else c.stream
            c.flag_start = c.flag_end = c.start = c.callback = None
            if flag[0]:
                c.flag_start, c.flag_end = us(flag[0]), us(flag[1])
            c.done = c.flag_start
            if c.seen == 0:  # still pending when its PE's tracing or the run ended
                self.unseen += 1
            else:
                self.completions.append(c)
        self._done_from_kernels()

    def _done_from_kernels(self):
        """The end of the work for completions without a flag: the latest end
        among the stream's kernels that were launched before the callback."""
        streams = collections.defaultdict(list)
        for k in self.kernels:
            if k.launch_end is not None:
                streams[k.device, k.stream].append((k.launch_start, k.end))
        ends = {}
        for key, ks in streams.items():
            ks.sort()
            latest, running = float("-inf"), []
            for _, e in ks:
                latest = max(latest, e)
                running.append(latest)
            ends[key] = ([k[0] for k in ks], running)
        for c in self.completions:
            if c.done is not None:
                continue
            # For a callback on stream 0 the kernels can be on either default
            # stream, and one waits for the other.
            for stream in {c.stream, c.legacy_stream}:
                launched, running = ends.get((c.device, stream), ([], []))
                i = bisect.bisect_right(launched, c.added) - 1
                if i >= 0 and (c.done is None or running[i] > c.done):
                    c.done = running[i]

    def between(self, first, last):
        """This process with only what falls between two times (us)."""
        p = copy.copy(self)
        p.kernels = [k for k in self.kernels if first <= k.start < last]
        p.completions = [c for c in self.completions
                         if first <= (c.seen if c.done is None else c.done) < last]
        return p

    def rows(self, by):
        """[(label, [(start, end, kernel)])] in whole microseconds."""
        by_key = collections.OrderedDict()
        for k in self.kernels:
            key = (k.device,) if by == "device" else (k.device, k.context, k.stream)
            by_key.setdefault(key, []).append(k)
        result = []
        for key in sorted(by_key):
            lanes = []  # each: [last end, spans]
            for k in by_key[key]:
                start, end = int(k.start), int(k.end)
                for lane in lanes:
                    if lane[0] <= start:
                        break
                else:
                    lane = [0, []]
                    lanes.append(lane)
                lane[0] = end
                lane[1].append((start, end, k))
            label = "device %d" % key[0]
            if by == "stream":
                label += " stream %d" % key[2]
            for i, lane in enumerate(lanes):
                extra = "" if len(lanes) == 1 else " (row %d of %d)" % (i + 1, len(lanes))
                result.append((label + extra, lane[1]))
        return result


class Trace:
    """The .sts file and the places of the logs."""

    def __init__(self, sts):
        if not os.path.isfile(sts):
            fail(sts + ": no such file")
        if not sts.endswith(".sts"):
            fail(sts + ": give the trace's .sts file")
        self.dir = os.path.dirname(os.path.abspath(sts))
        self.root = os.path.basename(sts)[:-len(".sts")]
        with open(sts) as f:
            self.lines = f.read().split("\n")
        self.value = {}
        self.entry_names = {}
        for line in self.lines:
            w = line.split()
            if len(w) >= 2 and w[0] not in ("CHARE", "ENTRY", "MESSAGE", "EVENT"):
                self.value[w[0]] = w[1:]
            m = re.match(r'ENTRY \S+ (\d+) "(.*)" (\d+) \d+$', line)
            if m:
                self.entry_names[int(m.group(1))] = m.group(2)
        self.pes = int(self.value["PROCESSORS"][0])
        self.pes_per_node, self.nodes = (
            map(int, self.value["SMPMODE"]) if "SMPMODE" in self.value
            else (1, self.pes))
        self.logs, self.gpu = {}, {}
        prefix = re.escape(self.root)
        for name in sorted(os.listdir(self.dir)):
            m = re.match(prefix + r"\.(\d+)\.log(\.gz)?$", name)
            if m:
                # Projections takes either; the plain one is quicker to read.
                if int(m.group(1)) not in self.logs or not m.group(2):
                    self.logs[int(m.group(1))] = name
            m = re.match(prefix + r"\.(\d+)\.gputrace$", name)
            if m:
                self.gpu[int(m.group(1))] = name

    def path(self, name):
        return os.path.join(self.dir, name)

    def records(self, pe):
        with open_text(self.path(self.logs[pe])) as f:
            f.readline()
            for line in f:
                yield line


def bounds(trace):
    """The first BEGIN_COMPUTATION and the last END_COMPUTATION of the PEs."""
    begins, ends = [], []
    for pe in trace.logs:
        for line in trace.records(pe):
            kind = line.split(None, 1)[0]
            if kind == str(BEGIN_COMPUTATION):
                begins.append(int(line.split()[1]))
            elif kind == str(END_COMPUTATION):
                ends.append(int(line.split()[1]))
    if not begins or not ends:
        fail("the logs have no beginning or no end; did the run finish?")
    return min(begins), max(ends)


def record_time(words):
    """The time of a log record, or None for a type this script does not know."""
    kind = int(words[0])
    if kind in (1, 2, 3, 20, 21):
        return int(words[3])
    if kind in (13, 98, 99, 100):
        return int(words[2])
    if kind in (6, 7, 11, 12, 14, 15, 16, 17, 18, 19):
        return int(words[1])
    return None


class PeLog:
    """What one PE's log says about entry methods and messages."""

    def __init__(self, trace, pe):
        self.spans = []      # (begin, end, entry)
        self.sent = []       # (time, event, entry), outside entry methods only
        self.begins = collections.defaultdict(list)  # (PE, event): [(time, entry)]
        self.largest_event = 0
        open_at = None
        for line in trace.records(pe):
            w = line.split()
            kind = w[0]
            if kind == "2":
                open_at = (int(w[3]), int(w[2]))
                self.begins[int(w[5]), int(w[4])].append(open_at)
            elif kind == "3":
                if open_at is not None:
                    self.spans.append((open_at[0], int(w[3]), open_at[1]))
                open_at = None
            elif kind in ("1", "20", "21") and open_at is None:
                self.sent.append((int(w[3]), int(w[4]), int(w[2])))
            if kind in ("1", "2", "3", "20", "21"):
                self.largest_event = max(self.largest_event, int(w[4]))
            elif kind in ("13", "98", "99", "100"):
                self.largest_event = max(self.largest_event, int(w[3]))
        self._starts = [s[0] for s in self.spans]

    def entry_at(self, t):
        """The entry method running at t (us), or None."""
        i = bisect.bisect_right(self._starts, int(t)) - 1
        if i >= 0 and int(t) <= self.spans[i][1]:
            return self.spans[i][2]
        return None


def find_callbacks(trace, process, logs):
    """Sets start and callback of the process's completions.

    The poll sends a callback's message between seen and sent, outside any entry
    method, and a PE polls one completion at a time, so the PE's completions and
    its messages are matched in order."""
    by_pe = collections.defaultdict(list)
    for c in process.completions:
        by_pe[c.pe].append(c)
    mine = [pe for pe in range(process.first_pe, process.first_pe + process.pes)
            if pe in logs]
    for pe, completions in by_pe.items():
        if pe not in logs:
            continue
        completions.sort(key=lambda c: c.seen)
        sent, i = logs[pe].sent, 0
        for c in completions:
            # The log cuts times to whole microseconds, the .gputrace file rounds
            # them to thousandths: allow for that at a microsecond's edge.
            first, last = int(c.seen - 0.001), int(c.sent + 0.001)
            if c.type in NO_MESSAGE:
                c.callback = NO_MESSAGE[c.type]
                if c.type in C_FUNCTIONS:
                    c.start = c.seen
                    # Messages the function itself sent.
                    while i < len(sent) and sent[i][0] < int(c.sent - 0.001):
                        i += 1
                continue
            while i < len(sent) and sent[i][0] < first:
                i += 1
            if i == len(sent) or sent[i][0] > last:
                if c.type in INLINE:
                    c.callback, c.start = "(inline)", c.seen
                continue
            created, event, entry = sent[i]
            i += 1
            events = [event]
            if c.type == SECTION:  # starts with the first element to run
                while i < len(sent) and sent[i][0] <= last and sent[i][2] == entry:
                    events.append(sent[i][1])
                    i += 1
            c.callback = trace.entry_names.get(entry, "entry %d" % entry)
            # Other processes have clocks of their own: no start from them.
            starts = [t for q in mine for event in events
                      for t, e in logs[q].begins.get((pe, event), ())
                      if e == entry and t >= created]
            if starts:
                c.start = max(float(min(starts)), c.seen)


def merged(intervals):
    """Sorted, disjoint intervals covering the same time."""
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def common(a, b):
    """What two merged lists of intervals have in common, as one."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        first, last = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if last > first:
            out.append([first, last])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def covered(a, b):
    """The time that two merged lists of intervals have in common."""
    return sum(last - first for first, last in common(a, b))


def add_records(trace, pe, added, out):
    """Copy pe's log to out with added records: (time, number, lines)."""
    added = sorted(added)
    i = 0
    with open_text(trace.path(trace.logs[pe])) as f, open_text(out, "w") as o:
        lines = f.read().split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        head = lines[0].split()
        o.write("%s %d\n" % (head[0], int(head[1]) + sum(len(a[2]) for a in added)))
        for line in lines[1:]:
            w = line.split()
            t = record_time(w) if w else None
            # A launch in the same microsecond as the end of its entry method
            # goes before that end, or it would belong to no entry method.
            while (i < len(added) and t is not None and
                   (added[i][0] < t or (added[i][0] == t and int(w[0]) in (3, 7)))):
                o.write("".join(x + "\n" for x in added[i][2]))
                i += 1
            o.write(line + "\n")
    return len(added) - i


def write_row(path, row_pe, spans, windows, entries, events, begin, end):
    at = begin
    out = ["%d %d" % (BEGIN_COMPUTATION, at)]
    windows, w = [(int(a), int(b)) for a, b in windows], 0
    for start, stop, k in spans:
        while w < len(windows) and windows[w][0] < start:
            a, b = max(at, windows[w][0]), min(start, windows[w][1])
            if b > a:
                out.append("%d %d %d" % (BEGIN_IDLE, a, row_pe))
                out.append("%d %d %d" % (END_IDLE, b, row_pe))
            if windows[w][1] > start:
                break
            w += 1
        source, event = events.get(id(k), (row_pe, 0))
        launch = int(k.launch_end) if k.launch_end is not None else start
        e = entries[k.name]
        # The array index is the stream, so the timeline shows it per kernel.
        out.append("%d 0 %d %d %d %d 0 %d %d 0" %
                   (BEGIN_PROCESSING, e, start, event, source, launch, k.stream))
        out.append("%d 0 %d %d %d %d 0 0" %
                   (END_PROCESSING, e, stop, event, source))
        at = stop
    # No idle record after the last kernel: Projections (6.10) cannot draw a row
    # when the selected range ends inside a last idle period.
    out.append("%d %d" % (END_COMPUTATION, max(end, at)))
    with open_text(path, "w") as f:
        f.write("PROJECTIONS-RECORD %d\n" % len(out))
        f.write("\n".join(out) + "\n")


def write_sts(trace, path, rows, entries, first_chare, event):
    """event: the number of the added user event, or None."""
    out = []
    first_entry = min(entries.values()) if entries else 0
    chares_done = entries_done = False
    event_done = event is None
    for line in trace.lines:
        tag = line.split(" ", 1)[0]
        if tag != "CHARE" and out and out[-1].startswith("CHARE ") and not chares_done:
            out.append('CHARE %d "GPU" 1' % first_chare)
            chares_done = True
        if tag != "ENTRY" and out and out[-1].startswith("ENTRY ") and not entries_done:
            for name, e in sorted(entries.items(), key=lambda x: x[1]):
                out.append('ENTRY CHARE %d "%s" %d 0' % (e, name, first_chare))
            entries_done = True
        if not event_done and tag in ("EVENT", "STAT", "END"):
            out.append("EVENT %d %s" % (event, WAITING_EVENT))
            event_done = True
        if tag == "TOTAL_EVENTS" and event is not None:
            line = "TOTAL_EVENTS %d" % (int(line.split()[1]) + 1)
        if tag == "PROCESSORS":
            line = "PROCESSORS %d" % (trace.pes + rows)
        elif tag == "TOTAL_CHARES":
            line = "TOTAL_CHARES %d" % (first_chare + 1)
        elif tag == "TOTAL_EPS":
            line = "TOTAL_EPS %d" % (first_entry + len(entries))
        out.append(line)
    if not (chares_done and entries_done):
        fail("the .sts file has no CHARE or ENTRY lines")
    with open(path, "w") as f:
        f.write("\n".join(out))


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))] if values else 0.0


def busy_time(kernels):
    """Time with at least one kernel on the device."""
    total, last = 0.0, float("-inf")
    for k in kernels:  # sorted by start
        if k.end > last:
            total += k.end - max(k.start, last)
            last = k.end
    return total


def completion_summary(processes, logs, entry_names):
    every = [c for p in processes for c in p.completions]
    lines = ["", "Completion delay in us, from the end of a stream's GPU work to the "
             "start of its callback (lower is better)", ""]
    lines.append("%-28s %8s %8s %17s %17s %17s" % (
        "", "", "flag", "notice", "queue", "total"))
    lines.append("%-28s %8s %8s %8s %8s %8s %8s %8s %8s" % (
        "callback", "count", "50%", "50%", "95%", "50%", "95%", "50%", "95%"))
    groups = collections.defaultdict(list)
    for c in every:
        groups[c.callback or "(message not found)"].append(c.stages())

    def cell(values, p):
        return "%8.1f" % percentile(values, p) if values else "%8s" % "-"

    for name, stages in sorted(groups.items(), key=lambda g: -len(g[1])):
        flag, notice, queue, total = (
            [x for x in column if x is not None] for column in zip(*stages))
        lines.append("%-28s %8d %s %s %s %s %s %s %s" % (
            name[:28], len(stages), cell(flag, .5), cell(notice, .5), cell(notice, .95),
            cell(queue, .5), cell(queue, .95), cell(total, .5), cell(total, .95)))
    lines += ["", "flag: writing HAPI's completion flag. notice: until the PE's poll saw "
              "it. queue: the callback's message in the PE's queue."]
    no_flag = sum(c.flag_start is None for c in every)
    if no_flag:
        lines.append("%d of %d completions without a recorded flag: their work ends with "
                     "the stream's last kernel, and copies after it count as notice." % (
                         no_flag, len(every)))
    unseen = sum(p.unseen for p in processes)
    if unseen:
        lines.append("%d completions were still pending when their PE's tracing or the "
                     "run ended." % unseen)

    running = collections.defaultdict(lambda: [0, 0.0])
    for c in every:
        notice = c.stages()[1]
        if notice is None or c.pe not in logs:
            continue
        e = logs[c.pe].entry_at(c.flag_end if c.flag_end is not None else c.done)
        r = running["(scheduler or idle)" if e is None else entry_names.get(e, str(e))]
        r[0] += 1
        r[1] += max(notice, 0.0)
    lines += ["", "%-40s %12s %18s" % ("PE was running, when the flag came",
                                       "completions", "mean notice (us)")]
    for name, (n, t) in sorted(running.items(), key=lambda r: -r[1][1])[:10]:
        lines.append("%-40s %12d %18.1f" % (name[:40], n, t / n))

    lines += ["", "%-8s %-7s %15s %37s" % (
        "process", "device", "GPU idle (ms)", "of it, finished work was waiting (%)")]
    for p in processes:
        for dev in sorted({k.device for k in p.kernels}):
            busy = merged((k.start, k.end) for k in p.kernels if k.device == dev)
            waiting = merged((c.done, c.start) for c in p.completions
                             if c.device == dev and c.done is not None
                             and c.start is not None)
            idle = common([[a[1], b[0]] for a, b in zip(busy, busy[1:])], p.windows)
            total = sum(b - a for a, b in idle)
            lines.append("%-8d %-7d %15.2f %37.1f" % (
                p.node, dev, total / 1e3,
                100 * covered(idle, waiting) / total if total else 0.0))
    lines += ["", "GPU idle: between the device's first and last kernel. The share is the "
              "most that the delay can have cost: other work may be what was missing."]
    return lines


def summary(trace, processes, logs):
    lines = []
    lines.append("%-8s %-7s %9s %13s %13s %10s" % (
        "process", "device", "kernels", "GPU busy (%)", "kernel (ms)", "overlap"))
    launcher = collections.Counter()
    unknown = 0
    kinds = collections.defaultdict(list)
    for p in processes:
        by_device = collections.defaultdict(list)
        by_pe = collections.defaultdict(list)
        for k in p.kernels:
            by_device[k.device].append(k)
            kinds[k.name].append(k)
            if k.launch_start is not None and k.pe in trace.logs:
                by_pe[k.pe].append(k)
            else:
                unknown += 1
        for dev, ks in sorted(by_device.items()):
            busy, total = busy_time(ks), sum(k.end - k.start for k in ks)
            span = covered([[ks[0].start, max(k.end for k in ks)]], p.windows)
            span = max(span, 1e-3)
            lines.append("%-8d %-7d %9d %13.1f %13.2f %10.2f" % (
                p.node, dev, len(ks), 100 * busy / span, total / 1e3,
                total / busy if busy else 0))
        for pe, ks in by_pe.items():
            for k in ks:
                e = logs[pe].entry_at(k.launch_start)
                launcher[trace.entry_names.get(e, "(outside any entry method)"),
                         k.name] += 1
    lines.append("")
    lines.append("GPU busy: share of the time from the device's first kernel to its last "
                 "with a kernel running. overlap: kernels at once while it is busy.")
    lines.append("")
    lines.append("%-40s %9s %12s %12s %12s %12s" % (
        "kernel", "count", "mean (us)", "total (ms)", "wait 50% (us)", "wait 95% (us)"))
    for name, ks in sorted(kinds.items(), key=lambda x: -sum(k.end - k.start for k in x[1])):
        total = sum(k.end - k.start for k in ks)
        waits = [k.start - k.launch_end for k in ks if k.launch_end is not None]
        lines.append("%-40s %9d %12.2f %12.2f %12.1f %12.1f" % (
            name[:40], len(ks), total / len(ks), total / 1e3,
            percentile(waits, 0.5), percentile(waits, 0.95)))
    lines.append("")
    lines.append("wait: from the end of the launch call to the kernel's start; "
                 "negative when the kernel starts before the call returns.")
    lines.append("")
    lines.append("%-40s %-34s %9s" % ("launched by", "kernel", "count"))
    for (entry, name), n in launcher.most_common(30):
        lines.append("%-40s %-34s %9d" % (entry[:40], name[:34], n))
    if unknown:
        lines.append("%d kernels without a launching PE" % unknown)
    if any(p.completions for p in processes):
        lines += completion_summary(processes, logs, trace.entry_names)
    lines.append("")
    for p in processes:
        # The trace clock counts seconds since 1970 in a double: steps of 0.24 us.
        if p.over_limit:
            lines.append("process %d left out its last %d kernels (+gputracelimit)" % (
                p.node, p.over_limit))
        lines.append("process %d clocks: matched to within %.2f us, drift corrected over "
                     "the run %.1f us; %d incomplete, %d dropped, %d without launch" % (
                         p.node, max(p.clock.window, 0.24), p.clock.drift_us,
                         p.incomplete, p.dropped, p.no_launch))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sts", help="the trace's .sts file")
    ap.add_argument("-o", "--out", help="new directory (default: <trace directory>-gpu)")
    ap.add_argument("--rows", choices=("device", "stream"), default="device")
    ap.add_argument("--links", action="store_true",
                    help="draw launches and callback delays (changes message counts)")
    ap.add_argument("--summary", action="store_true", help="print numbers, write no trace")
    ap.add_argument("--from", dest="first", type=float, metavar="MS",
                    help="the summary counts kernels that start, and work that ends, "
                         "from this time of the trace (ms); the rows are always complete")
    ap.add_argument("--to", dest="last", type=float, metavar="MS", help="and up to this one")
    args = ap.parse_args()

    trace = Trace(args.sts)
    if not trace.gpu:
        fail("no %s.<process>.gputrace in %s; run the program with +gputrace" %
             (trace.root, trace.dir))
    if not trace.logs:
        fail("no %s.<pe>.log files in %s" % (trace.root, trace.dir))
    if len(trace.gpu) != trace.nodes:
        fail("%d .gputrace files for %d processes" % (len(trace.gpu), trace.nodes))
    processes = [Process(trace.path(trace.gpu[n])) for n in sorted(trace.gpu)]
    begin, end = bounds(trace)
    begin = min([begin] + [int(k.start) for p in processes for k in p.kernels])
    if not any(p.kernels for p in processes):
        fail("the .gputrace files hold no kernels; was tracing on when they ran?")
    end = max([end] + [int(k.end) for p in processes for k in p.kernels])
    logs = {pe: PeLog(trace, pe) for pe in trace.logs}
    for p in processes:
        find_callbacks(trace, p, logs)
    counted, text = processes, ""
    if args.first is not None or args.last is not None:
        first = -float("inf") if args.first is None else args.first * 1e3
        last = float("inf") if args.last is None else args.last * 1e3
        counted = [p.between(first, last) for p in processes]
        if not any(p.kernels for p in counted):
            fail("no kernel starts in that time; the trace runs from %.1f to %.1f ms" %
                 (begin / 1e3, end / 1e3))
        text = "From %.1f to %.1f ms of the trace:\n\n" % (
            max(first, begin) / 1e3, min(last, end) / 1e3)
    text += summary(trace, counted, logs)
    if args.summary:
        print(text)
        return

    out = args.out or trace.dir + "-gpu"
    if os.path.exists(out):
        fail(out + " already exists")
    rows = [p.rows(args.rows) for p in processes]
    per_process = max(len(r) for r in rows)
    if (trace.pes + per_process * trace.nodes) % trace.nodes:
        fail("the trace has rows that belong to no process")

    first_chare = int(trace.value["TOTAL_CHARES"][0])
    first_entry = int(trace.value["TOTAL_EPS"][0])
    names = sorted({k.name for p in processes for k in p.kernels})
    entries = {name: first_entry + i for i, name in enumerate(names)}

    os.makedirs(out)
    events, changed, waiting_event = {}, set(), None
    if args.links:
        waiting_event = 1 + max([0] + [int(line.split()[1]) for line in trace.lines
                                       if line.startswith("EVENT ")])
        added = collections.defaultdict(list)
        last = {pe: log.largest_event for pe, log in logs.items()}
        for p in processes:
            for k in p.kernels:
                if k.launch_start is None or k.pe not in logs:
                    continue
                last[k.pe] += 1
                events[id(k)] = (k.pe, last[k.pe])
                added[k.pe].append((int(k.launch_start), last[k.pe], [
                    "%d 0 %d %d %d %d 0 0" % (CREATION, entries[k.name],
                                              int(k.launch_start), last[k.pe], k.pe)]))
            for c in p.completions:
                if c.done is None or c.start is None or c.pe not in logs:
                    continue
                # Like the runtime's own bracketed events: both ends together,
                # at the time of the second.
                last[c.pe] += 1
                added[c.pe].append((int(c.start), last[c.pe], [
                    "%d %d %d %d %d 0" % (USER_EVENT_PAIR, waiting_event, int(t),
                                          last[c.pe], c.pe) for t in (c.done, c.start)]))
        for pe, records in added.items():
            late = add_records(trace, pe, records, os.path.join(out, trace.logs[pe]))
            changed.add(pe)
            if late:
                print("PE %d: %d records after the end of its log are left out" % (pe, late))
    for pe, name in trace.logs.items():
        if pe not in changed:
            os.symlink(os.path.relpath(trace.path(name), out), os.path.join(out, name))
    # No .projrc: it holds the old end time. Projections writes a new one.

    table = ["%-6s %-8s %s" % ("PE", "process", "row")]
    for n, process_rows in enumerate(rows):
        for r in range(per_process):
            # Projections finds a row's process from its distance to the last PE.
            pe = trace.pes + r * trace.nodes + n
            label, spans = process_rows[r] if r < len(process_rows) else ("(unused)", [])
            write_row(os.path.join(out, "%s.%d.log.gz" % (trace.root, pe)),
                      pe, spans, processes[n].windows, entries, events, begin, end)
            table.append("%-6d %-8d %s" % (pe, processes[n].node, label))
    write_sts(trace, os.path.join(out, trace.root + ".sts"),
              per_process * trace.nodes, entries, first_chare, waiting_event)
    table = "\n".join(table)
    with open(os.path.join(out, trace.root + ".gpurows"), "w") as f:
        f.write(table + "\n\n" + text + "\n")
    print(text + "\n\n" + table + "\n\nWrote " + os.path.join(out, trace.root + ".sts"))


if __name__ == "__main__":
    main()
