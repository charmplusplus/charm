#!/usr/bin/env python3
"""projections_gpu_rows.py on a small trace written here, with known answers.

Two processes of two PEs. Times below are in us of a process's trace clock;
its CUPTI clock has an offset and runs 100 ppm fast. No GPU is needed.
"""

import gzip
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
# The build tree's copy (<build>/tests/util/gpu_rows), or the source tree's.
SCRIPT = next(p for p in (
    os.path.join(HERE, "../../../bin/projections_gpu_rows.py"),
    os.path.join(HERE, "../../../src/scripts/projections_gpu_rows.py"))
    if os.path.isfile(p))
HEADER = next(p for p in (
    os.path.join(HERE, "../../../include/ckcallback.h"),
    os.path.join(HERE, "../../../src/ck-core/ckcallback.h"))
    if os.path.isfile(p))
sys.path.insert(0, os.path.dirname(SCRIPT))
sys.dont_write_bytecode = True
import projections_gpu_rows as rows

RUN, DONE = 0, 1  # entry methods: launches kernels; a HAPI callback


def callback_types():
    """{name: number} of CkCallback::callbackType."""
    with open(HEADER) as f:
        body = re.search(r"enum callbackType[^{]*\{(.*?)\}", f.read(), re.S).group(1)
    names = [re.split(r"\W", w.strip())[0] for w in re.sub("//.*", "", body).split(",")]
    return {name: i for i, name in enumerate(names)}


TYPE = callback_types()
SEND_ARRAY, IGNORE, C_FUNCTION = TYPE["sendArray"], TYPE["ignore"], TYPE["callCFn"]


def write_logs(folder, more={}):
    """more: {PE: log records} before the end of the PE's log."""
    with open(folder + "/app.sts", "w") as f:
        f.write('PROJECTIONS_ID \nVERSION 11.0\nTOTAL_PHASES 1\nMACHINE "test"\n'
                "PROCESSORS 4\nSMPMODE 2 2\nTOTAL_CHARES 1\nTOTAL_EPS 2\nTOTAL_MSGS 1\n"
                'TOTAL_PSEUDOS 0\nTOTAL_EVENTS 1\nCHARE 0 "Block" 1\n'
                'ENTRY CHARE 0 "run()" 0 0\nENTRY CHARE 1 "done()" 0 0\n'
                "MESSAGE 0 64\nTOTAL_STATS 0\nEVENT 7 step\nEND\n")
    for pe in range(4):
        # run() from 1000 to 1100 (PE 0 and 2 launch in it), two callback
        # messages created by the poll at 1110 and 1111, and their done().
        log = ["6 900",
               "2 0 %d 1000 5 %d 64 0 %d 0" % (RUN, pe, pe),
               "3 0 %d 1100 5 %d 64 0" % (RUN, pe),
               "14 1100 %d" % pe, "15 1110 %d" % pe,
               "1 0 %d 1110 40 %d 64 0" % (DONE, pe),
               "1 0 %d 1111 41 %d 64 0" % (DONE, pe),
               "2 0 %d 1130 40 %d 64 0 %d 0" % (DONE, pe, pe),
               "3 0 %d 1140 40 %d 64 0" % (DONE, pe),
               "2 0 %d 1150 41 %d 64 0 %d 0" % (DONE, pe, pe),
               "3 0 %d 1160 41 %d 64 0" % (DONE, pe)] + more.get(pe, []) + ["7 9000"]
        with gzip.open("%s/app.%d.log.gz" % (folder, pe), "wt") as f:
            f.write("PROJECTIONS-RECORD %d\n%s\n" % (len(log), "\n".join(log)))


def write_gputrace(folder, node, kernels=True, more=(), legacy={}):
    """more: completions after the usual ones. legacy: {stream of a completion:
    the other default stream that its work can be on}."""
    offset = 5 * 10**15 + node * 123456789

    def ns(us):
        return offset + int(round(us * 1000.1))

    pe = 2 * node
    out = ["GPUTRACE 1", "PROCESS %d %d 2" % (node, pe),
           "CLOCK %d 100.000 0.000" % ns(100), "CLOCK %d 9000.000 0.000" % ns(9000),
           # tracing is off from 2000 to 5000
           "WINDOW %d %d" % (ns(900), ns(2000)), "WINDOW %d %d" % (ns(5000), ns(9000)),
           "NAME 0 pack(double*, int)", "NAME 1 void grid::update<3>(int (*)(int))"]
    rows = []
    if kernels:
        #        name stream start end   launched by PE at
        rows = [(0, 7, 1020, 1060, pe, 1010),    # alone, then overlapped by the next
                (1, 8, 1050, 1090, pe, 1012),
                (0, 7, 1500, 1510, -1, None),    # no launch record
                # after the pause, from no entry method; on stream 8, so that the
                # callback added there at 1016 has a later kernel to ignore
                (1, 8, 5500, 5600, pe, 5400)]
    for name, stream, start, end, by, at in rows:
        out.append("KERNEL %d 0 1 %d %d %d %d %d %d" % (
            name, stream, ns(start), ns(end), by,
            ns(at) if at else 0, ns(at + 2) if at else 0))
    done = []
    if kernels:
        #       type       stream added seen    sent    flag start and end
        done = [(SEND_ARRAY, 7, 1015, 1110.2, 1110.6, 1060, 1064),
                (SEND_ARRAY, 8, 1016, 1111.1, 1111.5, None, None),  # by an event
                (IGNORE, 7, 1017, 1112.0, 1112.2, 1064, 1066),
                (C_FUNCTION, 7, 1018, 1113.0, 1113.4, 1066, 1069)] + list(more)
    for kind, stream, added, seen, sent, a, b in done:
        out.append("DONE %d 0 %d %d %.3f %.3f %.3f %d %d %d" % (
            pe, stream, kind, added, seen, sent, ns(a) if a else 0, ns(b) if b else 0,
            legacy.get(stream, stream)))
    out.append("END %d 0 0 %d %d 0" % (len(rows), 1 if rows else 0, len(done)))
    with open("%s/app.%d.gputrace" % (folder, node), "w") as f:
        f.write("\n".join(out) + "\n")


def run(folder, *options):
    r = subprocess.run([sys.executable, SCRIPT, folder + "/app.sts"] + list(options),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    return r.returncode, r.stdout, r.stderr


def check(what, got, expected):
    if got != expected:
        sys.exit("test_gpu_rows: %s:\n  got      %r\n  expected %r" % (what, got, expected))


def records(folder, pe):
    with gzip.open("%s/app.%d.log.gz" % (folder, pe), "rt") as f:
        lines = f.read().split("\n")[:-1]
    check("record count of PE %d" % pe, int(lines[0].split()[1]), len(lines) - 1)
    return [line.split() for line in lines[1:]]


def line_with(text, start):
    return next(line.split() for line in text.split("\n") if line.startswith(start))


def table(text, head):
    """The lines of the table whose heading starts with head."""
    return text[text.index("\n" + head) + 1:].split("\n\n")[0].split("\n")[1:]


def check_callback_types(tmp):
    """The script's numbers, and the kinds that the main trace does not have."""
    def numbers(*names):
        return sorted(TYPE[n] for n in names)
    check("types without a message", sorted(rows.NO_MESSAGE), numbers(
        "invalid", "ignore", "ckExit", "resumeThread", "callCFn", "call1Fn", "replyCCS"))
    check("inline types", sorted(rows.INLINE), numbers(
        "isendChare", "isendGroup", "isendNodeGroup", "isendArray"))
    check("C functions", sorted(rows.C_FUNCTIONS), numbers("callCFn", "call1Fn"))
    check("other types", [rows.IGNORE, rows.RESUME_THREAD, rows.SECTION],
          [TYPE[n] for n in ("ignore", "resumeThread", "bcastSection")])

    # PE 0's poll sends to a section of three and then a message to run(), for a
    # completion seen in the microsecond of the section's last record. Later it
    # answers a CCS request and sets a future (here: run()). The section's
    # elements run on PE 2, in the other process, and on PEs 1 and 0: the
    # callback starts with PE 0's, at 1250.
    folder = tmp + "/kinds"
    os.mkdir(folder)
    begin = "2 0 %d %d %d 0 64 0 0 0"
    end = "3 0 %d %d %d 0 64 0"
    write_logs(folder, {
        0: ["1 0 %d %d %d 0 64 0" % m for m in (
            (DONE, 1200, 50), (DONE, 1201, 51), (DONE, 1202, 52), (RUN, 1203, 53),
            (RUN, 1212, 60))]
           + [begin % (DONE, 1250, 52), end % (DONE, 1260, 52),
              begin % (RUN, 1270, 53), end % (RUN, 1280, 53),
              begin % (RUN, 1400, 60), end % (RUN, 1410, 60)],
        1: [begin % (DONE, 1300, 51), end % (DONE, 1310, 51)],
        2: [begin % (DONE, 1230, 50), end % (DONE, 1240, 50)]})
    write_gputrace(folder, 0, more=[
        (TYPE["bcastSection"], 7, 1019, 1200.2, 1202.5, 1190, 1192),
        (SEND_ARRAY, 7, 1022, 1202.7, 1203.3, 1197, 1198),
        (TYPE["replyCCS"], 7, 1020, 1210.0, 1210.4, 1194, 1195),
        (TYPE["sendFuture"], 7, 1021, 1212.1, 1212.5, 1205, 1206)])
    write_gputrace(folder, 1, kernels=False)
    code, text, err = run(folder, "--summary")
    check("callback types run", (code, err), (0, ""))
    lines = {line[:28].strip(): line[28:].split() for line in table(text, "callback ")}
    # count, flag, notice 50 and 95%, queue, total; done() also has the two
    # array callbacks of the main trace, with totals of 70 and 60.
    check("section, with the array callbacks", (lines["done()"][0], lines["done()"][-1]),
          ("3", "70.0"))
    check("CCS reply", lines["(CCS reply)"],
          ["1", "1.0", "15.0", "15.0", "-", "-", "-", "-"])
    # The future's stages are longer than those of the message after the section.
    check("future", lines["run()"],
          ["2", "1.0", "6.1", "6.1", "187.9", "187.9", "195.0", "195.0"])

    trace = rows.Trace(folder + "/app.sts")
    process = rows.Process(trace.path(trace.gpu[0]))
    rows.find_callbacks(trace, process, {pe: rows.PeLog(trace, pe) for pe in trace.logs})
    check("callback and start of the section and of the message after it",
          [(c.callback, c.start) for c in process.completions
           if 1200 < c.seen < 1204], [("done()", 1250.0), ("run()", 1270.0)])


def check_default_streams(tmp):
    """Callbacks on stream 0, by event: the work can be on either default stream.
    One that its PE did not see before its tracing ended is only counted."""
    folder = tmp + "/default"
    os.mkdir(folder)
    write_logs(folder)
    # Streams 7 and 8 have kernels that end at 1060 and 1090 (launched by 1012)
    # and at 5600 (launched at 5400); 9 has none.
    write_gputrace(folder, 0, legacy={9: 7, 7: 8, 8: 7, 10: 11}, more=[
        (IGNORE, stream, added, 1120 + i, 1120.1 + i, None, None) for i, (stream, added) in
        enumerate([(9, 1015), (7, 1016), (8, 1017), (10, 1018), (9, 1011)])]
        + [(IGNORE, 7, 1019, 0, 0, None, None)])
    process = rows.Process(folder + "/app.0.gputrace")
    check("end of the work on a default stream",
          [c.done and round(c.done, 1) for c in process.completions[4:]],
          [1060.0, 1090.0, 1090.0, None, 1060.0])
    check("pending completions", process.unseen, 1)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        check_callback_types(tmp)
        check_default_streams(tmp)
        trace = tmp + "/trace"
        os.mkdir(trace)
        write_logs(trace)
        for node in 0, 1:
            write_gputrace(trace, node)

        code, text, err = run(trace, "-o", tmp + "/plain")
        check("plain run", (code, err), (0, ""))
        with open(tmp + "/plain/app.sts") as f:
            sts = f.read()
        # two rows per process for the overlap, two entry methods, one chare
        for line in ("PROCESSORS 8", "TOTAL_CHARES 2", "TOTAL_EPS 4", "TOTAL_EVENTS 1",
                     'CHARE 1 "GPU" 1', 'ENTRY CHARE 2 "pack" 1 0',
                     'ENTRY CHARE 3 "void grid::update<3>" 1 0'):
            check(line, sts.split("\n").count(line), 1)
        first = records(tmp + "/plain", 4)
        check("kernels of process 0's first row",
              [(int(w[3]), int(w[2]), int(w[8])) for w in first if w[0] == "2"],
              [(1020, 2, 7), (1500, 2, 7), (5500, 3, 8)])
        check("the overlapping kernel in its second row",
              [(int(w[3]), int(w[2])) for w in records(tmp + "/plain", 6) if w[0] == "2"],
              [(1050, 3)])
        # idle up to the pause and after it, not in it
        idle = [int(w[1]) for w in first if w[0] in ("14", "15")]
        check("idle in the first row", list(zip(idle[::2], idle[1::2])),
              [(900, 1020), (1060, 1500), (1510, 2000), (5000, 5500)])
        check("PE 0's own log", records(tmp + "/plain", 0), records(trace, 0))

        # 180 us with a kernel, of 1020-2000 and 5000-5600
        device = line_with(text, "0        0 ")
        check("device line", device, ["0", "0", "4", "11.4", "0.19", "1.06"])
        check("who launched", sorted(" ".join(line.split()) for line in
                                     table(text, "launched by")[:-1]),
              ["(outside any entry method) void grid::update<3> 2",
               "run() pack 2", "run() void grid::update<3> 2"])
        # done() twice per process: by flag, 1060-1064, seen 1110.2, runs 1130;
        # by event after the kernel that ends 1090, seen 1111.1, runs 1150.
        # The upper median of each: notice 46.2, queue 38.9, total 70.
        done = line_with(text, "done()")
        check("callback line", done,
              ["done()", "4", "4.0", "46.2", "46.2", "38.9", "38.9", "70.0", "70.0"])
        check("C function", line_with(text, "(C function)")[2:5], ["2", "3.0", "44.0"])
        check("ignored callback", line_with(text, "(ignored)")[1], "2")
        # notices of 46.2, 21.1, 46.0 and 44.0, all while run() was running
        check("what the PE was running", [" ".join(line.split()) for line in
                                          table(text, "PE was running")],
              ["run() 8 39.3"])
        check("completions without a flag",
              "2 of 8 completions without a recorded flag" in text, True)

        code, text, err = run(trace, "-o", tmp + "/links", "--links", "--rows", "stream")
        check("--links", (code, err), (0, ""))
        row = {}
        for pe in range(4, 8):
            for w in records(tmp + "/links", pe):
                if w[0] == "2":
                    row[int(w[5]), int(w[4])] = int(w[2])
        log = records(tmp + "/links", 0)
        sent = {(0, int(w[4])): int(w[2]) for w in log if w[0] == "1" and int(w[2]) >= 2}
        check("launches of PE 0 drawn", len(sent), 3)
        for message, entry in sent.items():
            check("kernel of message %r" % (message,), row.get(message), entry)
        waits = [int(w[2]) for w in log if w[0] == "100"]
        check("waits drawn on PE 0", sorted(zip(waits[::2], waits[1::2])),
              [(1060, 1130), (1066, 1113), (1090, 1150)])

        code, text, err = run(trace, "--summary", "--from", "5", "--to", "6")
        check("one ms", (code, line_with(text, "0        0 ")[2]), (0, "1"))

        # Refusals: a file cut short, no kernels, a process without a file.
        path = trace + "/app.1.gputrace"
        with open(path) as f:
            whole = f.read()
        with open(path, "w") as f:
            f.write(whole[:whole.index("END")])
        check("a file cut short", "no END line" in run(trace, "--summary")[2], True)
        for node in 0, 1:
            write_gputrace(trace, node, kernels=False)
        check("no kernels", "was tracing on" in run(trace, "--summary")[2], True)
        os.remove(path)
        check("a missing file", "1 .gputrace files for 2 processes" in
              run(trace, "--summary")[2], True)
    print("test_gpu_rows: PASS")


if __name__ == "__main__":
    main()
