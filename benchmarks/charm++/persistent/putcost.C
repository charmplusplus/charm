/* putcost: the Charm++ layer's cost per put when nothing migrates (plan
 * details 11.4): CkPut through a CkTarget against CmiPut through a Converse
 * attachment, on the same path, interleaved.
 *
 * Usage: putcost [-n N] [-reps R] [-bytes B] [-origin PE] [-array] [-done [-get]]
 *
 * The owner is the branch of group Bench on PE 0, the origin the branch on
 * PE -origin (default the last PE: in another process when there are two).
 * The owner makes, for the origin, a CkRegion of one piece of B bytes
 * (default 8) counted by a CkCounter of N (default 1000) that re-arms itself,
 * and, beside it, a Converse region of B bytes in other memory with a
 * Converse counter of N that re-arms itself, which the origin attaches
 * directly (CmiAttachTarget). A block is N puts of B bytes from one buffer
 * into the piece, all through one of the two; the counter's action tells the
 * origin, which then starts the next block. After a warm-up block of each
 * (the first CkPut attaches), each of R repeats (default 10) runs one block of
 * each, the order alternating between repeats. Per block: the issue time (the
 * N calls) and the block time (the first call to the action's message at the
 * origin), each divided by N. It prints the median, minimum and maximum of
 * each over the repeats, the per-repeat difference CkPut - CmiPut, and a line
 * PUTCOST key=value ... for scripts.
 *
 * Between processes a put of at most +put_message_max_bytes travels as a
 * message, a larger one as a put with signal (CmiRegionPutMessageMaxBytes);
 * run with +put_message_max_bytes 0 and with a large value to compare the two.
 *
 * With -array the CkRegion and CkCounter belong to element 0 of an array on
 * PE 0 instead of the group's branch (the Converse region stays the
 * branch's): run with +region_messages, CkPut then goes as a Charm++ message
 * to the element (Message mode), and the difference is that mode's cost.
 *
 * With -done a block is instead N CkPuts (with -get, N CkGets) of B bytes,
 * each with .done(cb), cb the origin's branch's entry method transferDone;
 * the block ends when the Nth callback has run. The target is the region's piece
 * with no counter (CkRegion::target(piece, origin)); the CkCounter and the
 * Converse region and counter are still made and destroyed, but nothing
 * counts into them and no CmiPut block runs. It prints the issue time and the
 * block time (first call to the Nth callback) per transfer, median, minimum
 * and maximum over R repeats after one warm-up block, and a line DONECOST ....
 */
#include "putcost.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMessageMode
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;

class Main : public CBase_Main {
 public:
  Main(CkArgMsg* m) {
    int n = 1000, reps = 10, bytes = 8, origin = CkNumPes() - 1, arr = 0, done = 0, get = 0;
    for (int i = 1; i < m->argc; i++) {
      const char* a = m->argv[i];
      if (!strcmp(a, "-n") && i + 1 < m->argc) n = atoi(m->argv[++i]);
      else if (!strcmp(a, "-reps") && i + 1 < m->argc) reps = atoi(m->argv[++i]);
      else if (!strcmp(a, "-bytes") && i + 1 < m->argc) bytes = atoi(m->argv[++i]);
      else if (!strcmp(a, "-origin") && i + 1 < m->argc) origin = atoi(m->argv[++i]);
      else if (!strcmp(a, "-array")) arr = 1;
      else if (!strcmp(a, "-done")) done = 1;
      else if (!strcmp(a, "-get")) get = 1;
      else CkAbort("putcost: unknown argument %s\n", a);
    }
    delete m;
    if (get && !done) CkAbort("putcost: -get needs -done\n");
    if (n < 1 || reps < 1 || bytes < 1 || origin < 0 || origin >= CkNumPes())
      CkAbort("putcost: -n, -reps, -bytes or -origin out of range\n");
    mainProxy = thisProxy;
    CProxy_Bench b = CProxy_Bench::ckNew(n, reps, bytes, origin, arr, done ? 1 + get : 0);
    b[0].setup();
  }
  void done() { CkExit(); }
};

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

class Bench : public CBase_Bench {
  int n, reps, bytes, originPe, arrayOwner;
  int doneMode;  // 0: CkPut against CmiPut; 1: CkPut with .done; 2: CkGet with .done
  CProxy_Own own;  // -array
  // owner
  std::vector<char> ckbuf, cbuf;
  CkRegion reg;
  CkCounter ctr;
  CmiRegion creg = nullptr;
  CmiCounter cctr = nullptr;
  int destroys = 0;
  // origin
  CkTarget t;
  CmiAttachment h = nullptr;
  std::vector<char> src;
  int rep = -1, step = 0;  // rep -1: the warm-up
  double t0 = 0, issue = 0;
  std::vector<double> issueNs[2], blockNs[2];  // [0] CkPut, [1] CmiPut
  // -done
  std::vector<char> dst;
  int got = 0;
  CkCallback doneCb;

  static void convFired(void* arg, CmiCounter) {
    Bench* b = static_cast<Bench*>(arg);
    b->thisProxy[b->originPe].blockDone(1);
  }
  static void convDestroyed(void* arg) { static_cast<Bench*>(arg)->destroyed(); }
  static void detached(void* arg) {
    Bench* b = static_cast<Bench*>(arg);
    b->report();
    b->thisProxy[0].finish();  // the owner applied this process's detach notice
  }

  // the kind of the block at this step: the order alternates between repeats
  int kindAt() const { return ((rep < 0 ? 0 : rep) + step) % 2; }

  void runBlock() {
    const int kind = kindAt();
    t0 = CkWallTimer();
    if (kind == 0) {
      for (int i = 0; i < n; i++) CkPut(t, src.data(), (size_t)bytes);
    } else {
      for (int i = 0; i < n; i++)
        if (CmiPut(h, 0, src.data(), (size_t)bytes, nullptr, nullptr, nullptr) != CMI_REGION_OK)
          CkAbort("putcost: CmiPut failed\n");
    }
    issue = CkWallTimer() - t0;
  }

  // -done: N transfers, each with its own .done callback
  void runDoneBlock() {
    got = 0;
    CkPutOpts o;
    o.done(doneCb);
    t0 = CkWallTimer();
    if (doneMode == 1) {
      for (int i = 0; i < n; i++) CkPut(t, src.data(), (size_t)bytes, o);
    } else {
      for (int i = 0; i < n; i++) CkGet(dst.data(), (size_t)bytes, t, o);
    }
    issue = CkWallTimer() - t0;
  }

  void reportDone() {
    const bool sameProc = CkNodeOf(0) == CkMyNode();
    const bool sameHost = CmiPhysicalNodeID(0) == CmiPhysicalNodeID(CkMyPe());
    const char* loc = sameProc ? "same_process" : sameHost ? "same_host" : "cross_host";
    const size_t mmax = CmiRegionPutMessageMaxBytes();
    const char* way = sameProc ? "local" : doneMode == 2 ? "get" : (size_t)bytes <= mmax ? "message" : "put_signal";
    if (arrayOwner && CkPersistentMessageMode()) way = "charm_message";
    const char* op = doneMode == 1 ? "put" : "get";
    double med[2], lo[2], hi[2];
    for (int w = 0; w < 2; w++) {
      const std::vector<double>& v = w == 0 ? issueNs[0] : blockNs[0];
      med[w] = median(v);
      lo[w] = *std::min_element(v.begin(), v.end());
      hi[w] = *std::max_element(v.begin(), v.end());
    }
    CkPrintf("putcost -done: owner PE 0 (%s), origin PE %d (%s), %d-byte %ss with .done as %s, %d per block, %d "
             "repeats\n",
             arrayOwner ? "array element" : "group branch", CkMyPe(), loc, bytes, op, way, n, reps);
    CkPrintf("putcost -done: issue ns/transfer median %.1f (min %.1f, max %.1f); block ns/transfer median %.1f (min "
             "%.1f, max %.1f)\n",
             med[0], lo[0], hi[0], med[1], lo[1], hi[1]);
    CkPrintf("DONECOST op=%s locality=%s way=%s bytes=%d n=%d reps=%d issue=%.2f issue_min=%.2f issue_max=%.2f "
             "block=%.2f block_min=%.2f block_max=%.2f\n",
             op, loc, way, bytes, n, reps, med[0], lo[0], hi[0], med[1], lo[1], hi[1]);
  }

  void report() {
    if (doneMode) return reportDone();
    const bool sameProc = CkNodeOf(0) == CkMyNode();
    const bool sameHost = CmiPhysicalNodeID(0) == CmiPhysicalNodeID(CkMyPe());
    const char* loc = sameProc ? "same_process" : sameHost ? "same_host" : "cross_host";
    const size_t mmax = CmiRegionPutMessageMaxBytes();
    const char* way = sameProc ? "local" : (size_t)bytes <= mmax ? "message" : "put_signal";
    std::vector<double> diff;
    for (int r = 0; r < reps; r++) diff.push_back(issueNs[0][r] - issueNs[1][r]);
    double med[2][2], lo[2][2], hi[2][2];
    for (int k = 0; k < 2; k++)
      for (int w = 0; w < 2; w++) {
        const std::vector<double>& v = w == 0 ? issueNs[k] : blockNs[k];
        med[k][w] = median(v);
        lo[k][w] = *std::min_element(v.begin(), v.end());
        hi[k][w] = *std::max_element(v.begin(), v.end());
      }
    if (arrayOwner && CkPersistentMessageMode()) way = "charm_message";
    CkPrintf("putcost: owner PE 0 (%s), origin PE %d (%s), %d-byte puts as %s, %d per block, %d repeats\n",
             arrayOwner ? "array element" : "group branch", CkMyPe(), loc, bytes, way, n, reps);
    const char* names[2] = {"CkPut ", "CmiPut"};
    for (int k = 0; k < 2; k++)
      CkPrintf("putcost: %s issue ns/put median %.1f (min %.1f, max %.1f); block ns/put median %.1f (min %.1f, max "
               "%.1f)\n",
               names[k], med[k][0], lo[k][0], hi[k][0], med[k][1], lo[k][1], hi[k][1]);
    CkPrintf("putcost: CkPut - CmiPut issue ns/put, per repeat: median %.1f (min %.1f, max %.1f)\n", median(diff),
             *std::min_element(diff.begin(), diff.end()), *std::max_element(diff.begin(), diff.end()));
    CkPrintf("PUTCOST locality=%s way=%s bytes=%d n=%d reps=%d ck_issue=%.2f ck_issue_min=%.2f ck_issue_max=%.2f "
             "cmi_issue=%.2f cmi_issue_min=%.2f cmi_issue_max=%.2f diff=%.2f diff_min=%.2f diff_max=%.2f "
             "ck_block=%.2f cmi_block=%.2f\n",
             loc, way, bytes, n, reps, med[0][0], lo[0][0], hi[0][0], med[1][0], lo[1][0], hi[1][0], median(diff),
             *std::min_element(diff.begin(), diff.end()), *std::max_element(diff.begin(), diff.end()), med[0][1],
             med[1][1]);
  }

 public:
  Bench(int n_, int reps_, int bytes_, int originPe_, int arr_, int done_)
      : n(n_), reps(reps_), bytes(bytes_), originPe(originPe_), arrayOwner(arr_), doneMode(done_) {}

  // owner (PE 0)
  void setup() {
    cbuf.assign((size_t)bytes, 0);
    creg = CmiRegionCreate(cbuf.data(), cbuf.size(), CMI_MEM_HOST, 0, 0);
    CmiRegionAddPiece(creg, 0, (size_t)bytes, nullptr, 0);
    cctr = CmiCounterCreate(n, CmiCounterActionFn(convFired, this), CMI_COUNTER_AUTO_REARM);
    CmiTarget ct = CmiTargetMake(creg, 0, cctr);
    if (arrayOwner) {  // Own[0] makes the target and sends it
      own = CProxy_Own::ckNew();
      own[0].insert(thisProxy, n, bytes, originPe, doneMode, (int)sizeof(ct), (char*)&ct, CkMyPe());
      own.doneInserting();
      return;
    }
    ckbuf.assign((size_t)bytes, 0);
    reg = CkRegion(ckbuf.data(), ckbuf.size());
    reg.addPiece(0, (size_t)bytes);
    ctr = CkCounter(n, CkCallback(CkIndex_Bench::ckFired(NULL), thisProxy[CkMyPe()]), CkCounter::AutoRearm);
    // -done: the piece with no counter, so that a put's only completion is its .done
    thisProxy[originPe].take(doneMode ? reg.target(0, thisProxy[originPe]) : reg.target(0, ctr, thisProxy[originPe]),
                             (int)sizeof(ct), (char*)&ct);
  }
  void ckFired(CkDataMsg* m) {
    delete m;
    thisProxy[originPe].blockDone(0);
  }
  // after the origin's detach notice: the four destroys
  void finish() {
    CkCallback cb(CkIndex_Bench::destroyed(), thisProxy[CkMyPe()]);
    if (arrayOwner) {
      own[0].finish();
    } else {
      reg.destroy(cb);
      ctr.destroy(cb);
    }
    CmiRegionDestroy(creg, 0, convDestroyed, this);
    CmiCounterDestroy(cctr, 0, convDestroyed, this);
  }
  void destroyed() {
    if (++destroys == 4) mainProxy.done();
  }

  // origin
  void take(CkTarget t_, int len, char* ct) {
    if (len != (int)sizeof(CmiTarget)) CkAbort("putcost: a target of %d bytes\n", len);
    t = t_;
    CmiTarget c;
    memcpy(&c, ct, sizeof(c));
    h = CmiAttachTarget(&c);
    src.assign((size_t)bytes, 7);
    for (int k = 0; k < 2; k++) {
      issueNs[k].clear();
      blockNs[k].clear();
    }
    rep = -1;
    step = 0;
    if (doneMode) {
      dst.assign((size_t)bytes, 1);  // the region holds 0s: a landed get clears it
      doneCb = CkCallback(CkIndex_Bench::transferDone(), thisProxy[CkMyPe()]);
      runDoneBlock();
      return;
    }
    runBlock();
  }
  void transferDone() {
    if (!doneMode) CkAbort("putcost: a .done callback without -done\n");
    if (++got < n) return;
    const double block = CkWallTimer() - t0;
    if (got > n) CkAbort("putcost: %d .done callbacks in a block of %d\n", got, n);
    if (rep >= 0) {
      issueNs[0].push_back(1e9 * issue / n);
      blockNs[0].push_back(1e9 * block / n);
    }
    if (++rep == reps) {
      if (doneMode == 2)
        for (int i = 0; i < bytes; i++)
          if (dst[i] != 0) CkAbort("putcost: the get read %d at byte %d, not 0\n", dst[i], i);
      CmiDetachTarget(h, detached, this);
      return;
    }
    runDoneBlock();
  }
  void blockDone(int kind) {
    const double block = CkWallTimer() - t0;
    if (kind != kindAt()) CkAbort("putcost: the action of a %s block during a %s block\n", kind ? "CmiPut" : "CkPut",
                                  kindAt() ? "CmiPut" : "CkPut");
    if (rep >= 0) {
      issueNs[kind].push_back(1e9 * issue / n);
      blockNs[kind].push_back(1e9 * block / n);
    }
    if (++step == 2) {
      step = 0;
      if (++rep == reps) {
        CmiDetachTarget(h, detached, this);
        return;
      }
    }
    runBlock();
  }
};

class Own : public CBase_Own {
  CProxy_Bench b;
  int originPe;
  std::vector<char> buf;
  CkRegion reg;
  CkCounter ctr;

 public:
  Own(CProxy_Bench b_, int n, int bytes, int originPe_, int doneMode, int len, char* ct) : b(b_), originPe(originPe_) {
    buf.assign((size_t)bytes, 0);
    reg = CkRegion(buf.data(), buf.size());
    reg.addPiece(0, (size_t)bytes);
    ctr = CkCounter(n, CkCallback(CkIndex_Own::ckFired(NULL), thisProxy[thisIndex]), CkCounter::AutoRearm);
    b[originPe].take(doneMode ? reg.target(0, CkOrigin(b[originPe])) : reg.target(0, ctr, CkOrigin(b[originPe])), len,
                     ct);
  }
  Own(CkMigrateMessage*) {}
  void ckFired(CkDataMsg* m) {
    delete m;
    b[originPe].blockDone(0);
  }
  void finish() {
    CkCallback cb(CkIndex_Bench::destroyed(), b[0]);
    reg.destroy(cb);
    ctr.destroy(cb);
  }
};

#include "putcost.def.h"
