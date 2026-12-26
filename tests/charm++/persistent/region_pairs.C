/* region_pairs: a counter's destroy completes after the destroys of the
 * regions it counts (manual, "A counter's destroy completes after the regions
 * it counts are destroyed") also when the owner migrated at a step after
 * every origin record of the pair was erased. Run with +balancer RotateLB and
 * 2 PEs or more.
 *
 * Usage: region_pairs [mode|all] [-unordered] [-device]
 *
 * The owner P[0] starts on PE 0 with a region R of its own memory (reopened
 * in its pup) and a counter C with an action, of one contribution per target;
 * in two_regions also a region R2 from CkRegion::alloc. The origin Q[0], on
 * PE 1, holds the target (R, C) (and (R2, C)) and puts ROUNDS rounds: C's
 * action checks the data, re-arms and starts the next round. Once the last
 * round's action has run and Q's last puts are done, the main chare destroys
 * Q's array whole and waits for quiescence, so the destruction has reached PE
 * 0 and erased P[0]'s origin records (CkPersistentArrayGone); checked: PE 0
 * erased one record per target Q held (originsErased), and P[0] asks no
 * origin for counts at the step. P[0] then calls AtSync, RotateLB
 * migrates it (checked), and in its ResumeFromSync it destroys, without
 * waiting, in the mode's order:
 *
 *   counter_first  C, then R
 *   region_first   R, then C
 *   two_regions    R, then C, then R2
 *   owner_deleted  none: P[0] is deleted (ckDestroy), and its destructor
 *                  releases C before R (members in reverse order), which
 *                  starts their teardowns without callbacks
 *   mixed_origins  R also names a counter C2 (of 1, no action), whose target
 *                  (R, C2), made before (R, C) so that R's counterIds is
 *                  {C2, C}, went to Q2[0], on PE 0 in a third array, which
 *                  never puts and stays alive (not migratable): at the step
 *                  P[0] still has that origin record and asks Q2[0] for its
 *                  counts (checked: one request; none under +region_messages,
 *                  where an owner asks no origin). P[0] destroys C, then R,
 *                  then C2
 *
 * The destroy callbacks are C functions, run when each destroy completes.
 * Checked: every callback comes (a 60 s watchdog aborts otherwise) and C's
 * comes last (in mixed_origins: R's comes first); in owner_deleted,
 * quiescence comes, which waits for both teardowns. -unordered skips the
 * order check, for +randomized_msgq, which may reorder Converse's completion
 * messages.
 *
 * -device: R is a device region from CkRegion::alloc under reconverse's mock
 * device operations (CkPersistentUseMockDeviceForTest: device memory is host
 * memory, so the action reads it directly; each PE's device is its rank
 * modulo 2), into which Q puts from host memory; it migrates to the new PE's
 * device. A CUDA or HIP build prints "skipped" and exits.
 *
 * Converse makes a counter's destroy wait for the regions paired with it in
 * CmiTargetMake; at the arrival no origin record names (R, C), so only the
 * region's list of counters (counterIds) can pair them again. Without that,
 * C's destroy in counter_first and two_regions completes at once, its
 * callback comes first, and the region's destroy reads the freed Converse
 * counter (on macOS: "CmiCounterLanded: the counter belongs to PE 0"); in
 * owner_deleted the read is the only symptom, so that mode fails without the
 * fix only where the freed record's owner field is overwritten (macOS, and
 * glibc's tcache key at that offset); the other modes fail by callback order.
 * In mixed_origins Q2[0]'s record
 * pairs (R, C2) at the arrival, but only counterIds pairs (R, C): without it
 * C's destroy completes at once and its callback comes before R's.
 */
#include "region_pairs.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere, CkPersistentUseMockDeviceForTest
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "pup_stl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int unordered;
/*readonly*/ int device;

static bool deviceArg() {
  for (char** a = CkGetArgv(); *a != nullptr; a++)
    if (strcmp(*a, "-device") == 0) return true;
  return false;
}
void useMockDevice() {
#if !CMK_GPU
  if (deviceArg()) CkPersistentUseMockDeviceForTest();
#endif
}
void setMockDevice() {
#if !CMK_GPU
  if (deviceArg()) CmiDeviceOpsMockSetDevice(CkMyRank() % 2);
#endif
}

enum Mode { COUNTER_FIRST, REGION_FIRST, TWO_REGIONS, OWNER_DELETED, MIXED_ORIGINS, NMODES };
static const char* modeNames[NMODES] = {"counter_first", "region_first", "two_regions", "owner_deleted",
                                        "mixed_origins"};
enum What { REGION, COUNTER, REGION2, COUNTER2 };
static const char* whatNames[] = {"R", "C", "R2", "C2"};
static const size_t B = 4096;
static const int ROUNDS = 3;

static inline char pat(int t, int r, size_t i) { return (char)(t * 37 + r * 11 + i * 7 + 1); }

// The watchdog of the mode in progress (PE 0).
static int wdSeq = 0, wdMode = -1;
static const char* wdStage = "";
static void watchdog(void* arg, double) {
  if ((int)(intptr_t)arg == wdSeq)
    CkAbort("region_pairs: %s: not finished after 60 s (waiting for %s)\n", modeNames[wdMode], wdStage);
}

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t nextMode = 0;
  int cur = -1, puts = 0, nTargets = 0, from = -1, to = -1;
  bool rounds = false;
  uint64_t countRequests = 0, originsErased = 0;
  CProxy_P p;
  CProxy_Q q, q2;

  void maybeDestroyOrigins() {
    if (!rounds || puts < nTargets) return;
    wdStage = "the destruction of the origin's array";
    countRequests = CkPersistentMigrationCountsHere().countRequests;
    originsErased = CkPersistentMigrationCountsHere().originsErased;
    CProxy_CkArray(q.ckGetArrayID()).ckDestroy();
    CkStartQD(CkCallback(CkIndex_Main::originsGone(), thisProxy));
  }

public:
  Main(CkArgMsg* m) {
    unordered = 0;
    device = 0;
    std::string which = "all";
    for (int i = 1; i < m->argc; i++) {
      if (strcmp(m->argv[i], "-unordered") == 0) unordered = 1;
      else if (strcmp(m->argv[i], "-device") == 0) device = 1;
      else which = m->argv[i];
    }
#if CMK_GPU
    if (device) {
      CkPrintf("region_pairs: -device skipped: a CUDA or HIP build installs the native device operations, not the "
               "mock this mode runs under\n");
      delete m;
      CkExit();
      return;
    }
#endif
    for (int k = 0; k < NMODES; k++)
      if (which == "all" || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_pairs: unknown mode %s\n", which.c_str());
    if (CkNumPes() < 2) CkAbort("region_pairs: needs 2 PEs or more (the owner migrates)\n");
    delete m;
    mainProxy = thisProxy;
    thisProxy.next();
  }
  void next() {
    if (nextMode == modes.size()) {
      CkPrintf("region_pairs: all modes passed\n");
      CkExit();
      return;
    }
    cur = modes[nextMode++];
    puts = 0;
    rounds = false;
    nTargets = cur == TWO_REGIONS ? 2 : 1;
    wdSeq++;
    wdMode = cur;
    wdStage = "the rounds";
    CcdCallFnAfter(watchdog, (void*)(intptr_t)wdSeq, 60000.0);
    q = CProxy_Q::ckNew();
    q[0].insert(1);
    q.doneInserting();
    q2 = CProxy_Q();
    if (cur == MIXED_ORIGINS) {  // PE 0: another PE than the owner's after its migration
      q2 = CProxy_Q::ckNew();
      q2[0].insert(0);
      q2.doneInserting();
    }
    p = CProxy_P::ckNew();
    p[0].insert(cur, 0);
    p.doneInserting();
    p[0].setup(q, q2);
  }
  // the last round's action has run
  void roundsDone() {
    rounds = true;
    maybeDestroyOrigins();
  }
  // one of Q's last puts is done
  void putDone() {
    puts++;
    maybeDestroyOrigins();
  }
  // P[0] is on PE 0 with Main: its records of Q's targets are erased
  void originsGone() {
    const uint64_t erased = CkPersistentMigrationCountsHere().originsErased - originsErased;
    if (erased != (uint64_t)nTargets)
      CkAbort("region_pairs: %s: destroying the origin's array erased %llu origin records on PE 0, expected %d\n",
              modeNames[cur], (unsigned long long)erased, nTargets);
    wdStage = "the step and the destroys";
    p[0].step();
  }
  void modeDone(int fromPe, int toPe) {
    // mixed_origins: Q2[0]'s array is alive at the step, and Q2[0] is asked;
    // under +region_messages no origin is asked (message mode: no count
    // request), and only counterIds pairs the region with its counters
    const uint64_t asked = cur == MIXED_ORIGINS && !CkPersistentMessageMode() ? 1 : 0;
    const uint64_t n = CkPersistentMigrationCountsHere().countRequests - countRequests;
    if (n != asked)
      CkAbort("region_pairs: %s: the owner asked origins for their counts at %llu steps, expected %llu\n",
              modeNames[cur], (unsigned long long)n, (unsigned long long)asked);
    CkPrintf("region_pairs: %s passed (the owner migrated from PE %d to PE %d)\n", modeNames[cur], fromPe, toPe);
    wdStage = "the destruction of the owner's array";
    CProxy_CkArray(p.ckGetArrayID()).ckDestroy();
    if (cur == MIXED_ORIGINS) CProxy_CkArray(q2.ckGetArrayID()).ckDestroy();
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }
  // owner_deleted: P[0] has sent itself its deletion
  void ownerDeleted(int fromPe, int toPe) {
    from = fromPe;
    to = toPe;
    wdStage = "quiescence after the owner's deletion";
    CkStartQD(CkCallback(CkIndex_Main::deletedQuiet(), thisProxy));
  }
  void deletedQuiet() { modeDone(from, to); }
};

class Q : public CBase_Q {
  CkTarget tgt[2];
  int n = 0;
  std::vector<char> src[ROUNDS][2];

public:
  Q() {}
  Q(CkMigrateMessage* m) : CBase_Q(m) {}
  void take(CkTarget a, CkTarget b) {
    tgt[0] = a;
    tgt[1] = b;
    n = b.valid() ? 2 : 1;
    go(0);
  }
  // mixed_origins: Q2[0], which never puts
  void hold(CkTarget a) {
    tgt[0] = a;
    setMigratable(false);  // a balancer leaves it on PE 0
  }
  void go(int r) {
    for (int t = 0; t < n; t++) {
      src[r][t].resize(B);
      for (size_t i = 0; i < B; i++) src[r][t][i] = pat(t, r, i);
      if (r == ROUNDS - 1)
        CkPut(tgt[t], src[r][t].data(), B, CkPutOpts().done(CkCallback(CkIndex_Main::putDone(), mainProxy)));
      else
        CkPut(tgt[t], src[r][t].data(), B);
    }
  }
};

class P;
static void regionDoneFn(void* p, void*);
static void counterDoneFn(void* p, void*);
static void region2DoneFn(void* p, void*);
static void counter2DoneFn(void* p, void*);

class P : public CBase_P {
  int mode = 0, round = 0, startPe = -1;
  std::vector<char> buf;
  CkRegion reg, reg2;
  CkCounter ctr;  // after reg: the destructor releases it first
  CkCounter ctr2;  // mixed_origins
  CProxy_Q q;
  std::vector<int> order;  // the destroy callbacks, as they came

  int nTargets() const { return mode == TWO_REGIONS ? 2 : 1; }
  int nCallbacks() const { return mode == TWO_REGIONS || mode == MIXED_ORIGINS ? 3 : 2; }
  void check(const char* b, int t) {
    for (size_t i = 0; i < B; i++)
      if (b[i] != pat(t, round, i))
        CkAbort("region_pairs: %s: round %d, target %d: byte %zu is %d, expected %d\n", modeNames[mode], round, t,
                i, b[i], pat(t, round, i));
  }

public:
  P(int m) : mode(m), buf(B, 0) { usesAtSync = true; }
  P(CkMigrateMessage* m) : CBase_P(m) {}
  void pup(PUP::er& p) {
    p | mode;
    p | round;
    p | startPe;
    p | buf;
    p | reg;
    p | reg2;
    p | ctr;
    p | ctr2;
    p | q;
    p | order;
    if (p.isUnpacking() && reg.valid() && !device) reg.reopen(buf.data());
  }
  void setup(CProxy_Q qp, CProxy_Q q2) {
    q = qp;
    reg = device ? CkRegion::alloc(B, CkMem::Device, CkMyRank() % 2) : CkRegion(buf.data(), B);
    ctr = CkCounter(nTargets(), CkCallback(CkIndex_P::action(NULL), thisProxy[thisIndex]));
    if (mode == MIXED_ORIGINS) {  // first: R's counterIds is {C2, C}
      ctr2 = CkCounter(1);
      q2[0].hold(reg.target(ctr2, q2[0]));
    }
    CkTarget t2;
    if (mode == TWO_REGIONS) {
      reg2 = CkRegion::alloc(B);
      t2 = reg2.target(ctr, q[0]);
    }
    q[0].take(reg.target(ctr, q[0]), t2);
  }
  // the round's puts have landed
  void action(CkDataMsg* m) {
    delete m;
    check(device ? (const char*)reg.data() : buf.data(), 0);  // mock device memory is host memory
    if (mode == TWO_REGIONS) check((const char*)reg2.data(), 1);
    if (++round < ROUNDS) {
      ctr.rearm(nTargets());
      q[0].go(round);
    } else {
      mainProxy.roundsDone();
    }
  }
  void step() {
    startPe = CkMyPe();
    AtSync();
  }
  // In one entry method, without waiting for one destroy before the next
  void ResumeFromSync() {
    if (CkMyPe() == startPe)
      CkAbort("region_pairs: %s: the owner did not migrate at the step (run with +balancer RotateLB)\n",
              modeNames[mode]);
    if (device && CkPersistentMigrationCountsHere().deviceCopiesIn == 0)
      CkAbort("region_pairs: %s: -device: no device region's contents arrived on PE %d\n", modeNames[mode],
              CkMyPe());
    const CkCallback r(regionDoneFn, this), c(counterDoneFn, this), r2(region2DoneFn, this),
        c2(counter2DoneFn, this);
    switch (mode) {
      case COUNTER_FIRST:
        ctr.destroy(c);
        reg.destroy(r);
        break;
      case REGION_FIRST:
        reg.destroy(r);
        ctr.destroy(c);
        break;
      case TWO_REGIONS:
        reg.destroy(r);
        ctr.destroy(c);
        reg2.destroy(r2);
        break;
      case OWNER_DELETED:
        mainProxy.ownerDeleted(startPe, CkMyPe());
        thisProxy[thisIndex].ckDestroy();
        break;
      case MIXED_ORIGINS:  // C's origin array is gone, C2's is not
        ctr.destroy(c);
        reg.destroy(r);
        ctr2.destroy(c2);
        break;
    }
  }
  void completed(int what) {
    for (int w : order)
      if (w == what) CkAbort("region_pairs: %s: the callback of %s came twice\n", modeNames[mode], whatNames[what]);
    order.push_back(what);
    if ((int)order.size() < nCallbacks()) return;
    std::string s;
    for (int w : order) s += std::string(" ") + whatNames[w];
    CkPrintf("region_pairs: %s: destroy callbacks in the order%s\n", modeNames[mode], s.c_str());
    // the region's before both counters' (mixed_origins), the counter's last
    const bool ok = mode == MIXED_ORIGINS ? order.front() == REGION : order.back() == COUNTER;
    if (!unordered && !ok)
      CkAbort("region_pairs: %s: the counter's destroy completed before the destroys of the regions it counts "
              "(callbacks:%s)\n",
              modeNames[mode], s.c_str());
    mainProxy.modeDone(startPe, CkMyPe());
  }
};

static void regionDoneFn(void* p, void*) { static_cast<P*>(p)->completed(REGION); }
static void counterDoneFn(void* p, void*) { static_cast<P*>(p)->completed(COUNTER); }
static void region2DoneFn(void* p, void*) { static_cast<P*>(p)->completed(REGION2); }
static void counter2DoneFn(void* p, void*) { static_cast<P*>(p)->completed(COUNTER2); }

#include "region_pairs.def.h"
