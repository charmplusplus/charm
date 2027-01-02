/* region_migrate: messages to and from objects that migrate, and origins and
 * owners of regions and counters that migrate at load-balancing steps
 * (milestone 2a of phase 4: such elements migrate only at a step they joined
 * with a blocking AtSync).
 *
 * Usage: region_migrate [mode ...] [-d [N]] [-fill_us U] [-unordered] [-r R]
 *        [-anylb] [-cells N] [-measure] [-every M] [-migs N] [-bytes B] [-flip K]
 *
 * Run the sync modes and measure with +balancer RotateLB: RotateLB moves every
 * element at every step (checked). Every load-balancing step is resumed on
 * every PE together by default (persistent regions and counters abort under
 * +LBNoSyncResume): the sync modes check the count of steps resumed together.
 * -anylb, for any other balancer or +MetaLB: an element need not
 * migrate at every step (at least one must, in owner_sync), and the cells on
 * PE 0 report a load 4 times the others' (UserSetLBLoad; under +MetaLB every
 * 10th round's load is imbalanced instead, and rounds start after quiescence); the
 * count of steps resumed together is then checked to be a multiple of the PEs
 * (nonzero in owner_sync). -cells N: owner_sync with N cells (default
 * max(4, PEs)).
 *
 *   d            A forwarded expedited message stays expedited (design
 *                question 14). Element 0 of Mover starts on PE A = P - 2 and
 *                migrates to PE B = P - 1. Drv[B] queues N filler entry methods
 *                on B (default 400), each spinning U microseconds (default
 *                1000), then tells Drv[A] to go. Drv[A] sends Mover[0] an
 *                [expedited] message while the element is on A, then migrates
 *                the element to B with ckMigrate before that message runs, so
 *                A's array manager forwards it. The message must run on B,
 *                forwarded (hops >= 1), and before the last filler. Needs 2
 *                PEs. -unordered skips the order check, for +randomized_msgq.
 *   origin_sync  The owner is the branch of group Own on PE 0 (it never
 *                migrates), with a region of its own memory, a piece per
 *                origin, and a counter of nOrig = max(4, PEs). The origins are
 *                elements of array Org, origin k on PE k % PEs. Each round each
 *                origin puts 4 KB into its piece with .done; once every put is
 *                done and the owner's action has checked every piece and
 *                re-armed, every origin calls AtSync. At ResumeFromSync each
 *                must be on another PE than before (with 2 PEs or more), its
 *                entry unattached (its handle was detached at the pack), and
 *                its next put attaches again. R rounds (default 6).
 *   owner_sync   Owners and origins migrate at the same steps. nCells = max(4,
 *                PEs) elements of array Cell form a ring, cell i on PE i % PEs.
 *                Cell i owns a region R of 4 KB (its own memory, reopened in
 *                its pup, for even i; CkRegion::alloc for odd i), a counter C
 *                of 2, and a region D from CkRegion::alloc whose contents are
 *                fixed at creation. Its left neighbour puts into R (counted by
 *                C), its right neighbour signals C through a counter-only
 *                target and reads D with CkGet, and the branch of group Reader
 *                on PE 0 reads every cell's D (a group origin). Each round: C's
 *                action checks R and re-arms; each get checks D (carried by
 *                every migration); once every cell's round is complete (its
 *                action ran, its put and get are done) and the reader's gets
 *                are done, every cell calls AtSync. At ResumeFromSync each cell
 *                must be on another PE, and the entries of its three targets
 *                must carry its owners' new access already (epoch = the
 *                owner's migrations so far; read at ResumeFromSync, compared
 *                by the main chare once every cell has resumed): the arrival
 *                of each owner is counted by the balancer only once every
 *                origin has acknowledged its access update. The reader checks
 *                its entries' epochs at the next round.
 *                At the end, the runtime's counts: records moved = migrations,
 *                every access update acknowledged, arrivals held.
 *
 *   measure      The cost of an owner's migration at a step, run with
 *                CHARM_PERSISTENT_STATS=1 (doc/internals/persistent-family.md,
 *                Statistics). Element 0 of array Meo (on PE 0) owns a region
 *                from CkRegion::alloc with one piece of B bytes (-bytes,
 *                default 4096) per origin and a counter of one contribution per
 *                origin. The origins, elements of array Mor (which does not use
 *                AtSync), sit one per PE other than PE 0 (on PE 0 with one PE).
 *                Each round every origin puts once; the owner's action re-arms
 *                and, every M rounds (-every, default 10), N times (-migs,
 *                default 20), calls AtSync before it sends the next round. It
 *                prints the statistics (the wait for the acknowledgements of
 *                the access updates, the re-attach per origin), the median
 *                round time and the time of a round with a step, and a line
 *                MEASURE key=value ... for scripts. In direct mode also the
 *                owner's wait from its count requests to its origins (one
 *                per origin object) to the release of its migration hold
 *                (countwait_us). With one PE per process, an owner leaving
 *                PE 0 has all P - 1 origins in other processes; leaving PE
 *                j > 0, it has one (Mor[j-1]) on its own PE and P - 2 in
 *                other processes.
 *
 *   flip         (-flip K) Steps with owners and steps without (Synchronized
 *                resume). max(4, PEs) elements of array Flip, element i on
 *                PE i % PEs, each own a counter of 1 without an action whose
 *                counter-only target element i+1 holds (never used). R steps
 *                (-r, default 6): every element calls AtSync; at its
 *                ResumeFromSync of step K each destroys its counter, and the
 *                next step starts once every destroy is done. The steps
 *                resumed on every PE together, summed over the PEs, must be
 *                R x PEs (with 2 PEs or more): every step resumes together,
 *                the K with owners and the rest without. Run it with any
 *                balancer. Under +LBNoSyncResume the first counter aborts
 *                (P62).
 *
 *   late_target  A target made for another object after both called AtSync
 *                (run with +balancer RotateLB, 2 PEs or more). Element 0 of
 *                array Late, on PE 0, owns an alloc region of B bytes with a
 *                counter of 1; elements 1 and 2 sit on the last PE. Element 0
 *                calls AtSync, then element 1; element 1 asks element 0 for a
 *                target, which element 0 makes and sends it, and only then asks
 *                element 2 to call AtSync, which lets the step start. RotateLB
 *                moves element 0 with the target made (CkPersistentPack holds
 *                its arrival until element 1 has the new access; element 0's
 *                ckJustMigrated checks that its new PE counted one held
 *                arrival). After its ResumeFromSync element 1 puts B bytes
 *                through the target, and element 0's action checks them on its
 *                new PE. The chain starts once all three elements exist.
 *
 * Each mode has a 60 s watchdog (measure: 300 s) that aborts with its state.
 *
 * Under +region_messages (make test-messages) the array owners' targets go by
 * messages: no access update is sent, so the entries' epochs are not
 * checked, the counts of updates and held arrivals are 0 (late_target: no
 * held arrival), and measure checks nothing. Every step still resumes on
 * every PE together (owner_sync, flip), as by default in either mode.
 */
#include "region_migrate.decl.h"
#include "ckpersistent-impl.h"  // the test hooks: CkPersistentMigrationCountsHere, CkTargetStateForTest
#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "pup_stl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Drv drv;
/*readonly*/ CProxy_Mover mover;
/*readonly*/ int anyLb = 0;  // -anylb

enum Mode { D, ORIGIN_SYNC, OWNER_SYNC, MEASURE, FLIP, LATE_TARGET, NMODES };
static const char* modeNames[NMODES] = {"d", "origin_sync", "owner_sync", "measure", "flip", "late_target"};

// measure: what each PE sends the main chare at the end
struct MeasurePe {
  CkPersistentStats s;
};

static const size_t B = 4096;

// The bytes of piece p in round r.
static inline unsigned char pat(int p, int r, size_t i) { return (unsigned char)(p * 37 + r * 11 + i * 7 + 1); }
static void fill(char* b, size_t n, int p, int r) {
  for (size_t i = 0; i < n; i++) b[i] = (char)pat(p, r, i);
}
static void check(const char* b, size_t n, int p, int r, const char* what) {
  for (size_t i = 0; i < n; i++)
    if ((unsigned char)b[i] != pat(p, r, i))
      CkAbort("region_migrate: %s: piece %d, round %d: byte %zu of %zu is %d, expected %d\n", what, p, r, i, n,
              (unsigned char)b[i], pat(p, r, i));
}

static void busy(double us) {
  const double t0 = CkWallTimer();
  while ((CkWallTimer() - t0) * 1e6 < us) {
  }
}

// The epoch of the running object's entry for t: the access updates it has
// taken.
static int epochOf(const CkTarget& t, const char* what) {
  uint32_t epoch = 0;
  if (CkTargetStateForTest(t, &epoch) < 0) CkAbort("region_migrate: %s: no entry for the target\n", what);
  return (int)epoch;
}

// Aborts unless the epoch of the running object's entry for t is `want`.
static void checkEpoch(const CkTarget& t, uint32_t want, const char* what) {
  uint32_t epoch = 0;
  const int state = CkTargetStateForTest(t, &epoch);
  if (state < 0) CkAbort("region_migrate: %s: no entry for the target\n", what);
  if (epoch != want)
    CkAbort("region_migrate: %s: the entry's epoch is %u, expected %u: the owner's access update had not come "
            "before the step resumed\n",
            what, epoch, want);
}

class Main;
static Main* mainObj = nullptr;  // PE 0, for the watchdog
static int modeSerial = 0;       // PE 0: incremented as each mode starts
static void watchdog(void* arg, double);

class UrgentMsg : public CMessage_UrgentMsg {};

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t next = 0;
  int cur = -1;

  // d
  int nFill = 400;
  double fillUs = 1000.0;
  bool ordered = true;
  int peA = -1, peB = -1;
  int urgentPe = -1, urgentHops = -1, urgentPos = -1, urgentCount = 0;
  int pending = 0;
  bool moverReady = false;

  // the sync modes
  int roundsArg = -1, rounds = 0, round = 0, n = 0, readyN = 0, doneN = 0, resumedN = 0, moves = 0, steps = 0;
  int cellsArg = 0;
  // owner_sync: each cell's migrations, and the epochs its targets' entries had at its ResumeFromSync
  std::vector<int> cellMigs, ePut, eSig, eGet;
  int destroys = 0, destroysExpected = 0;
  bool ownerRan = false, readerRan = false;
  CProxy_Org org;
  CProxy_Own own;
  CProxy_Cell cells;
  CProxy_Reader reader;

  // measure
  int mEvery = 10, mMigs = 20, mBytes = 4096, mPes = 0;
  CProxy_Mor mor;
  CProxy_Meo meo;
  MeasurePe mSum;
  std::vector<double> mTimes;
  std::vector<int> mMigRounds;

 public:
  void checkD() {
    CkPrintf("region_migrate -d: the expedited message sent to PE %d ran on PE %d after %d of the %d fillers"
             " (hops %d)\n",
             peA, urgentPe, urgentPos, nFill, urgentHops);
    if (urgentPe != peB)
      CkAbort("region_migrate -d: the message ran on PE %d, not on PE %d, where its element went\n", urgentPe, peB);
    if (urgentHops < 1) CkAbort("region_migrate -d: the message arrived with 0 hops: PE %d did not forward it\n", peA);
    if (ordered && urgentPos >= nFill)
      CkAbort("region_migrate -d: the expedited message forwarded from PE %d ran after all %d fillers queued on"
              " PE %d: the forward was not expedited\n",
              peA, nFill, peB);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void startD() {
    if (CkNumPes() < 2) {
      CkPrintf("region_migrate: d needs 2 PEs; skipped\n");
      runNext();
      return;
    }
    if (nFill < 1) CkAbort("region_migrate: -d needs at least one filler\n");
    CkPrintf("region_migrate: d with %d fillers of %.0f us%s\n", nFill, fillUs, ordered ? "" : ", order not checked");
    if (moverReady) arrived(peA);
  }

  void startSync() {
    const int P = CkNumPes();
    n = cur == OWNER_SYNC && cellsArg > 0 ? cellsArg : (P < 4 ? 4 : P);
    cellMigs.assign(n, 0);
    ePut.assign(n, 0);
    eSig.assign(n, 0);
    eGet.assign(n, 0);
    rounds = roundsArg > 0 ? roundsArg : 6;
    round = readyN = moves = steps = destroys = 0;
    CkPrintf("region_migrate: %s: %d %s, %d rounds\n", modeNames[cur], n, cur == ORIGIN_SYNC ? "origins" : "cells",
             rounds);
    if (cur == ORIGIN_SYNC) {
      destroysExpected = 2;
      org = CProxy_Org::ckNew();
      for (int k = 0; k < n; k++) org[k].insert(k % P);
      org.doneInserting();
      own = CProxy_Own::ckNew();
      own[0].setup(n, org);
    } else {
      destroysExpected = 3 * n;
      reader = CProxy_Reader::ckNew(n);
      if (anyLb) {
        // made at once, in the default map (MetaLB counts the elements made by insertion wrongly)
        cells = CProxy_Cell::ckNew(n, reader, n);
      } else {
        cells = CProxy_Cell::ckNew();
        for (int i = 0; i < n; i++) cells[i].insert(n, reader, i % P);
        cells.doneInserting();
      }
    }
  }

  // origin_sync: every origin has its target; owner_sync: every cell has its
  // three, and the reader its n
  void ready() {
    if (cur == MEASURE) {  // the origins have their targets
      if (++readyN == (CkNumPes() > 1 ? CkNumPes() - 1 : 1)) meo[0].start();
      return;
    }
    const int want = cur == ORIGIN_SYNC ? n : 2 * n;
    if (++readyN == want) startRound(1);
  }

  void startRound(int r) {
    round = r;
    doneN = resumedN = 0;
    ownerRan = readerRan = false;
    if (cur == ORIGIN_SYNC) {
      org.go(r);
    } else {
      cells.go(r);
      reader[0].go(r, cellMigs);
    }
  }

  void originDone(int k, int r) {
    if (r != round) CkAbort("region_migrate: origin %d finished round %d during round %d\n", k, r, round);
    doneN++;
    maybeSync();
  }
  void ownerDone(int r) {
    if (r != round || ownerRan) CkAbort("region_migrate: the owner's action of round %d during round %d\n", r, round);
    ownerRan = true;
    maybeSync();
  }
  void cellDone(int i, int r) {
    if (r != round) CkAbort("region_migrate: cell %d finished round %d during round %d\n", i, r, round);
    doneN++;
    maybeSync();
  }
  void readerDone(int r) {
    if (r != round || readerRan) CkAbort("region_migrate: the reader finished round %d during round %d\n", r, round);
    readerRan = true;
    maybeSync();
  }

  // Every transfer of the round is complete: the step, or the teardown.
  void maybeSync() {
    if (doneN < n || (cur == ORIGIN_SYNC ? !ownerRan : !readerRan)) return;
    if (round == rounds) {
      if (cur == ORIGIN_SYNC) own[0].teardown();
      else cells.teardown();
      return;
    }
    if (cur == ORIGIN_SYNC) org.step();
    else cells.step();
  }

  void resumed(int k, int fromPe, int pe, int ep, int es, int eg) {
    if (CkNumPes() > 1) {
      if (pe == fromPe && !anyLb) CkAbort("region_migrate: %s: element %d stayed on PE %d\n", modeNames[cur], k, pe);
      if (pe != fromPe) {
        moves++;
        cellMigs[k]++;
      }
    }
    ePut[k] = ep;
    eSig[k] = es;
    eGet[k] = eg;
    if (++resumedN < n) return;
    steps++;
    // under +region_messages no access update is sent: the epochs stay
    if (cur == OWNER_SYNC && CkNumPes() > 1 && !CkPersistentMessageMode())
      for (int i = 0; i < n; i++) {
        const int l = (i + n - 1) % n, r = (i + 1) % n;
        if (ePut[i] != cellMigs[r] || eSig[i] != cellMigs[l] || eGet[i] != cellMigs[l])
          CkAbort("region_migrate: owner_sync: at step %d cell %d's entries had epochs %d (the right cell's region, "
                  "migrated %d times), %d and %d (the left cell's counter and region, migrated %d times): the "
                  "owner's access update had not come before the step resumed\n",
                  steps, i, ePut[i], cellMigs[r], eSig[i], eGet[i], cellMigs[l]);
      }
    // -anylb: after quiescence, as MetaLB's samples of a round complete only then
    if (anyLb) CkStartQD(CkCallback(CkIndex_Main::nextRound(), thisProxy));
    else startRound(round + 1);
  }
  void nextRound() { startRound(round + 1); }

  void destroyed() {
    if (++destroys > destroysExpected)
      CkAbort("region_migrate: %s: %d destroy callbacks, expected %d\n", modeNames[cur], destroys, destroysExpected);
    if (destroys == destroysExpected) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void counted(CkReductionMsg* m) {
    const unsigned long long* c = (const unsigned long long*)m->getData();
    CkPrintf("region_migrate: %s: %d migrations in %d steps; owners moved %llu records, origins took %llu access "
             "updates, %llu acknowledged, %llu arrivals held for them\n",
             modeNames[cur], moves, steps, c[0], c[1], c[2], c[3]);
    // steps resumed on every PE together, summed over the PEs
    const unsigned long long P = CkNumPes(), together = c[4];
    CkPrintf("region_migrate: %s: %llu PE-steps resumed together\n", modeNames[cur], together);
    const bool msg = CkPersistentMessageMode();
    // every step resumes on every PE together (the default, #4609), in either
    // mode; with one PE a step can end without the balancer: nothing can migrate
    if (P > 1 && (together % P != 0 || together == 0 || (!anyLb && together != P * steps)))
      CkAbort("region_migrate: %s: %llu PE-steps resumed together in %d steps on %llu PEs\n",
              modeNames[cur], together, steps, P);
    if (anyLb && cur == OWNER_SYNC && CkNumPes() > 1 && moves == 0)
      CkAbort("region_migrate: owner_sync: no cell migrated in %d steps\n", steps);
    if (CkNumPes() > 1) {
      if (!anyLb && moves != n * (rounds - 1))
        CkAbort("region_migrate: %s: %d migrations, expected %d\n", modeNames[cur], moves, n * (rounds - 1));
      if (cur == OWNER_SYNC) {
        if (c[0] != (unsigned long long)moves)
          CkAbort("region_migrate: owner_sync: %llu owner records moved, %d migrations\n", c[0], moves);
        // each cell's update goes to its two neighbours and the reader (none in message mode)
        if (msg ? (c[1] != 0 || c[2] != 0 || c[3] != 0) : (c[1] != 3 * c[0] || c[2] != c[1] || c[3] != c[0]))
          CkAbort("region_migrate: owner_sync: %llu updates, %llu acknowledged, %llu arrivals held, for %llu "
                  "migrations\n",
                  c[1], c[2], c[3], c[0]);
      } else if (c[0] != 0) {
        CkAbort("region_migrate: origin_sync: %llu owner records moved\n", c[0]);
      }
    }
    delete m;
    // the elements will not join another step
    if (cur == ORIGIN_SYNC) CProxy_CkArray(org.ckGetArrayID()).ckDestroy();
    else CProxy_CkArray(cells.ckGetArrayID()).ckDestroy();
    CkPrintf("region_migrate: %s passed\n", modeNames[cur]);
    CkStartQD(CkCallback(CkIndex_Main::runNext(), thisProxy));  // once every PE has destroyed it
  }

  // measure: every PE's statistics and counts are cleared
  void measureReset() {
    if (mEvery < 1 || mMigs < 0 || mBytes < 1) CkAbort("region_migrate: measure: -every, -migs or -bytes out of range\n");
    const int P = CkNumPes();
    const int nOrig = P > 1 ? P - 1 : 1;
    CkPrintf("region_migrate: measure: %d PEs, %d processes, %d origins of %d bytes, a step every %d rounds, %d "
             "steps\n",
             P, CkNumNodes(), nOrig, mBytes, mEvery, mMigs);
    destroys = readyN = 0;
    destroysExpected = 2;
    mor = CProxy_Mor::ckNew();
    for (int k = 0; k < nOrig; k++) mor[k].insert(k, mBytes, P > 1 ? k + 1 : 0);
    mor.doneInserting();
    meo = CProxy_Meo::ckNew();
    meo[0].insert(nOrig, mBytes, mEvery, mMigs, mor, 0);
    meo.doneInserting();
  }
  void measureDone(std::vector<double> times, std::vector<int> migRounds) {
    mTimes = times;
    mMigRounds = migRounds;
    meo[0].teardown();  // destroyed, twice, then quiescence
  }
  void peStats(int pe, int len, char* s) {
    if (len != (int)sizeof(MeasurePe)) CkAbort("region_migrate: measure: statistics of %d bytes from PE %d\n", len, pe);
    MeasurePe v;
    memcpy(&v, s, sizeof(v));
    mSum.s.merge(v.s);
    if (++mPes < CkNumPes()) return;
    const CkPersistentStats& st = mSum.s;
    std::vector<double> plain, mig;
    for (size_t r = 1; r < mTimes.size(); r++) {
      const double dt = (mTimes[r] - mTimes[r - 1]) * 1e6;
      const bool stepped = std::find(mMigRounds.begin(), mMigRounds.end(), (int)r) != mMigRounds.end();
      (stepped ? mig : plain).push_back(dt);
    }
    std::sort(plain.begin(), plain.end());
    const double med = plain.empty() ? 0 : plain[plain.size() / 2];
    double migMean = 0;
    for (double d : mig) migMean += d;
    if (!mig.empty()) migMean /= mig.size();
    CkPrintf("region_migrate: measure: acknowledgement wait per migration, %" PRIu64 ": min %.1f mean %.1f max %.1f "
             "us, %.0f origin objects\n",
             st.ackWait.n, 1e6 * st.ackWait.min, 1e6 * st.ackWait.mean(), 1e6 * st.ackWait.max, st.origins.mean());
    CkPrintf("region_migrate: measure: count requests to the hold's release per migration, %" PRIu64 ": min %.1f "
             "mean %.1f max %.1f us, %.0f origin objects\n",
             st.countWait.n, 1e6 * st.countWait.min, 1e6 * st.countWait.mean(), 1e6 * st.countWait.max,
             st.origins.mean());
    CkPrintf("region_migrate: measure: re-attach per origin object, %" PRIu64 ": from the owner's arrival min %.1f "
             "mean %.1f max %.1f us; from the access update mean %.1f us\n",
             st.reattachLocal.n, 1e6 * st.reattach.min, 1e6 * st.reattach.mean(), 1e6 * st.reattach.max,
             1e6 * st.reattachLocal.mean());
    CkPrintf("region_migrate: measure: round time median %.1f us (%zu rounds); a round with a step %.1f us (%zu)\n",
             med, plain.size(), migMean, mig.size());
    CkPrintf("MEASURE pes=%d procs=%d origins=%.0f bytes=%d migs=%zu countwait_us=%.1f countwait_max_us=%.1f "
             "ackwait_us=%.1f reattach_us=%.1f round_us=%.1f step_round_us=%.1f\n",
             CkNumPes(), CkNumNodes(), st.origins.mean(), mBytes, mig.size(), 1e6 * st.countWait.mean(),
             1e6 * st.countWait.max, 1e6 * st.ackWait.mean(), 1e6 * st.reattach.mean(), med, migMean);
    // message mode: no count requests and no access update
    if (CkPersistentMessageMode() && st.countWait.n != 0)
      CkAbort("region_migrate: measure: %" PRIu64 " count waits under +region_messages\n", st.countWait.n);
    if (CkNumPes() > 1 && mMigs > 0 && !CkPersistentMessageMode()) {
      if (st.origins.n == 0)
        CkAbort("region_migrate: measure: no statistics were recorded; run with CHARM_PERSISTENT_STATS=1\n");
      if ((int)st.ackWait.n != mMigs || (int)st.countWait.n != mMigs || (int)mig.size() != mMigs)
        CkAbort("region_migrate: measure: %" PRIu64 " acknowledgement waits, %" PRIu64 " count waits and %zu stepped "
                "rounds recorded, %d migrations\n",
                st.ackWait.n, st.countWait.n, mig.size(), mMigs);
      if (st.reattachLocal.n > (uint64_t)mMigs * (CkNumPes() - 1))
        CkAbort("region_migrate: measure: %" PRIu64 " re-attaches, at most %d expected\n", st.reattachLocal.n,
                mMigs * (CkNumPes() - 1));
    }
    CProxy_CkArray(meo.ckGetArrayID()).ckDestroy();
    CkPrintf("region_migrate: measure passed\n");
    CkStartQD(CkCallback(CkIndex_Main::runNext(), thisProxy));
  }

  Main(CkArgMsg* m) {
    mainObj = this;
    for (int i = 1; i < m->argc; i++) {
      const char* a = m->argv[i];
      if (!strcmp(a, "-d")) {
        modes.push_back(D);
        if (i + 1 < m->argc && isdigit((unsigned char)m->argv[i + 1][0])) nFill = atoi(m->argv[++i]);
      } else if (!strcmp(a, "-fill_us") && i + 1 < m->argc) {
        fillUs = atof(m->argv[++i]);
      } else if (!strcmp(a, "-unordered")) {
        ordered = false;
      } else if (!strcmp(a, "-r") && i + 1 < m->argc) {
        roundsArg = atoi(m->argv[++i]);
      } else if (!strcmp(a, "-anylb")) {
        anyLb = 1;
      } else if (!strcmp(a, "-cells") && i + 1 < m->argc) {
        cellsArg = atoi(m->argv[++i]);
      } else if (!strcmp(a, "-measure")) {
        modes.push_back(MEASURE);
      } else if (!strcmp(a, "-every") && i + 1 < m->argc) {
        mEvery = atoi(m->argv[++i]);
      } else if (!strcmp(a, "-migs") && i + 1 < m->argc) {
        mMigs = atoi(m->argv[++i]);
      } else if (!strcmp(a, "-bytes") && i + 1 < m->argc) {
        mBytes = atoi(m->argv[++i]);
      } else if (!strcmp(a, "-flip") && i + 1 < m->argc) {
        flipK = atoi(m->argv[++i]);
        modes.push_back(FLIP);
      } else {
        int k = 0;
        while (k < NMODES && strcmp(a, modeNames[k])) k++;
        if (k == NMODES) CkAbort("region_migrate: unknown argument %s\n", a);
        modes.push_back(k);
      }
    }
    if (modes.empty()) modes.push_back(D);
    delete m;
    mainProxy = thisProxy;
    drv = CProxy_Drv::ckNew();
    // Mover[0] is made now, so that no array is left open for insertion
    // (which would hold an AtSync step)
    peA = CkNumPes() - 2;
    peB = CkNumPes() - 1;
    mover = CProxy_Mover::ckNew();
    // only for d: MetaLB would wait for samples from an element that never calls AtSync
    if (CkNumPes() >= 2 && std::find(modes.begin(), modes.end(), (int)D) != modes.end()) mover[0].insert(peA);
    mover.doneInserting();
    CkPrintf("region_migrate: %d PEs, %d processes\n", CkNumPes(), CkNumNodes());
    runNext();
  }

  void runNext() {
    if (next == modes.size()) {
      modeSerial++;
      CkPrintf("region_migrate: all modes passed\n");
      CkExit();
      return;
    }
    cur = modes[next++];
    CcdCallFnAfter(watchdog, (void*)(intptr_t)++modeSerial, cur == MEASURE ? 300000.0 : 60000.0);
    if (cur == D) startD();
    else if (cur == MEASURE) drv.statsReset();  // then measureReset
    else if (cur == FLIP) startFlip();
    else if (cur == LATE_TARGET) startLate();
    else startSync();
  }

  // flip
  int flipK = 0, flipN = 0, flipReadyN = 0, flipStepN = 0, flipSteps = 0;
  CProxy_Flip flips;
  void startFlip() {
    const int P = CkNumPes();
    flipN = P < 4 ? 4 : P;
    flipSteps = roundsArg > 0 ? roundsArg : 6;
    if (flipK < 1 || flipK >= flipSteps) CkAbort("region_migrate: flip: K must be in 1..%d\n", flipSteps - 1);
    CkPrintf("region_migrate: flip: %d elements, %d steps, owners for %d\n", flipN, flipSteps, flipK);
    flipReadyN = flipStepN = 0;
    flips = CProxy_Flip::ckNew();
    for (int i = 0; i < flipN; i++) flips[i].insert(flipN, flipK, i % P);
    flips.doneInserting();
    flips.setup();
  }
  void flipReady() {
    if (++flipReadyN == flipN) flips.go();
  }
  // every element has resumed step s (and, at step K, destroyed its counter)
  void flipStep(int s) {
    if (++flipStepN < flipN) return;
    flipStepN = 0;
    if (s < flipSteps) flips.go();
    else drv.gatherSync();
  }
  void flipCounted(int together) {
    const int P = CkNumPes();
    CkPrintf("region_migrate: flip: %d PE-steps resumed together in %d steps on %d PEs\n", together, flipSteps, P);
    if (P > 1 && together != flipSteps * P)
      CkAbort("region_migrate: flip: %d PE-steps resumed together, expected %d (%d steps on %d PEs)\n", together,
              flipSteps * P, flipSteps, P);
    CProxy_CkArray(flips.ckGetArrayID()).ckDestroy();
    CkPrintf("region_migrate: flip passed\n");
    CkStartQD(CkCallback(CkIndex_Main::runNext(), thisProxy));
  }

  // late_target
  CProxy_Late lates;
  int lateDestroys = 0;
  void startLate() {
    const int P = CkNumPes();
    if (P < 2) {
      CkPrintf("region_migrate: late_target skipped: it needs 2 PEs\n");
      CkStartQD(CkCallback(CkIndex_Main::runNext(), thisProxy));
      return;
    }
    lateDestroys = 0;
    drv.lateBase();  // then lateBased
  }
  int lateConstructedN = 0;
  // every PE has recorded its count of held arrivals
  void lateBased() {
    const int P = CkNumPes();
    lateConstructedN = 0;
    lates = CProxy_Late::ckNew();
    lates[0].insert(0);
    lates[1].insert(P - 1);
    lates[2].insert(P - 1);
    lates.doneInserting();
  }
  // element 2 must exist before element 1 calls AtSync, or PE P-1's barrier
  // would not wait for it
  void lateConstructed() {
    if (++lateConstructedN == 3) lates[0].start();
  }
  void lateReady() { lates[0].go(); }
  void lateChecked(int fromPe, int pe) {
    CkPrintf("region_migrate: late_target: element 0 moved from PE %d to PE %d and has element 1's put\n", fromPe,
             pe);
    lates[0].teardown();
  }
  void lateDestroyed() {
    if (++lateDestroys < 2) return;
    CProxy_CkArray(lates.ckGetArrayID()).ckDestroy();
    CkPrintf("region_migrate: late_target passed\n");
    CkStartQD(CkCallback(CkIndex_Main::runNext(), thisProxy));
  }

  std::string state() const {
    char b[256];
    if (cur == D)
      snprintf(b, sizeof(b), "d: pending %d, urgent ran %d times", pending, urgentCount);
    else if (cur == MEASURE)
      snprintf(b, sizeof(b), "measure: %zu rounds done, %zu steps, %d of %d destroys", mTimes.size(),
               mMigRounds.size(), destroys, destroysExpected);
    else
      snprintf(b, sizeof(b), "%s: round %d of %d, %d of %d ready, %d of %d done, owner %s, reader %s, %d of %d "
               "resumed, %d of %d destroys",
               modeNames[cur], round, rounds, readyN, cur == ORIGIN_SYNC ? n : 2 * n, doneN, n,
               ownerRan ? "ran" : "not run", readerRan ? "done" : "not done", resumedN, n, destroys,
               destroysExpected);
    return b;
  }

  // d: Mover[0] is on peA, and d is the current mode
  void arrived(int pe) {
    if (pe != peA) CkAbort("region_migrate: Mover[0] was created on PE %d, not on PE %d\n", pe, peA);
    moverReady = true;
    if (cur != D) return;
    pending = 2;
    drv[peB].fill(nFill, fillUs, peA);
  }
  void urgentRan(int pe, int hops, int before) {
    if (++urgentCount > 1) CkAbort("region_migrate -d: the expedited message ran twice\n");
    urgentPe = pe;
    urgentHops = hops;
    urgentPos = before;
    if (--pending == 0) checkD();
  }
  void fillersDone() {
    if (--pending == 0) checkD();
  }

  void quiet() {
    if (cur == D) {
      if (urgentCount != 1) CkAbort("region_migrate -d: the expedited message ran %d times\n", urgentCount);
      CkPrintf("region_migrate: d passed\n");
      runNext();
    } else if (cur == MEASURE) {
      mPes = 0;
      mSum = MeasurePe{};
      drv.statsSend();  // peStats from each PE
    } else {
      drv.gather();  // counted
    }
  }
};

static void watchdog(void* arg, double) {
  if ((int)(intptr_t)arg == modeSerial)
    CkAbort("region_migrate: not finished after 60 s: %s\n", mainObj->state().c_str());
}

class Drv : public CBase_Drv {
 public:
  int nFill = 0, fillersRun = 0;

  Drv() {}

  // On B: the fillers are queued on this PE before Drv[A] is told to go, so
  // before the message to forward exists.
  void fill(int n, double us, int fromPe) {
    nFill = n;
    fillersRun = 0;
    for (int i = 0; i < n; i++) thisProxy[CkMyPe()].filler(us);
    thisProxy[fromPe].go(CkMyPe());
  }
  void filler(double us) {
    busy(us);
    if (++fillersRun == nFill) mainProxy.fillersDone();
  }
  void go(int toPe);

  int syncSeen = 0;  // this PE's steps resumed together at the last gather
  uint64_t lateHeldBase = 0;  // late_target: this PE's held arrivals at the mode's start

  void lateBase() {
    lateHeldBase = CkPersistentMigrationCountsHere().heldArrivals;
    contribute(CkCallback(CkReductionTarget(Main, lateBased), mainProxy));
  }

  // this PE's counts of the migrations' events since the last gather
  void gather() {
    CkPersistentMigrationCounts& c = CkPersistentMigrationCountsHere();
    const int together = LBManager::Object()->syncResumeSteps();
    unsigned long long v[5] = {c.moved, c.updates, c.acked, c.heldArrivals, (unsigned long long)(together - syncSeen)};
    syncSeen = together;
    c = CkPersistentMigrationCounts{};
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }

  // flip: this PE's steps resumed together since the last gather
  void gatherSync() {
    const int together = LBManager::Object()->syncResumeSteps();
    const int v = together - syncSeen;
    syncSeen = together;
    contribute(sizeof(v), &v, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, flipCounted), mainProxy));
  }

  // measure: this PE starts from zero
  void statsReset() {
    CkPersistentStatsHere() = CkPersistentStats{};
    CkPersistentMigrationCountsHere() = CkPersistentMigrationCounts{};
    contribute(CkCallback(CkIndex_Main::measureReset(), mainProxy));
  }
  void statsSend() {
    MeasurePe v;
    v.s = CkPersistentStatsHere();
    mainProxy.peStats(CkMyPe(), (int)sizeof(v), (char*)&v);
  }
};

class Mover : public CBase_Mover {
 public:
  Mover() { mainProxy.arrived(CkMyPe()); }
  Mover(CkMigrateMessage* m) : CBase_Mover(m) {}
  void pup(PUP::er&) {}

  void urgent(UrgentMsg* m) {
    // hops: 0 for a direct delivery, one more for each PE whose array manager
    // forwarded or held the message (CkArray::recvMsg).
    const int hops = UsrToEnv(m)->getsetArrayHops();
    const int before = drv.ckLocalBranch()->fillersRun;
    delete m;
    mainProxy.urgentRan(CkMyPe(), hops, before);
  }
};

// On A: the send finds the element here and is queued here; the element
// leaves before the message runs, so this PE's array manager forwards it.
void Drv::go(int toPe) {
  Mover* e = mover[0].ckLocal();
  if (e == nullptr) CkAbort("region_migrate: Mover[0] is not on PE %d when the message is sent\n", CkMyPe());
  mover[0].urgent(new UrgentMsg);
  e->ckMigrate(toPe);
}

// origin_sync: the owner, on PE 0.
class Own : public CBase_Own {
  int n = 0, round = 0;
  std::vector<char> buf;
  CkRegion reg;
  CkCounter ctr;

 public:
  Own() {}
  void setup(int nOrig, CProxy_Org org) {
    n = nOrig;
    buf.assign(n * B, 0);
    reg = CkRegion(buf.data(), buf.size());
    for (int k = 0; k < n; k++) reg.addPiece(k * B, B);
    ctr = CkCounter(n, CkCallback(CkIndex_Own::action(NULL), thisProxy[CkMyPe()]));
    for (int k = 0; k < n; k++) org[k].take(reg.target(k, ctr, org[k]));
  }
  void action(CkDataMsg* m) {
    const int r = (int)CkGetRefNum(m);
    delete m;
    if (r != round + 1) CkAbort("region_migrate: origin_sync: the action of round %d after round %d\n", r, round);
    round = r;
    for (int k = 0; k < n; k++) check(buf.data() + k * B, B, k, r, "origin_sync");
    ctr.rearm(n);
    mainProxy.ownerDone(r);
  }
  void teardown() {
    CkCallback cb(CkIndex_Main::destroyed(), mainProxy);
    reg.destroy(cb);
    ctr.destroy(cb);
  }
};

// origin_sync: an origin, which migrates at every step.
class Org : public CBase_Org {
  int round = 0, fromPe = -1;
  CkTarget t;
  std::vector<char> src;

 public:
  Org() { usesAtSync = true; }
  Org(CkMigrateMessage* m) : CBase_Org(m) {}
  void pup(PUP::er& p) {
    p | round;
    p | fromPe;
    p | t;
    p | src;
  }
  void take(CkTarget tt) {
    t = tt;
    mainProxy.ready();
  }
  void go(int r) {
    round = r;
    src.resize(B);
    fill(src.data(), B, thisIndex, r);
    CkPut(t, src.data(), B, CkPutOpts().done(CkCallback(CkIndex_Org::putDone(), thisProxy[thisIndex])));
  }
  void putDone() { mainProxy.originDone(thisIndex, round); }
  void step() {
    fromPe = CkMyPe();
    AtSync();
  }
  void ResumeFromSync() {
    const int state = CkTargetStateForTest(t);
    if (CkNumPes() > 1 && state != CkTargetCache::Unattached)
      CkAbort("region_migrate: origin_sync: origin %d's entry is in state %d after its migration, not unattached\n",
              thisIndex, state);
    mainProxy.resumed(thisIndex, fromPe, CkMyPe(), 0, 0, 0);
  }
};

// owner_sync: a cell of the ring, an owner and an origin.
class Cell : public CBase_Cell {
  int n = 0, i = -1, round = 0, fromPe = -1, steps = 0, got = 0;
  int acted = 0, putOk = 0, getOk = 0;  // rounds whose action ran, put and get are done
  std::vector<char> buf, src, dst;
  CkRegion R, D;
  CkCounter C;
  CkTarget tput, tsig, tget;  // into the right cell's R; the left cell's C and D

  int left() const { return (i + n - 1) % n; }
  int right() const { return (i + 1) % n; }
  void maybeDone() {
    if (acted >= round && putOk == round && getOk == round) mainProxy.cellDone(i, round);
  }

 public:
  Cell(int nCells, CProxy_Reader reader) : n(nCells), i(thisIndex) {
    usesAtSync = true;
    if (anyLb) usesAutoMeasure = false;  // the load is UserSetLBLoad's
    if (i % 2 == 0) {
      buf.assign(B, 0);
      R = CkRegion(buf.data(), B);
    } else {
      R = CkRegion::alloc(B);
      memset(R.data(), 0, B);
    }
    R.addPiece(0, B);
    C = CkCounter(2, CkCallback(CkIndex_Cell::action(NULL), thisProxy[thisIndex]));
    D = CkRegion::alloc(B);
    fill((char*)D.data(), B, 1000 + i, 0);
    D.addPiece(0, B);
    thisProxy[left()].takePut(R.target(0, C, thisProxy[left()]));
    thisProxy[right()].takeLeft(C.target(thisProxy[right()]), D.target(0, thisProxy[right()]));
    reader[0].take(i, D.target(0, reader[0]));
  }
  Cell(CkMigrateMessage* m) : CBase_Cell(m) {
    if (anyLb) usesAutoMeasure = false;
  }
  // -anylb: the cells on PE 0 look heavier, so that a balancer has a reason to
  // migrate them; under MetaLB, the load of every 10th round is imbalanced (as
  // in meta_lb_test's period_selection), which makes MetaLB start a step
  void UserSetLBLoad() override {
    if (_lb_args.metaLbOn()) setObjTime(round % 10 == 0 ? CkMyPe() : 32.0);
    else setObjTime(CkMyPe() == 0 ? 40.0 : 10.0);
  }
  void pup(PUP::er& p) {
    p | n;
    p | i;
    p | round;
    p | fromPe;
    p | steps;
    p | got;
    p | acted;
    p | putOk;
    p | getOk;
    p | buf;
    p | src;
    p | dst;
    p | R;
    p | D;
    p | C;
    p | tput;
    p | tsig;
    p | tget;
    // a region of user memory is registered again at its new address
    if (p.isUnpacking() && !buf.empty()) R.reopen(buf.data());
  }
  void takePut(CkTarget t) {
    tput = t;
    if (++got == 2) mainProxy.ready();
  }
  void takeLeft(CkTarget s, CkTarget g) {
    tsig = s;
    tget = g;
    if (++got == 2) mainProxy.ready();
  }
  void go(int r) {
    round = r;
    src.resize(B);
    fill(src.data(), B, i, r);
    dst.assign(B, 0);
    CkPut(tput, src.data(), B, CkPutOpts().done(CkCallback(CkIndex_Cell::putDone(), thisProxy[thisIndex])));
    CkSignal(tsig);
    CkGet(dst.data(), B, tget, CkPutOpts().done(CkCallback(CkIndex_Cell::getDone(), thisProxy[thisIndex])));
  }
  void action(CkDataMsg* m) {
    const int r = (int)CkGetRefNum(m);
    delete m;
    // the neighbours' transfers of round r can come before this cell's go(r)
    if (r != acted + 1 || r < round || r > round + 1)
      CkAbort("region_migrate: owner_sync: cell %d's action of round %d in round %d\n", i, r, round);
    check((const char*)R.data(), B, left(), r, "owner_sync, a cell's region");
    C.rearm(2);
    acted = r;
    if (r == round) maybeDone();
  }
  void putDone() {
    putOk++;
    maybeDone();
  }
  void getDone() {
    check(dst.data(), B, 1000 + left(), 0, "owner_sync, a get from the left cell's alloc region");
    getOk++;
    maybeDone();
  }
  void step() {
    fromPe = CkMyPe();
    AtSync();
  }
  void ResumeFromSync() {
    steps++;
    mainProxy.resumed(i, fromPe, CkMyPe(), epochOf(tput, "owner_sync, a target into the right cell's region"),
                      epochOf(tsig, "owner_sync, a target of the left cell's counter"),
                      epochOf(tget, "owner_sync, a target of the left cell's alloc region"));
  }
  void teardown() {
    CkCallback cb(CkIndex_Main::destroyed(), mainProxy);
    R.destroy(cb);
    D.destroy(cb);
    C.destroy(cb);
  }
};

// owner_sync: the branch on PE 0 reads every cell's alloc region each round.
class Reader : public CBase_Reader {
  int n = 0, round = 0, left = 0;
  std::vector<CkTarget> ts;
  std::vector<std::vector<char>> dst;

 public:
  Reader(int nCells) : n(nCells), ts(nCells), dst(nCells) {}
  void take(int i, CkTarget t) {
    ts[i] = t;
    mainProxy.ready();
  }
  // migs: each cell's migrations so far
  void go(int r, const std::vector<int>& migs) {
    round = r;
    left = n;
    for (int i = 0; i < n; i++) {
      if (CkNumPes() > 1 && r > 1 && !CkPersistentMessageMode()) checkEpoch(ts[i], migs[i], "owner_sync, the reader's target of a cell's region");
      dst[i].assign(B, 0);
      CkGet(dst[i].data(), B, ts[i], CkPutOpts().done(CkCallback(CkIndex_Reader::getDone(), thisProxy[CkMyPe()])));
    }
  }
  void getDone() {
    if (--left > 0) return;
    for (int i = 0; i < n; i++) check(dst[i].data(), B, 1000 + i, 0, "owner_sync, the reader's get");
    mainProxy.readerDone(round);
  }
};

// measure: an origin, which does not join steps.
class Mor : public CBase_Mor {
  int k = -1, bytes = 0;
  CkTarget t;
  std::vector<char> src;

 public:
  // the balancer leaves it where it is, so that each origin is on its PE
  Mor(int k_, int b) : k(k_), bytes(b), src(b, (char)(k_ + 1)) { setMigratable(false); }
  Mor(CkMigrateMessage* m) : CBase_Mor(m) {}
  void take(CkTarget tt) {
    t = tt;
    mainProxy.ready();
  }
  void go(int r) {
    (void)r;
    CkPut(t, src.data(), bytes);
  }
};

// measure: the owner, which migrates at every M-th round's step.
class Meo : public CBase_Meo {
  int nOrig = 0, bytes = 0, every = 0, migs = 0, round = 0;
  CkRegion reg;
  CkCounter ctr;
  CProxy_Mor mor;
  std::vector<double> times;
  std::vector<int> migRounds;

 public:
  Meo(int n, int b, int e, int m, CProxy_Mor mo) : nOrig(n), bytes(b), every(e), migs(m), mor(mo) {
    usesAtSync = true;
    reg = CkRegion::alloc((size_t)n * b);
    for (int k = 0; k < n; k++) reg.addPiece((size_t)k * b, b);
    ctr = CkCounter(n, CkCallback(CkIndex_Meo::action(NULL), thisProxy[thisIndex]));
    for (int k = 0; k < n; k++) mor[k].take(reg.target(k, ctr, mor[k]));
  }
  Meo(CkMigrateMessage* m) : CBase_Meo(m) {}
  void pup(PUP::er& p) {
    p | nOrig;
    p | bytes;
    p | every;
    p | migs;
    p | round;
    p | reg;
    p | ctr;
    p | mor;
    p | times;
    p | migRounds;
  }
  void start() {
    times.push_back(CkWallTimer());
    mor.go(1);
  }
  void action(CkDataMsg* m) {
    round = (int)CkGetRefNum(m);
    delete m;
    times.push_back(CkWallTimer());
    ctr.rearm(nOrig);
    const int total = every * (migs + 1);
    if (round == total) {
      mainProxy.measureDone(times, migRounds);
      return;
    }
    if (round % every == 0 && (int)migRounds.size() < migs) {
      migRounds.push_back(round + 1);  // the round whose time includes the step
      AtSync();
      return;
    }
    mor.go(round + 1);
  }
  void ResumeFromSync() { mor.go(round + 1); }
  void teardown() {
    CkCallback cb(CkIndex_Main::destroyed(), mainProxy);
    reg.destroy(cb);
    ctr.destroy(cb);
  }
};

// flip: element i owns a counter whose counter-only target element i+1 holds
class Flip : public CBase_Flip {
  int n = 0, k = 0, step = 0;
  CkCounter ctr;
  CkTarget tgt;

 public:
  Flip(int nElts, int ownSteps) : n(nElts), k(ownSteps) { usesAtSync = true; }
  Flip(CkMigrateMessage* m) : CBase_Flip(m) {}
  void pup(PUP::er& p) {
    p | n;
    p | k;
    p | step;
    p | ctr;
    p | tgt;
  }
  void setup() {
    ctr = CkCounter(1);
    const int next = (thisIndex + 1) % n;
    thisProxy[next].take(ctr.target(thisProxy[next]));
  }
  void take(CkTarget t) {
    tgt = t;
    mainProxy.flipReady();
  }
  void go() { AtSync(); }
  void ResumeFromSync() {
    if (++step == k) ctr.destroy(CkCallback(CkIndex_Flip::destroyed(), thisProxy[thisIndex]));
    else mainProxy.flipStep(step);
  }
  void destroyed() { mainProxy.flipStep(step); }
};

// late_target: element 0 owns the region and counter; element 1 is the origin
// of the target made after both joined the step; element 2 joins last.
class Late : public CBase_Late {
  int fromPe = -1;
  bool resumed = false, have = false;
  CkRegion R;
  CkCounter C;
  CkTarget t;
  std::vector<char> src;

  void maybePut() {
    if (thisIndex != 1 || !have || !resumed) return;
    // the owner's arrival was held until this origin had its new access
    // (under +region_messages no access update is sent: the epoch stays)
    if (!CkPersistentMessageMode()) checkEpoch(t, 1, "late_target, element 1's target after the step");
    src.resize(B);
    fill(src.data(), B, 1, 0);
    CkPut(t, src.data(), B, CkPutOpts().done(CkCallback(CkIndex_Late::putDone(), thisProxy[thisIndex])));
  }

 public:
  Late() {
    usesAtSync = true;
    mainProxy.lateConstructed();
  }
  Late(CkMigrateMessage* m) : CBase_Late(m) {}
  // element 0's arrival waits for element 1's acknowledgement (CkPersistentPack);
  // under +region_messages it is not held
  void ckJustMigrated() override {
    CBase_Late::ckJustMigrated();
    if (thisIndex != 0) return;
    const uint64_t held = CkPersistentMigrationCountsHere().heldArrivals - drv.ckLocalBranch()->lateHeldBase;
    const uint64_t want = CkPersistentMessageMode() ? 0 : 1;
    if (held != want)
      CkAbort("region_migrate: late_target: PE %d counted %" PRIu64 " held arrivals for element 0, expected %" PRIu64
              "\n",
              CkMyPe(), held, want);
  }
  void pup(PUP::er& p) override {
    p | fromPe;
    p | resumed;
    p | have;
    p | R;
    p | C;
    p | t;
    p | src;
  }
  void start() {
    R = CkRegion::alloc(B);
    memset(R.data(), 0, B);
    R.addPiece(0, B);
    C = CkCounter(1, CkCallback(CkIndex_Late::action(NULL), thisProxy[thisIndex]));
    mainProxy.lateReady();
  }
  void go() {
    fromPe = CkMyPe();
    AtSync();
    if (thisIndex == 0) thisProxy[1].go();
    else if (thisIndex == 1) thisProxy[0].makeTarget();
  }
  // element 0, stopped in AtSync: the step waits for element 2
  void makeTarget() {
    thisProxy[1].take(R.target(0, C, thisProxy[1]));
    thisProxy[2].go();
  }
  void take(CkTarget tt) {
    t = tt;
    have = true;
    maybePut();
  }
  void ResumeFromSync() override {
    if (CkMyPe() == fromPe)
      CkAbort("region_migrate: late_target: element %d stayed on PE %d at the step\n", thisIndex, fromPe);
    resumed = true;
    maybePut();
  }
  void putDone() {}
  void action(CkDataMsg* m) {
    delete m;
    check((const char*)R.data(), B, 1, 0, "late_target, element 0's region on its new PE");
    mainProxy.lateChecked(fromPe, CkMyPe());
  }
  void teardown() {
    CkCallback cb(CkIndex_Main::lateDestroyed(), mainProxy);
    R.destroy(cb);
    C.destroy(cb);
  }
};

#include "region_migrate.def.h"
