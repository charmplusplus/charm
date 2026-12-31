/*
 * Rescale requests with a give-up time (CkRescaleRequest's giveUpAfter), and
 * the disk checkpoint that a program writes when one was not carried out in
 * time. Needs --enable-shrinkexpand, +rescalable and a CentralLB.
 *
 *   ./giveup <mode> [<checkpoint directory>] +pe N +rescalable +balancer GreedyRefineCentralLB
 *   ./giveup +restart <checkpoint directory> +pe M +rescalable +balancer ...
 *
 * Main runs iterations of a 1D array of Cells and checks their sum. Modes:
 *   nostep    no load balancing step runs, so the request to remove the last
 *             PE expires; Main then writes a checkpoint and exits.
 *   postponed as nostep, with a step at every second iteration at which Cell 0
 *             has a contribution open (start with +rescale_max_postponements 1:
 *             the request must not be refused).
 *   refused   as nostep, with a request that is refused at once.
 *   step      the step refuses the request: the program has a section of a group.
 *             The restarted run has none, and removes its last PE.
 *   join      as nostep. The restarted run adds a process that waits to join
 *             (run it with expand.sh).
 *   second    a request without a give-up time removes the last PE; then as nostep.
 *   middle    as second, but the PE removed is PE 1, so the PEs after it are
 *             renumbered (4 or more PEs).
 *   intime    the request can be carried out at every second iteration.
 *   replaced  a request that is refused and one that is pending, both with a
 *             give-up time, are followed by one without, which is carried out.
 *   other     while a request without a give-up time is pending, one with it is
 *             refused; the pending one stays announced and is carried out.
 *   held      a message to an element that does not exist postpones every
 *             request at the rescale point; requests with give-up times from
 *             1 to 40 ms, one after another, must all expire.
 *   inpoint   as held, with one request, whose give-up time passes while its
 *             rescale point is ordered and not yet handled on PE 0. If it had
 *             passed before the point, a new request doubles it.
 * In every mode a request's callback of CkRescaleOnExpired must come exactly
 * when it was neither carried out nor replaced. A restarted run checks the
 * Cells and goes on for a few iterations, with a step.
 */
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include "ckmulticast.h"
#include "ckrescale.h"
#include "giveup.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Cell cells;
/*readonly*/ bool withhold;

const int CELLS = 12;
const int HELD_REQUESTS = 40;

class Main : public CBase_Main {
  std::string mode, dir;
  int it = 0, last = 0;  // last: the iteration that ends a restarted run
  int seq = 0, outcome = 0, expiredSeq = 0, requests = 0, startPes = 0;
  int stepEvery = 2;  // a load balancing step at every such iteration; 0: none
  CProxySection_Member section;  // mode step
  bool inPoint = false;  // mode inpoint: the time passed in the rescale point
  double giveUpAt = 0;
  bool restarted = false, waitOver = false, lastLeft = false, otherDone = false;

  void request(int target, const std::vector<char> &keep, double giveUp) {
    outcome = 0;
    giveUpAt = CkWallTimer() + giveUp;
    seq = CkRescaleRequest(target, keep.data(),
                           CkCallback(CkIndex_Main::replied(nullptr), thisProxy), giveUp);
    requests++;
  }
  std::vector<char> withoutLast() const {
    std::vector<char> keep(CkNumPes(), 1);
    keep.back() = 0;
    return keep;
  }
  bool holds() const { return mode == "held" || mode == "inpoint"; }
  // Raised before PE 0's scheduler takes each message.
  static void passTime(void *main) {
    Main *m = (Main *)main;
    if (m->inPoint || !_ckRescalePointOrdered() || CkWallTimer() >= m->giveUpAt) return;
    m->inPoint = true;
    while (CkWallTimer() < m->giveUpAt + 0.01) {}
    CcdCallBacks();  // the request's timer
    CkPrintf("giveup: the give-up time passed in the rescale point\n");
  }
  void requestLast(double giveUp) { request(CkNumPes() - 1, withoutLast(), giveUp); }
  void listen() {
    CkRescaleOnExpired(CkCallback(CkIndex_Main::expired(nullptr), thisProxy));
  }
  // A timer set after a request's, for at least as long, fires after it.
  void waitAfter(double s) { CcdCallFnAfter([](void *, double) { mainProxy.waited(); }, nullptr, s * 1000); }
  bool saves() const { return mode != "intime" && mode != "replaced" && mode != "other" && !holds(); }

 public:
  Main(CkArgMsg *m) {
    if (m->argc < 2) CkAbort("giveup: no mode\n");
    mode = m->argv[1];
    if (m->argc > 2) dir = m->argv[2];
    delete m;
    if (saves() && dir.empty()) CkAbort("giveup: %s needs a checkpoint directory\n", mode.c_str());
    mainProxy = thisProxy;
    startPes = CkNumPes();
    withhold = mode == "postponed";
    if (mode == "nostep" || mode == "join" || mode == "refused" || mode == "other") stepEvery = 0;
    if (holds()) stepEvery = 1;
    if (mode == "inpoint") CcdCallOnConditionKeep(CcdSCHEDLOOP, passTime, this);
    cells = CProxy_Cell::ckNew(CELLS);
    if (mode == "step") {
      std::vector<int> pes(CkNumPes());
      for (int pe = 0; pe < CkNumPes(); pe++) pes[pe] = pe;
      const CkGroupID members = CProxy_Member::ckNew();
      section = CProxySection_Member(members, pes.data(), CkNumPes());
      section.ckSectionDelegate(CProxy_CkMulticastMgr(CProxy_CkMulticastMgr::ckNew()).ckLocalBranch());
    }
    if (holds()) {
      CProxy_Hole holes = CProxy_Hole::ckNew();
      holes.doneInserting();
      holes[0].poke();
    }
    thisProxy.start();
  }
  Main(CkMigrateMessage *m) : CBase_Main(m) {}

  void pup(PUP::er &p) {
    p | mode; p | dir; p | it; p | startPes;
    if (p.isUnpacking()) {
      restarted = true;
      last = it + 4;
    }
  }

  void start() {
    listen();
    if (mode == "refused") {
      std::vector<char> keep(CkNumPes(), 1);
      keep[0] = 0;
      request(CkNumPes() - 1, keep, 0.3);
    } else if (mode == "second") {
      requestLast(0);
    } else if (mode == "middle") {
      std::vector<char> keep(CkNumPes(), 1);
      keep[1] = 0;
      request(CkNumPes() - 1, keep, 0);
    } else if (mode == "other") {
      requestLast(0);
      std::vector<char> keep(CkNumPes(), 1);
      keep[0] = 0;
      request(CkNumPes() - 1, keep, 0.3);
    } else if (mode == "intime") {
      requestLast(2);
      waitAfter(2);
    } else if (mode == "replaced") {
      std::vector<char> keep(CkNumPes(), 1);
      keep[0] = 0;
      request(CkNumPes() - 1, keep, 0.3);
      requestLast(0.3);
      requestLast(0);
      waitAfter(0.3);
    } else {
      requestLast(mode == "held" ? 0.001 : mode == "inpoint" ? 0.5 : 0.3);
    }
    next();
  }

  void replied(CkDataMsg *m) {
    const CkRescaleReply r = *(CkRescaleReply *)m->getData();
    delete m;
    if (mode != "held") CkPrintf("giveup: request %d: outcome %d, %s\n", r.seq, r.outcome, r.text);
    if (mode == "replaced" && r.seq < seq) {
      if (r.outcome != (r.seq == 1 ? CK_RESCALE_REFUSED : CK_RESCALE_SUPERSEDED))
        CkAbort("giveup: request %d: outcome %d\n", r.seq, r.outcome);
      return;
    }
    if (mode == "other" && r.seq == 1) {
      if (r.outcome != CK_RESCALE_CARRIED_OUT || expiredSeq != 2)
        CkAbort("giveup: request 1: outcome %d\n", r.outcome);
      otherDone = true;
      return;
    }
    outcome = r.outcome;
    if (mode == "step" && !restarted &&
        (outcome != CK_RESCALE_REFUSED || !strstr(r.text, "[combo P49]")))
      CkAbort("giveup: the request was not refused for the section\n");
    const bool first = (mode == "second" || mode == "middle") && r.seq == 1;
    const int expected = restarted ? CK_RESCALE_CARRIED_OUT
                         : mode == "refused" || mode == "other" || mode == "step" ? CK_RESCALE_REFUSED
                         : first || mode == "replaced" ? CK_RESCALE_CARRIED_OUT
                         : mode == "intime" && outcome == CK_RESCALE_CARRIED_OUT
                             ? CK_RESCALE_CARRIED_OUT  // or expired, on a slow machine
                             : CK_RESCALE_EXPIRED;
    if (outcome != expected)
      CkAbort("giveup: request %d: outcome %d, expected %d\n", r.seq, outcome, expected);
    if (first) {
      if (CkNumPes() != startPes - 1) CkAbort("giveup: %d PEs\n", CkNumPes());
      lastLeft = true;
    }
  }

  void expired(CkDataMsg *m) {
    const int s = *(int *)m->getData();
    delete m;
    if (s != seq || expiredSeq == s)
      CkAbort("giveup: request %d expired after request %d, the newest is %d\n", s, expiredSeq, seq);
    expiredSeq = s;
    const int armed = mode == "other" ? 1 : 0;
    if (CkRescaleArmed() != armed)
      CkAbort("giveup: request %d is announced, expected %d\n", CkRescaleArmed(), armed);
  }

  void waited() { waitOver = true; }

  void sum(CmiInt8 s) {
    const CmiInt8 want = (CmiInt8)it * CELLS + CELLS * (CELLS - 1) / 2;
    if (s != want)
      CkAbort("giveup: iteration %d: sum %lld, expected %lld\n", it, (long long)s, (long long)want);
    if (restarted && mode == "join" && requests == 0) {
      last = it + 4;
      if (CkRescaleWaiting() > 0) request(CkNumPes() + 1, {}, 0);
    }
    const int change = mode == "step" ? -1 : mode == "join" ? 1 : 0;
    if (restarted && it >= last && (change == 0 || outcome != 0)) {
      if (change != 0 && CkNumPes() != startPes + change) CkAbort("giveup: %d PEs\n", CkNumPes());
      CkPrintf("giveup: PASSED after the restart, %d PEs\n", CkNumPes());
      CkExit();
      return;
    }
    if (restarted) {
      if (it > last + 60) CkAbort("giveup: no reply after the restart\n");
      next();
      return;
    }
    if (lastLeft) {
      lastLeft = false;
      stepEvery = 0;
      requestLast(0.3);
    } else if (outcome == CK_RESCALE_CARRIED_OUT && waitOver) {
      CkStartQD(CkCallback(CkIndex_Main::finish(), thisProxy));
      return;
    } else if (mode == "other") {
      if (otherDone) {
        CkPrintf("giveup: PASSED, %d requests, %d PEs\n", requests, CkNumPes());
        CkExit();
        return;
      }
      if (expiredSeq == seq) stepEvery = 2;
    } else if (outcome != 0 && expiredSeq == seq) {
      if (saves()) {
        CkStartCheckpoint(dir.c_str(), CkCallback(CkIndex_Main::written(nullptr), thisProxy), true);
        return;
      }
      if (mode == "inpoint" ? inPoint : mode != "held" || requests == HELD_REQUESTS) {
        finish();
        return;
      }
      if (requests == HELD_REQUESTS) CkAbort("giveup: no give-up time passed in a rescale point\n");
      requestLast(mode == "inpoint" ? 0.5 * (1 << std::min(requests, 5)) : 0.001 * (requests + 1));
    }
    next();
  }

  void next() {
    ++it;
    cells.step(it, stepEvery != 0 && it % stepEvery == 0);
  }

  void finish() {
    if ((expiredSeq == seq) != (outcome == CK_RESCALE_EXPIRED))
      CkAbort("giveup: outcome %d, but the last expired request is %d of %d\n", outcome, expiredSeq, seq);
    CkPrintf("giveup: PASSED, %d requests, %d PEs\n", requests, CkNumPes());
    CkExit();
  }

  // Also called at the restart, with no status.
  void written(CkCheckpointStatusMsg *m) {
    if (restarted) {
      if (mode == "step") requestLast(0);
      next();
      return;
    }
    if (m->status != CK_CHECKPOINT_SUCCESS) CkAbort("giveup: the checkpoint failed\n");
    delete m;
    CkPrintf("giveup: checkpoint written, %d PEs\n", CkNumPes());
    CkExit();
  }
};

class Cell : public CBase_Cell {
  int value;
  void give() {
    const CmiInt8 v = value;
    contribute(sizeof(v), &v, CkReduction::sum_long_long, CkCallback(CkReductionTarget(Main, sum), mainProxy));
  }

 public:
  Cell() : value(thisIndex) { usesAtSync = true; }
  Cell(CkMigrateMessage *m) {}
  void pup(PUP::er &p) { p | value; }
  void step(int it, bool balance) {
    value++;
    if (value != thisIndex + it) CkAbort("giveup: Cell %d: %d at iteration %d\n", thisIndex, value, it);
    if (!balance) {
      give();
      return;
    }
    if (withhold && thisIndex != 0) give();
    AtSync();
  }
  void ResumeFromSync() {
    if (!withhold || thisIndex == 0) give();
  }
};

class Member : public CBase_Member {
 public:
  Member() {}
  Member(CkMigrateMessage *m) : CBase_Member(m) {}
};

class Hole : public CBase_Hole {
 public:
  Hole() {}
  Hole(CkMigrateMessage *m) {}
  void poke() {}
};

#include "giveup.def.h"
