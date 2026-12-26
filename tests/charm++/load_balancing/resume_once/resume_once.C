// An element is resumed once per load balancing step it joins, in cases where
// a PE's resume meets an element that is not in the step it resumes.
//
//   ./resume_once twice|twicesolo|twiceasync|insert +pN +balancer <balancer>
//
// The balancers ResumeOnceLB (CentralLB) and ResumeOnceDistLB (DistBaseLB)
// follow one plan in the twice scenarios: at the first step every object on
// PE 0 moves to the last PE D, at the second every object on D moves to PE 0,
// and nothing moves otherwise. They move nothing in insert. For twicesolo on
// 2 PEs, RotateLB (TreeLB) makes the same moves.
//
// twice (N >= 2; PEs resume each on their own, so no +LBSyncResume): elements
//   X (0) and Z (1) start on PE 0, W (2) on D, and one element on each PE
//   between. X and Z call AtSync() then ReadyMigrate(false), so their moves
//   stay buffered: PE 0, with no arrival to wait for, resumes the step and
//   hands both back on PE 0, while D waits for their two arrivals. Main then
//   releases X; it lands on D, and Main has it call AtSync() there, joining
//   the second step while D is still in the first. Main then releases Z, whose
//   arrival completes D's step. D's resume of the first step must skip X,
//   which was handed that step on PE 0. The second step moves X, Z and W back
//   to PE 0, which has resumed only the first step when X arrives: X must stay
//   joined there and be resumed once, by PE 0's resume of the second step.
// twicesolo: as twice, but D starts with no element and there is no W; Z is
//   an element of a second array (Holder) that does not use AtSync, so its
//   arrival holds D's first step open and it never joins a step. X, joined
//   early, is D's only AtSync element when D resumes the first step, and the
//   second step must still start on D and resume X once.
// twiceasync: as twice, but X joins both steps the way a TCharm thread's
//   async_migrate does, with ReadyMigrate(false) then AtSync(0): its arrivals
//   are asynchronous ones, which no PE waits for. Needs a balancer that
//   accepts them (not TreeLB).
// insert (N >= 1): one element per PE. In the first step's ResumeFromSync each
//   inserts a new element on its own PE; the insert is inline, so the new
//   element joins the PE's barrier during the resume. The new element aborts
//   if it receives ResumeFromSync before it has called AtSync(). Main calls
//   doneInserting() and waits for quiescence before the second step, which
//   every element joins, and in which each is resumed once.
//
// Every ordering is causal: each step of a scenario starts from Main, after
// reports of the events it depends on. X checks that it joined the second
// step on a PE that had not resumed the first, and aborts if it is handed
// ResumeFromSync at a resume epoch not above the one it was last resumed at.
// Every element aborts if it is resumed more times than it joined.

#include <algorithm>
#include <cstring>
#include <vector>

#include "CentralLB.h"
#include "DistBaseLB.h"
#include "resume_once.decl.h"
#include "cklocrec.h"
#include "LBManager.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int scenario;
/*readonly*/ int destPe;
/*readonly*/ int numOriginal;

enum { kTwice = 0, kTwiceSolo = 1, kTwiceAsync = 2, kInsert = 3 };
enum { kX = 0, kZ = 1, kW = 2 };

// The element whose ResumeFromSync is inserting on this PE, or -1.
static thread_local int g_inserting = -1;

// The balancers' plan for step `step` (0 or 1) of a twice scenario.
static int planFrom(int step) { return step == 0 ? 0 : destPe; }
static int planTo(int step) { return step == 0 ? destPe : 0; }
static int planCount(int step) { return step == 0 || scenario == kTwiceSolo ? 2 : 3; }
static bool planMoves(int step) { return scenario != kInsert && step <= 1; }

class ResumeOnceLB : public CBase_ResumeOnceLB {
  int steps = 0;

 public:
  ResumeOnceLB(const CkLBOptions& opt) : CBase_ResumeOnceLB(opt) { lbname = "ResumeOnceLB"; }
  ResumeOnceLB(CkMigrateMessage* m) : CBase_ResumeOnceLB(m) {}
  void work(LDStats* stats) override {
    const int step = steps++;
    if (!planMoves(step)) return;
    int moved = 0;
    for (int i = 0; i < (int)stats->objData.size(); i++)
      if (stats->from_proc[i] == planFrom(step)) {
        stats->assign(i, planTo(step));
        moved++;
      }
    if (moved != planCount(step))
      CkAbort("resume_once: %d objects on PE %d at step %d, expected %d", moved,
              planFrom(step), step, planCount(step));
  }
};

class ResumeOnceDistLB : public CBase_ResumeOnceDistLB {
  int steps = 0;
  int step = -1;
  std::vector<LDObjHandle> mine;  // the objects this PE moves at this step

 public:
  ResumeOnceDistLB(const CkLBOptions& opt) : CBase_ResumeOnceDistLB(opt) {
    lbname = "ResumeOnceDistLB";
  }
  ResumeOnceDistLB(CkMigrateMessage* m) : CBase_ResumeOnceDistLB(m) {}

  // Every PE sets the arrivals it expects before any PE issues a move (issue).
  void Strategy(const DistBaseLB::LDStats* const stats) override {
    step = steps++;
    mine.clear();
    if (planMoves(step) && CkMyPe() == planFrom(step)) {
      for (const LDObjData& o : stats->objData)
        if (o.migratable) mine.push_back(o.handle);
      if ((int)mine.size() != planCount(step))
        CkAbort("resume_once: %d objects on PE %d at step %d, expected %d", (int)mine.size(),
                CkMyPe(), step, planCount(step));
    }
    if (planMoves(step) && CkMyPe() == planTo(step)) migrates_expected = planCount(step);
    contribute(CkCallback(CkReductionTarget(ResumeOnceDistLB, issue), thisProxy));
  }

  void issue() {
    LBMigrateMsg* msg = new ((int)mine.size(), CkNumPes(), CkNumPes(), 0) LBMigrateMsg;
    msg->n_moves = (int)mine.size();
    for (int i = 0; i < (int)mine.size(); i++) {
      msg->moves[i] = MigrateInfo();
      msg->moves[i].obj = mine[i];
      msg->moves[i].from_pe = CkMyPe();
      msg->moves[i].to_pe = planTo(step);
    }
    ProcessMigrationDecision(msg);
  }
};

static void registerResumeOnceLBs() {
  LBRegisterBalancer<ResumeOnceLB>("ResumeOnceLB",
                                   "test balancer of resume_once (CentralLB)");
  LBRegisterBalancer<ResumeOnceDistLB>("ResumeOnceDistLB",
                                       "test balancer of resume_once (DistBaseLB)");
}

// twice, twiceasync: X and Z on PE 0, W on D, element 3 + k on PE 1 + k.
// twicesolo: X on PE 0, element i on PE i. insert: element i (and the one it
// inserts, numOriginal + i) on PE i.
class PlaceMap : public CkArrayMap {
 public:
  PlaceMap() {}
  PlaceMap(CkMigrateMessage* m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex& idx) override {
    const int i = idx.data()[0];
    if (scenario == kInsert) return i % CkNumPes();
    if (scenario == kTwiceSolo) return i;
    if (i == kX || i == kZ) return 0;
    if (i == kW) return destPe;
    return i - 2;
  }
};

class Pe0Map : public CkArrayMap {
 public:
  Pe0Map() {}
  Pe0Map(CkMigrateMessage* m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex&) override { return 0; }
};

class Main : public CBase_Main {
  CProxy_Elem arr;
  CProxy_Holder holder;
  int phase = 1;
  int reports = 0;    // resumed() calls in this phase
  int created_ = 0;   // insert: elements inserted inline from a ResumeFromSync
  bool xJoined = false, zArrived = false, wResumed = false;
  std::vector<int> resumedIn;  // per element, resumes reported in this phase

 public:
  Main(CkArgMsg* m) {
    const char* names[] = {"twice", "twicesolo", "twiceasync", "insert"};
    scenario = -1;
    for (int s = 0; m->argc >= 2 && s < 4; s++)
      if (!strcmp(m->argv[1], names[s])) scenario = s;
    if (scenario < 0)
      CkAbort("usage: resume_once twice|twicesolo|twiceasync|insert +pN +balancer <balancer>");
    delete m;
    if (LBManager::Object()->getNLoadBalancers() == 0)
      CkAbort("resume_once: needs +balancer ResumeOnceLB, ResumeOnceDistLB or RotateLB");
    if (scenario != kInsert && CkNumPes() < 2)
      CkAbort("resume_once: %s needs 2 or more PEs", names[scenario]);
    if (scenario != kInsert && _lb_args.syncResume())
      CkAbort("resume_once: %s needs PEs that resume each on their own (+LBNoSyncResume, "
              "without +LBSyncResume or +LBAsync)",
              names[scenario]);
    mainProxy = thisProxy;
    destPe = CkNumPes() - 1;
    numOriginal = scenario == kInsert ? CkNumPes()
                  : scenario == kTwiceSolo ? CkNumPes() - 1
                                           : CkNumPes() + 1;
    resumedIn.assign(scenario == kInsert ? 2 * numOriginal : numOriginal, 0);
    // insert: bounds that cover the inserted indices numOriginal + i, which an
    // error-checking build checks at every lookup.
    CkArrayOptions opts(numOriginal);
    opts.setBounds(scenario == kInsert ? 2 * numOriginal : numOriginal);
    opts.setMap(CProxy_PlaceMap::ckNew());
    arr = CProxy_Elem::ckNew(opts);
    if (scenario == kTwiceSolo) {
      CkArrayOptions hopts(1);
      hopts.setMap(CProxy_Pe0Map::ckNew());
      holder = CProxy_Holder::ckNew(hopts);
    }
    CkPrintf("[TEST] resume_once %s: %d elements on %d PEs\n", names[scenario], numOriginal,
             CkNumPes());
    arr.step1();
  }

  void resumed(int idx, int pe, int resumes, int orderedTo) {
    resumedIn[idx]++;
    reports++;
    if (resumedIn[idx] > 1)
      CkAbort("resume_once: element %d resumed twice in phase %d", idx, phase);
    if (scenario == kInsert) insertResumed(idx, resumes);
    else twiceResumed(idx, pe, resumes, orderedTo);
  }

  void twiceResumed(int idx, int pe, int resumes, int orderedTo) {
    const bool solo = scenario == kTwiceSolo;
    if (phase == 1) {
      // Every element but W, which waits on D for the arrivals of X and Z.
      if (!solo && idx == kW)
        CkAbort("resume_once: PE %d resumed the first step before X and Z arrived", pe);
      if ((idx == kX || (!solo && idx == kZ)) && (pe != 0 || orderedTo != destPe))
        CkAbort("resume_once: element %d resumed on PE %d with its move to PE %d buffered, "
                "expected PE 0 and a move to PE %d",
                idx, pe, orderedTo, destPe);
      if (reports == numOriginal - (solo ? 0 : 1)) {
        phase = 2;
        arr[kX].release();
      }
    } else if (phase == 2) {
      // D's resume of the first step: W only.
      if (solo || idx != kW)
        CkAbort("resume_once: element %d resumed before the second step", idx);
      if (!xJoined)
        CkAbort("resume_once: PE %d resumed the first step before element 0 joined the "
                "second there; the scenario did not happen",
                pe);
      wResumed = true;
      if (zArrived) startStep2();
    } else {
      if (resumes != 2)
        CkAbort("resume_once: element %d resumed %d times after two steps", idx, resumes);
      const bool moved = idx == kX || (!solo && (idx == kZ || idx == kW));
      if (moved && pe != 0)
        CkAbort("resume_once: element %d resumed on PE %d after the second step, expected "
                "PE 0",
                idx, pe);
      if (reports == numOriginal) {
        CkPrintf("[TEST] resume_once: element 0 joined the second step on PE %d before that "
                 "PE resumed the first, and was resumed once for it, on PE 0\n",
                 destPe);
        CkPrintf("[TEST] PASS\n");
        CkExit();
      }
    }
  }

  // The second step, for every element but X, which has joined it.
  void startStep2() {
    phase = 3;
    reports = 0;
    std::fill(resumedIn.begin(), resumedIn.end(), 0);
    for (int i = 0; i < numOriginal; i++)
      if (i != kX) arr[i].step2();
  }

  void insertResumed(int idx, int resumes) {
    if (phase == 1) {
      if (idx >= numOriginal)
        CkAbort("resume_once: element %d resumed in the first step", idx);
      insertProgress();
      return;
    }
    const int want = idx < numOriginal ? 2 : 1;
    if (resumes != want)
      CkAbort("resume_once: element %d resumed %d times, expected %d", idx, resumes, want);
    if (reports == 2 * numOriginal) {
      CkPrintf("[TEST] resume_once insert: %d elements inserted during their PE's resume, "
               "each resumed once, after its first AtSync\n",
               numOriginal);
      CkPrintf("[TEST] PASS\n");
      CkExit();
    }
  }

  void created(int idx, int pe, int inserter) {
    if (inserter != idx - numOriginal)
      CkAbort("resume_once: element %d was created on PE %d outside element %d's "
              "ResumeFromSync: the insert was not inline",
              idx, pe, idx - numOriginal);
    created_++;
    insertProgress();
  }

  // insert: once every original element has been resumed and every new
  // element created, doneInserting(); the second step starts at quiescence,
  // when doneInserting has reached every PE.
  void insertProgress() {
    if (phase != 1 || reports < numOriginal || created_ < numOriginal) return;
    phase = 2;
    arr.doneInserting();
    CkStartQD(CkCallback(CkIndex_Main::insertStep2(), thisProxy));
  }

  void insertStep2() {
    reports = 0;
    std::fill(resumedIn.begin(), resumedIn.end(), 0);
    for (int i = 0; i < 2 * numOriginal; i++) arr[i].step2();
  }

  void arrived(int idx, int pe) {
    const int want = phase == 3 ? 0 : destPe;
    if (pe != want)
      CkAbort("resume_once: element %d arrived on PE %d in phase %d, expected PE %d", idx, pe,
              phase, want);
    if (phase == 3) return;
    if (idx == kX) arr[kX].join2();
    if (idx == kZ) zArrivedOnD();
  }

  void holderArrived(int pe) {
    const int want = phase == 3 ? 0 : destPe;
    if (pe != want)
      CkAbort("resume_once: the Holder element arrived on PE %d in phase %d, expected PE %d",
              pe, phase, want);
    if (phase != 3) zArrivedOnD();
  }

  // twice: D resumes the first step after this arrival; the second step
  // starts once W reports that resume. twicesolo: there is no W, and the
  // second step starts now; D starts it after its resume of the first.
  void zArrivedOnD() {
    zArrived = true;
    if (scenario == kTwiceSolo || wResumed) startStep2();
  }

  // X has joined the second step on D: release Z, whose arrival lets D resume.
  void joined(int idx, int pe) {
    xJoined = true;
    if (scenario == kTwiceSolo) holder[0].release();
    else arr[kZ].release();
  }
};

class Elem : public CBase_Elem {
  int joins = 0, resumes = 0;
  int epochAtResume = 0;  // its PE's resume epoch at its last ResumeFromSync
  int inserter = -1;  // insert: the element whose ResumeFromSync inserted this one

  int resumeEpoch() { return getCkLocRec()->getLBMgr()->resumeEpoch(); }

 public:
  Elem() {
    usesAtSync = true;
    inserter = g_inserting;
    if (scenario == kInsert && thisIndex >= numOriginal)
      mainProxy.created(thisIndex, CkMyPe(), inserter);
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}

  void step1() {
    joins++;
    if (scenario == kTwiceAsync && thisIndex == kX) {
      // TCharm's async_migrate: the window closed, then an asynchronous join.
      ReadyMigrate(false);
      AtSync(0);
      return;
    }
    AtSync();
    // AtSync opened the migration window at the join; the move stays buffered.
    const bool held = thisIndex == kX || (thisIndex == kZ && scenario != kTwiceSolo);
    if (scenario != kInsert && held) ReadyMigrate(false);
  }

  // The buffered move leaves when this entry method returns.
  void release() { ReadyMigrate(true); }

  void join2() {
    if (resumeEpoch() >= epochAtResume)
      CkAbort("resume_once: PE %d had resumed the first step before element %d joined the "
              "second there; the scenario did not happen",
              CkMyPe(), thisIndex);
    joins++;
    AtSync(scenario == kTwiceAsync ? 0 : 1);
    mainProxy.joined(thisIndex, CkMyPe());
  }

  void step2() {
    joins++;
    AtSync();
  }

  void ckJustMigrated() override {
    CBase_Elem::ckJustMigrated();
    mainProxy.arrived(thisIndex, CkMyPe());
  }

  void ResumeFromSync() override {
    const int epoch = resumeEpoch();
    if (scenario != kInsert && thisIndex == kX && joins == 2 && epoch <= epochAtResume)
      CkAbort("resume_once: element %d was handed ResumeFromSync on PE %d at resume epoch %d, "
              "having been resumed at epoch %d on PE 0: the step it joined on PE %d has not "
              "been resumed",
              thisIndex, CkMyPe(), epoch, epochAtResume, destPe);
    if (resumes >= joins) {
      if (inserter >= 0 && joins == 0)
        CkAbort("resume_once: element %d, inserted on PE %d from element %d's ResumeFromSync, "
                "received ResumeFromSync before it called AtSync",
                thisIndex, CkMyPe(), inserter);
      CkAbort("resume_once: element %d resumed on PE %d after %d joins and %d resumes",
              thisIndex, CkMyPe(), joins, resumes);
    }
    resumes++;
    epochAtResume = epoch;
    if (scenario == kInsert && thisIndex < numOriginal && resumes == 1) {
      g_inserting = thisIndex;
      thisProxy[numOriginal + thisIndex].insert(CkMyPe());
      g_inserting = -1;
    }
    mainProxy.resumed(thisIndex, CkMyPe(), resumes, getCkLocRec()->lbOrderedTo);
  }

  void pup(PUP::er& p) override {
    CBase_Elem::pup(p);
    p | joins;
    p | resumes;
    p | epochAtResume;
    p | inserter;
  }
};

// twicesolo's Z: migratable, never joins a step. Its move stays buffered until
// Main releases it.
class Holder : public CBase_Holder {
 public:
  Holder() { ReadyMigrate(false); }
  Holder(CkMigrateMessage* m) : CBase_Holder(m) {}
  void release() { ReadyMigrate(true); }
  void ckJustMigrated() override {
    CBase_Holder::ckJustMigrated();
    mainProxy.holderArrived(CkMyPe());
  }
};

#include "resume_once.def.h"
