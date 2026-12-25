// An element is resumed once per load balancing step it joins, in two cases
// where a PE's resume meets an element that is not in the step it resumes.
//
//   ./resume_once twice|insert +pN +balancer ResumeOnceLB
//
// twice (N >= 2; PEs resume each on their own, so no +LBSyncResume): elements
//   X (0) and Z (1) start on PE 0, W (2) on the last PE D, and one element on
//   each PE between. ResumeOnceLB moves X and Z to D at the first step, and
//   nothing else. X and Z call AtSync() then ReadyMigrate(false), so their
//   moves stay buffered: PE 0, with no arrival to wait for, resumes the step
//   and hands both back on PE 0, while D waits for their two arrivals. Main
//   then releases X; it lands on D, and Main has it call AtSync() there,
//   joining the next step while D is still in the first. Main then releases
//   Z, whose arrival completes D's step. D's resume of the first step must
//   skip X, which was handed that step on PE 0 and has joined the next one:
//   X aborts if it is resumed before Main has heard of D's resume (W's
//   ResumeFromSync) and of Z's arrival, and has checked X. The second step,
//   which every element joins, must then resume X once.
// insert (N >= 1): one element per PE. In the first step's ResumeFromSync each
//   inserts a new element on its own PE; the insert is inline, so the new
//   element joins the PE's barrier during the resume. The new element aborts
//   if it receives ResumeFromSync before it has called AtSync(). In the second
//   step, which every element joins, each is resumed once.
//
// Every ordering is causal: each step of the scenario starts from Main, after
// reports of the events it depends on. Every element aborts if it is resumed
// more times than it joined.

#include <algorithm>
#include <cstring>
#include <vector>

#include "CentralLB.h"
#include "resume_once.decl.h"
#include "cklocrec.h"
#include "LBManager.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int scenario;
/*readonly*/ int destPe;
/*readonly*/ int numOriginal;

enum { kTwice = 0, kInsert = 1 };
enum { kX = 0, kZ = 1, kW = 2 };

// The element whose ResumeFromSync is inserting on this PE, or -1.
static thread_local int g_inserting = -1;

class ResumeOnceLB : public CBase_ResumeOnceLB {
  int steps = 0;

 public:
  ResumeOnceLB(const CkLBOptions& opt) : CBase_ResumeOnceLB(opt) { lbname = "ResumeOnceLB"; }
  ResumeOnceLB(CkMigrateMessage* m) : CBase_ResumeOnceLB(m) {}
  void work(LDStats* stats) override {
    if (scenario != kTwice || steps++ > 0) return;
    int moved = 0;
    for (int i = 0; i < (int)stats->objData.size(); i++)
      if (stats->from_proc[i] == 0) {
        stats->assign(i, destPe);
        moved++;
      }
    if (moved != 2) CkAbort("resume_once: %d objects on PE 0 at the first step, expected 2", moved);
  }
};

static void registerResumeOnceLB() {
  LBRegisterBalancer<ResumeOnceLB>("ResumeOnceLB",
                                   "test balancer of resume_once: moves PE 0's objects once");
}

// twice: X and Z on PE 0, W on the last PE, element 3 + k on PE 1 + k.
// insert: element i (and the one it inserts, numOriginal + i) on PE i.
class PlaceMap : public CkArrayMap {
 public:
  PlaceMap() {}
  PlaceMap(CkMigrateMessage* m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex& idx) override {
    const int i = idx.data()[0];
    if (scenario == kInsert) return i % CkNumPes();
    if (i == kX || i == kZ) return 0;
    if (i == kW) return destPe;
    return i - 2;
  }
};

class Main : public CBase_Main {
  CProxy_Elem arr;
  int phase = 1;
  int reports = 0;    // resumed() calls in this phase
  int created_ = 0;   // insert: elements inserted inline from a ResumeFromSync
  bool zArrived = false, wResumed = false;
  std::vector<int> resumedIn;  // per element, resumes reported in this phase

 public:
  Main(CkArgMsg* m) {
    if (m->argc < 2 || (strcmp(m->argv[1], "twice") && strcmp(m->argv[1], "insert")))
      CkAbort("usage: resume_once twice|insert +pN +balancer ResumeOnceLB");
    scenario = strcmp(m->argv[1], "twice") ? kInsert : kTwice;
    delete m;
    if (LBManager::Object()->getNLoadBalancers() == 0)
      CkAbort("resume_once: needs +balancer ResumeOnceLB");
    if (scenario == kTwice && CkNumPes() < 2) CkAbort("resume_once: twice needs 2 or more PEs");
    if (scenario == kTwice && _lb_args.syncResume())
      CkAbort("resume_once: twice needs PEs that resume each on their own (no +LBSyncResume "
              "or +LBAsync)");
    mainProxy = thisProxy;
    destPe = CkNumPes() - 1;
    numOriginal = scenario == kTwice ? CkNumPes() + 1 : CkNumPes();
    resumedIn.assign(scenario == kTwice ? numOriginal : 2 * numOriginal, 0);
    CkArrayOptions opts(numOriginal);
    opts.setMap(CProxy_PlaceMap::ckNew());
    arr = CProxy_Elem::ckNew(opts);
    CkPrintf("[TEST] resume_once %s: %d elements on %d PEs\n",
             scenario == kTwice ? "twice" : "insert", numOriginal, CkNumPes());
    arr.step1();
  }

  void resumed(int idx, int pe, int resumes, int orderedTo) {
    resumedIn[idx]++;
    reports++;
    if (resumedIn[idx] > 1)
      CkAbort("resume_once: element %d resumed twice in phase %d", idx, phase);
    if (scenario == kTwice) twiceResumed(idx, pe, resumes, orderedTo);
    else insertResumed(idx, resumes);
  }

  void twiceResumed(int idx, int pe, int resumes, int orderedTo) {
    if (phase == 1) {
      // Every element but W, which waits on D for the arrivals of X and Z.
      if (idx == kW)
        CkAbort("resume_once: PE %d resumed the first step before X and Z arrived", pe);
      if ((idx == kX || idx == kZ) && (pe != 0 || orderedTo != destPe))
        CkAbort("resume_once: element %d resumed on PE %d with its move to PE %d buffered, "
                "expected PE 0 and a move to PE %d",
                idx, pe, orderedTo, destPe);
      if (reports == numOriginal - 1) {
        phase = 2;
        arr[kX].release();
      }
    } else if (phase == 2) {
      // D's resume of the first step: W only.
      if (idx != kW) CkAbort("resume_once: element %d resumed before the second step", idx);
      wResumed = true;
      if (zArrived) arr[kX].check();
    } else {
      if (resumes != 2)
        CkAbort("resume_once: element %d resumed %d times after two steps", idx, resumes);
      if ((idx == kX || idx == kZ) && pe != destPe)
        CkAbort("resume_once: element %d resumed on PE %d, expected PE %d", idx, pe, destPe);
      if (reports == numOriginal) {
        CkPrintf("[TEST] resume_once twice: element 0 joined the second step on PE %d before "
                 "that PE resumed the first, and was resumed once for it\n",
                 destPe);
        CkPrintf("[TEST] PASS\n");
        CkExit();
      }
    }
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

  // insert: the second step starts once every original element has been
  // resumed and every new element created.
  void insertProgress() {
    if (reports < numOriginal || created_ < numOriginal) return;
    phase = 2;
    reports = 0;
    std::fill(resumedIn.begin(), resumedIn.end(), 0);
    for (int i = 0; i < 2 * numOriginal; i++) arr[i].step2();
  }

  void arrived(int idx, int pe) {
    if (pe != destPe) CkAbort("resume_once: element %d arrived on PE %d", idx, pe);
    if (idx == kX) arr[kX].join2();
    if (idx == kZ) {
      zArrived = true;
      if (wResumed) arr[kX].check();
    }
  }

  // X has joined the second step on D: release Z, whose arrival lets D resume.
  void joined(int idx, int pe) { arr[kZ].release(); }

  void checked(int idx, int resumes) {
    if (resumes != 1)
      CkAbort("resume_once: element 0 resumed %d times before the second step", resumes);
    phase = 3;
    reports = 0;
    std::fill(resumedIn.begin(), resumedIn.end(), 0);
    for (int i = 0; i < numOriginal; i++)
      if (i != kX) arr[i].step2();
  }
};

class Elem : public CBase_Elem {
  int joins = 0, resumes = 0;
  bool awaitingDestResume = false;  // X: joined on D before D's resume of the first step
  int inserter = -1;  // insert: the element whose ResumeFromSync inserted this one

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
    AtSync();
    // AtSync opened the migration window at the join; the move stays buffered.
    if (scenario == kTwice && (thisIndex == kX || thisIndex == kZ)) ReadyMigrate(false);
  }

  // The buffered move leaves when this entry method returns.
  void release() { ReadyMigrate(true); }

  void join2() {
    awaitingDestResume = true;
    joins++;
    AtSync();
    mainProxy.joined(thisIndex, CkMyPe());
  }

  void check() {
    awaitingDestResume = false;
    mainProxy.checked(thisIndex, resumes);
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
    if (awaitingDestResume)
      CkAbort("resume_once: element %d was resumed on PE %d by the resume of the step it had "
              "already been handed back on PE 0, after it joined the next step there",
              thisIndex, CkMyPe());
    if (resumes >= joins) {
      if (inserter >= 0 && joins == 0)
        CkAbort("resume_once: element %d, inserted on PE %d from element %d's ResumeFromSync, "
                "received ResumeFromSync before it called AtSync",
                thisIndex, CkMyPe(), inserter);
      CkAbort("resume_once: element %d resumed on PE %d after %d joins and %d resumes",
              thisIndex, CkMyPe(), joins, resumes);
    }
    resumes++;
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
    p | awaitingDestResume;
    p | inserter;
  }
};

#include "resume_once.def.h"
