// An element migrated or destroyed while its own ResumeFromSync runs (rule
// M129 resumeDirectMove, manual "Load Balancing Chare Arrays").
//
// Every element joins one AtSync step. From ResumeFromSync:
//   migrate      each element calls ckMigrate(next PE), a direct move: the run
//                must abort naming [combo M129];
//   destroy      each element calls ckDestroy(), a direct deletion: the same;
//   destroymsg   the even elements send themselves ckDestroy(), a message, and
//                the odd ones report; then the survivors join a second step,
//                which must complete with exactly the odd elements (their
//                count and the sum of their indices);
//   destroylater the same with ckDestroyLater();
//   exitlater    each element calls ckDestroyLater(), and the first one on
//                PE 0 then calls CkExit(): the run must exit 0 (CkExit's
//                scheduler deletes that element, whose ResumeFromSync it never
//                returns to).
// -perpe k sets the elements per PE (default 2). With -perpe 1 and no
// balancer, a PE's step finishes inside its element's AtSync() and AtSyncWait
// hands the element back, outside the barrier's loop; such a run that goes
// quiet without the abort exits 1 (quiet()).
#include <cstdlib>
#include <cstring>
#include "resume_direct_move.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int mode;

enum Mode { MIGRATE, DESTROY, DESTROYMSG, DESTROYLATER, EXITLATER, NMODES };
static const char* modeNames[NMODES] = {"migrate", "destroy", "destroymsg", "destroylater",
                                        "exitlater"};

class Main : public CBase_Main
{
  CProxy_Elem elems;
  int n;
  int phase = 0;

public:
  Main(CkArgMsg* m)
  {
    mode = -1;
    for (int i = 0; i < NMODES && m->argc > 1; i++)
      if (strcmp(m->argv[1], modeNames[i]) == 0) mode = i;
    if (mode < 0)
      CkAbort("usage: resume_direct_move migrate|destroy|destroymsg|destroylater|exitlater [-perpe k]");
    int perPe = 2;
    if (m->argc > 3 && strcmp(m->argv[2], "-perpe") == 0) perPe = atoi(m->argv[3]);
    if (CkNumPes() < 2 || perPe < 1) CkAbort("resume_direct_move needs at least 2 PEs and 1 element per PE");
    delete m;
    mainProxy = thisProxy;
    n = perPe * CkNumPes();
    if (perPe == 1) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    elems = CProxy_Elem::ckNew(n);
    elems.step();
  }

  // counts[0]: elements that reported; counts[1]: the sum of their indices.
  void counted(int len, int* counts)
  {
    const int odd = n / 2;  // indices 1, 3, ..., n-1 sum to odd * odd
    if (counts[0] != odd || counts[1] != odd * odd)
      CkAbort("phase %d: %d elements with index sum %d reported, expected the %d odd ones (sum %d)",
              phase, counts[0], counts[1], odd, odd * odd);
    if (phase++ == 0)
    {
      elems.step();
      return;
    }
    CkPrintf("resume_direct_move %s: PASS (%d of %d elements left)\n", modeNames[mode], odd, n);
    CkExit();
  }

  void quiet()
  {
    CkPrintf("resume_direct_move %s: quiescent without the abort\n", modeNames[mode]);
    CkExit(1);
  }
};

class Elem : public CBase_Elem
{
  int steps = 0;

  void report()
  {
    const int counts[2] = {1, thisIndex};
    contribute(sizeof(counts), counts, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, counted), mainProxy));
  }

public:
  Elem() { usesAtSync = true; }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}

  void pup(PUP::er& p) { p | steps; }

  void step() { AtSync(); }

  void ResumeFromSync()
  {
    static bool exitCalled = false;  // per process; only PE 0 reads it
    if (++steps == 2)
    {
      report();
      return;
    }
    switch (mode)
    {
      case MIGRATE:
        ckMigrate((CkMyPe() + 1) % CkNumPes());
        break;
      case DESTROY:
        ckDestroy();
        break;
      case DESTROYMSG:
      case DESTROYLATER:
        if (thisIndex % 2 == 1)
          report();
        else if (mode == DESTROYMSG)
          thisProxy[thisIndex].ckDestroy();
        else
          ckDestroyLater();
        break;
      case EXITLATER:
        ckDestroyLater();
        if (CkMyPe() == 0 && !exitCalled)
        {
          exitCalled = true;
          CkExit();
        }
        break;
    }
  }
};

#include "resume_direct_move.def.h"
