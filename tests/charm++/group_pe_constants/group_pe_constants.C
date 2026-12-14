// Group and nodegroup element proxies with the index constants of charm.h.
// The pass mode runs five phases; each sends, waits for quiescence, and then
// checks the count of deliveries on every branch and in total:
//   0  g[CK_PE_ALL].m() from PE 0: once on every PE;
//   1  ng[CK_PE_ALL].m() from PE 0: once on every node;
//   2  g[CK_PE_ALL_BUT_ME].m() from PE 0 and from the last PE: PE p gets
//      (p != 0) + (p != last), so the sender's peers in its process count;
//   3  ng[CK_PE_ALL_BUT_ME].m() from node 0 and from the last node: likewise;
//   4  ng[CK_PE_ANY].m(): once on one node.
// Quiescence must count each delivery as a broadcast does: with one creation
// counted for several deliveries it is never detected, and a watchdog on PE 0
// aborts naming the phase. The abort modes send through g[CK_PE_ANY], g[-4]
// and ng[-4], which abort at the sender.
//
// Usage: ./group_pe_constants pass|group_any|group_neg4|nodegroup_neg4

// Covers: CkSendMsgBranch, CkSendMsgNodeBranch (negative indices),
//   _sendMsgBranchAllButMe, CkBroadcastMsgBranch, CkBroadcastMsgNodeBranch
// Rules: CK_PE_ALL through an element proxy behaves as the broadcast;
//   CK_PE_ALL_BUT_ME reaches every PE (node) but the sender's; CK_PE_ANY works
//   on nodegroup element proxies only; quiescence counts every delivery
// From: the review of #4483 (sends through element proxies with a negative index)

#include <atomic>
#include <string>
#include "group_pe_constants.decl.h"

CProxy_Main mainProxy;

static const int kPhases = 5;
static const char *kPhaseName[kPhases] = {
    "g[CK_PE_ALL]", "ng[CK_PE_ALL]", "g[CK_PE_ALL_BUT_ME]", "ng[CK_PE_ALL_BUT_ME]",
    "ng[CK_PE_ANY]"};
static const double kWatchdogMs = 120000;
static int quietPhase = -1;  // on PE 0: the last phase whose quiescence arrived

static void watchdog(void *arg, double)
{
  int phase = (int)(intptr_t)arg;
  if (quietPhase < phase)
    CkAbort("group_pe_constants: phase %d (%s): no quiescence after %.0f s\n", phase,
            kPhaseName[phase], kWatchdogMs / 1000);
}

// Deliveries expected on PE (or node) i of n in each phase but the last.
static int expectedOn(int phase, int i, int n)
{
  if (phase <= 1) return 1;
  return (i != 0) + (i != n - 1);
}

class Main : public CBase_Main
{
  CProxy_Grp g;
  CProxy_NodeGrp ng;
  int phase = 0;

 public:
  Main(CkArgMsg *m)
  {
    if (m->argc < 2) CkAbort("usage: %s <mode>\n", m->argv[0]);
    std::string mode = m->argv[1];
    delete m;
    mainProxy = thisProxy;
    g = CProxy_Grp::ckNew();
    ng = CProxy_NodeGrp::ckNew();
    if (mode == "group_any") {
      g[CK_PE_ANY].m(0);
    } else if (mode == "group_neg4") {
      g[-4].m(0);
    } else if (mode == "nodegroup_neg4") {
      ng[-4].m(0);
    } else if (mode == "pass") {
      CkPrintf("group_pe_constants: %d PEs, %d processes\n", CkNumPes(), CkNumNodes());
      start();
      return;
    } else {
      CkAbort("unknown mode %s\n", mode.c_str());
    }
    CkAbort("mode %s: the call returned instead of aborting\n", mode.c_str());
  }

  void start()
  {
    switch (phase) {
      case 0: g[CK_PE_ALL].m(phase); break;
      case 1: ng[CK_PE_ALL].m(phase); break;
      case 2:
        g[CK_PE_ALL_BUT_ME].m(phase);
        g[CkNumPes() - 1].sendAllButMe(phase);
        break;
      case 3:
        ng[CK_PE_ALL_BUT_ME].m(phase);
        ng[CkNumNodes() - 1].sendAllButMe(phase);
        break;
      case 4: ng[CK_PE_ANY].m(phase); break;
    }
    CcdCallFnAfter(watchdog, (void *)(intptr_t)phase, kWatchdogMs);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void quiet()
  {
    quietPhase = phase;
    if (phase == 0 || phase == 2)
      g.report(phase);
    else
      ng.report(phase);
  }

  void counted(int total)
  {
    int expected;
    if (phase == 0) expected = CkNumPes();
    else if (phase == 1) expected = CkNumNodes();
    else if (phase == 2) expected = 2 * (CkNumPes() - 1);
    else if (phase == 3) expected = 2 * (CkNumNodes() - 1);
    else expected = 1;
    if (total != expected)
      CkAbort("group_pe_constants: phase %d (%s): %d deliveries, expected %d\n", phase,
              kPhaseName[phase], total, expected);
    CkPrintf("group_pe_constants: phase %d (%s): %d deliveries\n", phase, kPhaseName[phase],
             total);
    if (++phase < kPhases) {
      start();
    } else {
      CkPrintf("group_pe_constants pass\n");
      CkExit();
    }
  }
};

class Grp : public CBase_Grp
{
  int count[kPhases] = {};

 public:
  Grp() {}
  void m(int phase) { count[phase]++; }
  void sendAllButMe(int phase) { thisProxy[CK_PE_ALL_BUT_ME].m(phase); }
  void report(int phase)
  {
    int expected = expectedOn(phase, CkMyPe(), CkNumPes());
    if (count[phase] != expected)
      CkAbort("group_pe_constants: phase %d (%s): PE %d got %d, expected %d\n", phase,
              kPhaseName[phase], CkMyPe(), count[phase], expected);
    contribute(sizeof(int), &count[phase], CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, counted), mainProxy));
  }
};

class NodeGrp : public CBase_NodeGrp
{
  std::atomic<int> count[kPhases] = {};  // m can run on several PEs of a node at once

 public:
  NodeGrp() {}
  void m(int phase) { count[phase]++; }
  void sendAllButMe(int phase) { thisProxy[CK_PE_ALL_BUT_ME].m(phase); }
  void report(int phase)
  {
    int got = count[phase];
    if (phase < kPhases - 1) {
      int expected = expectedOn(phase, CkMyNode(), CkNumNodes());
      if (got != expected)
        CkAbort("group_pe_constants: phase %d (%s): node %d got %d, expected %d\n", phase,
                kPhaseName[phase], CkMyNode(), got, expected);
    } else if (got > 1) {
      CkAbort("group_pe_constants: phase %d (%s): node %d got %d\n", phase,
              kPhaseName[phase], CkMyNode(), got);
    }
    contribute(sizeof(int), &got, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, counted), mainProxy));
  }
};

#include "group_pe_constants.def.h"
