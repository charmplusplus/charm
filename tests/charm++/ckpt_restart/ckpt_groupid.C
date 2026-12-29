// Ids of groups and nodegroups created on every PE after a restart.
//
// Every PE creates kEach groups and kEach nodegroups, each with a value of its
// own, and Main writes a disk checkpoint. The restarted run creates as many
// again on every PE. No new id may be one of the restored ones, and every
// branch of every group, restored or new, must have its group's value.
//
//   ./ckpt_groupid +p4                          writes groupid.log
//   ./ckpt_groupid +p<n> +restart groupid.log   checks, on any number of PEs
#include "ckpt_groupid.decl.h"
#include <set>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Maker makers;

static const int kEach = 2;

struct Made {
  CkGroupID group, nodeGroup;
  int value;
  void pup(PUP::er &p) { p | group; p | nodeGroup; p | value; }
};

class Main : public CBase_Main {
  std::vector<Made> all;
  size_t expected = 0, answers = 0;
  bool restarted = false;  // not pupped: true only in the restarted run

  void makeMore() {
    expected += kEach * CkNumPes();
    makers.make((int)all.size());
  }

 public:
  Main(CkArgMsg *m) {
    delete m;
    mainProxy = thisProxy;
    makers = CProxy_Maker::ckNew();
    makeMore();
  }
  Main(CkMigrateMessage *m) : CBase_Main(m), restarted(true) {}
  void pup(PUP::er &p) { p | all; p | expected; }

  void made(CkGroupID group, CkGroupID nodeGroup, int value) {
    all.push_back({group, nodeGroup, value});
    if (all.size() < expected) return;
    CkStartQD(restarted ? CkCallback(CkIndex_Main::check(), thisProxy)
                        : CkCallback(CkIndex_Main::write(), thisProxy));
  }
  void write() {
    CkStartCheckpoint("groupid.log", CkCallback(CkIndex_Main::written(), thisProxy));
  }
  void written() {
    if (restarted) makeMore();
    else CkExit();
  }

  void check() {
    std::set<int> groups, nodeGroups;
    for (const Made &m : all) {
      if (!groups.insert(m.group.idx).second)
        CkAbort("ckpt_groupid: two groups have the id %d\n", m.group.idx);
      if (!nodeGroups.insert(m.nodeGroup.idx).second)
        CkAbort("ckpt_groupid: two nodegroups have the id %d\n", m.nodeGroup.idx);
    }
    for (const Made &m : all) {
      CProxy_G(m.group).check(m.value);
      CProxy_N(m.nodeGroup).check(m.value);
    }
  }
  void checked() {
    if (++answers < 2 * all.size()) return;
    CkPrintf("ckpt_groupid: PASS, %d groups and %d nodegroups\n", (int)all.size(),
             (int)all.size());
    CkExit();
  }
};

class Maker : public CBase_Maker {
 public:
  Maker() {}
  Maker(CkMigrateMessage *m) : CBase_Maker(m) {}
  void make(int firstValue) {
    for (int k = 0; k < kEach; k++) {
      const int value = firstValue + kEach * CkMyPe() + k;
      CkGroupID group = CProxy_G::ckNew(value);
      mainProxy.made(group, CProxy_N::ckNew(value), value);
    }
  }
};

class G : public CBase_G {
  int value;

 public:
  G(int v) : value(v) {}
  G(CkMigrateMessage *m) : CBase_G(m) {}
  void pup(PUP::er &p) { p | value; }
  void check(int expected) {
    if (value != expected)
      CkAbort("ckpt_groupid: group %d has the value %d on PE %d, expected %d\n", thisgroup.idx,
              value, CkMyPe(), expected);
    contribute(CkCallback(CkReductionTarget(Main, checked), mainProxy));
  }
};

class N : public CBase_N {
  int value;

 public:
  N(int v) : value(v) {}
  N(CkMigrateMessage *m) : CBase_N(m) {}
  void pup(PUP::er &p) { p | value; }
  void check(int expected) {
    if (value != expected)
      CkAbort("ckpt_groupid: nodegroup %d has the value %d on process %d, expected %d\n",
              thisgroup.idx, value, CkMyNode(), expected);
    contribute(CkCallback(CkReductionTarget(Main, checked), mainProxy));
  }
};

#include "ckpt_groupid.def.h"
