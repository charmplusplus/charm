/*
 * A user map that gives element 1 a home that is not a PE of the run
 * (CkNumPes()): the send to that element must abort. The runtime changes the
 * PE that a map returns only after a rescale that changed the PEs
 * (CkLocMgr::homePe). Without an abort the message waits for an element that
 * no PE creates, and quiet() ends the run with status 0.
 */
#include "badmap.decl.h"

class BadMap : public CBase_BadMap {
public:
  BadMap() {}
  int procNum(int, const CkArrayIndex &idx) { return idx.data()[0] == 1 ? CkNumPes() : 0; }
};

class Elem : public CBase_Elem {
public:
  Elem() {}
  Elem(CkMigrateMessage *) {}
  void hello() {}
};

class Main : public CBase_Main {
  CProxy_Elem elems;

public:
  Main(CkArgMsg *m) {
    delete m;
    CkArrayOptions opts(2);
    opts.setMap(CProxy_BadMap::ckNew());
    elems = CProxy_Elem::ckNew(opts);
    CkStartQD(CkCallback(CkIndex_Main::poke(), thisProxy));
  }
  void poke() {
    CkPrintf("badmap: sending to element 1\n");
    elems[1].hello();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() {
    CkPrintf("badmap: no abort\n");
    CkExit();
  }
};

#include "badmap.def.h"
