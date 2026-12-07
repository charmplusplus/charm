// objid_elem0: a message for element 0 of a bounded array that reaches the
// element's home before the element exists is delivered once the element is
// inserted on another PE (charm #4409). Element 0 has element id 0, the value
// the home writes into the envelope of a message it holds. A PE other than the
// home sends, quiescence means the home holds the message, and then element 0
// is inserted on a PE other than the home. Needs 2 or more PEs.
#include "elem0.decl.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Elem arrProxy;

class Main : public CBase_Main
{
  int target;

public:
  Main(CkArgMsg* m)
  {
    delete m;
    if (CkNumPes() < 2) CkAbort("objid_elem0: needs 2 or more PEs\n");
    mainProxy = thisProxy;
    CkArrayOptions opts;
    opts.setBounds(8);
    arrProxy = CProxy_Elem::ckNew(opts);
    const int home = arrProxy.ckLocMgr()->homePe(CkArrayIndex1D(0));
    target = (home == CkNumPes() - 1) ? 0 : CkNumPes() - 1;
    CkPrintf("objid_elem0: element 0's home is PE %d; PE %d sends and gets the element\n",
             home, target);
    CProxy_Sender senders = CProxy_Sender::ckNew();
    senders[target].send();
    CkStartQD(CkCallback(CkIndex_Main::held(), thisProxy));
  }

  void held()
  {
    arrProxy[0].insert(target);
    arrProxy.doneInserting();
    CkStartQD(CkCallback(CkIndex_Main::lost(), thisProxy));
  }

  void lost() { CkAbort("objid_elem0: the message for element 0 was not delivered\n"); }

  void delivered(int pe)
  {
    if (pe != target)
      CkAbort("objid_elem0: element 0 is on PE %d, not PE %d\n", pe, target);
    CkPrintf("objid_elem0: element 0 got the message on PE %d\n", pe);
    CkExit();
  }
};

class Sender : public CBase_Sender
{
public:
  Sender() {}
  void send() { arrProxy[0].hello(); }
};

class Elem : public CBase_Elem
{
public:
  Elem() {}
  Elem(CkMigrateMessage*) {}
  void hello() { mainProxy.delivered(CkMyPe()); }
};

#include "elem0.def.h"
