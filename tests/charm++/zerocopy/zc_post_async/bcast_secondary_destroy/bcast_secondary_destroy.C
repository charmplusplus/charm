// A broadcast to a nocopypost entry method of an array with two elements on
// one PE, both posting in the post entry method. Element 0, the PE's first
// element, receives the transfer; the runtime then delivers element 1's post
// and regular entry methods inline, and element 1 destroys itself in its
// regular entry method. Element 1's completion is the last secondary's, so it
// sends the final delivery to element 0 and frees the transfer's bookkeeping;
// the runtime must not also treat element 0 as the only element left and do
// both again. Element 0 checks that its regular entry method runs once.
//
// Usage: ./bcast_secondary_destroy +pe 1
#include <vector>
#include "bcast_secondary_destroy.decl.h"

/*readonly*/ CProxy_Main mainProxy;

static const int kSize = 64;

class Main : public CBase_Main {
  std::vector<int> src;
  CProxy_Elem elems;

public:
  Main(CkArgMsg *m) {
    delete m;
    if (CkNumPes() != 1) CkAbort("bcast_secondary_destroy: run on one PE");
    mainProxy = thisProxy;
    src.assign(kSize, 5);
    elems = CProxy_Elem::ckNew(2);
    elems.recv(0, CkSendBuffer(src.data()), kSize);
  }

  // From element 0's regular entry method. A second final delivery, if any, is
  // already queued, so element 0 sees it before this check.
  void received(int round) { elems[0].check(round); }

  void checked() {
    CkPrintf("bcast_secondary_destroy: element 0 ran its regular entry method once\n");
    CkPrintf("All tests passed\n");
    CkExit();
  }
};

class Elem : public CBase_Elem {
  std::vector<int> buf;
  int deliveries = 0;

public:
  Elem() : buf(kSize) {}

  // Post entry method.
  void recv(int &round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) { data = buf.data(); }

  void recv(int round, int *data, int n) {
    for (int i = 0; i < n; i++)
      if (data[i] != 5) CkAbort("bcast_secondary_destroy: element %d value %d", thisIndex, data[i]);
    if (thisIndex == 1) {
      ckDestroy();
      return;
    }
    if (++deliveries > 1)
      CkAbort("bcast_secondary_destroy: element 0 ran its regular entry method %d times",
              deliveries);
    mainProxy.received(round);
  }

  void check(int round) {
    if (deliveries != 1)
      CkAbort("bcast_secondary_destroy: element 0 ran its regular entry method %d times",
              deliveries);
    mainProxy.checked();
  }
};

#include "bcast_secondary_destroy.def.h"
