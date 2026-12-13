// A broadcast to a nocopypost entry method of an array with numElems (2 or
// more) elements on one PE, all posting in the post entry method. Element 0,
// the PE's first element, receives the transfer; the runtime then delivers
// the other elements' post and regular entry methods inline, and element 1
// destroys itself in its regular entry method.
//   - The last secondary to complete sends the final delivery to element 0 and
//     frees the transfer's bookkeeping; the runtime must not also treat element
//     0 as the only element left and do both again. Element 0 checks that its
//     regular entry method runs once.
//   - With 3 or more elements, element 1 is not the last; its destruction moves
//     the last element into its slot of the array manager's element list while
//     the runtime goes through that list, and every other element must still
//     receive the broadcast once.
//
// Usage: ./bcast_secondary_destroy [numElems] +pe 1

// Covers: CkArray::forwardZCMsgToOtherElems, handleArrayMsgOnChildPostCompletionForRecvBcast,
//   CkRdmaAsyncPostPreprocess, updatePeerCounter, sendBcastRecvAllDone
// Rules: 2: a secondary destroying itself in its regular entry method gives one ALL_DONE, no double
//   free; 3, 5: the forward loop still reaches every element (reverse order)
// From: PR #4469

#include <cstdlib>
#include <vector>
#include "bcast_secondary_destroy.decl.h"

/*readonly*/ CProxy_Main mainProxy;

static const int kSize = 64;

class Main : public CBase_Main {
  std::vector<int> src;
  CProxy_Elem elems;
  int numElems, received = 0;

public:
  Main(CkArgMsg *m) {
    numElems = m->argc > 1 ? atoi(m->argv[1]) : 2;
    if (numElems < 2) CkAbort("bcast_secondary_destroy: needs at least 2 elements");
    delete m;
    if (CkNumPes() != 1) CkAbort("bcast_secondary_destroy: run on one PE");
    mainProxy = thisProxy;
    src.assign(kSize, 5);
    elems = CProxy_Elem::ckNew(numElems);
    elems.recv(0, CkSendBuffer(src.data()), kSize);
  }

  // From the regular entry method of every element but element 1. A second
  // final delivery to element 0, if any, is already queued, so element 0 sees
  // it before the check.
  void receivedFrom(int index) {
    if (++received == numElems - 1) elems[0].check();
    if (received > numElems - 1)
      CkAbort("bcast_secondary_destroy: %d deliveries for %d elements", received, numElems - 1);
  }

  void checked() {
    CkPrintf("bcast_secondary_destroy: the %d elements other than element 1 each ran their "
             "regular entry method once\n",
             numElems - 1);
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
      CkAbort("bcast_secondary_destroy: element %d ran its regular entry method %d times",
              thisIndex, deliveries);
    mainProxy.receivedFrom(thisIndex);
  }

  void check() {
    if (deliveries != 1)
      CkAbort("bcast_secondary_destroy: element 0 ran its regular entry method %d times",
              deliveries);
    mainProxy.checked();
  }
};

#include "bcast_secondary_destroy.def.h"
