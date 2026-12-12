// A broadcast to an entry method with two nocopypost parameters, on two array
// elements in one PE. Element 0, the PE's first element, which receives the
// transfer, posts both buffers in the post entry method. Element 1, a
// secondary that gets a copy, posts one buffer there and matches the other
// with CkMatchBuffer to post it later. Posting some buffers of an entry method
// asynchronously and others in the post entry method is not supported, so the
// run must abort with "Partial async posting of buffers is currently not
// supported!" (the Makefile checks the message), as it does for the first
// element.
//
// Usage: ./bcast_partial_post +pe 1
#include <vector>
#include "bcast_partial_post.decl.h"

/*readonly*/ CProxy_Main mainProxy;

static const int kSize = 64;
static const int kTag = 77;

class Main : public CBase_Main {
  std::vector<int> a, b;

public:
  Main(CkArgMsg *m) {
    delete m;
    if (CkNumPes() != 1) CkAbort("bcast_partial_post: run on one PE");
    mainProxy = thisProxy;
    a.assign(kSize, 1);
    b.assign(kSize, 2);
    CProxy_Elem elems = CProxy_Elem::ckNew(2);
    elems.recv(CkSendBuffer(a.data()), CkSendBuffer(b.data()), kSize);
  }

  void done() {
    CkPrintf("bcast_partial_post: every element ran its regular entry method\n");
    CkExit();
  }
};

class Elem : public CBase_Elem {
  std::vector<int> a, b;

public:
  Elem() : a(kSize), b(kSize) {}

  // Post entry method.
  void recv(int *&pa, int *&pb, int &n, CkNcpyBufferPost *ncpyPost) {
    pa = a.data();
    if (thisIndex == 0) {
      pb = b.data();
    } else {
      CkPrintf("bcast_partial_post: element %d posts one buffer and matches the other\n",
               thisIndex);
      CkMatchBuffer(ncpyPost, 1, kTag);
      thisProxy[thisIndex].latePost();
    }
  }

  void latePost() { CkPostBuffer(b.data(), kSize, kTag); }

  void recv(int *pa, int *pb, int n) {
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

#include "bcast_partial_post.def.h"
