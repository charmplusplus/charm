// Broadcasts to an entry method with two nocopypost parameters, on two array
// elements in one PE, that must abort. Element 0, the PE's first element,
// receives the transfer; element 1, a secondary, gets a copy from element 0's
// buffers. The mode is the first argument:
//   partial        element 0 posts both buffers in the post entry method;
//                  element 1 posts one there and matches the other with
//                  CkMatchBuffer to post it later. Posting some buffers of an
//                  entry method asynchronously and others in the post entry
//                  method is not supported, for a secondary as for the first
//                  element.
//   larger-inline  both post in the post entry method; element 0 posts
//                  kFirstPosted ints, element 1 all kSize.
//   larger-late    both call CkMatchBuffer and post later, with the same sizes.
// In the larger modes element 1 asks for more than element 0 received, which
// must abort; otherwise element 1 would read element 0's buffers beyond what
// element 0 posted. Those parts hold kUnposted, and element 1 reports reading
// them. The Makefile checks each run's exit status and message.
//
// Usage: ./bcast_partial_post <mode> +pe 1

// Covers: Entry::genCall (partial-post abort in the secondary branch), Parameter::copyFromPostedPtrs,
//   CkRdmaIssueRgets, CkPerformRget
// Rules: partial: partial async posting aborts in a secondary too; larger-inline, larger-late: a
//   receiver that posts more than the first receiver aborts (all receivers post the same size)
// From: PR #4469

#include <cstring>
#include <vector>
#include "bcast_partial_post.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int mode;

static const int kSize = 256;
static const int kFirstPosted = 100;
static const int kUnposted = -1;
enum { PARTIAL, LARGER_INLINE, LARGER_LATE };

class Main : public CBase_Main {
  std::vector<int> a, b;

public:
  Main(CkArgMsg *m) {
    if (m->argc < 2) CkAbort("usage: bcast_partial_post partial|larger-inline|larger-late");
    if (!strcmp(m->argv[1], "partial")) mode = PARTIAL;
    else if (!strcmp(m->argv[1], "larger-inline")) mode = LARGER_INLINE;
    else if (!strcmp(m->argv[1], "larger-late")) mode = LARGER_LATE;
    else CkAbort("bcast_partial_post: unknown mode %s", m->argv[1]);
    delete m;
    if (CkNumPes() != 1) CkAbort("bcast_partial_post: run on one PE");
    mainProxy = thisProxy;
    a.resize(kSize);
    b.resize(kSize);
    for (int i = 0; i < kSize; i++) a[i] = b[i] = i;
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
  int posted;
  // Tags are unique per PE, so each element has its own.
  int tagA() const { return 100 + 2 * thisIndex; }
  int tagB() const { return 101 + 2 * thisIndex; }

public:
  Elem() : a(kSize, kUnposted), b(kSize, kUnposted) {
    posted = thisIndex == 0 ? kFirstPosted : kSize;
  }

  // Post entry method.
  void recv(int *&pa, int *&pb, int &n, CkNcpyBufferPost *ncpyPost) {
    switch (mode) {
      case PARTIAL:
        pa = a.data();
        if (thisIndex == 0) {
          pb = b.data();
        } else {
          CkPrintf("bcast_partial_post: element %d posts one buffer and matches the other\n",
                   thisIndex);
          CkMatchBuffer(ncpyPost, 1, tagB());
          thisProxy[thisIndex].latePost();
        }
        break;
      case LARGER_INLINE:
        pa = a.data();
        pb = b.data();
        n = posted;
        break;
      case LARGER_LATE:
        CkMatchBuffer(ncpyPost, 0, tagA());
        CkMatchBuffer(ncpyPost, 1, tagB());
        thisProxy[thisIndex].latePost();
        break;
    }
  }

  void latePost() {
    if (mode == LARGER_LATE) CkPostBuffer(a.data(), posted, tagA());
    CkPostBuffer(b.data(), mode == PARTIAL ? kSize : posted, tagB());
  }

  void recv(int *pa, int *pb, int n) {
    for (int i = 0; i < posted; i++)
      if (pa[i] != i || pb[i] != i) {
        if (pa[i] == kUnposted || pb[i] == kUnposted)
          CkAbort("bcast_partial_post: element %d read element 0's buffer beyond what element 0 "
                  "posted (value %d at %d)",
                  thisIndex, pa[i] == kUnposted ? pa[i] : pb[i], i);
        CkAbort("bcast_partial_post: element %d value at %d is %d %d", thisIndex, i, pa[i], pb[i]);
      }
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

#include "bcast_partial_post.def.h"
