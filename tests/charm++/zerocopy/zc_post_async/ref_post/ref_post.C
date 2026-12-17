// The reference form of a post entry method: it takes the pointer parameter
// by reference and sets it to the receiver's buffer, with no CkMatchBuffer or
// CkPostBuffer. Point-to-point sends to array elements, group branches and
// nodegroup branches.
//
// Usage: ./ref_post [noreg] (any number of PEs and processes)
//
// With noreg, every post entry method sets regMode = CK_BUFFER_NOREG on its
// buffers, which the runtime ignores, as it ignores every posted mode: between
// processes (no CMA on reconverse) the transfer is an RDMA get, which registers
// the posted buffer and releases the registration when the message has arrived.
//
// Main sends kIds transfers to every receiver: every element of an array
// with kElemsPerPe elements per PE, every group branch and every nodegroup
// branch. Transfer ids:
//   0, 1  recv, one nocopypost buffer; its post entry method takes the
//         scalar parameters by value (int key, int which, int n);
//   2, 3  recv2, two nocopypost buffers of different types; its post entry
//         method takes the scalar parameters by reference;
//   4     recv with a zero-length array.
// Ids 0 and 2 send a small buffer, 1 and 3 a 1 MiB one. Each receiver has a key
// (its position in the list of all receivers), and the bytes sent depend on
// the key and the id, so data delivered to the wrong receiver or buffer
// fails the check. The regular entry method checks that each pointer is the
// buffer its post entry method set, on the same object, and every value.
// Main waits for one received() per transfer and one source release per
// buffer sent. Then every process reports the memory registrations it holds
// (reconverse's CmiRegisteredBuffers), which must be 0: the runtime releases a
// posted buffer's registration before the regular entry method runs, and a
// source's before its callback. A watchdog prints the pending counts every
// 60 s while transfers are outstanding; it decides nothing.

// Covers: Entry::genCall (the inline post branch), Parameter::extractPostedPtrs,
//   CkRdmaIssueRgets(env, ptrs, sizes, post), postTransferOp
// Rules: a post entry method that sets the pointer parameter by reference
//   receives the data in that buffer, on array elements, group branches and
//   nodegroup branches, with one and two nocopypost parameters
// From: Z8 in the post API review (the reference form documented first);
//   noreg: Q86 and Q90 (the registration modes of a posted buffer are ignored);
//   the registration count: TS-F1 of the same review

#include <climits>
#include <cstring>
#include <vector>
#include "ref_post.decl.h"

// CmiRegisteredBuffers (reconverse#332) is declared weak so that the test also
// builds against a reconverse without it, and then checks only the transfers.
// An ELF platform resolves a missing weak reference to null at link time; on
// macOS the reference is a weak import, which needs the symbol at link time.
#if defined(__ELF__) || defined(__APPLE__)
long CmiRegisteredBuffers(void) __attribute__((weak));
static long registeredBuffers() { return CmiRegisteredBuffers ? CmiRegisteredBuffers() : LONG_MIN; }
#else
static long registeredBuffers() { return LONG_MIN; }
#endif

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int postRegMode;  // set on every posted buffer

static const int kIds = 5;
static const int kElemsPerPe = 2;

static int countOf(int which) { return which == 4 ? 0 : which % 2 ? (1 << 20) / (int)sizeof(double) : 125; }
static int charCountOf(int which) { return countOf(which) + 7; }
static double dval(int key, int which, int i) { return key * 1e7 + which * 1e6 + i; }
static char cval(int key, int which, int i) { return (char)(i * 7 + which * 13 + key * 29 + 3); }

static void checkDoubles(const char *who, int key, int which, const double *d, int n) {
  if (n != countOf(which)) CkAbort("ref_post: %s key %d transfer %d arrived with n=%d", who, key, which, n);
  for (int i = 0; i < n; i++)
    if (d[i] != dval(key, which, i))
      CkAbort("ref_post: %s key %d transfer %d double %d is %f, expected %f", who, key, which, i, d[i],
              dval(key, which, i));
}

static void checkChars(const char *who, int key, int which, const char *b, int n) {
  if (n != charCountOf(which)) CkAbort("ref_post: %s key %d transfer %d arrived with nb=%d", who, key, which, n);
  for (int i = 0; i < n; i++)
    if (b[i] != cval(key, which, i))
      CkAbort("ref_post: %s key %d transfer %d char %d is %d, expected %d", who, key, which, i, b[i],
              cval(key, which, i));
}

// The receiving side, shared by the three kinds. Each transfer id has its own
// buffers, so the transfers to one receiver may run in any order, and the
// nodegroup's on several PEs of the node at once.
struct Buffers {
  const char *kind;
  int myKey = -1;
  std::vector<double> d[kIds];
  std::vector<char> b[kIds];

  void checkPost(int key, int which) {
    if (key != myKey || which < 0 || which >= kIds)
      CkAbort("ref_post: %s post entry for key %d transfer %d reached key %d", kind, key, which, myKey);
  }

  // Post entry methods: set the pointers only.
  void post(int key, int which, double *&ptr, int n, CkNcpyBufferPost *ncpyPost) {
    checkPost(key, which);
    ncpyPost[0].regMode = postRegMode;
    d[which].assign(n > 0 ? n : 1, -1.0);  // a real pointer for a zero-length transfer
    ptr = d[which].data();
  }

  void post2(int key, int which, double *&pa, int na, char *&pb, int nb, CkNcpyBufferPost *ncpyPost) {
    checkPost(key, which);
    ncpyPost[0].regMode = ncpyPost[1].regMode = postRegMode;
    d[which].assign(na, -1.0);
    b[which].assign(nb, 0);
    pa = d[which].data();
    pb = b[which].data();
  }

  // Regular entry methods.
  void got(int key, int which, double *ptr, int n) {
    if (ptr != d[which].data())
      CkAbort("ref_post: %s key %d transfer %d did not arrive in the posted buffer", kind, key, which);
    checkDoubles(kind, key, which, ptr, n);
    mainProxy.received(key, which);
  }

  void got2(int key, int which, double *pa, int na, char *pb, int nb) {
    if (pa != d[which].data() || pb != b[which].data())
      CkAbort("ref_post: %s key %d transfer %d did not arrive in the posted buffers", kind, key, which);
    checkDoubles(kind, key, which, pa, na);
    checkChars(kind, key, which, pb, nb);
    mainProxy.received(key, which);
  }
};

class Elem : public CBase_Elem {
  Buffers bufs;

public:
  Elem() {
    bufs.kind = "array element";
    bufs.myKey = thisIndex;
  }
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}

  // the scalars by value
  void recv(int key, int which, double *&d, int n, CkNcpyBufferPost *ncpyPost) { bufs.post(key, which, d, n, ncpyPost); }
  void recv(int key, int which, double *d, int n) { bufs.got(key, which, d, n); }
  // the scalars by reference
  void recv2(int &key, int &which, double *&a, int &na, char *&b, int &nb, CkNcpyBufferPost *ncpyPost) {
    bufs.post2(key, which, a, na, b, nb, ncpyPost);
  }
  void recv2(int key, int which, double *a, int na, char *b, int nb) { bufs.got2(key, which, a, na, b, nb); }
};

class Grp : public CBase_Grp {
  Buffers bufs;

public:
  Grp() {
    bufs.kind = "group branch";
    bufs.myKey = kElemsPerPe * CkNumPes() + CkMyPe();
  }

  void recv(int key, int which, double *&d, int n, CkNcpyBufferPost *ncpyPost) { bufs.post(key, which, d, n, ncpyPost); }
  void recv(int key, int which, double *d, int n) { bufs.got(key, which, d, n); }
  void recv2(int &key, int &which, double *&a, int &na, char *&b, int &nb, CkNcpyBufferPost *ncpyPost) {
    bufs.post2(key, which, a, na, b, nb, ncpyPost);
  }
  void recv2(int key, int which, double *a, int na, char *b, int nb) { bufs.got2(key, which, a, na, b, nb); }
};

class NGrp : public CBase_NGrp {
  Buffers bufs;

public:
  NGrp() {
    bufs.kind = "nodegroup branch";
    bufs.myKey = (kElemsPerPe + 1) * CkNumPes() + CkMyNode();
  }

  void report() { mainProxy.registrations(CkMyNode(), registeredBuffers()); }

  void recv(int key, int which, double *&d, int n, CkNcpyBufferPost *ncpyPost) { bufs.post(key, which, d, n, ncpyPost); }
  void recv(int key, int which, double *d, int n) { bufs.got(key, which, d, n); }
  void recv2(int &key, int &which, double *&a, int &na, char *&b, int &nb, CkNcpyBufferPost *ncpyPost) {
    bufs.post2(key, which, a, na, b, nb, ncpyPost);
  }
  void recv2(int key, int which, double *a, int na, char *b, int nb) { bufs.got2(key, which, a, na, b, nb); }
};

class Main : public CBase_Main {
  int numKeys;
  // the source buffers, kept until their release callbacks
  std::vector<std::vector<double>> dsrc;
  std::vector<std::vector<char>> csrc;
  std::vector<char> seen;  // one flag per (key, id)
  int pendingReceives = 0, pendingReleases = 0;
  CProxy_NGrp ngrp;
  int reports = 0;
  bool counted = false, finished = false;

  static void watchdog(void *arg, double) {
    Main *m = (Main *)arg;
    if (m->finished) return;
    CkPrintf("ref_post: still waiting after another 60 s: %d receipts and %d source releases pending\n",
             m->pendingReceives, m->pendingReleases);
    CcdCallFnAfter(watchdog, arg, 60000);
  }

public:
  Main(CkArgMsg *m) {
    const bool noreg = m->argc > 1 && strcmp(m->argv[1], "noreg") == 0;
    if (m->argc > 2 || (m->argc > 1 && !noreg)) CkAbort("Usage: ref_post [noreg]");
    delete m;
    mainProxy = thisProxy;
    postRegMode = noreg ? CK_BUFFER_NOREG : CK_BUFFER_REG;
    const int numElems = kElemsPerPe * CkNumPes();
    numKeys = numElems + CkNumPes() + CkNumNodes();
    dsrc.resize(numKeys * kIds);
    csrc.resize(numKeys * kIds);
    seen.assign(numKeys * kIds, 0);

    CProxy_Elem elems = CProxy_Elem::ckNew(numElems);
    CProxy_Grp grp = CProxy_Grp::ckNew();
    ngrp = CProxy_NGrp::ckNew();
    CkCallback cb(CkIndex_Main::sourceDone(NULL), thisProxy);

    for (int key = 0; key < numKeys; key++) {
      for (int w = 0; w < kIds; w++) {
        std::vector<double> &ds = dsrc[key * kIds + w];
        const int n = countOf(w);
        ds.resize(n > 0 ? n : 1);  // a real pointer for the zero-length transfer
        for (int i = 0; i < n; i++) ds[i] = dval(key, w, i);
        pendingReceives++;
        if (w < 2 || w == 4) {
          pendingReleases++;
          CkNcpyBuffer d = CkSendBuffer(ds.data(), cb);
          if (key < numElems) elems[key].recv(key, w, d, n);
          else if (key < numElems + CkNumPes()) grp[key - numElems].recv(key, w, d, n);
          else ngrp[key - numElems - CkNumPes()].recv(key, w, d, n);
        } else {
          std::vector<char> &cs = csrc[key * kIds + w];
          cs.resize(charCountOf(w));
          for (int i = 0; i < (int)cs.size(); i++) cs[i] = cval(key, w, i);
          const int nb = (int)cs.size();
          pendingReleases += 2;
          CkNcpyBuffer a = CkSendBuffer(ds.data(), cb), b = CkSendBuffer(cs.data(), cb);
          if (key < numElems) elems[key].recv2(key, w, a, n, b, nb);
          else if (key < numElems + CkNumPes()) grp[key - numElems].recv2(key, w, a, n, b, nb);
          else ngrp[key - numElems - CkNumPes()].recv2(key, w, a, n, b, nb);
        }
      }
    }
    CkPrintf("ref_post: %d transfers to %d array elements, %d group branches and %d nodegroup branches%s\n",
             pendingReceives, numElems, CkNumPes(), CkNumNodes(), noreg ? ", posted with CK_BUFFER_NOREG" : "");
    CcdCallFnAfter(watchdog, this, 60000);
  }

  void sourceDone(CkDataMsg *m) {
    delete m;
    pendingReleases--;
    finishOne();
  }

  void received(int key, int which) {
    if (key < 0 || key >= numKeys || which < 0 || which >= kIds || seen[key * kIds + which]++)
      CkAbort("ref_post: unexpected or repeated receipt of key %d transfer %d", key, which);
    pendingReceives--;
    finishOne();
  }

  void finishOne() {
    if (pendingReceives == 0 && pendingReleases == 0) {
      finished = true;
      ngrp.report();
    }
  }

  void registrations(int node, long registered) {
    if (registered != LONG_MIN && registered != 0)
      CkAbort("ref_post: process %d holds %ld memory registrations after all transfers (expected 0)", node,
              registered);
    if (registered == 0) counted = true;
    if (++reports < CkNumNodes()) return;
    CkPrintf("ref_post: %s\n", counted ? "no registration left"
                                        : "registrations not counted (no CmiRegisteredBuffers)");
    CkPrintf("All tests passed\n");
    CkExit();
  }
};

#include "ref_post.def.h"
