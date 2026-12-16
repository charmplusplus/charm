// Sends Entry Method Post API messages, point to point, and checks that no memory registration is left behind for the posted buffers,
// whatever registration and de-registration modes the receiver gives them.
// The runtime ignores those modes: it registers a posted buffer only for an
// RDMA get, in a handle the receiver never sees, and releases the registration
// when the message has arrived, even with CK_BUFFER_NODEREG or CK_BUFFER_NOREG.
//
// A phase ends when every message has run its regular entry method and every
// sender has had its source callback: the runtime releases the posted buffers
// before the former and the sent buffers before the latter, so the counts are
// final then.
//
// The count of registrations each process holds comes from reconverse's
// CmiRegisteredBuffers (reconverse#332). It is declared weak, so the test also
// builds against a reconverse without it and then only checks the transfers:
// an ELF platform resolves a missing weak reference to null at link time; on
// macOS the reference is a weak import, which needs the symbol at link time.
// The count must be exactly 0: a release without a registration makes it
// negative. Posted buffers are registered with two or more processes, where
// transfers are RDMA; within one process they are copies.
#include "zc_post_noleak.decl.h"
#include <climits>
#include <cstring>

// LONG_MIN: not counted
#if defined(__ELF__) || defined(__APPLE__)
long CmiRegisteredBuffers(void) __attribute__((weak));
static long registeredBuffers() { return CmiRegisteredBuffers ? CmiRegisteredBuffers() : LONG_MIN; }
#else
static long registeredBuffers() { return LONG_MIN; }
#endif

CProxy_Main mainProxy;
CProxy_Peer peers;
int numMsgs;

static const int bufSize = 64 * 1024;

// The posted buffer's modes in each phase. CK_BUFFER_PREREG posts a buffer
// from CkRdmaAlloc, as the manual's example does.
struct Variant {
  const char *name;
  unsigned short regMode, deregMode;
};
static const Variant variants[] = {
    {"REG/DEREG", CK_BUFFER_REG, CK_BUFFER_DEREG},
    {"REG/NODEREG", CK_BUFFER_REG, CK_BUFFER_NODEREG},
    {"UNREG/DEREG", CK_BUFFER_UNREG, CK_BUFFER_DEREG},
    {"UNREG/NODEREG", CK_BUFFER_UNREG, CK_BUFFER_NODEREG},
    {"PREREG/NODEREG", CK_BUFFER_PREREG, CK_BUFFER_NODEREG},
    {"NOREG/DEREG", CK_BUFFER_NOREG, CK_BUFFER_DEREG},
    {"NOREG/NODEREG", CK_BUFFER_NOREG, CK_BUFFER_NODEREG},
};
static const int numVariants = sizeof(variants) / sizeof(variants[0]);

static char pattern(int pe, int i) { return (char)(pe * 31 + i); }

class Main : public CBase_Main {
  int phase = 0;  // one phase per variant
  int reports = 0;
  bool counted = false;

  int variant() const { return phase; }

  void startPhase() { peers.startP2p(variant()); }

  void report() {
    reports = 0;
    peers.report();
  }

public:
  Main(CkArgMsg *m) {
    numMsgs = (m->argc > 1) ? atoi(m->argv[1]) : 100;
    delete m;
    mainProxy = thisProxy;
    CkPrintf("zc_post_noleak: %d messages per phase on %d PEs in %d processes\n",
             numMsgs, CkNumPes(), CkNumNodes());
    peers = CProxy_Peer::ckNew();
    startPhase();
  }

  void p2pDone() { report(); }

  void count(int node, long registered) {
    const char *what = "p2p";
    if (registered != LONG_MIN && registered != 0)
      CkAbort("zc_post_noleak: %s with posted %s: process %d holds %ld "
              "memory registrations (expected 0)\n", what, variants[variant()].name, node, registered);
    if (registered == 0) counted = true;
    if (++reports < CkNumNodes()) return;
    CkPrintf("zc_post_noleak: %s with posted %s passed\n", what, variants[variant()].name);
    if (++phase < numVariants) {
      startPhase();
      return;
    }
    CkPrintf("zc_post_noleak: %s\n", counted ? "no registration left"
             : "registrations not counted (no CmiRegisteredBuffers); transfers checked");
    CkExit();
  }
};

class Peer : public CBase_Peer {
  char *sendBuf, *postBuf, *preregBuf;
  int variant = 0, sent = 0, acked = 0, received = 0, sourcesDone = 0, posts = 0;

  int partner() const { return (CkMyPe() + CkNumPes() / 2) % CkNumPes(); }

  // Posts the buffer for one message with this variant's modes. One message is
  // in flight to each PE at a time, so the buffer can be reused.
  void post(int n, CkNcpyBufferPost *ncpyPost) {
    const Variant &v = variants[variant];
    char *buf = v.regMode == CK_BUFFER_PREREG ? preregBuf : postBuf;
    memset(buf, 0, n);
    ncpyPost[0].regMode = v.regMode;
    ncpyPost[0].deregMode = v.deregMode;
    const int tag = posts++;
    CkMatchBuffer(ncpyPost, 0, tag);
    CkPostBuffer(buf, n, tag);
  }

  void check(const char *what, const char *data, int n, int from) {
    for (int i = 0; i < n; i++)
      if (data[i] != pattern(from, i))
        CkAbort("zc_post_noleak: %s with posted %s: PE %d got byte %d wrong from PE %d\n",
                what, variants[variant].name, CkMyPe(), i, from);
  }

  void sendNext() {
    if (sent == numMsgs) return;
    CkCallback cb(CkIndex_Peer::sourceDone(NULL), thisProxy[CkMyPe()]);
    thisProxy[partner()].p2p(CkSendBuffer(sendBuf, cb), bufSize, CkMyPe(), variant, sent++);
  }

  // A partner's first message of a phase can arrive before this PE's
  // startP2p, so the counters are reset when a phase ends, not when it starts.
  void maybeDone() {
    if (received < numMsgs || acked < numMsgs || sourcesDone < numMsgs) return;
    sent = acked = received = sourcesDone = 0;
    contribute(CkCallback(CkReductionTarget(Main, p2pDone), mainProxy));
  }

public:
  Peer() {
    sendBuf = new char[bufSize];
    postBuf = new char[bufSize];
    preregBuf = (char *)CkRdmaAlloc(bufSize);
    for (int i = 0; i < bufSize; i++) sendBuf[i] = pattern(CkMyPe(), i);
  }

  void startP2p(int v) {
    variant = v;
    sendNext();
  }

  void p2p(char *data, int n, int from, int v, int round, CkNcpyBufferPost *ncpyPost) {
    variant = v;
    post(n, ncpyPost);
  }

  void p2p(char *data, int n, int from, int v, int round) {
    check("p2p", data, n, from);
    received++;
    thisProxy[from].p2pAck();
    maybeDone();
  }

  void p2pAck() {
    acked++;
    sendNext();
    maybeDone();
  }

  void sourceDone(CkDataMsg *m) {
    delete m;
    sourcesDone++;
    maybeDone();
  }

  void report() {
    if (CkMyRank() == 0) mainProxy.count(CkMyNode(), registeredBuffers());
  }
};

#include "zc_post_noleak.def.h"
