// A nocopypost message that demand-creates its receiver.
//
// Array B is bound to array A and never inserted. A[i] sends B[i].recv with a
// nocopypost parameter from A[i]'s own PE. The shared location manager knows
// the id's location (the sibling's), but B[i] does not exist, so the message
// goes through CkArray::recvMsg and deliverInline, which demand-creates B[i]
// and hands the message to CkArray::deliverToElement. That first delivery is
// the post delivery (CMK_ZC_P2P_RECV_MSG): the generated wrapper calls the
// post entry, and CkRdmaIssueRgets retypes the same message and enqueues it
// (memcpy and CMA) or keeps it for the completion of the get (RDMA). The
// message must not be freed after the wrapper returns. Before the fix,
// deliverToElement freed it as a nokeep message (doFree = true), so the later
// regular delivery read freed memory: a crash, a double free, or wrong data.
//
// Every later round goes to the existing B[i] through the normal path; they
// check that the element and the data stay right after the first delivery.
//
// With -next, A[i] sends to B[(i+1) % elements] instead, so the message that
// demand-creates B[i+1] comes from another PE, and in two processes from the
// other process for some i. Main then waits for quiescence after inserting A
// before the first send: without the wait, a demand-created bound element can
// be placed away from its partner (#4485).
//
//   ./zc_post_demand [-next] [elements, default 8] [rounds, default 3] [doubles, default 4096]
#include "zc_post_demand.decl.h"
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_A aProxy;
/*readonly*/ CProxy_B bProxy;
/*readonly*/ int nElems;
/*readonly*/ int nRounds;
/*readonly*/ int bufLen;
/*readonly*/ int shift;  // A[i] sends to B[(i + shift) % nElems]

static double value(int idx, int round, int k) { return idx * 1000003.0 + round * 1009.0 + k; }

class Main : public CBase_Main {
  std::vector<int> seen;
  int finished = 0;
public:
  Main(CkArgMsg *m) {
    shift = CmiGetArgFlagDesc(m->argv, "-next", "A[i] sends to B[i+1]") ? 1 : 0;
    const int argc = CmiGetArgc(m->argv);
    nElems = argc > 1 ? atoi(m->argv[1]) : 8;
    nRounds = argc > 2 ? atoi(m->argv[2]) : 3;
    bufLen = argc > 3 ? atoi(m->argv[3]) : 4096;
    delete m;
    mainProxy = thisProxy;
    CkPrintf("zc_post_demand: %d elements, %d rounds, %d doubles, %d PEs, A[i] sends to B[i+%d]\n",
             nElems, nRounds, bufLen, CkNumPes(), shift);

    aProxy = CProxy_A::ckNew(CkArrayOptions());
    for (int i = 0; i < nElems; i++) aProxy[i].insert(i % CkNumPes());
    aProxy.doneInserting();

    CkArrayOptions bopts;
    bopts.bindTo(aProxy);
    bProxy = CProxy_B::ckNew(bopts);
    seen.assign(nElems, 0);
    if (shift == 0)
      aProxy.go();
    else  // until #4485 is fixed: every location is known before B's first message
      CkStartQD(CkCallback(CkIndex_Main::start(), thisProxy));
  }

  void start() { aProxy.go(); }

  void done(int idx, int pe, int rounds) {
    if (idx < 0 || idx >= nElems || seen[idx]++)
      CkAbort("zc_post_demand: unexpected done from B[%d]\n", idx);
    if (pe != idx % CkNumPes() || rounds != nRounds)
      CkAbort("zc_post_demand: B[%d] on PE %d after %d rounds (expected PE %d, %d rounds)\n",
              idx, pe, rounds, idx % CkNumPes(), nRounds);
    if (++finished == nElems) {
      CkPrintf("zc_post_demand: all %d demand-created elements received %d rounds; passed\n",
               nElems, nRounds);
      CkExit();
    }
  }
};

class A : public CBase_A {
  std::vector<double> src;
  int round = 0, sources = 0, acks = 0;

  void sendRound() {
    for (int k = 0; k < bufLen; k++) src[k] = value((thisIndex + shift) % nElems, round, k);
    CkCallback cb(CkIndex_A::sent(nullptr), thisProxy[thisIndex]);
    bProxy[(thisIndex + shift) % nElems].recv(round, bufLen, CkSendBuffer(src.data(), cb));
  }
  void next() {
    // The source buffer is reused only after its transfer finished and the
    // receiver checked the round.
    if (sources == round + 1 && acks == round + 1 && ++round < nRounds) sendRound();
  }
public:
  A() : src(bufLen) {}
  void go() { sendRound(); }
  void sent(CkDataMsg *m) { delete m; sources++; next(); }
  void ack() { acks++; next(); }
};

static int senderOf(int b) { return (b - shift + nElems) % nElems; }

class B : public CBase_B {
  std::vector<double> dst;
  int expect = 0;
public:
  B() : dst(bufLen) {
    if (CkMyPe() != thisIndex % CkNumPes())
      CkAbort("zc_post_demand: B[%d] demand-created on PE %d, not with its sibling on PE %d\n",
              thisIndex, CkMyPe(), thisIndex % CkNumPes());
  }

  // Post entry: the data lands in dst.
  void recv(int &round, int &n, double *&d, CkNcpyBufferPost *ncpyPost) {
    if (round != expect || n != bufLen)
      CkAbort("zc_post_demand: B[%d] post entry got round %d n %d (expected %d, %d)\n",
              thisIndex, round, n, expect, bufLen);
    std::fill(dst.begin(), dst.end(), -1.0);
    d = dst.data();
  }

  void recv(int round, int n, double *d) {
    if (round != expect || n != bufLen || d != dst.data())
      CkAbort("zc_post_demand: B[%d] got round %d n %d at %p (expected %d, %d, %p)\n",
              thisIndex, round, n, (void *)d, expect, bufLen, (void *)dst.data());
    for (int k = 0; k < n; k++)
      if (d[k] != value(thisIndex, round, k))
        CkAbort("zc_post_demand: B[%d] round %d: element %d is %g, expected %g\n",
                thisIndex, round, k, d[k], value(thisIndex, round, k));
    expect++;
    aProxy[senderOf(thisIndex)].ack();
    if (expect == nRounds) mainProxy.done(thisIndex, CkMyPe(), expect);
  }
};

#include "zc_post_demand.def.h"
