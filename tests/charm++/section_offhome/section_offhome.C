// CkMulticast sections used from PEs other than their home PE.
//
// Main, on PE 0, builds four sections, so PE 0 is their home: one over an
// array, one over two arrays (cross-array), one over two groups, and a second
// one over the array whose proxy is a readonly ("shared"). An array map puts
// every member on a PE other than 0, and Main sets no reduction client. It
// hands the first three proxies to the user, an array element on the last
// PE, which takes them by value.
//
// A multicast carries (kind, n); every member contributes 1 with the user
// flag tag(kind, n). A client is Main::result with a tag as the callback's
// reference number, so Main sees in each result which client received it
// (the reference number) and which multicast it answers (the user flag).
// They must agree: a client set off the home PE is in place before a
// multicast sent after it from the same PE.
//
// Each round:
//  1. The user sets a new client and multicasts, for each of its three
//     sections. One member of the cross-array section, when the multicast
//     reaches it, asks the user to set that round's client again
//     (resetCross), so the client is replaced while the sub-sections'
//     results may be on their way; the result must still arrive, once.
//  2. Then each PE other than 0 in turn sets a client on the shared section
//     and multicasts to it, through the readonly proxy. All PEs of a process
//     share one copy of that proxy; each sends through its own branch of
//     the manager.
// Main starts a step when the results of the one before have arrived (and
// the user has confirmed resetCross).
//
// Before round 0 the user multicasts to the group section, which has no
// client yet; the members contribute with a callback, and the two groups'
// results must arrive as one.
//
// Closing steps, each started by the result of the one before:
//  0. the user sets a CkCallback(fn, param) client on the array section; the
//     function must run on the user's PE;
//  1. Main sets, on PE 0, a C-function client on the cross-array section,
//     which the root runs inline; inside it Main sets the next client;
//  2. the next cross-array result must reach that client;
//  3. the user sets no client (NULL) on the array section: the result goes
//     to the callback the members contribute with.
// The user also sets a client on a section proxy with no section, which does
// nothing.
//
// Options:
//  -bytes B     the array section's multicasts carry B bytes more
//  -near        the members are on PEs of PE 0's process (not PE 0); with
//               two processes the user is in the other one
//  -lbrecord    after its first three multicasts the user checks that its
//               PE recorded each for the load balancer once, with every
//               member of the (sub-)section (run with +balancer <LB>
//               +LBCommOn); the home PE's sends are not recorded as the
//               user's
//
// The run ends by CkExit from Main; reaching quiescence first means a
// result never arrived, and aborts.

#include "section_offhome.decl.h"
#include "ckmulticast.h"
#include "LBManager.h"
#include <stdlib.h>
#include <string.h>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_User userProxy;
/*readonly*/ CkGroupID mcastGid;
/*readonly*/ CProxySection_Elem sharedSec;
/*readonly*/ int rounds;
/*readonly*/ int bytes;
/*readonly*/ int lbRecord;

enum { kSingle = 0, kCross = 1, kGroup = 2, kShared = 3, kKinds = 4 };
static const char *kindName[kKinds] = {"array", "cross-array", "group", "shared"};
static const int kSizeA = 9, kSizeB = 5;
static const int kTagSpan = 10000;
// The n of the group section's multicast sent before it has a client
static const int kNoClient = kTagSpan - 1;

static inline int tag(int kind, int n) { return kind * kTagSpan + n; }

// Membership, by index in array A (two arrays for the cross-array section)
static inline bool inSingle(int i) { return i % 2 == 0; }
static inline bool inShared(int i) { return i % 2 == 1; }
static inline bool inCrossA(int i) { return i % 3 != 0; }
static inline bool inCrossB(int i) { return i >= 1; }
// The member of array A that asks for the cross-array client to be set again
static const int kResetter = 1;

static int countA(bool (*in)(int)) {
  int n = 0;
  for (int i = 0; i < kSizeA; i++) n += in(i);
  return n;
}
static int countB() {
  int n = 0;
  for (int i = 0; i < kSizeB; i++) n += inCrossB(i);
  return n;
}

struct WorkMsg : public CkMcastBaseMsg, public CMessage_WorkMsg {
  int kind, n;
  bool reset;   // the resetter asks the user to set the client again
  bool viaCb;   // contribute with a callback
  char *pad;
  WorkMsg(int k, int n_, bool reset_ = false, bool viaCb_ = false)
      : kind(k), n(n_), reset(reset_), viaCb(viaCb_) {}
};

static CkCallback clientFor(int kind, int n) {
  CkCallback cb(CkIndex_Main::result(NULL), mainProxy);
  cb.setRefnum(tag(kind, n));
  return cb;
}

// Places element i on PE 1 + (i + shift) % span: never on PE 0.
class OffHome : public CBase_OffHome {
  int span, shift;

public:
  OffHome(int span_, int shift_) : span(span_), shift(shift_) {}
  OffHome(CkMigrateMessage *m) : CBase_OffHome(m) {}
  int procNum(int, const CkArrayIndex &i) override { return 1 + (i.data()[0] + shift) % span; }
};

class Main : public CBase_Main {
  int P;
  int round = 0;
  bool userPhase = false;
  bool got[3] = {false, false, false};
  bool resetOk = false;
  int sharedPe = 0;        // the PE whose shared step is awaited, 0 if none
  int sharedN = 0;         // shared steps started
  int expect[kKinds] = {-1, -1, -1, -1};   // the n of the result awaited, per kind
  int members[kKinds] = {0, 0, 0, 0};
  CProxySection_Elem crossSec;
  CProxy_Sender senders;

  void check(CkReductionMsg *m, int kind, int n, const char *via) {
    if (m->getUserFlag() != tag(kind, n))
      CkAbort("section_offhome: %s, %s section: result with user flag %d, expected %d",
              via, kindName[kind], (int)m->getUserFlag(), tag(kind, n));
    if (m->getSize() != sizeof(int) || *(int *)m->getData() != members[kind])
      CkAbort("section_offhome: %s section, multicast %d: %d contributions, expected %d",
              kindName[kind], n, *(int *)m->getData(), members[kind]);
  }

  void startRound() {
    userPhase = true;
    resetOk = false;
    for (int k = 0; k < 3; k++) { got[k] = false; expect[k] = round; }
    // Round 0 starts when the group section's first result arrives.
    if (round > 0) userProxy[0].round(round);
  }

  void userPhaseStep() {
    if (!got[0] || !got[1] || !got[2] || !resetOk) return;
    userPhase = false;
    expect[kSingle] = expect[kCross] = expect[kGroup] = -1;
    sharedPe = 1;
    startShared();
  }

  void startShared() {
    expect[kShared] = sharedN;
    senders[sharedPe].sharedStep(sharedN);
  }

  // Closing step 1: a client the root runs inline, which sets the next client
  static void inlineClient(void *param, void *msg) { ((Main *)param)->inlineResult((CkReductionMsg *)msg); }

  void inlineResult(CkReductionMsg *m) {
    if (CkMyPe() != 0) CkAbort("section_offhome: the inline client ran on PE %d", CkMyPe());
    check(m, kCross, rounds, "inline client");
    delete m;
    CkCallback next = clientFor(kCross, rounds + 1);
    crossSec.setReductionClient(&next);
    expect[kCross] = rounds + 1;
    userProxy[0].closing(2);
  }

public:
  Main(CkArgMsg *m) {
    rounds = 10;
    bytes = 0;
    lbRecord = 0;
    bool nearHome = false;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-rounds") && i + 1 < m->argc) rounds = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-bytes") && i + 1 < m->argc) bytes = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-near")) nearHome = true;
      else if (!strcmp(m->argv[i], "-lbrecord")) lbRecord = 1;
      else CkAbort("section_offhome: unknown argument %s", m->argv[i]);
    }
    delete m;
    P = CkNumPes();
    if (P < 2) CkAbort("section_offhome: needs at least 2 PEs");
    if (rounds < 1 || rounds * (P - 1) >= kTagSpan)
      CkAbort("section_offhome: -rounds must be 1 to %d on %d PEs", (kTagSpan - 1) / (P - 1), P);
    mainProxy = thisProxy;

    // The members are on PEs 1 .. span, never on PE 0.
    int span = P - 1;
    if (nearHome) {
      if (CkNodeSize(0) < 2)
        CkPrintf("section_offhome: -near needs 2 PEs in PE 0's process; ignored\n");
      else
        span = CkNodeSize(0) - 1;
    }
    CkArrayOptions optsA(kSizeA), optsB(kSizeB);
    optsA.setMap(CProxy_OffHome::ckNew(span, 0));
    optsB.setMap(CProxy_OffHome::ckNew(span, 1));
    CProxy_Elem a = CProxy_Elem::ckNew(0, optsA), b = CProxy_Elem::ckNew(1, optsB);

    std::vector<CkArrayIndex> single, shared;
    std::vector<CkArrayID> aids = {a.ckGetArrayID(), b.ckGetArrayID()};
    std::vector<std::vector<CkArrayIndex>> cross(2);
    for (int i = 0; i < kSizeA; i++) {
      if (inSingle(i)) single.push_back(CkArrayIndex1D(i));
      if (inShared(i)) shared.push_back(CkArrayIndex1D(i));
      if (inCrossA(i)) cross[0].push_back(CkArrayIndex1D(i));
    }
    for (int i = 0; i < kSizeB; i++)
      if (inCrossB(i)) cross[1].push_back(CkArrayIndex1D(i));
    members[kSingle] = single.size();
    members[kShared] = shared.size();
    members[kCross] = cross[0].size() + cross[1].size();
    members[kGroup] = 2 * span;

    CProxySection_Elem singleSec = CProxySection_Elem::ckNew(a.ckGetArrayID(), single);
    crossSec = CProxySection_Elem(aids, cross);
    sharedSec = CProxySection_Elem::ckNew(a.ckGetArrayID(), shared);

    mcastGid = CProxy_CkMulticastMgr::ckNew();
    std::vector<int> pes;
    for (int pe = 1; pe <= span; pe++) pes.push_back(pe);
    // One section over the same PEs of two groups
    const CkGroupID gids[2] = {CProxy_Grp::ckNew(), CProxy_Grp::ckNew()};
    const int *elems[2] = {pes.data(), pes.data()};
    const int nElems[2] = {span, span};
    CProxySection_Grp grpSec(2, gids, elems, nElems);
    grpSec.ckSectionDelegate(CProxy_CkMulticastMgr(mcastGid).ckLocalBranch());

    senders = CProxy_Sender::ckNew();
    userProxy = CProxy_User::ckNew();
    userProxy[0].insert(P - 1);
    userProxy.doneInserting();
    userProxy[0].take(singleSec, crossSec, grpSec);
    CkStartQD(CkCallback(CkIndex_Main::quiescent(), thisProxy));
    startRound();
  }

  // A client set off the home PE: the reference number is the client's tag.
  void result(CkReductionMsg *m) {
    int ref = CkGetRefNum(m);
    int kind = ref / kTagSpan, n = ref % kTagSpan;
    if (kind < 0 || kind >= kKinds)
      CkAbort("section_offhome: result with reference number %d", ref);
    if (m->getUserFlag() != ref)
      CkAbort("section_offhome: %s section: the result of the multicast with tag %d went to "
              "the client with tag %d", kindName[kind], (int)m->getUserFlag(), ref);
    if (n != expect[kind])
      CkAbort("section_offhome: %s section: a result of multicast %d, awaited %d (-1: none)",
              kindName[kind], n, expect[kind]);
    check(m, kind, n, "client");
    delete m;
    expect[kind] = -1;

    if (userPhase) {
      got[kind] = true;
      userPhaseStep();
    } else if (kind == kShared) {
      sharedN++;
      if (++sharedPe < P) { startShared(); return; }
      sharedPe = 0;
      if (++round < rounds) { startRound(); return; }
      expect[kSingle] = rounds;
      userProxy[0].closing(0);
    } else if (kind == kSingle) {   // closing step 0 done; step 1
      CkCallback cb(inlineClient, this);
      crossSec.setReductionClient(&cb);
      userProxy[0].closing(1);
    } else {                        // closing step 2 done; step 3
      userProxy[0].closing(3);
    }
  }

  void resetDone(int r) {
    if (!userPhase || r != round || resetOk)
      CkAbort("section_offhome: resetDone(%d) in round %d", r, round);
    resetOk = true;
    userPhaseStep();
  }

  // No client, so the callback of the contributions: the group section
  // before round 0, and closing step 3
  void fromContribution(CkReductionMsg *m) {
    if (m->getUserFlag() == tag(kGroup, kNoClient)) {
      check(m, kGroup, kNoClient, "contribution callback");
      delete m;
      userProxy[0].round(0);
      return;
    }
    check(m, kSingle, rounds + 1, "contribution callback");
    delete m;
    CkPrintf("section_offhome: %d rounds, %d shared steps and the closing steps passed\n",
             rounds, sharedN);
    CkExit();
  }

  void quiescent() {
    CkAbort("section_offhome: quiescence in round %d (awaiting array %d, cross-array %d, "
            "group %d, shared %d from PE %d; -1: none): a result did not arrive",
            round, expect[kSingle], expect[kCross], expect[kGroup], expect[kShared], sharedPe);
  }
};

class Elem : public CBase_Elem {
  int arrayNum;
  // Kept across multicasts: a cookie carries the section's reduction number
  CkSectionInfo cookie[kKinds];

public:
  Elem(int a) : arrayNum(a) {}
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}

  void work(WorkMsg *m) {
    int kind = m->kind, n = m->n, one = 1;
    bool viaCb = m->viaCb;
    if (m->reset && arrayNum == 0 && thisIndex == kResetter) userProxy[0].resetCross(n);
    CkGetSectionInfo(cookie[kind], m);
    delete m;
    if (viaCb)
      CProxySection_Elem::contribute(sizeof(int), &one, CkReduction::sum_int, cookie[kind],
                                     CkCallback(CkIndex_Main::fromContribution(NULL), mainProxy),
                                     tag(kind, n));
    else
      CProxySection_Elem::contribute(sizeof(int), &one, CkReduction::sum_int, cookie[kind],
                                     tag(kind, n));
  }
};

class Grp : public CBase_Grp {
  CkSectionInfo cookie;

public:
  Grp() {}

  void work(WorkMsg *m) {
    if (CkMyPe() == 0) CkAbort("section_offhome: the group branch on PE 0 is not a member");
    int n = m->n, one = 1;
    bool viaCb = m->viaCb;
    CkGetSectionInfo(cookie, m);
    delete m;
    CkMulticastMgr *mg = CProxy_CkMulticastMgr(mcastGid).ckLocalBranch();
    if (viaCb)
      mg->contribute(sizeof(int), &one, CkReduction::sum_int, cookie,
                     CkCallback(CkIndex_Main::fromContribution(NULL), mainProxy), tag(kGroup, n));
    else
      mg->contribute(sizeof(int), &one, CkReduction::sum_int, cookie, tag(kGroup, n));
  }
};

// One branch per PE: sets a client and multicasts through the readonly proxy.
class Sender : public CBase_Sender {
public:
  Sender() {}

  void sharedStep(int n) {
    if (sharedSec.ckGetSectionInfo().get_pe() == CkMyPe())
      CkAbort("section_offhome: shared step on the section's home PE %d", CkMyPe());
    CkCallback cb = clientFor(kShared, n);
    sharedSec.setReductionClient(&cb);
    sharedSec.work(new (0) WorkMsg(kShared, n));
  }
};

// The CkCallback(fn, param) client: runs on the PE that made the callback.
// param is that PE's number plus 1.
static void cfnClient(void *param, void *msg) {
  int pe = (int)(intptr_t)param - 1;
  if (CkMyPe() != pe)
    CkAbort("section_offhome: the C-function client ran on PE %d, not on the user's PE %d",
            CkMyPe(), pe);
  CkSetRefNum(msg, tag(kSingle, rounds));
  mainProxy.result((CkReductionMsg *)msg);
}

class User : public CBase_User {
  CProxySection_Elem single, cross;
  CProxySection_Grp grp;

  CkMulticastMgr *mgr() { return CProxy_CkMulticastMgr(mcastGid).ckLocalBranch(); }

  // This PE recorded the three array multicasts just sent, each once and with
  // all its members: the array section and the two sub-sections.
  void checkLbRecords() {
#if CMK_LBDB_ON
    LBManager *lb = LBManagerObj();
    if (!lb->CollectingCommStats())
      CkAbort("section_offhome: -lbrecord needs +balancer <LB> +LBCommOn");
    CkLocMgr *loc = CProxy_ArrayBase(thisArrayID).ckLocMgr();
    CmiUInt8 me = loc->lbObjID(loc->lookupID(CkArrayIndex1D(thisIndex)));
    std::vector<LDCommData> comm(lb->GetCommDataSz());
    lb->GetCommData(comm.data());
    int want[3] = {countA(inSingle), countA(inCrossA), countB()};
    int found = 0;
    for (LDCommData &c : comm) {
      if (c.recv_type() != LD_OBJLIST_MSG || c.from_proc() || c.sender.objID() != me) continue;
      int len;
      c.receiver.get_destObjs(len);
      int k = 0;
      while (k < 3 && want[k] != len) k++;
      if (k == 3 || c.messages != 1)
        CkAbort("section_offhome: a multicast record with %d members and %d messages",
                len, c.messages);
      want[k] = -1;
      found++;
    }
    if (found != 3)
      CkAbort("section_offhome: PE %d has %d multicast records from the user, expected 3",
              CkMyPe(), found);
    CkPrintf("section_offhome: the user's PE recorded its 3 array multicasts\n");
#endif
  }

public:
  User() {}
  User(CkMigrateMessage *m) : CBase_User(m) {}

  // By value: the copies must keep the delegation.
  void take(CProxySection_Elem single_, CProxySection_Elem cross_, CProxySection_Grp grp_) {
    single = single_; cross = cross_;
    CProxySection_Grp copy(grp_);
    grp = copy;
    if (!grp.ckIsDelegated()) CkAbort("section_offhome: the group section proxy is not delegated");
    if (single.ckGetSectionInfo().get_pe() == CkMyPe())
      CkAbort("section_offhome: the user is on the sections' home PE %d", CkMyPe());
    // A proxy with no section: nothing to set.
    CProxySection_Grp none;
    CkCallback cb(CkCallback::ignore);
    mgr()->setReductionClient(none, &cb);
    // Main starts round 0 when this result arrives.
    grp.work(new (0) WorkMsg(kGroup, kNoClient, false, true));
  }

  void round(int r) {
    CkCallback cb = clientFor(kSingle, r);
    single.setReductionClient(&cb);
    single.work(new (bytes) WorkMsg(kSingle, r));
    cb = clientFor(kCross, r);
    cross.setReductionClient(&cb);
    cross.work(new (0) WorkMsg(kCross, r, true));
    cb = clientFor(kGroup, r);
    mgr()->setReductionClient(grp, &cb);
    grp.work(new (0) WorkMsg(kGroup, r));
    if (lbRecord && r == 0) checkLbRecords();
  }

  // From the resetter, while round r's cross-array reduction is under way
  void resetCross(int r) {
    CkCallback cb = clientFor(kCross, r);
    cross.setReductionClient(&cb);
    mainProxy.resetDone(r);
  }

  void closing(int step) {
    if (step == 0) {
      CkCallback cb(cfnClient, (void *)(intptr_t)(CkMyPe() + 1));
      single.setReductionClient(&cb);
      single.work(new (bytes) WorkMsg(kSingle, rounds));
    } else if (step == 1) {
      cross.work(new (0) WorkMsg(kCross, rounds));
    } else if (step == 2) {
      cross.work(new (0) WorkMsg(kCross, rounds + 1));
    } else {
      single.setReductionClient(NULL);
      single.work(new (bytes) WorkMsg(kSingle, rounds + 1, false, true));
    }
  }
};

#include "section_offhome.def.h"
