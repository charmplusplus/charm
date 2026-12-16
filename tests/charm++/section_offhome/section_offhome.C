// CkMulticast sections used from a PE other than their home PE.
//
// Main, on PE 0, builds three sections, so PE 0 is their home: one over an
// array, one over two arrays (cross-array) and one over a group. No member is
// on PE 0, and Main sets no reduction client. It hands the three proxies to
// the user, an array element on the last PE.
//
// Each round the user, for each section, sets a new reduction client and then
// multicasts work(kind, round); every member contributes 1 with the user flag
// tag(kind, round). The client of a round is Main::result with tag(kind,
// round) as the callback's reference number, so Main sees in each result
// which client received it (the reference number) and which multicast it
// answers (the user flag). They must agree: a client set off the home PE is
// in place before a multicast sent after it from the same PE. Main starts
// the next round when the three results of a round have arrived.
//
// After the last round the user sets, on the array section, first a
// CkCallback(fn, param) client, whose function must run on the user's PE,
// and then no client (NULL), where the result must go to the callback the
// members contribute with. It also sets a client on a section proxy with no
// section, which does nothing.
//
// -backlog K: before each round the user sends K messages for an ordinary
// entry method to PE 0, so that PE 0 has ordinary messages queued when the
// client and the multicast arrive. It makes no difference to what the run
// must do.
//
// The run ends by CkExit from Main; reaching quiescence first means a
// reduction never completed, and aborts.

#include "section_offhome.decl.h"
#include "ckmulticast.h"
#include <stdlib.h>
#include <string.h>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CkGroupID mcastGid;
/*readonly*/ int rounds;
/*readonly*/ int backlog;

enum { kSingle = 0, kCross = 1, kGroup = 2, kKinds = 3 };
static const char *kindName[kKinds] = {"array", "cross-array", "group"};
static const int kSizeA = 9, kSizeB = 5;

// Rounds rounds and rounds + 1 are the two closing steps on the array section.
static inline int tag(int kind, int round) { return kind * 1000 + round; }

static inline bool inSingle(int i) { return i % 2 == 0; }
static inline bool inCrossA(int i) { return i % 3 != 0; }
static inline bool inCrossB(int i) { return i >= 1; }

struct WorkMsg : public CkMcastBaseMsg, public CMessage_WorkMsg {
  int kind, round;
  WorkMsg(int k, int r) : kind(k), round(r) {}
};

class Main : public CBase_Main {
  int round = 0;
  bool got[kKinds] = {false, false, false};
  int members[kKinds] = {0, 0, 0};
  CProxy_User user;

  void check(CkReductionMsg *m, int kind, int r, const char *via) {
    if (m->getUserFlag() != tag(kind, r))
      CkAbort("section_offhome: round %d, %s: result with user flag %d, expected %d",
              r, via, (int)m->getUserFlag(), tag(kind, r));
    if (m->getSize() != sizeof(int) || *(int *)m->getData() != members[kind])
      CkAbort("section_offhome: round %d, %s section: %d contributions, expected %d",
              r, kindName[kind], *(int *)m->getData(), members[kind]);
  }

public:
  Main(CkArgMsg *m) {
    rounds = 10;
    backlog = 0;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-rounds") && i + 1 < m->argc) rounds = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-backlog") && i + 1 < m->argc) backlog = atoi(m->argv[++i]);
      else CkAbort("section_offhome: unknown argument %s", m->argv[i]);
    }
    delete m;
    if (rounds < 1 || rounds > 900) CkAbort("section_offhome: -rounds must be 1 to 900");
    const int P = CkNumPes();
    if (P < 2) CkAbort("section_offhome: needs at least 2 PEs");
    mainProxy = thisProxy;

    // Every member is on a PE other than 0.
    CProxy_Elem a = CProxy_Elem::ckNew(), b = CProxy_Elem::ckNew();
    for (int i = 0; i < kSizeA; i++) a[i].insert(1 + i % (P - 1));
    for (int i = 0; i < kSizeB; i++) b[i].insert(1 + (i + 1) % (P - 1));
    a.doneInserting();
    b.doneInserting();

    std::vector<CkArrayIndex> single;
    std::vector<CkArrayID> aids = {a.ckGetArrayID(), b.ckGetArrayID()};
    std::vector<std::vector<CkArrayIndex>> cross(2);
    for (int i = 0; i < kSizeA; i++) {
      if (inSingle(i)) single.push_back(CkArrayIndex1D(i));
      if (inCrossA(i)) cross[0].push_back(CkArrayIndex1D(i));
    }
    for (int i = 0; i < kSizeB; i++)
      if (inCrossB(i)) cross[1].push_back(CkArrayIndex1D(i));
    members[kSingle] = single.size();
    members[kCross] = cross[0].size() + cross[1].size();
    members[kGroup] = P - 1;

    CProxySection_Elem singleSec = CProxySection_Elem::ckNew(a.ckGetArrayID(), single);
    CProxySection_Elem crossSec(aids, cross);

    mcastGid = CProxy_CkMulticastMgr::ckNew();
    CProxy_Grp grp = CProxy_Grp::ckNew();
    std::vector<int> pes;
    for (int pe = 1; pe < P; pe++) pes.push_back(pe);
    CProxySection_Grp grpSec(grp.ckGetGroupID(), pes.data(), (int)pes.size());
    grpSec.ckSectionDelegate(CProxy_CkMulticastMgr(mcastGid).ckLocalBranch());

    user = CProxy_User::ckNew();
    user[0].insert(P - 1);
    user.doneInserting();
    user[0].take(singleSec, crossSec, grpSec);
    CkStartQD(CkCallback(CkIndex_Main::quiescent(), thisProxy));
  }

  // The client the user set: the reference number is the client's tag.
  void result(CkReductionMsg *m) {
    int ref = CkGetRefNum(m);
    int kind = ref / 1000, r = ref % 1000;
    if (kind < 0 || kind >= kKinds)
      CkAbort("section_offhome: result with reference number %d", ref);
    if (r != round || m->getUserFlag() != tag(kind, round))
      CkAbort("section_offhome: %s section: the result of the multicast with tag %d went to "
              "the client set in round %d; Main is in round %d",
              kindName[kind], (int)m->getUserFlag(), r, round);
    check(m, kind, round, "client");
    delete m;
    if (round >= rounds) {   // closing step 1: the CkCallback(fn, param) client
      user[0].round(++round);
      return;
    }
    if (got[kind])
      CkAbort("section_offhome: round %d: two results for the %s section", round, kindName[kind]);
    got[kind] = true;
    for (int k = 0; k < kKinds; k++)
      if (!got[k]) return;
    for (int k = 0; k < kKinds; k++) got[k] = false;
    user[0].round(++round);
  }

  // Closing step 2: no client, so the callback of the contributions
  void fromContribution(CkReductionMsg *m) {
    if (round != rounds + 1)
      CkAbort("section_offhome: round %d: a result went to the callback of the contributions "
              "while a client was set", round);
    check(m, kSingle, round, "contribution callback");
    delete m;
    CkPrintf("section_offhome: %d rounds and the closing steps passed\n", rounds);
    CkExit();
  }

  void noop() {}

  void quiescent() {
    CkAbort("section_offhome: quiescence in round %d: a reduction did not complete", round);
  }
};

class Elem : public CBase_Elem {
  // Kept across rounds: a cookie carries the section's reduction number
  CkSectionInfo cookie[2];

public:
  Elem() {}
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}

  void work(WorkMsg *m) {
    int kind = m->kind, r = m->round, one = 1;
    CkGetSectionInfo(cookie[kind], m);
    delete m;
    if (r == rounds + 1)
      CProxySection_Elem::contribute(sizeof(int), &one, CkReduction::sum_int, cookie[kind],
                                     CkCallback(CkIndex_Main::fromContribution(NULL), mainProxy),
                                     tag(kind, r));
    else
      CProxySection_Elem::contribute(sizeof(int), &one, CkReduction::sum_int, cookie[kind],
                                     tag(kind, r));
  }
};

class Grp : public CBase_Grp {
  CkSectionInfo cookie;

public:
  Grp() {}

  void work(WorkMsg *m) {
    if (CkMyPe() == 0) CkAbort("section_offhome: the group branch on PE 0 is not a member");
    int r = m->round, one = 1;
    CkGetSectionInfo(cookie, m);
    delete m;
    CProxy_CkMulticastMgr(mcastGid).ckLocalBranch()->contribute(
        sizeof(int), &one, CkReduction::sum_int, cookie, tag(kGroup, r));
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

public:
  User() {}
  User(CkMigrateMessage *m) : CBase_User(m) {}

  // By reference and assigned: copy construction of a group section proxy
  // does not keep its delegation.
  void take(const CProxySection_Elem &single_, const CProxySection_Elem &cross_,
            const CProxySection_Grp &grp_) {
    single = single_; cross = cross_; grp = grp_;
    if (!grp.ckIsDelegated()) CkAbort("section_offhome: the group section proxy is not delegated");
    if (single.ckGetSectionInfo().get_pe() == CkMyPe())
      CkAbort("section_offhome: the user is on the sections' home PE %d", CkMyPe());
    // A proxy with no section: nothing to set.
    CProxySection_Grp none;
    CkCallback cb(CkCallback::ignore);
    CProxy_CkMulticastMgr(mcastGid).ckLocalBranch()->setReductionClient(none, &cb);
    round(0);
  }

  void round(int r) {
    for (int i = 0; i < backlog; i++) mainProxy.noop();
    if (r == rounds) {
      CkCallback cb(cfnClient, (void *)(intptr_t)(CkMyPe() + 1));
      single.setReductionClient(&cb);
      single.work(new WorkMsg(kSingle, r));
      return;
    }
    if (r == rounds + 1) {
      single.setReductionClient(NULL);
      single.work(new WorkMsg(kSingle, r));
      return;
    }
    // The manager copies the callback.
    for (int kind = 0; kind < kKinds; kind++) {
      CkCallback cb(CkIndex_Main::result(NULL), mainProxy);
      cb.setRefnum(tag(kind, r));
      if (kind == kSingle) {
        single.setReductionClient(&cb);
        single.work(new WorkMsg(kind, r));
      } else if (kind == kCross) {
        cross.setReductionClient(&cb);
        cross.work(new WorkMsg(kind, r));
      } else {
        CProxy_CkMulticastMgr(mcastGid).ckLocalBranch()->setReductionClient(grp, &cb);
        grp.work(new WorkMsg(kind, r));
      }
    }
  }
};

#include "section_offhome.def.h"
