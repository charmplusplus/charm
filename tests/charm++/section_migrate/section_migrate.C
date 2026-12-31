// CkMulticast array section whose members, and the element that owns the
// section proxy (the root), migrate during the run.
//
// Element 0 owns the section proxy, built once over the indices i with
// i % 3 != 2 (element 0 is a member). Each round:
//   - element 0 multicasts work(round) to the section;
//   - each member checks that the round is the next one it expects (so a
//     duplicate, a stale or a missing delivery is caught) and contributes two
//     section reductions with the cookie from that message: sum_int of
//     {index, 1, round} and max_int of {index, round};
//   - main receives both results through the reduction client that element 0
//     set with setReductionClient, and checks their values and their
//     reduction numbers (2*round and 2*round+1, so the numbering continues
//     across resetSection);
//   - after both results arrive, every element migrates, by migrateMe
//     (default) or by AtSync load balancing (-lb, run with +balancer
//     RotateLB), and the next round starts once the migration is complete.
// The section's root stays on the PE where element 0 built the section; from
// its other PEs element 0's multicasts go through that PE. When element 0
// unpacks on a new PE it calls resetSection, which does nothing now, and sets
// the reduction client again, which reaches the root's PE by a message.
//
// By default the section is delegated by hand to a CkMulticastMgr made by main
// (the manual's "manual delegation"); -auto uses the array's own manager,
// which every section proxy of the array is delegated to when it is created.
//
// With -inflight, the odd rounds instead migrate while their multicast and
// contributions are in flight: with migrateMe the members other than element 0
// move (-root moves element 0 too), with -lb every element moves. Between
// rounds element 0 then moves only after a whole round has gone through its
// current tree, the only point at which the program knows that tree is ready.
//
// With -inlineclient (needs -stillroot), the reduction client is a C function,
// which CkCallback::send calls inside the root's reduceFragment. The members
// contribute the sum, move, and then contribute the max; the client of the max
// multicasts the next round from inside the reduction, so after a move the
// root rebuilds its tree before recvRedMsg advances the reduction number.
//
// With -copy, element 0 hands a copy of the section proxy to a group branch
// on every PE before the first round, and in every round each branch
// multicasts copyWork(round) through its copy while the tree is rebuilt and
// element 0 moves. One copy is on the PE where the section was created, the
// others are not. In every round element 0 also hands each branch a fresh
// copy, made on its current PE, and the branch multicasts through it once.
// Each member checks that it gets every round's copyWork from every PE
// exactly once through each kind of copy.
//
// Options:
//   -lb        migrate by AtSync load balancing instead of migrateMe
//   -inflight  odd rounds migrate in flight (see above)
//   -root      with -inflight and migrateMe, element 0 also moves in flight
//   -stillroot with migrateMe, element 0 never moves, so the root keeps its
//              tree and rebuilds it after members have moved
//   -double    element 0 migrates twice in a row (migrateMe: it sends itself
//              a second hop from ckJustMigrated; -lb: two load balancing steps
//              back to back), before its new tree can finish setting up
//   -every     with -inflight, every round migrates in flight
//   -auto      use the array's automatic section delegation
//   -inlineclient  C-function reduction client that multicasts the next round
//   -copy      every PE also multicasts through copies of the section proxy
//   -unbounded create an unbounded array (hashed object IDs) placed off PE 0
//   -early     with -unbounded, build the section before inserting remote elements
//   -r R       rounds (default 12)     -n N   elements (default 24)
//
// At the end each element checks how many work messages it received (rounds
// for a member, 0 otherwise) and main checks the member count.
// A watchdog aborts the run after 20 s without progress.

#include "section_migrate.decl.h"
#include "ckmulticast.h"
#include "LBManager.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unordered_set>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Elem elemProxy;
/*readonly*/ CkGroupID mcastGid;
/*readonly*/ int numElems;
/*readonly*/ int useLB;
/*readonly*/ int rootHops;
/*readonly*/ int autoDelegate;
/*readonly*/ int numRounds;
/*readonly*/ int inlineClient;
/*readonly*/ int useCopies;
/*readonly*/ CProxy_Copier copierProxy;

static const double kWatchdogSecs = 20.0;

// copyWork sources of a round: the round-0 copy and the fresh copy on each PE.
static inline int numSources() { return 2 * CkNumPes(); }
static inline int freshSource(int pe) { return CkNumPes() + pe; }

static inline bool isMember(int i) { return i % 3 != 2; }

static inline unsigned long long mix64(unsigned long long z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

struct WorkMsg : public CkMcastBaseMsg, public CMessage_WorkMsg {
  int round;
  int src;  // copyWork: which copy of the proxy sent it (numSources)
  WorkMsg(int r, int s = -1) : round(r), src(s) {}
};

static void watchdogFire(void*, double) { mainProxy.checkProgress(); }

// Checks a result of round r: its reduction number (2*r or 2*r+1, not yet in
// seen, the bits of the ones that arrived) and its value.
static void checkResult(int round, int seen, CkReductionMsg* m) {
  int memberCount = 0, sumIdx = 0, maxIdx = -1;
  for (int i = 0; i < numElems; i++)
    if (isMember(i)) { memberCount++; sumIdx += i; maxIdx = i; }
  int redNo = m->getRedNo();
  int kind = redNo % 2;
  int* v = (int*)m->getData();
  int n = m->getSize() / sizeof(int);
  if (redNo / 2 != round || (seen & (1 << kind)))
    CkAbort("section_migrate: round %d got reduction number %d (already seen "
            "0x%x); expected %d or %d once each", round, redNo, seen,
            2 * round, 2 * round + 1);
  if (kind == 0) {
    if (n != 3 || v[0] != sumIdx || v[1] != memberCount || v[2] != memberCount * round)
      CkAbort("section_migrate: round %d sum: got {%d,%d,%d}, expected {%d,%d,%d}",
              round, v[0], v[1], v[2], sumIdx, memberCount, memberCount * round);
  } else {
    if (n != 2 || v[0] != maxIdx || v[1] != round)
      CkAbort("section_migrate: round %d max: got {%d,%d}, expected {%d,%d}",
              round, v[0], v[1], maxIdx, round);
  }
}

class Elem;
static void inlineClientFn(void* root, void* msg);

// setReductionClient copies the callback.
static CkCallback client(Elem* root) {
  if (inlineClient) return CkCallback(inlineClientFn, root);
  return CkCallback(CkIndex_Main::redDone(NULL), mainProxy);
}

class Main : public CBase_Main {
  bool inflight = false;
  bool every = false;
  bool rootInFlight = false;
  bool stillRoot = false;
  bool unbounded = false;
  bool earlySection = false;
  bool needComm = false;  // -comm: the run must record communication
  int round = 0;
  int redSeen = 0;      // bit k: reduction 2*round+k arrived
  bool migDone = false;
  int syncsLeft = 0;
  int memberCount = 0;
  int roundsDone = 0;   // -inlineclient: rounds whose max reduction arrived
  double lastProgress;

  void progress() { lastProgress = CkWallTimer(); }

  bool inFlightRound() { return inflight && (every || round % 2 == 1); }

  void triggerMigration(bool inFlight) {
    migDone = false;
    if (useLB) {
      syncsLeft = rootHops;
      elemProxy.doSync();
    } else {
      elemProxy.hop(round, stillRoot || (inFlight && !rootInFlight));
      CkStartQD(CkCallback(CkIndex_Main::qdDone(), thisProxy));
    }
  }

  void maybeNext() {
    if (redSeen != 3 || !migDone) return;
    round++;
    thisProxy.startRound();
  }

public:
  Main(CkArgMsg* m) {
    numElems = 24;
    useLB = 0;
    rootHops = 1;
    autoDelegate = 0;
    numRounds = 12;
    inlineClient = 0;
    useCopies = 0;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-lb")) useLB = 1;
      else if (!strcmp(m->argv[i], "-inflight")) inflight = true;
      else if (!strcmp(m->argv[i], "-double")) rootHops = 2;
      else if (!strcmp(m->argv[i], "-every")) every = true;
      else if (!strcmp(m->argv[i], "-root")) rootInFlight = true;
      else if (!strcmp(m->argv[i], "-stillroot")) stillRoot = true;
      else if (!strcmp(m->argv[i], "-auto")) autoDelegate = 1;
      else if (!strcmp(m->argv[i], "-unbounded")) unbounded = true;
      else if (!strcmp(m->argv[i], "-early")) earlySection = true;
      else if (!strcmp(m->argv[i], "-inlineclient")) inlineClient = 1;
      else if (!strcmp(m->argv[i], "-copy")) useCopies = 1;
      else if (!strcmp(m->argv[i], "-comm")) needComm = true;
      else if (!strcmp(m->argv[i], "-r") && i + 1 < m->argc) numRounds = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-n") && i + 1 < m->argc) numElems = atoi(m->argv[++i]);
      else CkAbort("section_migrate: unknown argument %s", m->argv[i]);
    }
    delete m;
    if (inlineClient && (!stillRoot || useLB || inflight))
      CkAbort("section_migrate: -inlineclient needs -stillroot, without -lb or -inflight");
    if (useCopies && inlineClient)
      CkAbort("section_migrate: -copy does not work with -inlineclient");
    for (int i = 0; i < numElems; i++)
      if (isMember(i)) memberCount++;
    CkPrintf("section_migrate: %d PEs, %d processes, %d elements (%d members), "
             "%d rounds, %s%s%s%s, %s delegation%s%s%s%s\n", CkNumPes(), CkNumNodes(),
             numElems, memberCount, numRounds, useLB ? "AtSync LB" : "migrateMe",
             inflight ? (every ? ", in flight every round" : ", in flight in odd rounds") : "",
             rootInFlight ? " including the root" : stillRoot ? ", root stays" : "",
             rootHops == 2 ? ", root hops twice" : "",
             autoDelegate ? "automatic" : "manual",
             unbounded ? ", unbounded" : "",
             earlySection ? ", early section" : "",
             inlineClient ? ", inline client" : "",
             useCopies ? ", proxy copies" : "");
    mainProxy = thisProxy;
    if (useCopies) copierProxy = CProxy_Copier::ckNew();
    mcastGid = CProxy_CkMulticastMgr::ckNew(2);
    if (unbounded) {
      elemProxy = CProxy_Elem::ckNew(CkArrayOptions());
      elemProxy[0].insert(0);
      if (!earlySection) {
        for (int i = 1; i < numElems; i++) {
          int pe = (CkNumPes() > 1) ? 1 + ((i - 1) % (CkNumPes() - 1)) : 0;
          elemProxy[i].insert(pe);
        }
        elemProxy.doneInserting();
      }
    } else {
      elemProxy = CProxy_Elem::ckNew(numElems);
    }
    progress();
    CcdCallFnAfter(watchdogFire, NULL, 1000);
    CkStartQD(CkCallback(CkIndex_Main::setup(), thisProxy));
  }

  void setup() {
#if CMK_LBDB_ON
    LBManager* lbmgr = LBManagerObj();
    if (needComm && !(lbmgr && lbmgr->CollectingCommStats()))
      CkAbort("section_migrate: -comm needs a balancer and +LBCommOn");
    if (lbmgr && lbmgr->CollectingCommStats()) {
      CProxySection_Elem s = CProxySection_Elem::ckNew(elemProxy.ckGetArrayID(), 0, 0, 1);
      s.ping(new WorkMsg(0));
      std::vector<LDCommData> comm(lbmgr->GetCommDataSz());
      lbmgr->GetCommData(comm.data());
      int fromPe = 0;
      for (const LDCommData& c : comm)
        fromPe += c.recv_type() == LD_OBJLIST_MSG && c.from_proc() && c.src_proc == CkMyPe();
      if (fromPe != 1)
        CkAbort("section_migrate: main's multicast recorded %d times as sent by PE %d", fromPe, CkMyPe());
    }
#endif
    elemProxy[0].makeSection();
  }

  void sectionReady() {
    round = 0;
    if (unbounded && earlySection) {
      for (int i = 1; i < numElems; i++) {
        int pe = (CkNumPes() > 1) ? 1 + ((i - 1) % (CkNumPes() - 1)) : 0;
        elemProxy[i].insert(pe);
      }
      elemProxy.doneInserting();
      CkStartQD(CkCallback(CkIndex_Main::startRound(), thisProxy));
      return;
    }
    startRound();
  }

  void startRound() {
    progress();
    if (round == numRounds) {
      // The copies' multicasts are not part of a round's reductions.
      if (useCopies) CkStartQD(CkCallback(CkIndex_Main::finishAll(), thisProxy));
      else finishAll();
      return;
    }
    redSeen = 0;
    migDone = false;
    elemProxy[0].send(round);
    if (useCopies) copierProxy.send(round);
    if (inFlightRound()) triggerMigration(true);
  }

  void finishAll() { elemProxy.finish(numRounds); }

  void redDone(CkReductionMsg* m) {
    progress();
    checkResult(round, redSeen, m);
    redSeen |= 1 << (m->getRedNo() % 2);
    delete m;
    if (redSeen == 3 && !inFlightRound()) triggerMigration(false);
    maybeNext();
  }

  // -inlineclient: element 0's client has checked reduction redNo of round r.
  // The members move after the sum; element 0 multicasts the next round itself.
  // Reports of consecutive rounds may arrive out of order.
  void inlineReduced(int r, int redNo) {
    progress();
    if (redNo % 2 == 0) {
      round = r;
      redSeen = 1;
      triggerMigration(false);
    } else if (++roundsDone == numRounds) {
      elemProxy.finish(numRounds);
    }
  }

  void qdDone() {
    migDone = true;
    if (inlineClient) elemProxy.contributeMax(round);
    else maybeNext();
  }

  void synced() {
    progress();
    if (--syncsLeft > 0) { elemProxy.doSync(); return; }
    migDone = true;
    maybeNext();
  }

  void finished(int members) {
    if (members != memberCount)
      CkAbort("section_migrate: %d members finished, expected %d", members, memberCount);
    CkPrintf("section_migrate PASS\n");
    CkExit();
  }

  void checkProgress() {
    double idle = CkWallTimer() - lastProgress;
    // One tick before the abort, every element prints its state.
    if (idle > kWatchdogSecs - 1.5 && idle <= kWatchdogSecs - 0.5)
      elemProxy.report();
    if (idle > kWatchdogSecs) {
      CkAbort("section_migrate: no progress for %.0f s at round %d (reductions "
              "seen 0x%x, migration %s)", kWatchdogSecs, round, redSeen,
              migDone ? "done" : "pending");
    }
    CcdCallFnAfter(watchdogFire, NULL, 1000);
  }
};

static CkMulticastMgr* mcastMgr(const CkArrayID& aid) {
  CkGroupID g = autoDelegate ? CProxy_CkArray(aid).ckLocalBranch()->getmCastMgr()
                             : mcastGid;
  return CProxy_CkMulticastMgr(g).ckLocalBranch();
}

#if CMK_LBDB_ON
// The balancer ids of the members whose ids this process knows now.
static std::unordered_set<CmiUInt8> knownMemberIds(CkLocMgr* locMgr) {
  std::unordered_set<CmiUInt8> ids;
  for (int i = 0; i < numElems; i++) {
    CmiUInt8 id = 0;
    if (isMember(i) && locMgr->lookupID(CkArrayIndex1D(i), id))
      ids.insert(locMgr->lbObjID(id));
  }
  return ids;
}
#endif

// -copy: holds copies of the section proxy and multicasts through them.
class Copier : public CBase_Copier {
  CProxySection_Elem sec;    // taken before the first round
  CProxySection_Elem fresh;  // taken in the current round

public:
  Copier() {}
  void take(CProxySection_Elem s) { sec = s; }
  void send(int r) { sec.copyWork(new WorkMsg(r, CkMyPe())); }
  void takeFresh(int r, CProxySection_Elem s) {
    fresh = s;
    fresh.copyWork(new WorkMsg(r, freshSource(CkMyPe())));
  }
};

class Elem : public CBase_Elem {
  CProxySection_Elem sec;       // element 0 only
  CProxySection_Elem emptySec;  // element 0 only
  bool hasSection = false;
  CkSectionInfo cookie;
  int nextRound = 0;
  int worksReceived = 0;
  int hopsLeft = 0, hopRound = 0;
  int clientRound = 0, clientSeen = 0;  // -inlineclient, element 0 only
  std::vector<int> copyGot;     // -copy: [round * numSources() + source], copyWork messages received

  int pickDest(int r, int h) {
    int P = CkNumPes();
    int step = 1 + (int)(mix64(((unsigned long long)(unsigned)r << 40) ^
                               ((unsigned long long)(unsigned)h << 32) ^
                               (unsigned)thisIndex) % (P - 1));
    return (CkMyPe() + step) % P;
  }

public:
  Elem() { usesAtSync = useLB; }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}

  void pup(PUP::er& p) {
    p | sec; p | emptySec; p | hasSection; p | cookie;
    p | nextRound; p | worksReceived; p | hopsLeft; p | hopRound;
    p | clientRound; p | clientSeen; p | copyGot;
    if (p.isUnpacking() && hasSection) {
      if (autoDelegate) {
        sec.resetSection();
        emptySec.resetSection();
        CkCallback cb = client(this);
        sec.setReductionClient(&cb);
      } else {
        CkMulticastMgr* mg = mcastMgr(sec.ckGetArrayID());
        mg->resetSection(sec);
        mg->resetSection(emptySec);
        CkCallback cb = client(this);
        mg->setReductionClient(sec, &cb);
      }
    }
  }

  void makeSection() {
    std::vector<CkArrayIndex> members;
    std::vector<CkArrayIndex> emptyMembers;
    for (int i = 0; i < numElems; i++)
      if (isMember(i)) members.emplace_back(CkArrayIndex1D(i));
    sec = CProxySection_Elem::ckNew(thisProxy.ckGetArrayID(), members);
    emptySec = CProxySection_Elem::ckNew(thisProxy.ckGetArrayID(), emptyMembers);
    if (autoDelegate) {
      CkCallback cb = client(this);
      sec.setReductionClient(&cb);
    } else {
      CkMulticastMgr* mg = mcastMgr(thisProxy.ckGetArrayID());
      sec.ckSectionDelegate(mg);
      emptySec.ckSectionDelegate(mg);
      CkCallback cb = client(this);
      mg->setReductionClient(sec, &cb);
    }
    hasSection = true;
    if (useCopies) {
      copierProxy.take(sec);
      CkStartQD(CkCallback(CkIndex_Main::sectionReady(), mainProxy));
    } else {
      mainProxy.sectionReady();
    }
  }

  void send(int r) {
#if CMK_LBDB_ON
    LBManager* lbmgr = LBManagerObj();
    const bool commStats = lbmgr && lbmgr->CollectingCommStats();
    CkLocMgr* locMgr = CProxy_ArrayBase(thisArrayID).ckLocMgr();
    // Other PEs of this process add ids to its table while this PE sends, so
    // the ids are taken before the send as well as after it.
    std::unordered_set<CmiUInt8> idsBefore;
    if (commStats) idsBefore = knownMemberIds(locMgr);
#endif
    // Multicasting to a genuinely empty section with comm tracing active must be safe.
    emptySec.work(new WorkMsg(r));
    sec.work(new WorkMsg(r));
    if (useCopies) copierProxy.takeFresh(r, sec);
#if CMK_LBDB_ON
    if (commStats) {
      const LDOMHandle& om = locMgr->getOMHandle();
      CmiUInt8 myLbId = 0;
      if (!locMgr->lookupID(CkArrayIndex1D(thisIndex), myLbId))
        CkAbort("section_migrate: lookupID failed for local root element %d", thisIndex);
      myLbId = locMgr->lbObjID(myLbId);
      std::unordered_set<CmiUInt8> idsAfter = knownMemberIds(locMgr);
      int sz = lbmgr->GetCommDataSz();
      std::vector<LDCommData> comm(sz);
      if (sz > 0) lbmgr->GetCommData(comm.data());
      bool foundFullRecord = false;
      for (auto& c : comm) {
        if (c.recv_type() == LD_OBJLIST_MSG) {
          int len = 0;
          const LDObjKey* dests = c.receiver.get_destObjs(len);
          if (len <= 0)
            CkAbort("section_migrate: round %d recorded empty LD_OBJLIST_MSG (len=%d)", r, len);
          if (!c.from_proc() && c.sender.omID() == om.id && c.sender.objID() == myLbId) {
            std::unordered_set<CmiUInt8> recorded;
            for (int k = 0; k < len; k++) {
              if (dests[k].omID() != om.id)
                CkAbort("section_migrate: round %d wrong dest omID", r);
              if (!recorded.insert(dests[k].objID()).second)
                CkAbort("section_migrate: round %d duplicate ObjID in LD_OBJLIST_MSG", r);
              if (idsAfter.find(dests[k].objID()) == idsAfter.end())
                CkAbort("section_migrate: round %d unexpected ObjID in LD_OBJLIST_MSG", r);
            }
            bool hasAllBefore = true;
            for (CmiUInt8 id : idsBefore)
              if (recorded.find(id) == recorded.end()) hasAllBefore = false;
            if (hasAllBefore) foundFullRecord = true;
          }
        }
      }
      int expectedMembers = 0;
      for (int i = 0; i < numElems; i++)
        if (isMember(i)) expectedMembers++;
      // The record lists the members whose ids this process knew at the send:
      // all those known before it, none unknown after it. A process may not
      // have heard of every member yet (doc/internals/section-trees.md).
      if (!foundFullRecord){
        CkAbort("section_migrate: round %d: no LD_OBJLIST_MSG lists the %zu members known before the send (%zu after)",
                r, idsBefore.size(), idsAfter.size());
      }
      // In one process every member's id is known.
      if (CkNumNodes() == 1 && (int)idsAfter.size() != expectedMembers){
        CkAbort("section_migrate: round %d: %zu of %d member ids known", r, idsAfter.size(), expectedMembers);
      }
    }
#endif
  }

  void work(WorkMsg* m) {
    int r = m->round;
    if (!isMember(thisIndex))
      CkAbort("section_migrate: element %d is not a member but got round %d", thisIndex, r);
    if (r != nextRound)
      CkAbort("section_migrate: element %d got round %d, expected %d", thisIndex, r, nextRound);
    nextRound++;
    worksReceived++;
    CkGetSectionInfo(cookie, m);
    delete m;
    CkMulticastMgr* mg = mcastMgr(thisProxy.ckGetArrayID());
    int s[3] = { thisIndex, 1, r };
    mg->contribute(sizeof(s), s, CkReduction::sum_int, cookie);
    if (!inlineClient) contributeMax(r);
  }

  // -copy: a multicast through a copy of the section proxy, m->src.
  void copyWork(WorkMsg* m) {
    int r = m->round, src = m->src;
    delete m;
    if (!isMember(thisIndex))
      CkAbort("section_migrate: element %d is not a member but got round %d from copy %d",
              thisIndex, r, src);
    if (r < 0 || r >= numRounds || src < 0 || src >= numSources())
      CkAbort("section_migrate: element %d got round %d from copy %d", thisIndex, r, src);
    copyGot.resize(numRounds * numSources(), 0);
    if (++copyGot[r * numSources() + src] != 1)
      CkAbort("section_migrate: element %d got round %d from copy %d twice", thisIndex, r, src);
  }

  // With -inlineclient, main calls this once the members have moved.
  void contributeMax(int r) {
    if (!isMember(thisIndex)) return;
    if (r != nextRound - 1)
      CkAbort("section_migrate: element %d asked for round %d's max, last round %d",
              thisIndex, r, nextRound - 1);
    int x[2] = { thisIndex, r };
    mcastMgr(thisProxy.ckGetArrayID())->contribute(sizeof(x), x, CkReduction::max_int, cookie);
  }

  // -inlineclient: element 0's reduction client, called inside reduceFragment
  // on the root's PE. After a round's max it multicasts the next round.
  void clientResult(CkReductionMsg* m) {
    int redNo = m->getRedNo();
    checkResult(clientRound, clientSeen, m);
    delete m;
    clientSeen |= 1 << (redNo % 2);
    mainProxy.inlineReduced(clientRound, redNo);
    if (clientSeen != 3) return;
    clientSeen = 0;
    if (++clientRound < numRounds) send(clientRound);
  }

  void ping(WorkMsg* m) { delete m; }

  // Element 0 hops rootHops times in a row, the others once.
  void hop(int r, bool skipRoot) {
    if (CkNumPes() < 2 || (skipRoot && thisIndex == 0)) return;
    hopsLeft = (thisIndex == 0 ? rootHops : 1) - 1;
    hopRound = r;
    migrateMe(pickDest(r, hopsLeft));
  }

  void hopAgain() {
    hopsLeft--;
    migrateMe(pickDest(hopRound, hopsLeft));
  }

  void ckJustMigrated() {
    CBase_Elem::ckJustMigrated();
    if (hopsLeft > 0) thisProxy[thisIndex].hopAgain();
  }

  void doSync() { AtSync(); }

  void report() {
    CkPrintf("section_migrate: element %d on PE %d: next round %d, received %d, "
             "cookie PE %d redNo %d%s\n", thisIndex, CkMyPe(), nextRound,
             worksReceived, cookie.get_pe(), cookie.get_redNo(),
             hasSection ? " (section root)" : "");
  }

  void ResumeFromSync() {
    contribute(CkCallback(CkReductionTarget(Main, synced), mainProxy));
  }

  void finish(int rounds) {
    int expected = isMember(thisIndex) ? rounds : 0;
    if (worksReceived != expected)
      CkAbort("section_migrate: element %d received %d work messages, expected %d",
              thisIndex, worksReceived, expected);
    if (useCopies && isMember(thisIndex)) {
      copyGot.resize(numRounds * numSources(), 0);
      for (int r = 0; r < rounds; r++)
        for (int src = 0; src < numSources(); src++)
          if (copyGot[r * numSources() + src] != 1)
            CkAbort("section_migrate: element %d did not get round %d from the %s copy on PE %d",
                    thisIndex, r, src < CkNumPes() ? "first" : "fresh", src % CkNumPes());
    }
    int one = isMember(thisIndex) ? 1 : 0;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, finished), mainProxy));
  }
};

static void inlineClientFn(void* root, void* msg) {
  ((Elem*)root)->clientResult((CkReductionMsg*)msg);
}

#include "section_migrate.def.h"
