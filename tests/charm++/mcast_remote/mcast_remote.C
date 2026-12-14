// Multicasts through a section proxy used away from the PE that made the section.
//
// ./mcast_remote +balancer <LB> +LBCommOn
//   Element 0 builds a section of all elements and hands the proxy to the last
//   element, on another PE, which multicasts through it. CkMulticast sends that
//   multicast to the section's home PE (element 0's), which sends it down the
//   tree. The sending PE, not the home PE, must record the multicast for the
//   load balancer, once, from the sender to every member.
// ./mcast_remote -readonly
//   Main delegates a section of all elements to a CkMulticastMgr and keeps the
//   proxy in a readonly and in itself. The last element multicasts through the
//   readonly; with several processes it is in another process, where the
//   readonly was unpacked before the manager's branch existed. Every member
//   contributes to a section reduction, which needs the cookie that only a
//   multicast through the manager carries.
// ./mcast_remote -ckpt, then ./mcast_remote +restart mcast_remote.log [-stale]
//   Main hands its own copy of the delegated proxy to the last element for
//   one multicast and reduction, and checkpoints. The restart restores the
//   readonly and Main before the manager, and PE 0 packs the readonlies for
//   the other processes before the manager exists. The restarted Main
//   delegates its proxy again and hands it to the last element; the members
//   contribute as before. With -stale Main does not delegate again and the
//   multicast must abort.
// ./mcast_remote -ckpt-auto, then ./mcast_remote +restart mcast_remote.log
//   The same with the section delegated by its array (the default) to the
//   array's own CkMulticastMgr; the restarted Main calls ckAutoDelegate().
#include "mcast_remote.decl.h"
#include "ckmulticast.h"
#include "LBManager.h"
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int numElems;
/*readonly*/ int mode;  // 0: load balancer record, 1: -readonly, 2: -ckpt, 3: -ckpt-auto
/*readonly*/ CkGroupID mcastGrp;
/*readonly*/ CProxySection_Elem roSec;

struct WorkMsg : public CkMcastBaseMsg, public CMessage_WorkMsg {};

class Main : public CBase_Main {
  CProxy_Elem elems;
  CProxySection_Elem sec;
  bool restarted = false;  // not pupped: true only in the restarted run

  void delegate() {
    CkCallback *cb = new CkCallback(CkIndex_Main::reduced(NULL), thisProxy);
    if (mode == 3) {
      sec.ckAutoDelegate();
      sec.setReductionClient(cb);
    } else {
      CkMulticastMgr *mgr = CProxy_CkMulticastMgr(mcastGrp).ckLocalBranch();
      sec.ckSectionDelegate(mgr);
      mgr->setReductionClient(sec, cb);
    }
  }

 public:
  Main(CkArgMsg *m) {
    const char *arg = m->argc < 2 ? "" : m->argv[1];
    mode = !strcmp(arg, "-readonly") ? 1 : !strcmp(arg, "-ckpt") ? 2 : !strcmp(arg, "-ckpt-auto") ? 3 : 0;
    delete m;
    if (CkNumPes() < 2) CkAbort("mcast_remote: needs at least 2 PEs");
    numElems = 2 * CkNumPes();
    mainProxy = thisProxy;
    CkArrayOptions opts(numElems);
    if (mode == 1 || mode == 2) opts.setSectionAutoDelegate(false);
    elems = CProxy_Elem::ckNew(opts);
    if (!mode) {
      elems[0].start();
      return;
    }
    if (mode != 3) mcastGrp = CProxy_CkMulticastMgr::ckNew();
    std::vector<CkArrayIndex> all;
    for (int i = 0; i < numElems; i++) all.emplace_back(CkArrayIndex1D(i));
    sec = CProxySection_Elem::ckNew(elems.ckGetArrayID(), all);
    delegate();
    roSec = sec;
    if (mode == 1) {
      elems[numElems - 1].sendReadonly();
    } else {
      elems[numElems - 1].sendThrough(sec);
    }
  }
  Main(CkMigrateMessage *m) : CBase_Main(m), restarted(true) {}
  void pup(PUP::er &p) {
    p | elems;
    p | sec;
  }
  void checked() { CkStartQD(CkCallback(CkIndex_Main::done(), thisProxy)); }
  void done() { CkPrintf("mcast_remote PASS\n"); CkExit(); }
  void reduced(CkReductionMsg *m) {
    int sum = *(int *)m->getData();
    delete m;
    if (sum != numElems) CkAbort("mcast_remote: %d of %d members contributed", sum, numElems);
    if (mode == 1 || restarted) done();
    else CkStartCheckpoint("mcast_remote.log", CkCallback(CkIndex_Main::checkpointed(), thisProxy));
  }
  // Runs after the checkpoint, and again in the run restarted from it.
  void checkpointed() {
    if (!restarted) {
      done();
      return;
    }
    bool stale = false;
    char **argv = CkGetArgv();
    for (int i = 1; argv[i]; i++) stale = stale || !strcmp(argv[i], "-stale");
    if (!stale) delegate();
    elems[numElems - 1].sendThrough(sec);
  }
};

class Elem : public CBase_Elem {
  CkSectionInfo cookie;

 public:
  Elem() {}
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}
  void pup(PUP::er &p) { p | cookie; }
  void sendReadonly() {
    if (CkMyPe() == 0) CkAbort("mcast_remote: element %d is on PE 0", thisIndex);
    roSec.work(new WorkMsg);
  }
  void sendThrough(CProxySection_Elem s) { s.work(new WorkMsg); }
  void start() {
    std::vector<CkArrayIndex> all;
    for (int i = 0; i < numElems; i++) all.emplace_back(CkArrayIndex1D(i));
    thisProxy[numElems - 1].takeSection(CProxySection_Elem::ckNew(thisArrayID, all));
  }
  void takeSection(CProxySection_Elem sec) {
    if (sec.ckGetSectionInfo().get_pe() == CkMyPe())
      CkAbort("mcast_remote: element %d is on the section's home PE %d", thisIndex, CkMyPe());
    sec.work(new WorkMsg);
#if CMK_LBDB_ON
    LBManager *lb = LBManagerObj();
    if (!lb->CollectingCommStats()) CkAbort("mcast_remote: run with +balancer <LB> +LBCommOn");
    CkLocMgr *mgr = CProxy_ArrayBase(thisArrayID).ckLocMgr();
    CmiUInt8 me = mgr->lbObjID(mgr->lookupID(CkArrayIndex1D(thisIndex)));
    std::vector<LDCommData> comm(lb->GetCommDataSz());
    lb->GetCommData(comm.data());
    int found = 0;
    for (LDCommData &c : comm) {
      if (c.recv_type() != LD_OBJLIST_MSG || c.from_proc() || c.sender.objID() != me) continue;
      int len;
      c.receiver.get_destObjs(len);
      if (len != numElems || c.messages != 1)
        CkAbort("mcast_remote: record has %d of %d members, %d messages", len, numElems,
                c.messages);
      found++;
    }
    if (found != 1)
      CkAbort("mcast_remote: PE %d has %d multicast records from element %d", CkMyPe(), found,
              thisIndex);
#endif
    mainProxy.checked();
  }
  void work(WorkMsg *m) {
    if (mode) {
      CkGetSectionInfo(cookie, m);
      int one = 1;
      if (mode == 3)
        CProxySection_Elem::contribute(sizeof(int), &one, CkReduction::sum_int, cookie);
      else
        CProxy_CkMulticastMgr(mcastGrp).ckLocalBranch()->contribute(sizeof(int), &one,
                                                                    CkReduction::sum_int, cookie);
    }
    delete m;
  }
};

#include "mcast_remote.def.h"
