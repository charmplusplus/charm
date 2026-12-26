// A section delegated to CkMulticast, across a checkpoint to disk and a restart.
//
// ./section_restart [-auto]
//   Main delegates a section of all elements to a CkMulticastMgr it created
//   (-auto: the array delegates it to its own manager, the default for an
//   array) and keeps the proxy in itself and in a readonly. The Sender branch
//   on the last PE multicasts through Main's proxy, every member contributes
//   to a section reduction with the cookie it took from the multicast, and
//   Main checkpoints to section_restart.log.
// ./section_restart +restart section_restart.log [-stale [-root] | -member | -copy | -autoinpup]
//   The restart restores the readonly and Main before the manager, and PE 0
//   packs the readonlies for the other processes before the manager exists.
//   The restart empties the proxy's cookie and the members' cookies. Main
//   delegates its proxy again (ckSectionDelegate, or ckAutoDelegate for -auto)
//   and the multicast and reduction run as before. With -stale Main does not
//   delegate again, and the multicast must abort: on the last PE, or with
//   -root on the section's home PE. With -member the members contribute
//   with their restored cookies, before any multicast, which must abort.
//   With -copy the members take a new copy of the delegated-again proxy's
//   cookie, as in a section that only reduces, and contribute with it.
//   With -autoinpup (after an -auto run) Main calls ckAutoDelegate while it
//   is restored, before the array's branch exists, which must abort.
//   The restarted run aborts if it reaches quiescence: a reduction whose
//   contributions wait for another reduction number would end that way.
#include "section_restart.decl.h"
#include "ckmulticast.h"
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Sender senders;
/*readonly*/ CProxy_Elem elems;
/*readonly*/ int numElems;
/*readonly*/ bool autoDelegate;
/*readonly*/ CkGroupID mcastGrp;
/*readonly*/ CProxySection_Elem roSec;

struct WorkMsg : public CkMcastBaseMsg, public CMessage_WorkMsg {};

static bool hasArg(const char *name) {
  char **argv = CkGetArgv();
  for (int i = 1; argv[i]; i++)
    if (!strcmp(argv[i], name)) return true;
  return false;
}

class Main : public CBase_Main {
  CProxySection_Elem sec;
  bool restarted = false;  // not pupped: true only in the restarted run

  void delegate() {
    CkCallback *cb = new CkCallback(CkIndex_Main::reduced(NULL), thisProxy);
    if (autoDelegate) {
      sec.ckAutoDelegate();
      sec.setReductionClient(cb);
    } else {
      CkMulticastMgr *mgr = CProxy_CkMulticastMgr(mcastGrp).ckLocalBranch();
      sec.ckSectionDelegate(mgr);
      mgr->setReductionClient(sec, cb);
    }
    delete cb;
  }

 public:
  Main(CkArgMsg *m) {
    autoDelegate = m->argc > 1 && !strcmp(m->argv[1], "-auto");
    delete m;
    numElems = 2 * CkNumPes();
    mainProxy = thisProxy;
    if (!autoDelegate) mcastGrp = CProxy_CkMulticastMgr::ckNew();
    senders = CProxy_Sender::ckNew();
    CkArrayOptions opts(numElems);
    if (!autoDelegate) opts.setSectionAutoDelegate(false);
    elems = CProxy_Elem::ckNew(opts);
    std::vector<CkArrayIndex> all;
    for (int i = 0; i < numElems; i++) all.emplace_back(CkArrayIndex1D(i));
    sec = CProxySection_Elem::ckNew(elems.ckGetArrayID(), all);
    delegate();
    roSec = sec;
    senders[CkNumPes() - 1].sendThrough(sec);
  }
  Main(CkMigrateMessage *m) : CBase_Main(m), restarted(true) {}
  void pup(PUP::er &p) {
    p | sec;
    // -autoinpup breaks the restart rule: the array has no branch yet.
    if (p.isUnpacking() && restarted && hasArg("-autoinpup")) sec.ckAutoDelegate();
  }
  void reduced(CkReductionMsg *m) {
    int sum = *(int *)m->getData();
    delete m;
    if (sum != numElems) CkAbort("section_restart: %d of %d members contributed", sum, numElems);
    if (restarted) {
      CkPrintf("section_restart PASS\n");
      CkExit();
    } else {
      CkStartCheckpoint("section_restart.log", CkCallback(CkIndex_Main::checkpointed(), thisProxy));
    }
  }
  // Runs after the checkpoint, and again in the run restarted from it.
  void checkpointed() {
    if (!restarted) {
      CkPrintf("section_restart PASS\n");
      CkExit();
      return;
    }
    CkStartQD(CkCallback(CkIndex_Main::quiescent(), thisProxy));
    if (!hasArg("-stale")) delegate();
    if (hasArg("-member")) elems.contributeNow();
    else if (hasArg("-copy")) elems.contributeWithCopy(sec);
    else if (hasArg("-root")) sec.work(new WorkMsg);
    else senders[CkNumPes() - 1].sendThrough(sec);
  }
  void quiescent() { CkAbort("section_restart: quiescence before the section reduction completed"); }
};

class Sender : public CBase_Sender {
 public:
  Sender() {}
  Sender(CkMigrateMessage *m) : CBase_Sender(m) {}
  void sendThrough(CProxySection_Elem s) { s.work(new WorkMsg); }
};

class Elem : public CBase_Elem {
  CkSectionInfo cookie;

 public:
  Elem() {}
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}
  void pup(PUP::er &p) { p | cookie; }
  void work(WorkMsg *m) {
    CkGetSectionInfo(cookie, m);
    contributeNow();
    delete m;
  }
  // Contributes with a new copy of the section proxy's cookie.
  void contributeWithCopy(CProxySection_Elem s) {
    cookie = s.ckGetSectionInfo();
    contributeNow();
  }
  // Contributes with the cookie as it is.
  void contributeNow() {
    int one = 1;
    if (autoDelegate)
      CProxySection_Elem::contribute(sizeof(int), &one, CkReduction::sum_int, cookie);
    else
      CProxy_CkMulticastMgr(mcastGrp).ckLocalBranch()->contribute(sizeof(int), &one,
                                                                  CkReduction::sum_int, cookie);
  }
};

#include "section_restart.def.h"
