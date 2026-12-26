// Restart of singleton (plain) chares when some were deleted before the
// checkpoint.
//
// Main creates kChares singleton chares, the last two on PE 1; their ids have
// their home on PE 0. One on each PE (tags 2 and 4) deletes itself; then Main
// writes a disk checkpoint. A restart on the same PE count must restore every
// surviving chare under its id, and the home's record of the chares on PE 1.
// Main holds the chares' own handles (id and PE) and the ones ckNew returned
// (the same ids, without the PE). After the restart it asks each surviving
// chare for its tag and value through both, and through the second from the
// last PE (group R).
//
// Main's migration constructor creates one more chare (tag kChares), as
// ChaNGa's does: its id must differ from the restored ones, also after a
// restart from a checkpoint that a restarted run wrote (-again).
//
//   ./ckpt_singleton +p2                    writes the checkpoint to singleton.log
//   ./ckpt_singleton +p2 +restart singleton.log
//                                           checks the surviving chares
//   ... -again                              then writes a checkpoint to
//                                           singleton2.log
//   ... -send-deleted                       then sends to a deleted chare by its
//                                           own handle: must abort ("no longer
//                                           exists")
//   ... -send-deleted-new                   the same by the handle ckNew
//                                           returned, from PE 0
//   ... -relay-deleted-new                  the same, from the last PE
//   ... -nested                             a restored chare's migration
//                                           constructor creates a chare, which
//                                           must run and get an id of its own
//   ./ckpt_singleton +p3 +restart singleton.log [-own-ids]
//                                           a different PE count does not
//                                           restore singleton chares: the first
//                                           send (by the handle ckNew returned,
//                                           or with -own-ids by the chare's own
//                                           handle) must abort with a message
//                                           that says so
#include "ckpt_singleton.decl.h"
#include <cstdio>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_R relays;

static const int kChares = 5;  // tags 2, 4 deleted; 0, 1, 3 survive
static bool deadTag(int tag) { return tag == 2 || tag == 4; }
static int peOf(int tag) { return tag == 3 || tag == 4 ? 1 : 0; }
static int valueOf(int tag) { return 1000 + 7 * tag; }

static bool hasArg(const char *flag) {
  char **argv = CkGetArgv();
  for (int i = 0; argv[i] != nullptr; i++)
    if (strcmp(argv[i], flag) == 0) return true;
  return false;
}

class Main : public CBase_Main {
  std::vector<CProxy_S> s;  // the chares' own handles
  std::vector<CProxy_S> v;  // the handles ckNew returned
  std::vector<CProxy_S> older;  // the chares earlier restarts created
  int died_ = 0;
  int replies = 0;
  bool restarted = false;  // not pupped: true only in the restarted run
  bool again = false;      // not pupped: writing a second checkpoint
  CProxy_S fresh;          // not pupped: the chare the restarted Main creates

 public:
  Main(CkArgMsg *m) {
    delete m;
    mainProxy = thisProxy;
    relays = CProxy_R::ckNew();
    s.resize(kChares);
    v.resize(kChares);
    v[0] = CProxy_S(CProxy_S::ckNew(0, valueOf(0), 0));
  }
  Main(CkMigrateMessage *m) : CBase_Main(m), restarted(true) {
    fresh = CProxy_S(CProxy_S::ckNew(kChares, valueOf(kChares), 0));
  }

  void pup(PUP::er &p) {
    p | s;
    p | v;
    p | older;
    p | died_;
  }

  void created(int tag, CProxy_S proxy) {
    if (tag == kChares) return;  // the restarted Main's chare
    if (tag == kChares + 1) {    // a restored chare's (-nested)
      checkNew(proxy);
      CkPrintf("ckpt_singleton: the chare created during the restore runs\n");
      return;
    }
    s[tag] = proxy;
    if (tag + 1 < kChares) {
      v[tag + 1] = CProxy_S(CProxy_S::ckNew(tag + 1, valueOf(tag + 1), peOf(tag + 1)));
      return;
    }
    for (int t = 0; t < kChares; t++)
      if (deadTag(t)) s[t].die();
  }

  void died(int tag) {
    int want = 0;
    for (int t = 0; t < kChares; t++) want += deadTag(t);
    if (++died_ < want) return;
    CkPrintf("ckpt_singleton: %d chares, %d deleted; writing a checkpoint to "
             "singleton.log\n", kChares, died_);
    CkStartCheckpoint("singleton.log", CkCallback(CkIndex_Main::checkpointed(), thisProxy));
  }

  void checkpointed() {
    if (!restarted) {
      CkPrintf("ckpt_singleton: checkpoint written\n");
      CkExit();
      return;
    }
    if (again) {
      CkPrintf("ckpt_singleton: second checkpoint written\n");
      CkExit();
      return;
    }
    CkPrintf("ckpt_singleton: restarted on %d PEs\n", CkNumPes());
    checkNew(fresh);
    for (CProxy_S &o : older) o.report(kChares);
    for (int t = 0; t < kChares; t++)
      if (!deadTag(t)) {
        if (!ownIdsOnly()) {
          v[t].report(t);
          relays[CkNumPes() - 1].relay(v[t], t);
        }
        s[t].report(t);
      }
    if (!ownIdsOnly()) fresh.report(kChares);
  }

  static bool ownIdsOnly() { return hasArg("-own-ids"); }

  // A chare created in the restarted run: no restored chare has its id.
  void checkNew(CProxy_S p) {
    const void *id = p.ckGetChareID().objPtr;
    for (const std::vector<CProxy_S> *l : {&v, &older})
      for (const CProxy_S &o : *l)
        if (o.ckGetChareID().objPtr == id)
          CkAbort("ckpt_singleton: a new chare has the id of a restored one\n");
  }

  void reported(int want, int tag, int value, int pe) {
    if (tag != want || deadTag(tag) || value != valueOf(tag) || pe != peOf(tag))
      CkAbort("ckpt_singleton: the chare sent to as tag %d reported tag %d, value %d, "
              "PE %d\n", want, tag, value, pe);
    int expect = 0;
    for (int t = 0; t < kChares; t++) expect += !deadTag(t);
    if (!ownIdsOnly()) expect = 3 * expect + 1 + older.size();  // + the restarted Main's chare
    if (++replies < expect) return;
    CkPrintf("ckpt_singleton: %d replies from the restored chares and the one "
             "created in the restart, each from the right chare with its state\n",
             replies);
    if (hasArg("-again")) {
      again = true;
      older.push_back(fresh);
      CkStartCheckpoint("singleton2.log", CkCallback(CkIndex_Main::checkpointed(), thisProxy));
      return;
    }
    // Each must abort: chare 2 no longer exists.
    if (hasArg("-send-deleted")) {
      CkPrintf("ckpt_singleton: sending to deleted chare 2 by its own handle\n");
      s[2].report(2);
      return;
    }
    if (hasArg("-send-deleted-new")) {
      CkPrintf("ckpt_singleton: sending to deleted chare 2 by ckNew's handle\n");
      v[2].report(2);
      return;
    }
    if (hasArg("-relay-deleted-new")) {
      CkPrintf("ckpt_singleton: sending to deleted chare 2 by ckNew's handle "
               "from PE %d\n", CkNumPes() - 1);
      relays[CkNumPes() - 1].relay(v[2], 2);
      return;
    }
    CkPrintf("ckpt_singleton: PASS\n");
    CkExit();
  }
};

class S : public CBase_S {
  int tag = -1;
  int value = -1;

 public:
  S(int t, int v) : tag(t), value(v) {
    mainProxy.created(tag, CProxy_S(thishandle));
  }
  S(CkMigrateMessage *m) : CBase_S(m) {
    // -nested: the first restored chare creates one more while the others are
    // still being restored.
    static bool created = false;
    if (CkMyPe() == 0 && !created && hasArg("-nested")) {
      created = true;
      CProxy_S::ckNew(kChares + 1, valueOf(kChares + 1), 0);
    }
  }

  void pup(PUP::er &p) {
    CBase_S::pup(p);
    p | tag;
    p | value;
  }

  void die() {
    mainProxy.died(tag);
    delete this;
  }

  void report(int want) { mainProxy.reported(want, tag, value, CkMyPe()); }
};

class R : public CBase_R {
 public:
  R() {}
  R(CkMigrateMessage *m) : CBase_R(m) {}
  void relay(CProxy_S s, int want) { s.report(want); }
};

#include "ckpt_singleton.def.h"
