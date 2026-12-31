// Restart of singleton (plain) chares when some were deleted before the
// checkpoint.
//
// Main creates kChares singleton chares on PE 0, one after another, so that
// chare k has slot k of PE 0's chare table. Chares 2 and 4 delete
// themselves; then Main writes a disk checkpoint. The checkpoint records the
// deleted slots as absent. A restart on the same PE count must keep every
// surviving chare at its slot: Main holds the chares' own ids (PE and slot,
// not a virtual id) and the virtual ids that ckNew returned (an index into
// PE 0's virtual id table, whose deleted entries are empty too). After the
// restart it asks each surviving chare for its tag and value three ways:
// through the virtual id from PE 0, through the virtual id from PE 1 (group
// R), and through the chare's own id. Before the fix the restart wrote the
// first absent chare slot past the end of an empty table (a crash on the first
// deleted chare) and placed the later chares at shifted slots; the virtual id
// table was restored without its empty entries, so a virtual id reached
// another chare or read past the end of the table.
//
// Main's migration constructor creates one more chare (tag kChares), as
// ChaNGa's does. Its virtual id must not take the index of a restored one:
// the restarted run also asks that chare for its tag and value. When the
// mainchares were restored before the singleton chares, the new virtual id
// had index 0 and the restore of the checkpoint's entry 0 collided with it.
//
//   ./ckpt_singleton +p2                    writes the checkpoint to singleton.log
//   ./ckpt_singleton +p2 +restart singleton.log
//                                           checks the surviving chares
//   ./ckpt_singleton +p2 +restart singleton.log -send-deleted
//                                           then sends to a deleted chare by
//                                           its own id: must abort ("no longer
//                                           exists")
//   ... -send-deleted-vid                   the same through its virtual id,
//                                           from PE 0
//   ... -relay-deleted-vid                  the same through its virtual id,
//                                           from PE 1
//   ... -nested                             a restored chare's migration
//                                           constructor creates a chare: must
//                                           abort (P77)
//   ... -early                              an initproc routine creates a chare
//                                           before the restore: must abort (P51)
//   ./ckpt_singleton +p3 +restart singleton.log [-own-ids]
//                                           a different PE count does not
//                                           restore singleton chares: the first
//                                           send (through a virtual id, or with
//                                           -own-ids through the chare's own
//                                           id) must abort with a message that
//                                           says so
#include "ckpt_singleton.decl.h"
#include <cstdio>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_R relays;

// Tag 0 survives, so entry 0 of both tables is a live chare in the checkpoint
// (as ChaNGa's is): an id the restarted run creates must not take it.
static const int kChares = 5;  // tags 2, 4 deleted; 0, 1, 3 survive
static bool deadTag(int tag) { return tag == 2 || tag == 4; }
static int valueOf(int tag) { return 1000 + 7 * tag; }

static bool hasArg(const char *flag) {
  char **argv = CkGetArgv();
  for (int i = 0; argv[i] != nullptr; i++)
    if (strcmp(argv[i], flag) == 0) return true;
  return false;
}

void createEarly() {
  if (CkMyPe() == 0 && hasArg("-early")) CProxy_S::ckNew(kChares + 1, valueOf(kChares + 1), 0);
}

class Main : public CBase_Main {
  std::vector<CProxy_S> s;  // the chares' own ids
  std::vector<CProxy_S> v;  // the virtual ids ckNew returned
  int died_ = 0;
  int replies = 0;
  bool restarted = false;  // not pupped: true only in the restarted run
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
    p | died_;
  }

  // Each chare is created after the previous one exists, so tag k is slot k.
  void created(int tag, CProxy_S proxy) {
    if (tag == kChares) return;  // the restarted Main's chare
    s[tag] = proxy;
    if (tag + 1 < kChares) {
      v[tag + 1] = CProxy_S(CProxy_S::ckNew(tag + 1, valueOf(tag + 1), 0));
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
    CkPrintf("ckpt_singleton: restarted on %d PEs\n", CkNumPes());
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

  void reported(int want, int tag, int value, int pe) {
    if (tag != want || deadTag(tag) || value != valueOf(tag) || pe != 0)
      CkAbort("ckpt_singleton: the chare sent to as tag %d reported tag %d, value %d, "
              "PE %d\n", want, tag, value, pe);
    int expect = 0;
    for (int t = 0; t < kChares; t++) expect += !deadTag(t);
    if (!ownIdsOnly()) expect = 3 * expect + 1;  // + the restarted Main's chare
    if (++replies < expect) return;
    CkPrintf("ckpt_singleton: %d replies from the restored chares and the one "
             "created in the restart, each from the right chare with its state\n",
             replies);
    // Each must abort: chare 2 no longer exists.
    if (hasArg("-send-deleted")) {
      CkPrintf("ckpt_singleton: sending to deleted chare 2 by its own id\n");
      s[2].report(2);
      return;
    }
    if (hasArg("-send-deleted-vid")) {
      CkPrintf("ckpt_singleton: sending to deleted chare 2 through its virtual id\n");
      v[2].report(2);
      return;
    }
    if (hasArg("-relay-deleted-vid")) {
      CkPrintf("ckpt_singleton: sending to deleted chare 2 through its virtual id "
               "from PE %d\n", CkNumPes() - 1);
      relays[CkNumPes() - 1].relay(v[2], 2);
      return;
    }
    CkPrintf("ckpt_singleton: PASS\n");
    CkExit();
  }
};

class S : public CBase_S {
#ifdef EXTRA_MEMBER
  double extra = 0;  // ckpt_singleton_extra: one more member, packed first
#endif
  int tag = -1;
  int value = -1;

 public:
  S(int t, int v) : tag(t), value(v) {
    // thishandle is the chare's own id (PE and slot), not the virtual id the
    // creating proxy holds.
    mainProxy.created(tag, CProxy_S(thishandle));
  }
  S(CkMigrateMessage *m) : CBase_S(m) {
    // -nested: the first restored chare creates one more while the others are
    // still being restored; its virtual id would take entry 0 of the table.
    static bool created = false;
    if (!created && hasArg("-nested")) {
      created = true;
      CProxy_S::ckNew(kChares + 1, valueOf(kChares + 1), 0);
    }
  }

  void pup(PUP::er &p) {
    CBase_S::pup(p);
#ifdef EXTRA_MEMBER
    p | extra;
#endif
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
