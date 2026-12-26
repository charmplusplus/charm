// Restart of singleton (plain) chares when some were deleted before the
// checkpoint.
//
// Main creates kMain chares, the last two on PE 1; their ids have their home on
// PE 0. Group R's last branch creates one more on PE 0, whose home is that
// branch's PE. One on each PE (tags 2 and 4) deletes itself; then Main writes a
// disk checkpoint. A restart on the same PE count must restore every surviving
// chare under its id, and each home's record of the chares on other PEs, and
// nothing else. Main holds the chares' own handles (id and PE) and the ones
// ckNew returned (the same ids, without the PE). After the restart it asks each
// surviving chare for its tag and value through both, and through the second
// from the last PE, and each PE for its number of table entries.
//
// Main's migration constructor creates one more chare (tag kFresh), as
// ChaNGa's does: its id must differ from the restored ones, also after a
// restart from a checkpoint that a restarted run wrote (-again).
//
//   ./ckpt_singleton +p2                    writes the checkpoint to singleton.log
//   ... -twice                              then deletes chare 3, the last on PE 1,
//                                           and R's, the last whose home that
//                                           is, and writes a second checkpoint
//                                           over the first; restart it with
//                                           -twice too
//   ... -late-notice                        PE 0 handles the death notice of
//                                           chare 4 only when the checkpoint
//                                           has counted it as in progress
//   ... -late-creation                      Main creates one more chare (tag
//                                           kLate), on PE 1, and starts the
//                                           checkpoint in the same entry method;
//                                           PE 1 constructs it only when the
//                                           checkpoint has counted it. A restart
//                                           then sends to it and deletes it
//   ./ckpt_singleton +p2 +restart singleton.log
//                                           checks the surviving chares
//   ... -again                              then writes a checkpoint to
//                                           singleton2.log
//   ... -greet                              chares 0 and 1 send to each other,
//                                           and chare 3 to R's, whose home is
//                                           chare 3's PE, while they are restored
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
//   ... -fresh-only [-again]                sends only to the chares restarted
//                                           runs created
#include "ckpt_singleton.decl.h"
#include "ck.h"
#include "ckcheckpoint.h"
#include "cksingleton.h"
#include <cstdio>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_R relays;

static bool hasArg(const char *flag) {
  char **argv = CkGetArgv();
  for (int i = 0; argv[i] != nullptr; i++)
    if (strcmp(argv[i], flag) == 0) return true;
  return false;
}

static const int kMain = 5, kChares = kMain + 1;  // the last is R's
static const int kFresh = kChares, kNested = kChares + 1, kLate = kChares + 2;
static bool deadTag(int tag) { return tag == 2 || tag == 4 || (tag >= 3 && tag < kChares && hasArg("-twice")); }
static int peOf(int tag) { return tag == 3 || tag == 4 || tag == kLate ? 1 : 0; }
static int valueOf(int tag) { return 1000 + 7 * tag; }

class Main : public CBase_Main {
  std::vector<CProxy_S> s;  // the chares' own handles
  std::vector<CProxy_S> v;  // the handles ckNew returned; with -late-creation one more
  std::vector<CProxy_S> older;  // the chares earlier restarts created
  int known = 0;     // handles that arrived
  int pending = 0;   // answers to wait for before a checkpoint
  int checkpoints = 0;
  int replies = 0;
  bool restarted = false;  // not pupped: true only in the restarted run
  bool again = false;      // not pupped: writing a second checkpoint
  CProxy_S fresh;          // not pupped: the chare the restarted Main creates
  bool held = false;       // a message is held back until the checkpoint waits for it
  size_t entries = 0;      // PE 0's table entries before the late chare is deleted

  bool hasLate() const { return v.size() > (size_t)kChares; }

  static CProxy_S make(int tag) { return CProxy_S(CProxy_S::ckNew(tag, valueOf(tag), peOf(tag))); }

 public:
  Main(CkArgMsg *m) {
    delete m;
    mainProxy = thisProxy;
    relays = CProxy_R::ckNew();
    s.resize(kChares);
    v.resize(kChares);
    for (int t = 0; t < kMain; t++) v[t] = make(t);
    relays[CkNumPes() - 1].create(kMain);
  }
  Main(CkMigrateMessage *m) : CBase_Main(m), restarted(true) { fresh = make(kFresh); }

  void pup(PUP::er &p) {
    p | s;
    p | v;
    p | older;
    p | checkpoints;
  }

  void created(int tag, CProxy_S proxy) {
    if (tag == kFresh || tag == kLate) return;
    if (tag == kNested) {       // a restored chare's (-nested)
      checkNew(proxy);
      if (sameChare(proxy, fresh)) CkAbort("ckpt_singleton: two new chares have one id\n");
      CkPrintf("ckpt_singleton: the chare created during the restore runs\n");
      replied();
      return;
    }
    s[tag] = proxy;
    haveHandle();
  }
  void handle(int tag, CProxy_S proxy) {
    v[tag] = proxy;
    haveHandle();
  }
  void haveHandle() {
    if (++known < kChares + 1) return;
    if (hasArg("-late-notice")) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    else change();
  }
  void change() {
    pending = 5;
    s[0].setPeer(v[1], 1);  // one through each kind of handle
    s[1].setPeer(s[0], 0);
    s[3].setPeer(v[kMain], kMain);
    s[2].die();
    s[4].die();
  }

  void done() {
    if (--pending > 0) return;
    if (hasArg("-late-creation") || restarted) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    else checkpoint();
  }

  // Nothing is in flight, so what the checkpoint waits for is the held message.
  void quiet() {
    if (restarted) {  // the late chare is deleted
      if (CkSingletonEntries() != entries - 1)
        CkAbort("ckpt_singleton: PE 0 still has its record of the deleted late chare\n");
      pass();
    } else if (hasArg("-late-notice")) relays[0].hold(DeleteVidMsg);
    else relays[1].hold(NewChareMsg);
  }
  void holding() {
    held = true;
    if (hasArg("-late-notice")) {
      change();
      return;
    }
    v.push_back(make(kLate));
    checkpoint();
  }
  void releaseWhenCounted() {
    if (CkCheckpointMigrationWaits() == 0) {
      CcdCallFnAfter([](void *m, double) { ((Main *)m)->releaseWhenCounted(); }, this, 5);
      return;
    }
    held = false;
    relays[hasArg("-late-notice") ? 0 : 1].release();
  }

  void checkpoint() {
    checkpoints++;
    CkPrintf("ckpt_singleton: writing checkpoint %d to singleton.log\n", checkpoints);
    CkStartCheckpoint("singleton.log", CkCallback(CkIndex_Main::checkpointed(), thisProxy));
    if (held) releaseWhenCounted();
  }

  void checkpointed() {
    if (held) CkAbort("ckpt_singleton: the checkpoint did not wait for a chare's creation or death\n");
    if (!restarted) {
      CkPrintf("ckpt_singleton: checkpoint written\n");
      if (hasArg("-twice") && checkpoints == 1) {
        pending = 2;
        s[3].die();
        s[kMain].die();
        return;
      }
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
    for (CProxy_S &o : older) o.report(kFresh);
    if (!hasArg("-fresh-only")) {
      for (int t = 0; t < kChares; t++)
        if (!deadTag(t)) {
          if (!ownIdsOnly()) {
            v[t].report(t);
            relays[CkNumPes() - 1].relay(v[t], t);
          }
          s[t].report(t);
        }
      if (hasLate()) {
        v[kChares].report(kLate);
        relays[CkNumPes() - 1].relay(v[kChares], kLate);
      }
      relays.entries();
    }
    if (!ownIdsOnly()) fresh.report(kFresh);
  }

  static bool ownIdsOnly() { return hasArg("-own-ids"); }
  static bool sameChare(const CProxy_S &a, const CProxy_S &b) {
    return a.ckGetChareID().objPtr == b.ckGetChareID().objPtr;
  }

  // A chare created in the restarted run: no restored chare has its id.
  void checkNew(CProxy_S p) {
    for (const std::vector<CProxy_S> *l : {&v, &older})
      for (const CProxy_S &o : *l)
        if (sameChare(o, p)) CkAbort("ckpt_singleton: a new chare has the id of a restored one\n");
  }

  // On 2 PEs: PE 0 has its own chares and is the home of all but R's; PE 1 has
  // its own and is the home of R's.
  void entriesAre(int pe, int n) {
    int want = 0;
    for (int t = 0; t < kChares; t++)
      if (!deadTag(t)) want += peOf(t) == pe || (t == kMain ? CkNumPes() - 1 : 0) == pe;
    if (hasLate()) want++;  // the chare on PE 1, its home's record on PE 0
    if (pe == 0) want += 1 + older.size() + hasArg("-nested");  // a nested chare's creation message is held here or it is alive
    if (n != want)
      CkAbort("ckpt_singleton: PE %d has %d singleton table entries after the restart, not %d\n",
              pe, n, want);
    replied();
  }

  void reported(int want, int tag, int value, int pe) {
    if (tag != want || deadTag(tag) || value != valueOf(tag) || pe != peOf(tag))
      CkAbort("ckpt_singleton: the chare sent to as tag %d reported tag %d, value %d, "
              "PE %d\n", want, tag, value, pe);
    replied();
  }

  void replied() {
    int expect = older.size() + 1;  // + the restarted Main's chare
    if (!hasArg("-fresh-only")) {
      for (int t = 0; t < kChares; t++) expect += deadTag(t) ? 0 : 3;
      expect += CkNumPes();
      expect += hasArg("-nested") ? 1 : 0;
      expect += hasArg("-greet") ? 3 : 0;
      expect += hasLate() ? 2 : 0;
    }
    if (++replies < expect) return;
    CkPrintf("ckpt_singleton: %d replies from the restored chares and those "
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
    if (hasLate() && !hasArg("-fresh-only")) {
      entries = CkSingletonEntries();
      pending = 1;
      v[kChares].die();
      return;
    }
    pass();
  }
  void pass() {
    CkPrintf("ckpt_singleton: PASS\n");
    CkExit();
  }
};

class S : public CBase_S {
  int tag = -1;
  int value = -1;
  int peerTag = -1;
  CProxy_S peer;

 public:
  S(int t, int v) : tag(t), value(v) { mainProxy.created(tag, CProxy_S(thishandle)); }
  S(CkMigrateMessage *m) : CBase_S(m) {
    // -nested: the first restored chare creates one more while the others are
    // still being restored.
    static bool created = false;
    if (CkMyPe() == 0 && !created && hasArg("-nested")) {
      created = true;
      CProxy_S::ckNew(kNested, valueOf(kNested), 0);
    }
  }

  void pup(PUP::er &p) {
    CBase_S::pup(p);
    p | tag;
    p | value;
    p | peerTag;
    p | peer;
    // Of chares 0 and 1, one is not restored yet when the other sends to it.
    if (p.isUnpacking() && peerTag >= 0 && hasArg("-greet")) peer.report(peerTag);
  }

  void setPeer(CProxy_S p, int t) {
    peer = p;
    peerTag = t;
    mainProxy.done();
  }

  void die() {
    mainProxy.done();
    delete this;
  }

  void report(int want) { mainProxy.reported(want, tag, value, CkMyPe()); }
};

class R : public CBase_R {
  int heldType = 0;  // not pupped; a message type to keep, or 0
  envelope *kept = nullptr;

  static void handler(void *msg, void *ck) {
    R *r = relays.ckLocalBranch();
    envelope *env = (envelope *)msg;
    if (r->heldType != 0 && env->getMsgtype() == r->heldType) {
      r->heldType = 0;
      r->kept = env;
    } else _processHandler(msg, (CkCoreState *)ck);
  }

 public:
  R() {}
  void hold(int msgtype) {
    heldType = msgtype;
    CmiNumberHandlerEx(_charmHandlerIdx, handler, CkpvAccess(_coreState));
    mainProxy.holding();
  }
  void release() {  // or it has not arrived yet: let it pass
    heldType = 0;
    envelope *env = kept;
    kept = nullptr;
    if (env != nullptr) _processHandler(env, CkpvAccess(_coreState));
  }
  R(CkMigrateMessage *m) : CBase_R(m) {}
  void create(int tag) {
    mainProxy.handle(tag, CProxy_S(CProxy_S::ckNew(tag, valueOf(tag), peOf(tag))));
  }
  void relay(CProxy_S s, int want) { s.report(want); }
  void entries() { mainProxy.entriesAre(CkMyPe(), CkSingletonEntries()); }
};

#include "ckpt_singleton.def.h"
