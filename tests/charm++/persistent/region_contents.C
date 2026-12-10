/* region_contents: an owner's migration leaves out the contents of a
 * CkRegion::alloc region made with CkRegion::SkipDeadContents when they are
 * dead, and carries every other alloc region's (CkRegion::contentsLive,
 * doc/internals/persistent-family.md, "Dead contents"); for a region of user
 * memory contentsLive() applies the same rule and the pup decides. Each case
 * is one owner element (element 0 of a new array, on PE 0) that is the origin
 * of its own targets, so its puts land when CkPut returns; it migrates once
 * per case, at a load-balancing step (AtSync; run with +balancer RotateLB,
 * which moves it to the next PE). At its ResumeFromSync it reports how many of
 * its CkRegion::alloc regions the migration did not carry (the runtime's
 * per-PE count, read in ckAboutToMigrate and in the pack) and what
 * contentsLive() said in its pup; the main chare checks both against the case.
 * Every round's action checks every byte of the round, so a region that was
 * not carried but should have been fails there or at the resume's check. In
 * one PE nothing migrates and only the data are checked.
 *
 * At its AtSync the owner is quiet for the family (no round partly filled, no
 * action pending), so a counter's value is either the N it was re-armed with
 * or 0 (a complete round not re-armed): of the rule's conditions on the value,
 * only the fired round can be seen at a step (a partly filled round aborts,
 * region_errors).
 *
 * Usage: region_contents [case ...|all] [-data_only]
 *
 * -data_only: the counts and contentsLive() are printed, not checked, so that
 * only the bytes decide (to see which data a wrong skip would lose).
 *
 * The alloc regions of every case below but keep and owner_written are made
 * with SkipDeadContents, so that the rule decides.
 *
 * Not carried (the contents are dead):
 *   dead         a counter of 1; round 1's action re-arms and calls AtSync.
 *   dead_auto    an AutoRearm counter of 1; round 1's action calls AtSync.
 *   user_dead    as dead, with a region of the element's own memory: its pup
 *                asks contentsLive(), which must say false, and then carries
 *                only the buffer's size.
 *
 * Carried without SkipDeadContents (the default), in the state that the rule
 * calls dead:
 *   keep         as dead_auto: the resume checks round 1's bytes.
 *   owner_written  as dead, and after the re-arm the owner writes the region
 *                itself; at the resume the owner (its own origin) reads it
 *                with CkGet and checks it. With the rule applied to every
 *                alloc region, as before this default, those bytes were lost.
 *
 * Carried with SkipDeadContents, each for one condition of the rule:
 *   fired        round 2's action reads and calls AtSync without re-arming
 *                (a fired round not re-armed); the resume checks round 2's
 *                bytes, then re-arms.
 *   uncounted    piece 1 has a target without a counter: its bytes, put in
 *                round 1, must be intact at the resume.
 *   never_armed  the owner fills the region and migrates before any transfer
 *                (no re-arm yet): the resume checks the fill.
 *   no_targets   the owner fills a region that has no target and migrates.
 *   user_live    as fired, with a region of the element's own memory:
 *                contentsLive() must say true.
 *
 * Each case has a 60 s watchdog.
 */
#include "region_contents.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere, CkTargetStateForTest
#include "pup_stl.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;

enum Case { DEAD, DEAD_AUTO, USER_DEAD, FIRED, UNCOUNTED, NEVER_ARMED, NO_TARGETS, KEEP, OWNER_WRITTEN, USER_LIVE,
            NCASES };
static const char* caseNames[NCASES] = {"dead",       "dead_auto", "user_dead",     "fired",    "uncounted",
                                        "never_armed", "no_targets", "keep", "owner_written", "user_live"};
// the cases whose alloc region is made without SkipDeadContents
static bool defaultCase(int c) { return c == KEEP || c == OWNER_WRITTEN; }
static bool userCase(int c) { return c == USER_DEAD || c == USER_LIVE; }
// the alloc regions a migration in case c must not carry
static int skipOf(int c) { return c == DEAD || c == DEAD_AUTO ? 1 : 0; }

static const size_t S = 4096;

static inline unsigned char pat(int c, int piece, int round, size_t k) {
  return (unsigned char)(c * 31 + piece * 13 + round * 7 + k * 3 + 1);
}
static void fill(char* p, int c, int piece, int round) {
  for (size_t k = 0; k < S; k++) p[k] = (char)pat(c, piece, round, k);
}
static void check(const char* p, int c, int piece, int round, const char* what) {
  for (size_t k = 0; k < S; k++)
    if ((unsigned char)p[k] != pat(c, piece, round, k))
      CkAbort("region_contents: %s: %s, piece %d, round %d: byte %zu is %d, expected %d\n", caseNames[c], what, piece,
              round, k, (unsigned char)p[k], pat(c, piece, round, k));
}
static bool migrating() { return CkNumPes() > 1; }

static int caseSerial = 0;
static const char* curName = "";
static void watchdog(void* arg, double) {
  if ((int)(intptr_t)arg == caseSerial) CkAbort("region_contents: %s not finished after 60 s\n", curName);
}

class Main : public CBase_Main {
  std::vector<int> cases;
  size_t next = 0;
  int cur = -1;
  bool arrivedSeen = false, doneSeen = false, dataOnly = false;
  CProxy_Dd dd;

  void maybeEnd() {
    if (!doneSeen || (migrating() && !arrivedSeen)) return;
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

public:
  Main(CkArgMsg* m) {
    for (int i = 1; i < m->argc; i++) {
      std::string a = m->argv[i];
      if (a == "-data_only") {
        dataOnly = true;
        continue;
      }
      bool found = false;
      for (int k = 0; k < NCASES; k++)
        if (a == "all" || a == caseNames[k]) {
          cases.push_back(k);
          found = true;
        }
      if (!found) CkAbort("region_contents: unknown case %s\n", a.c_str());
    }
    if (cases.empty())
      for (int k = 0; k < NCASES; k++) cases.push_back(k);
    delete m;
    mainProxy = thisProxy;
    CkPrintf("region_contents: %d PEs, %d processes\n", CkNumPes(), CkNumNodes());
    runNext();
  }
  void runNext() {
    if (next == cases.size()) {
      caseSerial++;
      CkPrintf("region_contents: all cases passed\n");
      CkExit();
      return;
    }
    cur = cases[next++];
    arrivedSeen = doneSeen = false;
    curName = caseNames[cur];
    CcdCallFnAfter(watchdog, (void*)(intptr_t)++caseSerial, 60000.0);
    dd = CProxy_Dd::ckNew();
    dd[0].insert(cur, 0);
    dd.doneInserting();
  }
  // at the owner's resume after its migration: the alloc regions not
  // carried, the number the case expects, what contentsLive() said in the pup
  void arrived(int c, int skipped, int expectSkip, int queryLive, int fromPe, int pe) {
    if (c != cur || arrivedSeen) CkAbort("region_contents: an arrival of case %s during %s\n", caseNames[c], curName);
    arrivedSeen = true;
    if (pe == fromPe) CkAbort("region_contents: %s: the owner did not migrate from PE %d\n", curName, fromPe);
    const int wantLive = userCase(c) ? (c == USER_LIVE) : !expectSkip;
    if (dataOnly) {
      CkPrintf("region_contents: %s: %d alloc regions not carried (expected %d), contentsLive() %d (expected %d)\n",
               curName, skipped, expectSkip, queryLive, wantLive);
      maybeEnd();
      return;
    }
    if (expectSkip != skipOf(c))
      CkAbort("region_contents: %s: expected %d skipped, the case says %d\n", curName, expectSkip, skipOf(c));
    if (skipped != expectSkip)
      CkAbort("region_contents: %s: the migration did not carry %d CkRegion::alloc regions, expected %d\n", curName,
              skipped, expectSkip);
    if (queryLive != wantLive)
      CkAbort("region_contents: %s: contentsLive() said %d in the pup, expected %d\n", curName, queryLive, wantLive);
    CkPrintf("region_contents: %s: %s (PE %d to PE %d)\n", curName, queryLive ? "carried" : "not carried", fromPe, pe);
    maybeEnd();
  }
  void caseDone(int c) {
    if (c != cur || doneSeen) CkAbort("region_contents: case %s finished during %s\n", caseNames[c], curName);
    doneSeen = true;
    maybeEnd();
  }
  void quiet() {
    CkPrintf("region_contents: %s passed\n", curName);
    // its element will not join another step; the next case's step starts once
    // every PE has destroyed it
    CProxy_CkArray(dd.ckGetArrayID()).ckDestroy();
    CkStartQD(CkCallback(CkIndex_Main::runNext(), thisProxy));
  }
};

class Dd : public CBase_Dd {
  int c = -1, round = 0, fromPe = -1, destroys = 0, destroysExpected = 0;
  int skipped = 0, expectSkip = 0, queryLive = 1;
  uint64_t skipBase = 0;
  bool moving = false;
  std::vector<char> buf;   // the user cases' region
  std::vector<char> src[4];
  CkRegion reg;
  CkCounter ctr;
  CkTarget t0, t1;

  CkCallback mine(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  char* piece(int k) const { return (char*)reg.data() + k * S; }
  void put(const CkTarget& t, int k, int r, int slot) {
    src[slot].resize(S);
    fill(src[slot].data(), c, k, r);
    CkPut(t, src[slot].data(), S);
  }
  void allocRegion(int pieces) {
    reg = CkRegion::alloc(pieces * S, defaultCase(c) ? 0 : CkRegion::SkipDeadContents);
    for (int k = 0; k < pieces; k++) reg.addPiece(k * S, S);
  }
  void userRegion(int pieces) {
    buf.assign(pieces * S, 0);
    reg = CkRegion(buf.data(), buf.size());
    for (int k = 0; k < pieces; k++) reg.addPiece(k * S, S);
  }
  void counter(int n, int flags = 0, const CkEntryOptions* o = nullptr) {
    ctr = CkCounter(n, mine(CkIndex_Dd::action(NULL)), flags, o);
  }
  CkTarget self(int k) { return reg.target(k, ctr, thisProxy[thisIndex]); }
  // the load-balancing step; ResumeFromSync goes on
  void step() {
    moving = true;
    fromPe = CkMyPe();
    AtSync();
  }
  void finish() {
    destroys = destroysExpected = 0;
    CkCallback cb = mine(CkIndex_Dd::destroyed());
    if (reg.valid()) reg.destroy(cb), destroysExpected++;
    if (ctr.valid()) ctr.destroy(cb), destroysExpected++;
  }

public:
  Dd(int c_) : c(c_) {
    usesAtSync = true;
    expectSkip = skipOf(c);
    switch (c) {
      case DEAD:
      case FIRED:
      case OWNER_WRITTEN:
        allocRegion(1);
        counter(1);
        t0 = self(0);
        break;
      case DEAD_AUTO:
        allocRegion(1);
        counter(1, CkCounter::AutoRearm);
        t0 = self(0);
        break;
      case KEEP:
        allocRegion(1);
        counter(1, CkCounter::AutoRearm);
        t0 = self(0);
        break;
      case UNCOUNTED:
        allocRegion(2);
        counter(1);
        t0 = self(0);
        t1 = reg.target(1, thisProxy[thisIndex]);  // no counter
        break;
      case NEVER_ARMED:
        allocRegion(1);
        fill(piece(0), c, 0, 0);
        counter(1);
        t0 = self(0);
        break;
      case NO_TARGETS:
        allocRegion(1);
        fill(piece(0), c, 0, 0);
        break;
      case USER_DEAD:
        userRegion(1);
        counter(1);
        t0 = self(0);
        break;
      case USER_LIVE:
        userRegion(1);
        counter(1);
        t0 = self(0);
        break;
    }
    thisProxy[0].go();
  }
  Dd(CkMigrateMessage* m) : CBase_Dd(m) {}

  void pup(PUP::er& p) {
    if (p.isPacking()) {
      // this migration's pack, which ran after ckAboutToMigrate
      skipped = (int)(CkPersistentMigrationCountsHere().contentsSkipped - skipBase);
      queryLive = reg.valid() ? reg.contentsLive() : 1;
    }
    p | c;
    p | round;
    p | fromPe;
    p | destroys;
    p | destroysExpected;
    p | skipped;
    p | expectSkip;
    p | queryLive;
    p | skipBase;
    p | moving;
    p | src[0];
    p | src[1];
    p | src[2];
    p | src[3];
    p | reg;
    p | ctr;
    p | t0;
    p | t1;
    // a region of the element's own memory: its bytes travel only if live
    int live = p.isUnpacking() || !reg.valid() ? 1 : reg.contentsLive();
    p | live;
    size_t n = buf.size();
    p | n;
    if (p.isUnpacking()) buf.resize(n);
    if (live && n > 0) PUParray(p, buf.data(), n);
    if (p.isUnpacking() && userCase(c) && reg.valid()) reg.reopen(buf.data());
  }

  void ckAboutToMigrate() {
    ArrayElement::ckAboutToMigrate();
    skipBase = CkPersistentMigrationCountsHere().contentsSkipped;
  }


  // round 1
  void go() {
    switch (c) {
      case NEVER_ARMED:
      case NO_TARGETS:
        step();
        break;
      case UNCOUNTED:
        put(t1, 1, 1, 1);  // not counted
        put(t0, 0, 1, 0);
        break;
      default:
        put(t0, 0, 1, 0);
    }
  }

  void action(CkDataMsg* m) {
    const int r = (int)CkGetRefNum(m);
    delete m;
    if (r != round + 1) CkAbort("region_contents: %s: the action of round %d after round %d\n", caseNames[c], r, round);
    round = r;
    char what[64];
    snprintf(what, sizeof(what), "round %d's action on PE %d", r, CkMyPe());
    check(piece(0), c, 0, r, what);
    if (r == 2 || c == NEVER_ARMED) {
      if (c == FIRED || c == USER_LIVE) {
        step();  // not re-armed: the resume reads round 2 again
        return;
      }
      finish();
      return;
    }
    switch (c) {
      case DEAD:
      case USER_DEAD:
      case UNCOUNTED:
      case OWNER_WRITTEN:
        ctr.rearm(1);
        if (c == OWNER_WRITTEN) fill(piece(0), c, 0, 9);  // the owner's own data: no transfer lands
        step();
        break;
      case DEAD_AUTO:
      case KEEP:
        step();
        break;
      case FIRED:
      case USER_LIVE:
        ctr.rearm(1);
        put(t0, 0, 2, 2);
        break;
    }
  }

  void ResumeFromSync() {
    if (!moving) return;
    moving = false;
    if (migrating()) mainProxy.arrived(c, skipped, expectSkip, queryLive, fromPe, CkMyPe());
    char what[64];
    snprintf(what, sizeof(what), "at the resume on PE %d", CkMyPe());
    switch (c) {
      case FIRED:
      case USER_LIVE:
        check(piece(0), c, 0, 2, what);
        ctr.rearm(1);
        finish();
        break;
      case UNCOUNTED:
        check(piece(1), c, 1, 1, what);
        put(t0, 0, 2, 2);
        break;
      case NEVER_ARMED:
        check(piece(0), c, 0, 0, what);
        put(t0, 0, 1, 0);
        break;
      case NO_TARGETS:
        check(piece(0), c, 0, 0, what);
        finish();
        break;
      case KEEP:
        check(piece(0), c, 0, 1, what);
        put(t0, 0, 2, 2);
        break;
      case OWNER_WRITTEN:
        ownerRead();
        break;
      case DEAD:
      case DEAD_AUTO:
      case USER_DEAD:
        put(t0, 0, 2, 2);
        break;
    }
  }

  // owner_written: the owner reads what it wrote, as an origin would, then
  // round 2
  void ownerRead() {
    src[3].assign(S, 0);
    CkGet(src[3].data(), S, t0, CkPutOpts().done(mine(CkIndex_Dd::ownerReadDone())));
  }
  void ownerReadDone() {
    char what[64];
    snprintf(what, sizeof(what), "the owner's CkGet on PE %d", CkMyPe());
    check(src[3].data(), c, 0, 9, what);
    put(t0, 0, 2, 2);
  }
  void destroyed() {
    if (++destroys == destroysExpected) mainProxy.caseDone(c);
  }
};

#include "region_contents.def.h"
