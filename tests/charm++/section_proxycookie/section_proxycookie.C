// Members of two array sections contribute to section reductions with a COPY
// OF THEIR SECTION PROXY'S OWN COOKIE (proxy.ckGetSectionInfo()), delivered by
// an array broadcast, as SpECTRE's Parallel::Section does (charm issue #3351).
// They never take a cookie from a multicast, except in the control mode.
//
//   -mode 0    no multicast is ever sent to the sections (reduce-only)
//   -mode 1    one multicast to each section first; the members ignore its
//              cookie
//   -mode 2    control: the members take the cookie of that multicast
//              (CkGetSectionInfo) and contribute with it, the documented way
//   -migrate   every element moves to the next PE between rounds
//   -rounds N  rounds (default 4)
//   -burst K   reductions each member contributes to in a row in each round,
//              without waiting for a result (default 1)
//   -late      modes 0 and 1: round 2 contributes with new copies of the proxy
//              cookie, taken after round 1 completed; the home PE must abort
//   -mcastevery  mode 1: a multicast to each section before every round, not
//              only the first; a member aborts if one reaches it without the
//              tree (SimpleSend), which a contribution made with a copy must
//              not cause
//   -frag      modes 0 and 1: contribute in fragments of one int (fragSize);
//              the home PE must abort
//   -skip P    the elements start in blocks on the PEs other than P, so PE P
//              has no member of either section (with -migrate only in the
//              first round; P 0 is the sections' home PE) and the other PEs
//              hold uneven counts
//
// Section s (0 or 1) has the elements i with i % 3 == s. Each contribution
// is {1, s + 1, g, g * g}, g counting the member's contributions from 1, so
// every result must name its section, have every member's contribution
// exactly once, and be a reduction of this round that was not delivered
// before. Every member checks the number of multicasts it has received.
#include <vector>
#include "section_proxycookie.decl.h"
#include "ckmulticast.h"

CProxy_Main mainProxy;
int mode;
int burst;
bool mcastEvery;
bool frag;
int skipPe;

struct WorkMsg : public CkMcastBaseMsg, public CMessage_WorkMsg {};

static const int N = 16, STRIDE = 3;

// -skip: element i goes to block i * (PEs - 1) / N of the PEs other than skipPe
class SkipMap : public CkArrayMap {
public:
  SkipMap() {}
  SkipMap(CkMigrateMessage *m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex &idx) override {
    int k = idx.data()[0] * (CkNumPes() - 1) / N;
    return k < skipPe ? k : k + 1;
  }
};

class Main : public CBase_Main {
  CProxy_Elem arr;
  CProxySection_Elem sec[2];
  int nMembers[2];
  std::vector<bool> seen[2];
  int round = 0, rounds = 4, got = 0;
  bool migrate = false, late = false;
public:
  Main(CkArgMsg *m) {
    mode = 0;
    burst = 1;
    mcastEvery = false;
    frag = false;
    skipPe = -1;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-mode") && i + 1 < m->argc) mode = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-rounds") && i + 1 < m->argc) rounds = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-burst") && i + 1 < m->argc) burst = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-migrate")) migrate = true;
      else if (!strcmp(m->argv[i], "-late")) late = true;
      else if (!strcmp(m->argv[i], "-mcastevery")) mcastEvery = true;
      else if (!strcmp(m->argv[i], "-frag")) frag = true;
      else if (!strcmp(m->argv[i], "-skip") && i + 1 < m->argc) skipPe = atoi(m->argv[++i]);
      else CkAbort("section_proxycookie: unknown argument %s", m->argv[i]);
    }
    if (mcastEvery && mode != 1) CkAbort("section_proxycookie: -mcastevery needs -mode 1");
    if (skipPe >= CkNumPes() || (skipPe >= 0 && CkNumPes() < 2))
      CkAbort("section_proxycookie: -skip needs a PE number, and 2 PEs or more");
    delete m;
    mainProxy = thisProxy;
    CkArrayOptions opts(N);
    if (skipPe >= 0) opts.setMap(CProxy_SkipMap::ckNew());
    arr = CProxy_Elem::ckNew(opts);
    for (int s = 0; s < 2; s++) {
      std::vector<CkArrayIndex1D> idx;
      for (int i = s; i < N; i += STRIDE) idx.push_back(CkArrayIndex1D(i));
      nMembers[s] = (int)idx.size();
      sec[s] = CProxySection_Elem::ckNew(arr.ckGetArrayID(), idx.data(), nMembers[s]);
      seen[s].assign(rounds * burst + 1, false);
    }
    char empty[32] = "";
    if (skipPe >= 0) snprintf(empty, sizeof(empty), ", PE %d empty", skipPe);
    CkPrintf("section_proxycookie: mode %d, sections of %d and %d of %d elements, %d PEs, "
             "%d rounds of %d%s%s%s%s\n", mode, nMembers[0], nMembers[1], N, CkNumPes(), rounds,
             burst, migrate ? ", migrating" : "", mcastEvery ? ", multicast every round" : "",
             frag ? ", in fragments" : "", empty);
    if (mode == 0) arr.take(sec[0], sec[1]);
    else multicast();
  }
  // One multicast to each section; the round starts when they are delivered
  void multicast() {
    sec[0].prime(new WorkMsg);
    sec[1].prime(new WorkMsg);
    CkStartQD(CkCallback(CkIndex_Main::primed(), thisProxy));
  }
  void primed() {
    CkPrintf("multicasts delivered\n");
    if (round == 0) arr.take(sec[0], sec[1]);
    else arr.again();
  }
  void result(CkReductionMsg *m) {
    if (m->getSize() != 4 * (int)sizeof(int)) CkAbort("result of %d bytes", m->getSize());
    int *v = (int *)m->getData();
    int n = v[0];
    int s = n > 0 ? v[1] / n - 1 : -1;
    int g = n > 0 ? v[2] / n : 0;
    if (s < 0 || s > 1 || n != nMembers[s] || v[1] != n * (s + 1) || v[2] != n * g ||
        v[3] != n * g * g || g <= round * burst || g > (round + 1) * burst || seen[s][g])
      CkAbort("round %d: wrong result {%d, %d, %d, %d}", round + 1, v[0], v[1], v[2], v[3]);
    seen[s][g] = true;
    delete m;
    if (++got < 2 * burst) return;
    got = 0;
    round++;
    CkPrintf("round %d: %d reductions in each section\n", round, burst);
    if (round == rounds) {
      CkPrintf("section_proxycookie mode %d: PASSED\n", mode);
      CkExit();
    } else if (late) {
      arr.take(sec[0], sec[1]);
    } else if (migrate) {
      arr.move();
      CkStartQD(CkCallback(CkIndex_Main::moved(), thisProxy));
    } else {
      moved();
    }
  }
  void moved() {
    if (mcastEvery) multicast();
    else arr.again();
  }
};

class Elem : public CBase_Elem {
  CkSectionInfo cookie;  // empty until take(), or prime() in mode 2
  int sec;               // the section this element is in, or -1
  int g = 0;             // contributions made
  int rounds = 0;        // rounds started
  int mcasts = 0;        // multicasts received
  void contributeBurst() {
    // Multicasts received before round rounds + 1: one per round with
    // -mcastevery, else one in modes 1 and 2, none in mode 0
    int want = mcastEvery ? rounds + 1 : (mode == 0 ? 0 : 1);
    if (mcasts != want)
      CkAbort("element %d, round %d: %d multicasts received, expected %d", thisIndex,
              rounds + 1, mcasts, want);
    rounds++;
    CkCallback cb(CkIndex_Main::result(NULL), mainProxy);
    for (int k = 0; k < burst; k++) {
      ++g;
      int v[4] = {1, sec + 1, g, g * g};
      // cookie is passed by reference: contribute advances its reduction number
      CProxySection_Elem::contribute(sizeof(v), v, CkReduction::sum_int, cookie, cb, -1,
                                     frag ? (int)sizeof(int) : -1);
    }
  }
public:
  Elem() : sec(thisIndex % STRIDE < 2 ? thisIndex % STRIDE : -1) {
    if (CkMyPe() == skipPe) CkAbort("element %d created on PE %d (-skip)", thisIndex, CkMyPe());
  }
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}
  void pup(PUP::er &p) { p | cookie; p | sec; p | g; p | rounds; p | mcasts; }
  void prime(WorkMsg *m) {
    // A multicast reaches a member without the tree (SimpleSend) only after
    // the root has seen members move, which contributions made with a copy
    // of the proxy cookie must not report
    if (mode != 2 && m->gpe() == -1)
      CkAbort("element %d on PE %d: a multicast arrived by SimpleSend", thisIndex, CkMyPe());
    mcasts++;
    if (mode == 2) CkGetSectionInfo(cookie, m);
    delete m;
  }
  void take(CProxySection_Elem a, CProxySection_Elem b) {
    if (sec < 0) return;
    if (mode != 2) cookie = (sec == 0 ? a : b).ckGetSectionInfo();  // SpECTRE: Section::cookie_
    contributeBurst();
  }
  void again() { if (sec >= 0) contributeBurst(); }
  void move() { migrateMe((CkMyPe() + 1) % CkNumPes()); }
};

#include "section_proxycookie.def.h"
