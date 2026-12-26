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
//
// Section s (0 or 1) has the elements i with i % 3 == s. Each contribution
// is {1, s + 1, g}, g counting the member's contributions from 1, so every
// result must name its section, have every member's contribution, and be a
// reduction of this round that was not delivered before.
#include <vector>
#include "section_proxycookie.decl.h"
#include "ckmulticast.h"

CProxy_Main mainProxy;
int mode;
int burst;

struct WorkMsg : public CkMcastBaseMsg, public CMessage_WorkMsg {};

static const int N = 16, STRIDE = 3;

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
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-mode") && i + 1 < m->argc) mode = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-rounds") && i + 1 < m->argc) rounds = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-burst") && i + 1 < m->argc) burst = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-migrate")) migrate = true;
      else if (!strcmp(m->argv[i], "-late")) late = true;
    }
    delete m;
    mainProxy = thisProxy;
    arr = CProxy_Elem::ckNew(N);
    for (int s = 0; s < 2; s++) {
      std::vector<CkArrayIndex1D> idx;
      for (int i = s; i < N; i += STRIDE) idx.push_back(CkArrayIndex1D(i));
      nMembers[s] = (int)idx.size();
      sec[s] = CProxySection_Elem::ckNew(arr.ckGetArrayID(), idx.data(), nMembers[s]);
      seen[s].assign(rounds * burst + 1, false);
    }
    CkPrintf("section_proxycookie: mode %d, sections of %d and %d of %d elements, %d PEs, "
             "%d rounds of %d%s\n", mode, nMembers[0], nMembers[1], N, CkNumPes(), rounds,
             burst, migrate ? ", migrating" : "");
    if (mode == 0) {
      arr.take(sec[0], sec[1]);
    } else {
      sec[0].prime(new WorkMsg);
      sec[1].prime(new WorkMsg);
      CkStartQD(CkCallback(CkIndex_Main::primed(), thisProxy));
    }
  }
  void primed() {
    CkPrintf("multicasts delivered\n");
    arr.take(sec[0], sec[1]);
  }
  void result(CkReductionMsg *m) {
    if (m->getSize() != 3 * (int)sizeof(int)) CkAbort("result of %d bytes", m->getSize());
    int *v = (int *)m->getData();
    int n = v[0];
    int s = n > 0 ? v[1] / n - 1 : -1;
    int g = n > 0 ? v[2] / n : 0;
    if (s < 0 || s > 1 || n != nMembers[s] || v[1] != n * (s + 1) || v[2] != n * g ||
        g <= round * burst || g > (round + 1) * burst || seen[s][g])
      CkAbort("round %d: wrong result {%d, %d, %d}", round + 1, v[0], v[1], v[2]);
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
      arr.again();
    }
  }
  void moved() { arr.again(); }
};

class Elem : public CBase_Elem {
  CkSectionInfo cookie;  // empty until take(), or prime() in mode 2
  int sec;               // the section this element is in, or -1
  int g = 0;             // contributions made
  void contributeBurst() {
    CkCallback cb(CkIndex_Main::result(NULL), mainProxy);
    for (int k = 0; k < burst; k++) {
      int v[3] = {1, sec + 1, ++g};
      // cookie is passed by reference: contribute advances its reduction number
      CProxySection_Elem::contribute(sizeof(v), v, CkReduction::sum_int, cookie, cb);
    }
  }
public:
  Elem() : sec(thisIndex % STRIDE < 2 ? thisIndex % STRIDE : -1) {}
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}
  void pup(PUP::er &p) { p | cookie; p | sec; p | g; }
  void prime(WorkMsg *m) {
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
