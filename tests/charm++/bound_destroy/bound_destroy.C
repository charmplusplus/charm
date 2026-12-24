// bound_destroy: destroying one of two bound arrays leaves the other one
// usable (charm #4460).
//
// A has N elements; B is bound to A. A group entry method (the client of B's
// reduction) destroys B's elements with a broadcast of ckDestroy and, after
// quiescence, creates B2 bound to A and broadcasts to it. Then B and B2 are
// destroyed as arrays (CkArray::ckDestroy), B3 is bound to A, A's elements
// migrate (with 2 or more PEs), A is destroyed while B3 lives, B3's elements migrate, an array C is
// bound to B3, and an array D whose elements destroy themselves in their
// constructors and which then gets one element by insertion. Every stage ends in a reduction that checks which elements
// ran: the count, the indices, the array each element was created for, the
// PE, the number of arrivals, and that a bound element is on the PE of A's
// element. Each destruction and each round of migrations is followed by
// quiescence before the next step, so no step depends on message order.
#include "bound_destroy.decl.h"

/* readonly */ CProxy_Ctl ctlProxy;
/* readonly */ CProxy_El aProxy;
/* readonly */ int N;

enum { F_COUNT, F_STAGE, F_IDX, F_IDXSQ, F_WHICH, F_COLOC, F_PEOK, F_MOVES, NF };

class Main : public CBase_Main {
public:
  Main(CkArgMsg* m) {
    delete m;
    N = 4 * CkNumPes() + 3;
    ctlProxy = CProxy_Ctl::ckNew();
    CkArrayOptions ao(N);
    aProxy = CProxy_El::ckNew(0, ao);
    CkArrayOptions bo(N);
    bo.bindTo(aProxy);
    ctlProxy[0].begin(CProxy_El::ckNew(1, bo));
  }
};

class El : public CBase_El {
  int which, wantPe = -1, moves = 0;

public:
  // Array 5's elements destroy themselves in their constructor: the record
  // stays with their siblings.
  El(int which_) : which(which_) {
    if (which == 5) {
      ctlProxy[0].died();
      ckDestroy();
    }
  }
  El(CkMigrateMessage* m) {}
  void pup(PUP::er& p) {
    p | which;
    p | wantPe;
    p | moves;
  }
  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    moves++;
  }
  void run(int stage, bool checkA) {
    int f[NF];
    f[F_COUNT] = 1;
    f[F_STAGE] = stage;
    f[F_IDX] = thisIndex;
    f[F_IDXSQ] = thisIndex * thisIndex;
    f[F_WHICH] = which;
    f[F_COLOC] = checkA && aProxy[thisIndex].ckLocal() != nullptr;
    f[F_PEOK] = wantPe < 0 || wantPe == CkMyPe();
    f[F_MOVES] = moves;
    contribute(sizeof(f), f, CkReduction::sum_int,
               CkCallback(CkIndex_Ctl::done(nullptr), ctlProxy[0]));
  }
  void hop() {
    wantPe = (CkMyPe() + 1) % CkNumPes();
    migrateMe(wantPe);
  }
};

class Ctl : public CBase_Ctl {
  int stage = 1, hops = 0, deaths = 0;
  CProxy_El b, b2, b3, c, d;

  // The reduction of this stage came from all N elements of array `which`.
  void check(CkReductionMsg* m, int which, int coloc, int moves) {
    CkEnforce(m->getSize() == NF * sizeof(int));
    const int* f = (const int*)m->getData();
    const int want[NF] = {N, N * stage, N * (N - 1) / 2, (N - 1) * N * (2 * N - 1) / 6,
                          N * which, coloc, N, moves};
    static const char* name[NF] = {"elements", "stage", "index sum", "index square sum",
                                   "array tag", "on the PE of A's element", "on the wanted PE",
                                   "arrivals"};
    bool ok = true;
    for (int i = 0; i < NF; i++)
      if (f[i] != want[i]) {
        CkPrintf("bound_destroy FAIL: stage %d, %s: %d, expected %d\n", stage, name[i], f[i],
                 want[i]);
        ok = false;
      }
    if (!ok) CkAbort("bound_destroy: wrong reduction");
    CkPrintf("bound_destroy: stage %d ok (%d elements of array %d)\n", stage, N, which);
    delete m;
  }
  CProxy_El bindNew(int which, const CProxy_El& to) {
    CkArrayOptions o(N);
    o.bindTo(to);
    return CProxy_El::ckNew(which, o);
  }
  void afterQD() { CkStartQD(CkCallback(CkIndex_Ctl::settled(), thisProxy[0])); }
  static void destroyArray(const CProxy_El& a) { CProxy_CkArray(a.ckGetArrayID()).ckDestroy(); }

public:
  Ctl() {}
  void begin(CProxy_El b_) {
    b = b_;
    b.run(1, true);
  }
  void died() { deaths++; }
  void done(CkReductionMsg* m) {
    const bool multi = CkNumPes() > 1;
    switch (stage) {
      case 1:  // B ran: destroy its elements by broadcast, then a new array bound to A
        check(m, 1, N, 0);
        b.ckDestroy();
        stage = 2;
        afterQD();
        break;
      case 2:
        check(m, 2, N, 0);
        stage = 3;
        aProxy.run(3, true);
        break;
      case 3:  // A, with B's elements gone; destroy B (empty) and B2 as arrays
        check(m, 0, N, 0);
        destroyArray(b);
        destroyArray(b2);
        stage = 4;
        afterQD();
        break;
      case 4:
        check(m, 3, N, 0);
        stage = 5;
        aProxy.run(5, true);
        break;
      case 5:  // A again; next its elements migrate
        check(m, 0, N, 0);
        stage = 6;
        if (multi) {
          hops = 1;
          aProxy.hop();
        }
        afterQD();
        break;
      case 6:
        check(m, 0, N, N * hops);
        stage = 7;
        b3.run(7, true);
        break;
      case 7:  // B3 moved with A; now A is destroyed and B3 lives on
        check(m, 3, N, N * hops);
        destroyArray(aProxy);
        stage = 8;
        afterQD();
        break;
      case 8:
        check(m, 3, 0, N * hops);
        stage = 9;
        if (multi) {
          hops = 2;
          b3.hop();
        }
        afterQD();
        break;
      case 9:  // B3 migrated after A's destruction; bind a new array to B3
        check(m, 3, 0, N * hops);
        c = bindNew(4, b3);
        stage = 10;
        c.run(10, false);
        break;
      case 10:
        check(m, 4, 0, 0);
        stage = 11;
        b3.run(11, false);
        break;
      case 11:  // D bound to B3; each element destroys itself as it is built
        check(m, 3, 0, N * hops);
        d = bindNew(5, b3);
        stage = 12;
        afterQD();
        break;
      case 12:  // B3 after D's elements died in their constructors
        check(m, 3, 0, N * hops);
        if (deaths != N) CkAbort("bound_destroy FAIL: %d of D's %d elements destroyed themselves", deaths, N);
        // D has no element left: insert one, and a reduction over D is its alone
        d[N / 2].insert(6);
        stage = 13;
        d.run(13, false);
        break;
      case 13: {
        CkEnforce(m->getSize() == NF * sizeof(int));
        const int* f = (const int*)m->getData();
        if (f[F_COUNT] != 1 || f[F_STAGE] != 13 || f[F_IDX] != N / 2 || f[F_WHICH] != 6)
          CkAbort("bound_destroy FAIL: stage 13, D has %d elements (index sum %d, tag sum %d), "
                  "expected the one inserted at %d", f[F_COUNT], f[F_IDX], f[F_WHICH], N / 2);
        CkPrintf("bound_destroy: stage 13 ok (1 element of array 6, D's only one)\n");
        delete m;
        CkPrintf("bound_destroy PASS\n");
        CkExit();
        break;
      }
    }
  }
  // Quiescence: the destruction or the migrations of the last stage are done
  // on every PE.
  void settled() {
    switch (stage) {
      case 2:
        b2 = bindNew(2, aProxy);
        b2.run(2, true);
        break;
      case 4:
        b3 = bindNew(3, aProxy);
        b3.run(4, true);
        break;
      case 6: aProxy.run(6, true); break;
      case 8: b3.run(8, false); break;
      case 9: b3.run(9, false); break;
      case 12: b3.run(12, false); break;
    }
  }
};

#include "bound_destroy.def.h"
