// Zero-copy Post API broadcasts to an array, several in flight at once. Each
// round sends A and then B to every element; an element that ran a post entry
// method must find the data in the buffer it posted, and every element must
// receive both once. A round that does not finish in 60 s aborts the run,
// after every PE prints the state of its elements.
//
//   d: a default array, 4 elements per PE. Before each round the first element
//      of one PE moves to the PE half the machine away (another process when
//      there are two), or back, so it can arrive while a broadcast is in flight
//      there. No PE is left without an element, which would lose the broadcast
//      (#4364).
//   s: an array with stable locations, 4 elements per PE.
//   e: one process; one element, on PE 0. Every other PE is held in an entry
//      method while the round starts, so PE 0 takes the broadcast and the
//      empty PEs report last.
//   h: +p1; the element posts half of each source, into a buffer that ends at
//      an inaccessible page (POSIX only).
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <thread>
#include <chrono>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "bcast_post_many.decl.h"

static constexpr int N = 4096;

CProxy_Main mainProxy;
CProxy_Elem elems;
int mode;
int rounds;

static int valA(int r, int i) { return r * 131 + i; }
static int valB(int r, int i) { return r * 137 + i + 7; }
static int posted() { return mode == 'h' ? N / 2 : N; }

static int currentRound = 0;
static CProxy_Spinner spinners;
static void abortNow(void *arg, double)
{
  CkAbort("bcast_post_many %c: round %d did not finish in 60 s\n", mode, currentRound);
}
static void watchdog(void *arg, double)
{
  if (currentRound == (int)(intptr_t)arg) {
    spinners.dump(currentRound);
    CcdCallFnAfter(abortNow, nullptr, 2000);
  }
}
class Elem;
static thread_local std::vector<Elem *> localElems;

class Main : public CBase_Main {
  int *a, *b;
  int numElems;

  void send() {
    const int r = currentRound;
    for (int i = 0; i < N; i++) { a[i] = valA(r, i); b[i] = valB(r, i); }
    CcdCallFnAfter(watchdog, (void *)(intptr_t)r, 60000);
    if (mode == 'd') elems[4 * (r % CkNumPes())].leave(r);
    elems.recvA(CkSendBuffer(a), N, r);
    elems.recvB(CkSendBuffer(b), N, r);
  }

public:
  Main(CkArgMsg *m) {
    mode = m->argc > 1 ? m->argv[1][0] : 'd';
    rounds = m->argc > 2 ? atoi(m->argv[2]) : 100;
    delete m;
    mainProxy = thisProxy;
    if ((mode == 'e' && (CkNumNodes() != 1 || CkNumPes() < 2)) || (mode == 'h' && CkNumPes() != 1)) {
      CkPrintf("bcast_post_many %c: needs %s, skipped\n", mode,
               mode == 'e' ? "one process with two or more PEs" : "one PE");
      CkExit();
      return;
    }
#if defined(_WIN32)
    if (mode == 'h') {
      CkPrintf("bcast_post_many h: needs mmap, skipped\n");
      CkExit();
      return;
    }
#endif
    a = new int[N];
    b = new int[N];
    spinners = CProxy_Spinner::ckNew();
    CkArrayOptions opts;
    if (mode == 'e' || mode == 'h') {
      numElems = 1;
      elems = CProxy_Elem::ckNew();
      elems[0].insert(0);
      elems.doneInserting();
    } else {
      numElems = 4 * CkNumPes();
      opts = CkArrayOptions(numElems);
      if (mode == 's') opts.setStaticInsertion(true).setAnytimeMigration(false);
      elems = CProxy_Elem::ckNew(opts);
    }
    if (mode == 'e')
      spinners.spin();
    else
      send();
  }

  // e: the empty PEs report, then stay busy for a while
  void spinning() {
    static int n = 0;
    if (++n == CkNumPes() - 1) {
      n = 0;
      send();
    }
  }

  void done() {
    if (++currentRound == rounds) {
      CkPrintf("bcast_post_many %c: %d rounds passed\n", mode, rounds);
      delete[] a;
      delete[] b;
      CkExit();
      return;
    }
    if (mode == 'e')
      spinners.spin();
    else
      send();
  }
};

class Spinner : public CBase_Spinner {
public:
  Spinner() {}
  void dump(int r);
  void spin() {
    if (CkMyPe() == 0) return;
    mainProxy.spinning();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
};

class Elem : public CBase_Elem {
  int *bufA = nullptr, *bufB = nullptr;
  void *region = nullptr;
  size_t regionSize = 0;
  int postA = -1, postB = -1, gotA = -1, gotB = -1, moved = -1;

  void allocate() {
#if !defined(_WIN32)
    if (mode == 'h') {
      // Each buffer ends where an inaccessible page begins
      const size_t page = sysconf(_SC_PAGESIZE);
      const size_t bytes = ((posted() * sizeof(int) + page - 1) / page) * page;
      regionSize = 2 * (bytes + page);
      char *p = (char *)mmap(nullptr, regionSize, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED) CkAbort("bcast_post_many: mmap failed\n");
      mprotect(p + bytes, page, PROT_NONE);
      mprotect(p + 2 * bytes + page, page, PROT_NONE);
      region = p;
      bufA = (int *)(p + bytes - posted() * sizeof(int));
      bufB = (int *)(p + 2 * bytes + page - posted() * sizeof(int));
      return;
    }
#endif
    bufA = new int[N];
    bufB = new int[N];
  }

  void check(const char *w, int *data, int *buf, int r, int post, int (*val)(int, int)) {
    // An element that moved this round may take the data without its post entry
    if (post != r && moved != r)
      CkAbort("bcast_post_many: element %d on PE %d, round %d: %s post entry did not run\n",
              thisIndex, CkMyPe(), r, w);
    for (int i = 0; i < posted(); i++)
      if (data[i] != val(r, i) || (post == r && buf[i] != val(r, i)))
        CkAbort("bcast_post_many: element %d on PE %d, round %d: %s data[%d] = %d, buf[%d] = %d, "
                "expected %d\n", thisIndex, CkMyPe(), r, w, i, data[i], i, buf[i], val(r, i));
  }

  void received(int r) {
    if (gotA == r && gotB == r) contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }

public:
  void show(int r) {
    CkError("DUMP PE %d elem %d: gotA %d gotB %d postA %d postB %d moved %d (round %d)\n", CkMyPe(),
             thisIndex, gotA, gotB, postA, postB, moved, r);
  }
  Elem() { allocate(); localElems.push_back(this); }
  Elem(CkMigrateMessage *m) : CBase_Elem(m) { localElems.push_back(this); }
  ~Elem() {
    localElems.erase(std::find(localElems.begin(), localElems.end(), this));
#if !defined(_WIN32)
    if (region != nullptr) { munmap(region, regionSize); return; }
#endif
    delete[] bufA;
    delete[] bufB;
  }

  void pup(PUP::er &p) {
    p | postA; p | postB; p | gotA; p | gotB; p | moved;
    if (p.isUnpacking()) allocate();
    PUParray(p, bufA, posted());
    PUParray(p, bufB, posted());
  }

  // Moves at once, and only while it has no post entry of this round, whose
  // buffer would be left behind (migrateMe would queue the move)
  void leave(int r) {
    if (postA == r || postB == r || CkNumPes() == 1) return;
    moved = r;
    ckEmigrate((CkMyPe() + CkNumPes() / 2) % CkNumPes());
  }

  void recvA(int *&data, int &n, int &r, CkNcpyBufferPost *ncpyPost) {
    postA = r; data = bufA; n = posted();
  }
  void recvB(int *&data, int &n, int &r, CkNcpyBufferPost *ncpyPost) {
    postB = r; data = bufB; n = posted();
  }

  void recvA(int *data, int n, int r) {
    if (gotA == r) CkAbort("bcast_post_many: element %d received A of round %d twice\n", thisIndex, r);
    check("A", data, bufA, r, postA, valA);
    gotA = r;
    received(r);
  }
  void recvB(int *data, int n, int r) {
    if (gotB == r) CkAbort("bcast_post_many: element %d received B of round %d twice\n", thisIndex, r);
    check("B", data, bufB, r, postB, valB);
    gotB = r;
    received(r);
  }
};

void Spinner::dump(int r) {
  for (Elem *e : localElems) e->show(r);
}
#include "bcast_post_many.def.h"
