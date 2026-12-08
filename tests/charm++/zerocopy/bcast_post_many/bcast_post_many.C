// Zero-copy Post API broadcasts to an array, several in flight at once. Each
// round sends A and then B to every element; an element that ran a post entry
// method must find the data in the buffer it posted, and every element must
// receive both once. On every element the post entry methods run in the order
// the broadcasts were sent, and an element that receives the data without its
// post entry method (an arrival) gets the process's copy, not a pointer into
// another element's buffer. A round that does not finish in 60 s aborts the
// run, after every PE prints the state of its elements.
//
//   d: a default array, 4 elements per PE. Before each round the first element
//      of one PE moves to the PE half the machine away (another process when
//      there are two), or back, so it can arrive while a broadcast is in flight
//      there. No PE is left without an element, which would lose the broadcast
//      (#4364).
//   s: an array with stable locations, 4 elements per PE.
//   e: one process; one element, on PE 0. The other PEs wait in an entry method
//      until the element's post entry method for B has sent it afterB() and
//      that has run, so PE 0 takes both broadcasts and the empty PEs report last.
//   h: +p1; the element posts half of each source, into a buffer that ends at
//      an inaccessible page (POSIX only).
//   l: a default array, 3 elements per PE, with a late primary. In each process
//      the first PE (the others wait, as in e) takes both broadcasts, and the
//      element that posts A, the primary, posts its buffer with CkPostBuffer
//      only after its post entry method for B, so B's data arrives first and
//      every other element of the process is behind for B when A's arrives.
//      With a third argument, the last element other than the primary to
//      finish the round on PE round % PEs then, from its entry method for B,
//      which runs as it catches up to B, destroys itself (x; a new element
//      takes its place there), moves to the next PE at once with ckEmigrate
//      (g), or asks to with migrateMe (m), which moves it after the entry
//      method.
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>
#include <algorithm>
#include <cstring>
#include <thread>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "bcast_post_many.decl.h"

static constexpr int N = 4096;

CProxy_Main mainProxy;
CProxy_Elem elems;
int mode;
int action;
int rounds;
int firstNew;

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

// Per process: the round up to which its waiting PEs are released, and the
// round whose A its primary posts late (l)
static std::atomic<int> spinRelease{-1};
static std::atomic<int> lateA{-1};

class Elem;
static thread_local std::vector<Elem *> localElems;
static std::mutex allMutex;
static std::vector<Elem *> allElems;
// l: the round whose primary is on this PE, and how many of this PE's other
// elements have finished the round
static thread_local int primaryHere = -1;
static thread_local int finishedRound = -1, finished = 0;

class Main : public CBase_Main {
  int *a, *b;
  int waiting = 0, insertPe = -1, reports = 0;

  void startRound() {
    CcdCallFnAfter(watchdog, (void *)(intptr_t)currentRound, 60000);
    if ((mode == 'e' || mode == 'l') && CkNumPes() > CkNumNodes())
      spinners.spin(currentRound);
    else
      send();
  }

  void send() {
    const int r = currentRound;
    for (int i = 0; i < N; i++) { a[i] = valA(r, i); b[i] = valB(r, i); }
    waiting = action == '-' ? 1 : 2;
    if (mode == 'd') elems[4 * (r % CkNumPes())].leave(r);
    elems.recvA(CkSendBuffer(a), N, r);
    elems.recvB(CkSendBuffer(b), N, r);
  }

  // A round ends with its reduction and, with an action, the leaver's report;
  // a destroyed element's replacement is inserted before the next round
  void step() {
    if (--waiting > 0) return;
    if (insertPe >= 0) {
      waiting = 1;
      elems[firstNew + currentRound].insert(insertPe);
      insertPe = -1;
      return;
    }
    if (++currentRound == rounds) {
      CkPrintf("bcast_post_many %c %c: %d rounds passed\n", mode, action, rounds);
      delete[] a;
      delete[] b;
      CkExit();
      return;
    }
    startRound();
  }

  void skip(const char *why) {
    CkPrintf("bcast_post_many %c: needs %s, skipped\n", mode, why);
    CkExit();
  }

public:
  Main(CkArgMsg *m) {
    mode = m->argc > 1 ? m->argv[1][0] : 'd';
    rounds = m->argc > 2 ? atoi(m->argv[2]) : 100;
    action = m->argc > 3 ? m->argv[3][0] : '-';
    delete m;
    mainProxy = thisProxy;
    if (std::strchr("dsehl", mode) == nullptr || std::strchr("-xgm", action) == nullptr)
      CkAbort("bcast_post_many: unknown mode %c or action %c\n", mode, action);
    if (mode == 'e' && (CkNumNodes() != 1 || CkNumPes() < 2))
      { skip("one process with two or more PEs"); return; }
    if (mode == 'h' && CkNumPes() != 1)
      { skip("one PE"); return; }
    if ((action == 'g' || action == 'm') && CkNumPes() < 2)
      { skip("two or more PEs"); return; }
    if (action != '-' && mode != 'l')
      CkAbort("bcast_post_many: x, g and m go with mode l\n");
#if defined(_WIN32)
    if (mode == 'h')
      { skip("mmap"); return; }
#endif
    a = new int[N];
    b = new int[N];
    spinners = CProxy_Spinner::ckNew();
    if (mode == 'e' || mode == 'h') {
      firstNew = 1;
      elems = CProxy_Elem::ckNew();
      elems[0].insert(0);
      elems.doneInserting();
    } else {
      firstNew = (mode == 'l' ? 3 : 4) * CkNumPes();
      CkArrayOptions opts(firstNew);
      if (mode == 's') opts.setStaticInsertion(true).setAnytimeMigration(false);
      if (action == 'x') opts.setBounds(firstNew + rounds);  // room for the new elements
      elems = CProxy_Elem::ckNew(opts);
    }
    startRound();
  }

  // e, l: every PE but the first of each process is waiting
  void spinning() {
    if (++reports == CkNumPes() - CkNumNodes()) {
      reports = 0;
      send();
    }
  }

  void left(int pe) { insertPe = pe; step(); }
  void settled() { step(); }
  void done() { step(); }
};

class Spinner : public CBase_Spinner {
public:
  Spinner() {}
  void dump(int r);
  void spin(int r) {
    if (CkMyRank() == 0) return;
    mainProxy.spinning();
    while (spinRelease.load() < r) std::this_thread::yield();
  }
};

class Elem : public CBase_Elem {
  int *bufA = nullptr, *bufB = nullptr;
  void *region = nullptr;
  size_t regionSize = 0;
  int postA = -1, postB = -1, gotA = -1, gotB = -1, moved = -1;
  int last = -1;                    // 2r for A of round r, 2r + 1 for B
  int lateRound = -1, lateTag = 0;  // l: the round whose A this primary posts late
  bool settle = false;              // l, g or m: report the arrival to Main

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

  void enlist() {
    localElems.push_back(this);
    std::lock_guard<std::mutex> g(allMutex);
    allElems.push_back(this);
  }

  void delivered(int k) {
    if (k <= last)
      CkAbort("bcast_post_many: element %d on PE %d: %c of round %d delivered after %c of round %d\n",
              thisIndex, CkMyPe(), "AB"[k % 2], k / 2, "AB"[last % 2], last / 2);
    last = k;
  }

  // Data delivered without the post entry method comes from the copy
  void fromCopy(const char *w, const int *data, int r, int k) {
    delivered(k);
    const uintptr_t p = (uintptr_t)data;
    std::lock_guard<std::mutex> g(allMutex);
    for (Elem *e : allElems)
      for (const int *buf : {e->bufA, e->bufB})
        if (buf != nullptr && p >= (uintptr_t)buf && p < (uintptr_t)(buf + posted()))
          CkAbort("bcast_post_many: element %d on PE %d, round %d: %s data without its post entry "
                  "points into element %d's buffer\n", thisIndex, CkMyPe(), r, w, e->thisIndex);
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
    if (gotA != r || gotB != r) return;
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
    if (action == '-' || lateRound == r || CkMyPe() != r % CkNumPes()) return;
    if (finishedRound != r) { finishedRound = r; finished = 0; }
    if (++finished < (int)localElems.size() - (primaryHere == r ? 1 : 0)) return;
    settle = action != 'x';
    if (action == 'x') {
      mainProxy.left(CkMyPe());
      ckDestroy();
    } else if (action == 'g') {
      ckEmigrate((CkMyPe() + 1) % CkNumPes());
    } else {
      migrateMe((CkMyPe() + 1) % CkNumPes());
    }
  }

public:
  void show(int r) {
    CkError("DUMP PE %d elem %d: gotA %d gotB %d postA %d postB %d moved %d last %d (round %d)\n",
            CkMyPe(), thisIndex, gotA, gotB, postA, postB, moved, last, r);
  }
  Elem() {
    allocate();
    enlist();
    if (thisIndex >= firstNew) mainProxy.settled();
  }
  Elem(CkMigrateMessage *m) : CBase_Elem(m) { enlist(); }
  ~Elem() {
    localElems.erase(std::find(localElems.begin(), localElems.end(), this));
    {
      std::lock_guard<std::mutex> g(allMutex);
      allElems.erase(std::find(allElems.begin(), allElems.end(), this));
    }
#if !defined(_WIN32)
    if (region != nullptr) { munmap(region, regionSize); return; }
#endif
    delete[] bufA;
    delete[] bufB;
  }

  void pup(PUP::er &p) {
    p | postA; p | postB; p | gotA; p | gotB; p | moved;
    p | last; p | lateRound; p | lateTag; p | settle;
    if (p.isUnpacking()) {
      std::lock_guard<std::mutex> g(allMutex);
      allocate();
    }
    PUParray(p, bufA, posted());
    PUParray(p, bufB, posted());
  }

  void ckJustMigrated() {
    CBase_Elem::ckJustMigrated();
    if (settle) {
      settle = false;
      mainProxy.settled();
    }
  }

  // Moves at once, and only while it has no post entry of this round, whose
  // buffer would be left behind (migrateMe would queue the move)
  void leave(int r) {
    if (postA == r || postB == r || CkNumPes() == 1) return;
    moved = r;
    ckEmigrate((CkMyPe() + CkNumPes() / 2) % CkNumPes());
  }

  void afterB(int r) { spinRelease.store(r); }

  void postLate(int r) {
    CkPostBuffer(bufA, (size_t)posted(), lateTag);
    spinRelease.store(r);
  }

  void recvA(int *&data, int &n, int &r, CkNcpyBufferPost *ncpyPost) {
    delivered(2 * r);
    postA = r; data = bufA; n = posted();
    // l: the first A post entry of the round in this process is the primary's,
    // since the others run only after its transfer
    int prev = lateA.load();
    if (mode == 'l' && prev < r && lateA.compare_exchange_strong(prev, r)) {
      lateRound = r;
      primaryHere = r;
      lateTag = CkNewPostTag();
      CkMatchBuffer(ncpyPost, 0, lateTag);
    }
  }
  void recvB(int *&data, int &n, int &r, CkNcpyBufferPost *ncpyPost) {
    delivered(2 * r + 1);
    postB = r; data = bufB; n = posted();
    if (mode == 'e') thisProxy[thisIndex].afterB(r);
    if (lateRound == r) thisProxy[thisIndex].postLate(r);
  }

  void recvA(int *data, int n, int r) {
    if (gotA == r) CkAbort("bcast_post_many: element %d received A of round %d twice\n", thisIndex, r);
    if (postA != r) fromCopy("A", data, r, 2 * r);
    check("A", data, bufA, r, postA, valA);
    gotA = r;
    received(r);
  }
  void recvB(int *data, int n, int r) {
    if (gotB == r) CkAbort("bcast_post_many: element %d received B of round %d twice\n", thisIndex, r);
    if (postB != r) fromCopy("B", data, r, 2 * r + 1);
    check("B", data, bufB, r, postB, valB);
    gotB = r;
    received(r);
  }
};

void Spinner::dump(int r) {
  for (Elem *e : localElems) e->show(r);
}
#include "bcast_post_many.def.h"
