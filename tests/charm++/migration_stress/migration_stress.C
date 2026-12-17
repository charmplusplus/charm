// Elements migrate at random while every PE sends them normal, [createhere] and
// [createhome] messages, also through a bound array. After each round the number of
// messages received must equal the number sent. All elements exist from the start, so
// a default constructor call means that a message created a second copy of one.
// Usage: ./migration_stress [b] [seed]   (b: arrays with bounds)
#include <cstdlib>
#include <cstring>
#include <vector>
#include "pup_stl.h"
#include "migration_stress.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Elem elems;
/*readonly*/ CProxy_Sibling siblings;
/*readonly*/ CProxy_Sender senders;
/*readonly*/ int seed;

static const int numElems = 24;
static const int rounds = 10;
static const int sendsPerRound = 200;

class Main : public CBase_Main {
  int round = 0;

public:
  Main(CkArgMsg* m) {
    bool bounds = false;
    seed = 1;
    for (int i = 1; i < m->argc; i++) {
      if (strcmp(m->argv[i], "b") == 0) bounds = true;
      else seed = atoi(m->argv[i]);
    }
    delete m;
    mainProxy = thisProxy;

    CkArrayOptions opts, boundOpts;
    if (bounds) {
      opts.setBounds(numElems);
      boundOpts.setBounds(numElems);
    }
    elems = CProxy_Elem::ckNew(opts);
    boundOpts.bindTo(elems);
    siblings = CProxy_Sibling::ckNew(boundOpts);
    senders = CProxy_Sender::ckNew();
    for (int i = 0; i < numElems; i++) {
      elems[i].insert(i % 2 ? 200000 : 1000, -1);
      siblings[i].insert(0, -1);
    }
    elems.doneInserting();
    siblings.doneInserting();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() { senders.report(); }
  void total(int, long* counts) {
    if (counts[0] != counts[1])
      CkAbort("migration_stress: round %d, seed %d: %ld messages sent, %ld received\n",
              round, seed, counts[0], counts[1]);
    if (round == rounds) {
      CkPrintf("migration_stress: PASS on %d PEs, seed %d, %ld messages\n", CkNumPes(),
               seed, counts[0]);
      CkExit();
      return;
    }
    round++;
    senders.burst();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
};

class Sender : public CBase_Sender {
  unsigned state;

public:
  long sent = 0, received = 0;

  Sender() : state(seed * 7919u + CkMyPe() * 104729u) {}
  int random(int n) {
    state = state * 1103515245u + 12345u;
    return (state >> 8) % n;
  }
  void burst() {
    std::vector<char> data(70000);
    for (int k = 0; k < sendsPerRound; k++) {
      const int i = random(numElems);
      switch (random(8)) {
        case 0: case 1: case 2: elems[i].plain(8, data.data()); break;
        case 3: elems[i].plain(data.size(), data.data()); break;
        case 4: elems[i].here(); break;
        case 5: elems[i].home(); break;
        case 6: siblings[i].plain(); break;
        case 7: siblings[i].here(); break;
      }
      sent++;
      if (k % 10 == 0) elems[random(numElems)].hop(3);
    }
  }
  void report() {
    long counts[2] = {sent, received};
    contribute(sizeof(counts), counts, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, total), mainProxy));
  }
};

static Sender* local() { return senders.ckLocalBranch(); }

class Elem : public CBase_Elem {
  std::vector<char> data;

  void received() {
    Sender* s = local();
    s->received++;
    if (s->random(4) == 0) {
      s->sent++;
      elems[s->random(numElems)].forwarded();
    }
  }

public:
  Elem() {
    CkAbort("migration_stress: second copy of element %d created on PE %d\n", thisIndex,
            CkMyPe());
  }
  Elem(int bytes) : data(bytes) {}
  Elem(CkMigrateMessage*) {}
  void pup(PUP::er& p) { p | data; }
  void plain(int, char*) { received(); }
  void here() { received(); }
  void home() { received(); }
  void forwarded() { local()->received++; }
  void hop(int left) {
    if (left > 0) thisProxy[thisIndex].hop(left - 1);
    const int to = local()->random(CkNumPes());
    if (to != CkMyPe()) migrateMe(to);
  }
};

class Sibling : public CBase_Sibling {
public:
  Sibling() {
    CkAbort("migration_stress: second copy of sibling %d created on PE %d\n", thisIndex,
            CkMyPe());
  }
  Sibling(int) {}
  Sibling(CkMigrateMessage*) {}
  void plain() { local()->received++; }
  void here() { local()->received++; }
};

#include "migration_stress.def.h"
