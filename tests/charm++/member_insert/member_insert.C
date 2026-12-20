// Elements of a chare array insert new elements into the same array, with no
// beginInserting() or doneInserting() (manual, "Dynamic Insertion", insertion
// by elements of the same array).
//
// Usage: ./member_insert [-steps N]
//
// Main inserts two elements per PE, indexed by heap numbers B .. B+n-1 (B a
// power of two, at least n), calls doneInserting() and broadcasts step(0).
// At step s every element contributes {mass, 1, split, s, s*s, first} to one
// sum reduction, the only reduction over the array, so round s is step s. An
// element that splits then inserts its children 2h and 2h+1 on its own PE,
// each with half its mass, and destroys itself; splits start at step 1, after
// the first reduction has completed (see splits()). The reduction's target
// checks the round and broadcasts step(s+1).
//
// The checks, at every step:
// - the masses sum to the initial total, and the count of contributions is
//   the previous count plus the previous step's splits: the round counts
//   every live element once and no destroyed one;
// - the sums of s and s*s are count*s and count*s*s: every contribution in
//   round s was made at step s;
// - the count of first contributions is twice the previous step's splits:
//   a child inserted after its parent contributed to round s contributes
//   first to round s+1;
// - each element receives step(t) for every t after the step that inserted
//   it, in order, and not that step's own broadcast.
//
// A watchdog aborts if a step makes no progress for 30 s.

#include "member_insert.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Piece pieceProxy;
/*readonly*/ int extraDepth;  // levels below the initial elements a split may reach
/*readonly*/ int baseDepth;   // depth of the initial elements' heap numbers

static int depthOf(int h)
{
  int d = -1;
  for (unsigned u = (unsigned)h; u != 0; u >>= 1) d++;
  return d;
}

// Deterministic: about one element in three splits at each step from step 1,
// while it has room below it. None splits at step 0: step(0) can reach a PE
// before doneInserting() does, and a child inserted there would be counted in
// round 0, which it never receives. Round 0 completes only after
// doneInserting() has reached every PE.
static bool splits(int h, int s)
{
  if (s == 0 || depthOf(h) - baseDepth >= extraDepth) return false;
  const unsigned x = (unsigned)h * 2654435761u + (unsigned)s * 40503u;
  return (x >> 16) % 3 == 0;
}

class Main : public CBase_Main
{
  int nSteps = 12, step = 0, watched = -1;
  long long total = 0, expectCount = 0, expectFirst = 0, nSplits = 0, maxCount = 0;

public:
  Main(CkArgMsg* m)
  {
    for (int i = 1; i < m->argc; i++)
    {
      if (!strcmp(m->argv[i], "-steps") && i + 1 < m->argc) nSteps = atoi(m->argv[++i]);
      else CkAbort("member_insert: unknown argument %s\n", m->argv[i]);
    }
    delete m;
    mainProxy = thisProxy;
    extraDepth = 4;

    const int n = 2 * CkNumPes();
    int base = 1;
    while (base < n) base <<= 1;
    baseDepth = depthOf(base);

    pieceProxy = CProxy_Piece::ckNew();
    for (int i = 0; i < n; i++)
    {
      const long long mass = 1000 + i;
      pieceProxy[base + i].insert(mass, -1, i % CkNumPes());
      total += mass;
    }
    pieceProxy.doneInserting();
    expectCount = expectFirst = maxCount = n;
    CcdCallFnAfter(watchdogTick, this, 30000);
    pieceProxy.step(0);
  }

  static void watchdogTick(void* arg, double) { ((Main*)arg)->watchdog(); }
  void watchdog()
  {
    if (step == watched)
      CkAbort("member_insert: no progress for 30 s at step %d (expecting %lld contributions)\n",
              step, expectCount);
    watched = step;
    CcdCallFnAfter(watchdogTick, this, 30000);
  }

  void stepDone(int n, long long* v)
  {
    const long long count = v[1];
    if (v[0] != total)
      CkAbort("member_insert: step %d: masses sum to %lld, expected %lld\n", step, v[0], total);
    if (count != expectCount)
      CkAbort("member_insert: step %d: %lld contributions, expected %lld live elements\n", step,
              count, expectCount);
    if (v[3] != count * step || v[4] != count * step * step)
      CkAbort("member_insert: step %d: the round holds contributions made at other steps "
              "(sum of steps %lld, of squares %lld, count %lld)\n",
              step, v[3], v[4], count);
    if (v[5] != expectFirst)
      CkAbort("member_insert: step %d: %lld first contributions, expected %lld (the children "
              "inserted at step %d)\n",
              step, v[5], expectFirst, step - 1);
    nSplits += v[2];
    expectCount = count + v[2];
    expectFirst = 2 * v[2];
    if (count > maxCount) maxCount = count;
    if (++step == nSteps)
    {
      CkPrintf("member_insert: %d steps passed on %d PEs: %lld splits, up to %lld elements\n",
               nSteps, CkNumPes(), nSplits, maxCount);
      CkExit();
      return;
    }
    pieceProxy.step(step);
  }
};

class Piece : public CBase_Piece
{
  long long mass = 0;
  int next = 0;  // the next step this element expects
  bool first = true;

public:
  Piece(long long m, int born) : mass(m), next(born + 1) {}
  Piece(CkMigrateMessage* m) : CBase_Piece(m) {}

  void pup(PUP::er& p)
  {
    p | mass;
    p | next;
    p | first;
  }

  void step(int s)
  {
    if (s != next)
      CkAbort("member_insert: element %d received step %d, expected step %d\n", thisIndex, s,
              next);
    next = s + 1;
    const bool split = splits(thisIndex, s);
    long long v[6] = {mass, 1, split ? 1 : 0, s, (long long)s * s, first ? 1 : 0};
    first = false;
    contribute(sizeof(v), v, CkReduction::sum_long_long,
               CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
    if (!split) return;
    // Contributed first: the children's first round is step s+1's, and they
    // do not receive this step's broadcast.
    const long long left = mass / 2;
    thisProxy[2 * thisIndex].insert(left, s, CkMyPe());
    thisProxy[2 * thisIndex + 1].insert(mass - left, s, CkMyPe());
    ckDestroy();
  }
};

#include "member_insert.def.h"
