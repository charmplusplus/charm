// Runs one load balancer (+balancer ...) on a deterministic, imbalanced load
// and checks the placement after each AtSync step.
//
// Elements report a modelled load (usesAutoMeasure = false, UserSetLBLoad),
// so the checks do not depend on timing: the statistics use the loads they
// set. Time spent outside elements is the PEs' measured background, which the
// Makefile's runs leave out of the balancers' statistics (+LBNoBackground)
// except with -spin. PackedMap starts 3/4 of the
// elements on PE 0 and the rest on PEs 1..P/2-1 (all on PE 0 when P < 4),
// leaving the upper half of the PEs empty. Every element exchanges a message with both ring
// neighbours each iteration, so communication-aware balancers see a graph.
// Elements with i % nonmig == 0 (-nonmig, default 16, 0 for none) are
// non-migratable and must never move.
//
// After each step one sum reduction gives element count and index sum, pup
// checksum failures, migrations, and the per-PE load of that step's loads on
// the placement before and after the step. PE 0 then checks the class given
// with -expect:
//   improve  max/avg after <= tol * lower bound; on the first step it must
//            also be strictly better than before; with -maxmig F, later
//            steps move at most F of the migratable elements (refinement)
//   rotate   every migratable element moved from PE p to (p+1)%P
//   dummy    no element moved
//   random   integrity checks only
//   distlb   what DistributedLB guarantees whatever its random choices and the
//            order of its messages, with r its target ratio
//            (+DistLBTargetRatio) and avg the mean load over all PEs: nothing
//            moves while the busiest PE is within r x avg; otherwise a PE that
//            gives load started above r x avg and ends above r x avg less the
//            largest migratable element load, and a PE that receives load
//            started below r x avg and ends at most at the first phase's
//            threshold max(r x avg, (max + avg) / 2), so the busiest PE gets
//            no busier.
//            Step 0 must move an element when every PE below r x avg has room
//            under it for the lightest migratable element of the busiest PE;
//            that fails only if no gossip message reached the busiest PE (each
//            PE sends at most 2 log2 P + 1 rounds to two random PEs; with 4 PEs
//            the chance is below 1e-7)
// -expect also takes one class per step separated by slashes, for runs that
// give several +balancer options (step s uses the s-th class, the last one
// for the rest): -expect rotate/dummy.
// The lower bound is max(total/P, largest migratable load, largest
// non-migratable load on one PE). With -localfreq F the balancer is taken to
// balance only within each process except on steps s with (s+1)%F == 0 (a
// TreeLB process level with a root step_freq of F); on those other steps the
// bound is computed per process.
//
// With -profile zero every element reports a load of 0 to the balancer, and
// the checks count each element as one unit: the balancer has to spread the
// elements by count.
//
// -profile distinct is the heavy profile plus i/16 for element i, so that no
// two elements have the same load: a balancer that sorts by load then sees the
// same order whatever order the statistics arrived in.
//
// With -profile tail the last quarter of the elements (with 4 or more PEs, the
// ones the initial placement keeps off PE 0) weigh 6 units each and the others
// 1, on every step.
//
// With -grid X the elements form an X by n/X torus (X and n/X at least 3) and
// each exchanges a message with its four neighbours instead of two on a ring.
// -profile block is 1 unit everywhere and, from step 2 on, 3 units in the
// lower left quarter-by-quarter square of that torus (the first n/16 elements
// without -grid).
//
// With -noise f an element reports its load times 1 + f while it is on a PE p
// with (p + step) % 4 == 0, as a measured load that is off on some PEs; the
// checks use the true loads. With -noisegroup g as well, the PEs whose load is
// off are those of every other block of g PEs, (p / g + step) % 2 == 0: with
// +LBTestDevices P/g, a whole device group.
//
// With -edges 0 the elements exchange no messages: the object graph has no
// edges.
//
// With -manual 1 load balancing is manual (TurnManualLBOn on every PE): AtSync
// does not start a step; after every element has called AtSync a reduction
// reaches Main, which calls CkStartLB().
//
// With -leave p PE p is no longer available from step 1 on: after step 0 PE 0
// clears it in the availability vector (set_avail_vector), and only then do
// the elements go on. With -return k PE 0 makes p available again after step
// k-1 in the same way. The checks then count the other PEs, fail if a
// migratable element is left on p, and fail if any process's vector
// (get_avail_vector) differs from the one of the step that just ended. With
// -availpe q PE q makes the call instead, which aborts unless q is 0. With
// -availlen k the vector has k entries instead of one per PE, and with
// -availnone 1 no PE is available in it, for tests that such vectors abort.
//
// With -scale k every element reports its load times 2^-k; the checks keep the
// unscaled loads. A power of two scales every sum and comparison exactly, so a
// balancer whose decisions depend only on load ratios decides the same.
//
// With -spin s, in step 0, element 3n/4 (on PE 1 when P >= 4) has the Spinner
// group busy-wait s seconds of wall time on its PE before it calls AtSync. A
// group's entry method is not object time, so this is background load of that
// PE in the balancer's statistics; Spinner checks that the background reached
// s at the end of its entry method (the background does not decrease before
// the step reads it).
//
// With -device 1 (GPU builds only) every element reports its load as device
// time (setObjGPUTime) and a share of it as host time (setObjTime): a sixteenth,
// or s times with -hostshare s. The PEs that drive the same GPU
// (hapiMyDeviceKey) form a group, as CentralLB groups them, and only -expect
// improve is checked. The step is taken as LBLoadDim.h models it: the largest
// group's device time or the busiest PE's host time, whichever is larger. It
// must stay within the tolerance of its lower bound, the larger of the device
// bound -- max(total/groups, largest migratable load, largest non-migratable
// load of a group), over the groups with an available PE -- and the host
// bound, the PE bound above times the share. So
// a balance of device time that leaves one PE's host time setting the step
// fails.
//
// -evacuate only (with -leave p, for +LBEvacuateOnly) also fails a step that
// started with a migratable element on p (an evacuation step) and moved a
// migratable element off another PE, or left a PE which received elements more
// than one element load (plus slack for the background time the balancer adds)
// above the least loaded available PE: the elements that stay count before the
// movers are placed, each on the least loaded PE. With -device 1 the same holds
// for the GPU groups, and for the PEs within a group. It also fails unless p
// held migratable load before step 1. The later steps are checked as -expect
// says, as steps that balance the available PEs.
//
// With -trigger 1 the program starts each step as SpECTRE does: no element
// calls AtSync (usesAtSync false); each sets its load itself (setObjTime in
// UserSetLBLoad, which the runtime calls only for AtSync clients) and joins a
// reduction to Main, which waits for quiescence and calls go() on a
// one-element, non-migratable Trigger array on PE 0, the job's only AtSync
// client. The step has to run on every PE, the PEs without an AtSync client
// included, and balance and move the elements that did not call AtSync; it
// resumes only the Trigger, whose ResumeFromSync tells Main. An element whose
// ResumeFromSync the runtime calls fails the step. Main then sends every
// element one message, a broadcast on even steps and one send per element on
// odd ones; each element answers with its report, so the count checks that
// every element got it. The rows add +LBSyncResume, so that the trigger is
// resumed only after every PE has made its moves.
//
//   ./lbsweep +p4 -expect improve [-tol 1.34] [-n 64] [-steps 3]
//       [-profile heavy|distinct|ramp|uniform|zero|tail] [-nonmig 16] [-maxmig 0.5]
//       [-localfreq 1] [-manual 0] [-leave p] [-return k] [-availpe q] [-availlen P]
//       [-availnone 0] [-evacuate only]
//       [-scale 0] [-spin 0] [-device 1] [-hostshare 0.0625] [-grid X] [-noise f]
//       [-noisegroup g] [-edges 0] [-trigger 1] +balancer GreedyLB
#include "lbsweep.decl.h"
#if CMK_GPU
#include "hapi.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Spinner spinner;
/* readonly */ int numElems;
/* readonly */ int numSteps;
/* readonly */ int numIters;
/* readonly */ int profile;
/* readonly */ int nonmigEvery;
/* readonly */ int manualLB;
/* readonly */ int leavePe;
/* readonly */ int availLen;
/* readonly */ int availPe;
/* readonly */ int returnStep;
/* readonly */ int availNone;
/* readonly */ int loadScaleExp;
/* readonly */ double spinSec;
/* readonly */ int deviceMode;
/* readonly */ double hostShare;
/* readonly */ int gridX;
/* readonly */ int numNbrs;  // 2 on the ring, 4 on the -grid torus, 0 with -edges 0
/* readonly */ double noiseFrac;
/* readonly */ int noiseGroup;
/* readonly */ int triggerMode;

// Runs on every PE before the main chare: manual mode has to be on everywhere
// before the first AtSync, so the flag is read from argv here as well.
void lbsweepInitProc(void)
{
  char** argv = CkGetArgv();
  for (int a = 0; argv[a] != NULL && argv[a + 1] != NULL; a++)
    if (!strcmp(argv[a], "-manual") && atoi(argv[a + 1]) != 0) TurnManualLBOn();
}

static bool knownClass(const std::string& c)
{
  return c == "improve" || c == "rotate" || c == "dummy" || c == "random" || c == "distlb";
}

enum { PROFILE_HEAVY, PROFILE_DISTINCT, PROFILE_RAMP, PROFILE_UNIFORM, PROFILE_ZERO, PROFILE_TAIL,
       PROFILE_BLOCK };

// Large compared with the real busy time per step, which the balancers add
// as background load.
static const double UNIT = 10.0;

// The load the checks use; PROFILE_ZERO counts elements.
static double loadOf(int i, int step)
{
  switch (profile)
  {
    case PROFILE_HEAVY:
      return UNIT * (((i + 3 * step) % 8 == 0) ? 6.0 : 1.0);
    case PROFILE_DISTINCT:
      return UNIT * (((i + 3 * step) % 8 == 0) ? 6.0 : 1.0) + i / 16.0;
    case PROFILE_RAMP:
      return UNIT * (1 + (i + 5 * step) % 8);
    case PROFILE_TAIL:
      return UNIT * (i >= 3 * numElems / 4 ? 6.0 : 1.0);
    case PROFILE_BLOCK:
    {
      bool in = i < numElems / 16;
      if (gridX > 0)
      {
        const int gy = numElems / gridX;
        in = i % gridX < gridX / 4 && i / gridX < gy / 4;
      }
      return UNIT * (step >= 2 && in ? 3.0 : 1.0);
    }
    default:
      return UNIT;
  }
}

static bool isNonmig(int i) { return nonmigEvery > 0 && i % nonmigEvery == 0; }

static int initialPe(int i)
{
  const int P = CkNumPes();
  const int half = P / 2 > 1 ? P / 2 : 1;
  if (half == 1) return 0;
  const int onZero = (3 * numElems) / 4;
  if (i < onZero) return 0;
  return 1 + (i - onZero) % (half - 1);
}

static double payloadValue(int i, int k) { return i * 1000.0 + k + 0.5; }

// The k-th of the numNbrs elements element i exchanges with.
static int nbrOf(int i, int k)
{
  if (gridX <= 0) return k == 0 ? (i + 1) % numElems : (i + numElems - 1) % numElems;
  const int gy = numElems / gridX, x = i % gridX, y = i / gridX;
  switch (k)
  {
    case 0: return y * gridX + (x + 1) % gridX;
    case 1: return y * gridX + (x + gridX - 1) % gridX;
    case 2: return ((y + 1) % gy) * gridX + x;
    default: return ((y + gy - 1) % gy) * gridX + x;
  }
}

static double ghostValue(int from, int ref) { return from * 7.0 + ref * 0.25; }

// Reduction layout: fixed slots, then three blocks of CkNumPes() doubles.
enum { R_COUNT, R_INDEXSUM, R_BAD, R_MOVED, R_NONMIG_MOVED, R_ROTATE_BAD, R_STAYER_MOVED,
       R_AVAIL_BAD, R_RUNTIME_RESUMED, R_FIXED };
static int rBefore() { return R_FIXED; }
static int rAfter() { return R_FIXED + CkNumPes(); }
static int rNonmig() { return R_FIXED + 2 * CkNumPes(); }
static int rSize() { return R_FIXED + 3 * CkNumPes(); }

// -leave: PE leavePe is unavailable in step s.
static bool leftAt(int s)
{
  return leavePe >= 0 && s >= 1 && (returnStep <= 0 || s < returnStep);
}

class PackedMap : public CBase_PackedMap
{
 public:
  PackedMap() {}
  int procNum(int, const CkArrayIndex& idx) override { return initialPe(idx.data()[0]); }
};

class Elem : public CBase_Elem
{
  Elem_SDAG_CODE
  int step = 0, iter = 0, got = 0;
  int prevPE = -1;
  int bad = 0;
  int runtimeResumes = 0;  // -trigger: calls of ResumeFromSync, which must be none
  std::vector<double> payload;

 public:
  Elem()
  {
    usesAtSync = !triggerMode;
    usesAutoMeasure = false;
    if (isNonmig(thisIndex)) setMigratable(false);
    if (CkMyPe() != initialPe(thisIndex))
      CkAbort("lbsweep: element %d created on PE %d, map says %d\n", thisIndex,
              CkMyPe(), initialPe(thisIndex));
    payload.resize(4 + thisIndex % 5);
    for (size_t k = 0; k < payload.size(); k++) payload[k] = payloadValue(thisIndex, k);
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}

  void pup(PUP::er& p)
  {
    p | step;
    p | iter;
    p | got;
    p | prevPE;
    p | bad;
    p | runtimeResumes;
    p | payload;
  }

  // The runtime's resume. With -trigger the elements do not use AtSync and
  // must not get it.
  void ResumeFromSync()
  {
    if (!triggerMode)
    {
      synced();
      return;
    }
    CkPrintf("lbsweep: the runtime resumed element %d in step %d\n", thisIndex, step);
    runtimeResumes++;
  }

  // With -device 1 the load is device time, and hostShare of it host time.
  void UserSetLBLoad()
  {
    double l =
        profile == PROFILE_ZERO ? 0.0 : std::ldexp(loadOf(thisIndex, step), -loadScaleExp);
    const bool off = noiseGroup > 0 ? (CkMyPe() / noiseGroup + step) % 2 == 0
                                    : (CkMyPe() + step) % 4 == 0;
    if (noiseFrac != 0.0 && off) l *= 1.0 + noiseFrac;
    if (deviceMode)
    {
      setObjGPUTime(l);
      setObjTime(l * hostShare);
    }
    else
      setObjTime(l);
  }

  void sendGhosts()
  {
    const int ref = step * numIters + iter;
    const double v = ghostValue(thisIndex, ref);
    for (int k = 0; k < numNbrs; k++)
      thisProxy[nbrOf(thisIndex, k)].recvGhost(ref, thisIndex, v);
  }

  void checkGhost(int ref, int from, double v)
  {
    bool neighbour = false;
    for (int k = 0; k < numNbrs; k++) neighbour = neighbour || from == nbrOf(thisIndex, k);
    if (!neighbour || v != ghostValue(from, ref))
    {
      CkPrintf("lbsweep: element %d got ghost ref %d from %d value %g\n", thisIndex, ref,
               from, v);
      bad++;
    }
  }

  void report()
  {
    const int P = CkNumPes();
    const int pe = CkMyPe();
    size_t want = 4 + thisIndex % 5;
    bool ok = payload.size() == want;
    for (size_t k = 0; ok && k < want; k++) ok = payload[k] == payloadValue(thisIndex, k);
    if (!ok)
    {
      CkPrintf("lbsweep: element %d payload corrupted after step %d\n", thisIndex, step);
      bad++;
    }
    const bool moved = pe != prevPE;
    const double load = loadOf(thisIndex, step);
    std::vector<double> v(rSize(), 0.0);
    v[R_COUNT] = 1;
    v[R_INDEXSUM] = thisIndex;
    v[R_BAD] = bad;
    v[R_MOVED] = moved;
    v[R_RUNTIME_RESUMED] = runtimeResumes;
    if (isNonmig(thisIndex))
    {
      v[R_NONMIG_MOVED] = moved;
      v[rNonmig() + prevPE] += load;
      if (moved)
        CkPrintf("lbsweep: non-migratable element %d moved from PE %d to %d\n",
                 thisIndex, prevPE, pe);
    }
    else
    {
      v[R_ROTATE_BAD] = pe != (prevPE + 1) % P;
      // Moved off a PE that was available in this step (-leave).
      v[R_STAYER_MOVED] = moved && leftAt(step) && prevPE != leavePe;
    }
    if (leavePe >= 0)
    {
      // This process's vector is the one this step was decided with.
      std::vector<char> av;
      get_avail_vector(av);
      for (int p = 0; p < P; p++)
        if (av[p] != (p == leavePe && leftAt(step) ? 0 : 1)) v[R_AVAIL_BAD] = 1;
    }
    v[rBefore() + prevPE] += load;
    v[rAfter() + pe] += load;
    contribute(v, CkReduction::sum_double, CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }
};

// -trigger 1: the job's one AtSync client, as SpECTRE's AtSyncIndicator.
class Trigger : public CBase_Trigger
{
 public:
  Trigger()
  {
    usesAtSync = true;
    usesAutoMeasure = false;
    setMigratable(false);
  }
  Trigger(CkMigrateMessage* m) : CBase_Trigger(m) {}
  void UserSetLBLoad() override { setObjTime(0.0); }
  void go() { AtSync(); }
  void ResumeFromSync() override
  {
    if (CkMyPe() != 0) CkAbort("lbsweep: the trigger is on PE %d, not on PE 0\n", CkMyPe());
    mainProxy.lbDone();
  }
};

// -spin: busy-waits spinSec on this PE in a group entry method, which is
// background load, then lets element idx call AtSync.
class Spinner : public CBase_Spinner
{
 public:
  Spinner() {}
  void spin(CProxy_Elem elems, int idx)
  {
    const double t0 = CkWallTimer();
    while (CkWallTimer() - t0 < spinSec) {}
    LBRealType total, cpu, idle, bg, bgcpu;
    LBManager::Object()->GetTime(&total, &cpu, &idle, &bg, &bgcpu);
    if (bg < spinSec)
      CkAbort("lbsweep: PE %d background %.3f s after a %.3f s spin\n", CkMyPe(), (double)bg,
              spinSec);
    elems[idx].spun();
  }
};

// -leave: on PE availPe (0 unless -availpe), marks PE pe unavailable, or every
// PE available when pe is -1, then reports to Main.
class Avail : public CBase_Avail
{
 public:
  Avail() {}
  void setAvail(int pe)
  {
    std::vector<char> v(availLen > 0 ? availLen : CkNumPes(), availNone ? 0 : 1);
    if (pe >= 0 && pe < (int)v.size()) v[pe] = 0;
    set_avail_vector(v);
    mainProxy.availSet();
  }
};

// -device: each PE reports the GPU it drives, in its own slot.
class DeviceKey : public CBase_DeviceKey
{
 public:
  DeviceKey()
  {
    std::vector<unsigned long long> k(CkNumPes(), 0);
#if CMK_GPU
    k[CkMyPe()] = hapiMyDeviceKey();
#endif
    contribute(k, CkReduction::sum_ulong_long,
               CkCallback(CkReductionTarget(Main, deviceKeys), mainProxy));
  }
};

class Main : public CBase_Main
{
  std::vector<std::string> expects{"improve"};
  double tol = 4.0 / 3.0;
  double maxMigFrac = 1.0;
  int localFreq = 1;
  std::string evacuate;  // -evacuate: "" or "only"
  int stepsDone = 0;
  int failures = 0;
  // The step summaries and failures again, for the abort message: the abort
  // can end the process before its earlier output is flushed.
  std::string stepText, failText;
  CProxy_PackedMap map;
  CProxy_Avail availGroup;
  CProxy_Trigger trigger;
  int triggerSteps = 0, triggerResumes = 0;  // -trigger
  std::vector<int> groupOf;  // -device: GPU group of each PE
  int numGroups = 0;

  void fail(const char* what)
  {
    CkPrintf("lbsweep: FAIL step %d: %s\n", stepsDone, what);
    failures++;
    failText += "\n  step " + std::to_string(stepsDone) + ": " + what;
  }

  CProxy_Elem elems;

  // PE p is out of the balancer's reach in this step (-leave).
  bool gone(int p) const { return p == leavePe && leftAt(stepsDone); }

  // Lower bound over the available PEs of [lo, hi): average, largest movable
  // load, largest fixed load. An unavailable PE keeps its fixed load, so only
  // its movable load counts toward the others' average.
  double bound(const double* load, const double* fixed, int lo, int hi)
  {
    double total = 0, fixedMax = 0;
    int n = 0;
    for (int p = lo; p < hi; p++)
    {
      total += gone(p) ? load[p] - fixed[p] : load[p];
      fixedMax = std::max(fixedMax, fixed[p]);
      if (!gone(p)) n++;
    }
    double migMax = 0;
    for (int i = 0; i < numElems; i++)
      if (!isNonmig(i)) migMax = std::max(migMax, loadOf(i, stepsDone));
    return std::max(std::max(total / std::max(n, 1), migMax), fixedMax);
  }

 public:
  Main(CkArgMsg* m)
  {
    numElems = 64;
    numSteps = 3;
    numIters = 2;
    profile = PROFILE_HEAVY;
    nonmigEvery = 16;
    manualLB = 0;
    leavePe = -1;
    availLen = 0;
    availPe = 0;
    returnStep = 0;
    availNone = 0;
    loadScaleExp = 0;
    spinSec = 0;
    deviceMode = 0;
    hostShare = 1.0 / 16;
    gridX = 0;
    noiseFrac = 0.0;
    noiseGroup = 0;
    triggerMode = 0;
    int edges = 1;
    for (int a = 1; a < m->argc; a++)
    {
      const char* o = m->argv[a];
      const char* val = a + 1 < m->argc ? m->argv[a + 1] : nullptr;
      if (!val) CkAbort("lbsweep: option %s needs a value\n", o);
      if (!strcmp(o, "-n")) numElems = atoi(val);
      else if (!strcmp(o, "-steps")) numSteps = atoi(val);
      else if (!strcmp(o, "-iters")) numIters = atoi(val);
      else if (!strcmp(o, "-nonmig")) nonmigEvery = atoi(val);
      else if (!strcmp(o, "-expect"))
      {
        expects.clear();
        std::string list = val;
        size_t start = 0, slash;
        do
        {
          slash = list.find('/', start);
          expects.push_back(list.substr(start, slash - start));
          start = slash + 1;
        } while (slash != std::string::npos);
      }
      else if (!strcmp(o, "-manual")) manualLB = atoi(val);
      else if (!strcmp(o, "-tol")) tol = atof(val);
      else if (!strcmp(o, "-maxmig")) maxMigFrac = atof(val);
      else if (!strcmp(o, "-localfreq")) localFreq = atoi(val);
      else if (!strcmp(o, "-leave")) leavePe = atoi(val);
      else if (!strcmp(o, "-availlen")) availLen = atoi(val);
      else if (!strcmp(o, "-availpe")) availPe = atoi(val);
      else if (!strcmp(o, "-return")) returnStep = atoi(val);
      else if (!strcmp(o, "-availnone")) availNone = atoi(val);
      else if (!strcmp(o, "-scale")) loadScaleExp = atoi(val);
      else if (!strcmp(o, "-spin")) spinSec = atof(val);
      else if (!strcmp(o, "-device")) deviceMode = atoi(val);
      else if (!strcmp(o, "-hostshare")) hostShare = atof(val);
      else if (!strcmp(o, "-grid")) gridX = atoi(val);
      else if (!strcmp(o, "-noise")) noiseFrac = atof(val);
      else if (!strcmp(o, "-noisegroup")) noiseGroup = atoi(val);
      else if (!strcmp(o, "-edges")) edges = atoi(val);
      else if (!strcmp(o, "-trigger")) triggerMode = atoi(val);
      else if (!strcmp(o, "-evacuate"))
      {
        evacuate = val;
        if (evacuate != "only") CkAbort("lbsweep: -evacuate takes only\n");
      }
      else if (!strcmp(o, "-profile"))
      {
        if (!strcmp(val, "heavy")) profile = PROFILE_HEAVY;
        else if (!strcmp(val, "distinct")) profile = PROFILE_DISTINCT;
        else if (!strcmp(val, "ramp")) profile = PROFILE_RAMP;
        else if (!strcmp(val, "uniform")) profile = PROFILE_UNIFORM;
        else if (!strcmp(val, "zero")) profile = PROFILE_ZERO;
        else if (!strcmp(val, "tail")) profile = PROFILE_TAIL;
        else if (!strcmp(val, "block")) profile = PROFILE_BLOCK;
        else CkAbort("lbsweep: unknown profile %s\n", val);
      }
      else CkAbort("lbsweep: unknown option %s\n", o);
      a++;
    }
    std::string expectList;
    for (const std::string& c : expects)
    {
      if (!knownClass(c)) CkAbort("lbsweep: unknown -expect class %s\n", c.c_str());
      expectList += (expectList.empty() ? "" : "/") + c;
    }
    // DistributedLB moves only elements above 1e-4 s, which -scale can go below.
    if (loadScaleExp != 0)
      for (const std::string& c : expects)
        if (c == "distlb") CkAbort("lbsweep: -expect distlb takes no -scale\n");
    if (numElems < 1 || numSteps < 1 || numIters < 1 || localFreq < 1)
      CkAbort("lbsweep: bad -n/-steps/-iters/-localfreq\n");
    if (gridX != 0 && (gridX < 3 || numElems % gridX != 0 || numElems / gridX < 3))
      CkAbort("lbsweep: -grid %d needs a multiple of it, at least 3 times it, as -n\n", gridX);
    numNbrs = edges == 0 ? 0 : gridX > 0 ? 4 : 2;
    if (triggerMode && manualLB) CkAbort("lbsweep: -trigger and -manual exclude each other\n");
#if !CMK_GPU
    if (deviceMode) CkAbort("lbsweep: -device needs a GPU build\n");
#endif
    if (deviceMode)
      for (const std::string& c : expects)
        if (c != "improve") CkAbort("lbsweep: -device checks only -expect improve\n");
    if (leavePe == 0 || leavePe >= CkNumPes())
      CkAbort("lbsweep: -leave takes a PE from 1 to %d\n", CkNumPes() - 1);
    if (!evacuate.empty() && leavePe < 0) CkAbort("lbsweep: -evacuate needs -leave\n");
    if (availPe < 0 || availPe >= CkNumPes())
      CkAbort("lbsweep: -availpe takes a PE below %d\n", CkNumPes());
    if (returnStep != 0 && (leavePe < 0 || returnStep < 2 || returnStep >= numSteps))
      CkAbort("lbsweep: -return takes a step from 2 to %d, with -leave\n", numSteps - 1);
    CkPrintf("lbsweep: %d elements on %d PEs in %d processes, %d steps, expect %s, tol %.3f\n",
             numElems, CkNumPes(), CkNumNodes(), numSteps, expectList.c_str(), tol);
    delete m;
    mainProxy = thisProxy;
    map = CProxy_PackedMap::ckNew();
    spinner = CProxy_Spinner::ckNew();
    if (leavePe >= 0) availGroup = CProxy_Avail::ckNew();
    if (triggerMode)
    {
      trigger = CProxy_Trigger::ckNew();
      trigger[0].insert(0);
      trigger.doneInserting();
    }
    if (deviceMode)
      CProxy_DeviceKey::ckNew();  // deviceKeys() creates the elements
    else
      start();
  }

  void start()
  {
    CkArrayOptions opts(numElems);
    opts.setMap(map);
    elems = CProxy_Elem::ckNew(opts);
    elems.run();
  }

  // -device: the GPU of each PE, in PE order; PEs with the same key form a group.
  void deviceKeys(int n, unsigned long long* k)
  {
    std::vector<unsigned long long> keys;
    groupOf.assign(n, -1);
    for (int p = 0; p < n; p++)
    {
      const size_t g = std::find(keys.begin(), keys.end(), k[p]) - keys.begin();
      if (g == keys.size()) keys.push_back(k[p]);
      groupOf[p] = (int)g;
    }
    std::string groups;
    for (int p = 0; p < n; p++) groups += (p ? " " : "") + std::to_string(groupOf[p]);
    CkPrintf("lbsweep: %zu GPU group(s); group of each PE: %s\n", keys.size(), groups.c_str());
    numGroups = (int)keys.size();
    start();
  }

  // -leave: PE availPe has set the availability vector.
  void availSet() { elems.proceed(); }

  // Every element has called AtSync (manual mode only).
  void readyForLB() { CkStartLB(); }

  // -trigger: every element has ended its step. Once nothing is in flight the
  // trigger starts the balancing step.
  void elemsReady() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  void quiet()
  {
    triggerSteps++;
    trigger[0].go();
  }

  // -trigger: the step has resumed the trigger. One message to every element,
  // which answers with its report (stepDone).
  void lbDone()
  {
    const int s = triggerSteps - 1;
    if (++triggerResumes != triggerSteps)
    {
      char msg[128];
      snprintf(msg, sizeof(msg), "the trigger was resumed %d times in %d steps", triggerResumes,
               triggerSteps);
      fail(msg);
      return;
    }
    if (s % 2 == 0)
      elems.resumed(s);
    else
      for (int i = 0; i < numElems; i++) elems[i].resumed(s);
  }

  void stepDone(int n, double* v)
  {
    const int P = CkNumPes();
    const std::string& expect = expects[std::min<size_t>(stepsDone, expects.size() - 1)];
    CkAssert(n == rSize());
    const double* before = v + rBefore();
    const double* after = v + rAfter();
    const double* fixed = v + rNonmig();
    const long count = lround(v[R_COUNT]);
    const long moved = lround(v[R_MOVED]);
    long nonmigCount = 0;
    for (int i = 0; i < numElems; i++) nonmigCount += isNonmig(i);
    const long migratable = numElems - nonmigCount;

    char msg[256];
    if (count != numElems)
    {
      snprintf(msg, sizeof(msg), "%ld elements reported, expected %d", count, numElems);
      fail(msg);
    }
    if (lround(v[R_INDEXSUM]) != (long)numElems * (numElems - 1) / 2) fail("index sum wrong");
    if (lround(v[R_BAD]) != 0) fail("ghost or payload check failed");
    if (lround(v[R_NONMIG_MOVED]) != 0) fail("a non-migratable element moved");
    if (lround(v[R_AVAIL_BAD]) != 0) fail("a process's availability vector is not the step's");
    if (lround(v[R_RUNTIME_RESUMED]) != 0)
      fail("the runtime resumed an element that does not use AtSync");

    double total = 0, maxB = 0, maxA = 0;
    int avail = 0;
    for (int p = 0; p < P; p++)
    {
      maxB = std::max(maxB, before[p]);
      maxA = std::max(maxA, after[p]);
      if (gone(p)) continue;  // its fixed load stays on it, out of the average
      total += after[p];
      avail++;
    }
    const double avg = total / avail;
    if (leavePe >= 0 && gone(leavePe) && after[leavePe] > fixed[leavePe] + 1e-9)
    {
      snprintf(msg, sizeof(msg), "migratable load %.1f left on PE %d, which is not available",
               after[leavePe] - fixed[leavePe], leavePe);
      fail(msg);
    }
    if (!evacuate.empty() && stepsDone == 1 && before[leavePe] <= fixed[leavePe] + 1e-9)
      fail("no migratable load on the leaving PE before step 1, nothing to evacuate");
    // -evacuate only: a step that starts with migratable load on the leaving PE.
    const bool evacStep =
        evacuate == "only" && gone(leavePe) && before[leavePe] > fixed[leavePe] + 1e-9;
    if (evacStep && lround(v[R_STAYER_MOVED]) != 0)
    {
      snprintf(msg, sizeof(msg), "%ld element(s) moved off available PEs",
               lround(v[R_STAYER_MOVED]));
      fail(msg);
    }
    if (evacStep)
    {
      double migMax = 0;
      for (int i = 0; i < numElems; i++)
        if (!isNonmig(i)) migMax = std::max(migMax, loadOf(i, stepsDone));
      // Each mover went to the least loaded group (with -device 1, the PEs
      // sharing a GPU; otherwise each PE alone), and to its least loaded PE.
      const int G = deviceMode ? numGroups : P;
      auto grp = [&](int p) { return deviceMode ? groupOf[p] : p; };
      std::vector<double> gB(G, 0.0), gA(G, 0.0), peMin(G, 1e300);
      std::vector<bool> used(G, false);
      for (int p = 0; p < P; p++)
        if (!gone(p))
        {
          gB[grp(p)] += before[p];
          gA[grp(p)] += after[p];
          peMin[grp(p)] = std::min(peMin[grp(p)], after[p]);
          used[grp(p)] = true;
        }
      double gMin = 1e300;
      for (int g = 0; g < G; g++)
        if (used[g]) gMin = std::min(gMin, gA[g]);
      for (int g = 0; g < G; g++)
        if (used[g] && gA[g] > gB[g] + 1e-9 && gA[g] > gMin + migMax + 1.0)
        {
          snprintf(msg, sizeof(msg), "%s %d received elements up to load %.1f, least loaded %.1f",
                   deviceMode ? "group" : "PE", g, gA[g], gMin);
          fail(msg);
        }
      if (deviceMode)
        for (int p = 0; p < P; p++)
          if (!gone(p) && after[p] > before[p] + 1e-9 && after[p] > peMin[grp(p)] + migMax + 1.0)
          {
            snprintf(msg, sizeof(msg),
                     "PE %d received elements up to load %.1f, least loaded PE of its group %.1f",
                     p, after[p], peMin[grp(p)]);
            fail(msg);
          }
    }
    if (deviceMode)
    {
      // The step as LBLoadDim.h models it: the largest group's device time or
      // the busiest available PE's host time. A group all of whose PEs are
      // gone receives nothing, so the bound and the step after it count only
      // the groups with an available PE.
      std::vector<double> gB(numGroups, 0.0), gA(numGroups, 0.0), gF(numGroups, 0.0);
      std::vector<bool> live(numGroups, false);
      double peMaxB = 0, peMaxA = 0;
      for (int p = 0; p < P; p++)
      {
        gB[groupOf[p]] += before[p];
        gA[groupOf[p]] += after[p];
        gF[groupOf[p]] += fixed[p];
        if (!gone(p)) live[groupOf[p]] = true;
        peMaxB = std::max(peMaxB, before[p]);
        if (!gone(p)) peMaxA = std::max(peMaxA, after[p]);
      }
      int G = 0;
      double gTotal = 0, gMaxB = 0, gMaxA = 0, gFixedMax = 0, migMax = 0;
      for (int g = 0; g < numGroups; g++)
      {
        gMaxB = std::max(gMaxB, gB[g]);
        if (!live[g]) continue;
        G++;
        gTotal += gA[g];
        gMaxA = std::max(gMaxA, gA[g]);
        gFixedMax = std::max(gFixedMax, gF[g]);
      }
      for (int i = 0; i < numElems; i++)
        if (!isNonmig(i)) migMax = std::max(migMax, loadOf(i, stepsDone));
      const double devBound = std::max(std::max(gTotal / G, migMax), gFixedMax);
      const double stepBound = std::max(devBound, hostShare * bound(after, fixed, 0, P));
      const double stepB = std::max(gMaxB, hostShare * peMaxB);
      const double stepA = std::max(gMaxA, hostShare * peMaxA);
      char line[256];
      snprintf(line, sizeof(line),
               "step %d (%s): %d GPU group(s), step/bound %.3f -> %.3f (largest group device "
               "%.3f, busiest PE host %.3f), migrations %ld of %ld",
               stepsDone, expect.c_str(), G, stepB / stepBound, stepA / stepBound,
               gMaxA / stepBound, hostShare * peMaxA / stepBound, moved, migratable);
      CkPrintf("lbsweep: %s\n", line);
      stepText += std::string("\n  ") + line;
      if (stepA > tol * stepBound * (1 + 1e-6))
      {
        snprintf(msg, sizeof(msg), "step/bound %.3f above %.3f", stepA / stepBound, tol);
        fail(msg);
      }
      if (stepsDone == 0 && P > 1 && stepB > stepBound * (1 + 1e-6) && stepA >= stepB * (1 - 1e-6))
        fail("first step did not shorten the step");
      if (stepsDone > 0 && moved > maxMigFrac * migratable)
      {
        snprintf(msg, sizeof(msg), "%ld migrations, more than %.2f of %ld", moved, maxMigFrac,
                 migratable);
        fail(msg);
      }
    }
    else
    {
      const bool local = (stepsDone + 1) % localFreq != 0;
      double lb = bound(after, fixed, 0, P);
      if (local)
        for (int node = 0; node < CkNumNodes(); node++)
          lb = std::max(lb, bound(before, fixed, CkNodeFirst(node),
                                  CkNodeFirst(node) + CkNodeSize(node)));
      char line[256];
      snprintf(line, sizeof(line),
               "step %d (%s): max/avg %.3f -> %.3f, %s bound %.3f, migrations %ld of %ld",
               stepsDone, expect.c_str(), maxB / avg, maxA / avg, local ? "process" : "global",
               lb / avg, moved, migratable);
      CkPrintf("lbsweep: %s\n", line);
      stepText += std::string("\n  ") + line;

      if (expect == "improve")
      {
        if (maxA > tol * lb * (1 + 1e-6))
        {
          snprintf(msg, sizeof(msg), "max/avg %.3f above %.3f x bound %.3f", maxA / avg, tol,
                   lb / avg);
          fail(msg);
        }
        if (stepsDone == 0 && P > 1 && maxB > lb * (1 + 1e-6) && maxA >= maxB * (1 - 1e-6))
          fail("first step did not reduce the max load");
        if (stepsDone > 0 && moved > maxMigFrac * migratable)
        {
          snprintf(msg, sizeof(msg), "%ld migrations, more than %.2f of %ld", moved, maxMigFrac,
                   migratable);
          fail(msg);
        }
      }
      else if (expect == "rotate")
      {
        if (P > 1 && lround(v[R_ROTATE_BAD]) != 0)
        {
          snprintf(msg, sizeof(msg), "%ld migratable elements not moved to the next PE",
                   lround(v[R_ROTATE_BAD]));
          fail(msg);
        }
      }
      else if (expect == "dummy")
      {
        if (moved != 0) fail("elements moved under a balancer that must not move any");
      }
      else if (expect == "distlb")
      {
        const double r = _lb_args.targetRatio();
        double sum = 0;
        int busiest = 0;
        for (int p = 0; p < P; p++)
        {
          sum += before[p];
          if (before[p] > before[busiest]) busiest = p;
        }
        const double mean = sum / P, eps = 1e-9 * std::max(maxB, 1.0);
        const double limit = r * mean, t0 = std::max(limit, (maxB + mean) / 2);
        double wmax = 0;
        for (int i = 0; i < numElems; i++)
          if (!isNonmig(i)) wmax = std::max(wmax, loadOf(i, stepsDone));
        if (maxB < limit - eps && moved != 0)
          fail("elements moved with the busiest PE within the target ratio");
        if (maxB > limit + eps)
        {
          for (int p = 0; p < P; p++)
          {
            if (after[p] > before[p] + eps && (before[p] > limit + eps || after[p] > t0 + eps))
            {
              snprintf(msg, sizeof(msg),
                       "PE %d received load from %.1f to %.1f (limit %.1f, threshold %.1f)", p,
                       before[p], after[p], limit, t0);
              fail(msg);
            }
            if (after[p] < before[p] - eps && before[p] < limit - eps)
            {
              snprintf(msg, sizeof(msg), "PE %d gave load at %.1f, below the limit %.1f", p,
                       before[p], limit);
              fail(msg);
            }
            // A PE gives only while above its threshold, which is never below the limit.
            if (after[p] < before[p] - eps && after[p] < limit - wmax - eps)
            {
              snprintf(msg, sizeof(msg),
                       "PE %d gave load down to %.1f, below the limit %.1f less the largest "
                       "element %.1f",
                       p, after[p], limit, wmax);
              fail(msg);
            }
          }
          // Step 0 starts from the initial map, so the busiest PE's elements are known.
          if (stepsDone == 0 && moved == 0)
          {
            double wmin = -1;
            int movable = 0;
            for (int i = 0; i < numElems; i++)
              if (initialPe(i) == busiest && !isNonmig(i) && loadOf(i, 0) > 0)
              {
                movable++;
                if (wmin < 0 || loadOf(i, 0) < wmin) wmin = loadOf(i, 0);
              }
            bool room = movable >= 2;
            for (int p = 0; p < P; p++)
              if (before[p] < limit - eps && before[p] + wmin > limit - eps) room = false;
            if (room) fail("nothing moved, though every PE below the limit had room");
          }
        }
      }

    }

    // -leave, -return: the vector of the next step, set before any element
    // goes on to it.
    if (leavePe >= 0 && stepsDone == 0 && numSteps > 1) availGroup[availPe].setAvail(leavePe);
    if (leavePe >= 0 && returnStep > 0 && stepsDone == returnStep - 1)
      availGroup[availPe].setAvail(-1);

    if (++stepsDone == numSteps)
    {
      if (failures)
        CkAbort("lbsweep: %d check(s) failed:%s\n  --%s\n", failures, failText.c_str(),
                stepText.c_str());
      CkPrintf("lbsweep: PASS\n");
      CkExit(0);
    }
  }
};

#include "lbsweep.def.h"
