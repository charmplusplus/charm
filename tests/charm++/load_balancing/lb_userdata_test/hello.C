// LB user data and the position and SFC key slots.
//
// Usage: hello <elements> <steps> <lbstep> [mode]
//   mode: badpos | noslots | late | mismatch | order | destroy | record | flip
//         | ckpt | gpu4
//
// With TestUserDataLB, which claims a user data record and the position and
// key slots, each element writes its index, its step and its handle into the
// record before each AtSync. By its index modulo 4 it gives the balancer a
// position and an SFC key through the hooks lbPosition and lbSfcKey, the same
// written into its record at the slot offsets, a position only, or nothing
// (userdata_struct.h). TestUserDataLB checks on PE 0 that every object's
// statistics carry exactly that, and moves every object to the next PE, so
// the hooks also run after migrations. With +LBDump the records go to the
// dump; with +LBSim they are read back and checked again.
//
// noslots (with TestNoSlotsLB, which claims nothing): the record size is 0, no
// object has a record, and the hooks are not called. record: TestUserDataLB
// claims the record only, as ChaNGa does; the slots are absent, or claimed by
// +LBDump and +LBSim. flip: the hooks give values at even steps only and the
// objects stay on their PEs, so a hook's value must not outlive its step.
// ckpt: a disk checkpoint (udckpt) after the first step; a run with +restart
// udckpt continues from it, and the balancer, claiming again in its migration
// constructor, checks the records and slots of the later steps. A hook called
// while its slot is not claimed aborts the test.
//
// Expected aborts: badpos, element 0's lbPosition returns NaN; late, element
// 0 claims a record after the first step; mismatch, PE 1 claims more than the
// other PEs, and order, PE 1 claims the same in another order
// (TestUserDataLB.C); destroy, element 1 destroys itself in lbPosition. gpu4
// writes the header of a format 4 dump from a GPU build (ugpu4.1) and exits;
// reading it with +LBSim must abort.
//
// With TestHybridUserDataLB (a HybridBaseLB balancer) the records and slots
// are checked at every level of its tree, and objects move between domains.
//
// Main first checks the precision of float positions for 21-bit-per-axis keys
// (checkFloatKeys).
#include "hello.decl.h"

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <cmath>
#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include "userdata_struct.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Hello helloProxy;
/*readonly*/ int nElements;
/*readonly*/ int nSteps;
/*readonly*/ int lbstep;
/*readonly*/ int testMode;

enum { kNormal = 0, kBadPos, kNoSlots, kLate, kDestroy, kFlip, kCkpt };

CkpvExtern(int, _lb_obj_index);

namespace {

// A deterministic generator of doubles in [0, 1).
struct Lcg {
  uint64_t s;
  double next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(s >> 11) * (1.0 / 9007199254740992.0);
  }
};

// The Morton key of a float position at `bits` bits per axis, in the cube of
// side span from lo. A Hilbert key orders the same cells differently, so two
// positions share a Hilbert key exactly when they share this one.
uint64_t cellKey(const std::array<float, 3>& p, const double lo[3], double span, int bits)
{
  const double cells = std::ldexp(1.0, bits);
  uint32_t X[3];
  for (int a = 0; a < 3; a++) {
    const double q = std::floor(((double)p[a] - lo[a]) / span * cells);
    X[a] = (uint32_t)std::min(cells - 1, std::max(0.0, q));
  }
  uint64_t key = 0;
  for (int b = bits - 1; b >= 0; b--)
    for (int a = 0; a < 3; a++) key = (key << 1) | ((X[a] >> b) & 1u);
  return key;
}

template <class T>
int countDistinct(std::vector<T> v)
{
  std::sort(v.begin(), v.end());
  return (int)(std::unique(v.begin(), v.end()) - v.begin());
}

struct KeyCount {
  int objects, floats, keys;
};

// A clustered set: a halo of 20000 objects over [-1, 1]^3, two corners at -1
// and 1 that fix the frame (span 2, so a 21-bit key cell is 2^-20 wide), and
// a core of 16^3 objects 1.5 cells apart, each moved by up to 0.1 cell. Every
// coordinate is shifted by `shift`, then rounded to float; the keys are taken
// over the bounding box of the float positions.
KeyCount clusteredKeys(int bits, double shift)
{
  const double cell = std::ldexp(1.0, -20);
  const double center[3] = {0.3, -0.45, 0.6};
  std::vector<std::array<double, 3>> pts;
  Lcg rng{12345};
  for (int i = 0; i < 20000; i++)
    pts.push_back({2.0 * rng.next() - 1.0, 2.0 * rng.next() - 1.0, 2.0 * rng.next() - 1.0});
  pts.push_back({-1.0, -1.0, -1.0});
  pts.push_back({1.0, 1.0, 1.0});
  for (int i = 0; i < 16; i++)
    for (int j = 0; j < 16; j++)
      for (int k = 0; k < 16; k++) {
        const int ijk[3] = {i, j, k};
        std::array<double, 3> p;
        for (int a = 0; a < 3; a++)
          p[a] = center[a] + (1.5 * ijk[a] + 0.2 * rng.next() - 0.1) * cell;
        pts.push_back(p);
      }

  std::vector<std::array<float, 3>> fpts;
  double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
  for (const auto& p : pts) {
    std::array<float, 3> f;
    for (int a = 0; a < 3; a++) {
      f[a] = (float)(p[a] + shift);
      lo[a] = std::min(lo[a], (double)f[a]);
      hi[a] = std::max(hi[a], (double)f[a]);
    }
    fpts.push_back(f);
  }
  double span = 0.0;
  for (int a = 0; a < 3; a++) span = std::max(span, hi[a] - lo[a]);
  std::vector<uint64_t> keys;
  for (const auto& f : fpts) keys.push_back(cellKey(f, lo, span, bits));
  return {(int)pts.size(), countDistinct(fpts), countDistinct(keys)};
}

// A float keeps 24 significant bits; a 3-D key 21 bits per axis. Rounding a
// coordinate x to float moves it by at most 2^-24 |x|, which is at most 1/16
// of a key cell here (|x| <= 1, span 2), so objects that stay in distinct
// cells keep distinct keys. Checked: (1) every object of the set has its own
// float position and its own 21-bit key; (2) at 20 bits the core merges, so
// (1) tests the 21-bit resolution; (3) 16 spans from the origin, where a
// float step is 4 key cells, distinct float positions still get distinct
// keys but the core merges in float: the limit the manual states.
void checkFloatKeys()
{
  const KeyCount k21 = clusteredKeys(21, 0.0);
  const KeyCount k20 = clusteredKeys(20, 0.0);
  const KeyCount far21 = clusteredKeys(21, 32.0);
  if (k21.floats != k21.objects || k21.keys != k21.objects)
    CkAbort("lb_userdata_test: %d objects have %d distinct float positions and %d distinct "
            "21-bit keys; each should have its own\n", k21.objects, k21.floats, k21.keys);
  if (k20.keys >= k20.objects)
    CkAbort("lb_userdata_test: at 20 bits per axis the core should merge; %d keys for %d objects\n",
            k20.keys, k20.objects);
  if (far21.keys != far21.floats || far21.floats >= far21.objects)
    CkAbort("lb_userdata_test: 16 spans from the origin, %d objects have %d distinct float "
            "positions and %d distinct keys; expected fewer floats than objects and one key per "
            "float\n", far21.objects, far21.floats, far21.keys);
  CkPrintf("lb_userdata_test: float positions: %d clustered objects keep %d distinct 21-bit keys "
           "(%d at 20 bits); 16 spans from the origin they merge to %d floats, %d keys\n",
           k21.objects, k21.keys, k20.keys, far21.floats, far21.keys);
}

}  // namespace

/*mainchare*/
class Main : public CBase_Main {
public:
  Main(CkArgMsg* m) {
    //Process command-line arguments
    nElements=5;
    if(m->argc >1 ) nElements=atoi(m->argv[1]);
    nSteps = 100;
    if (m->argc > 2) nSteps = atoi(m->argv[2]);
    lbstep = 10;
    if (m->argc > 3) lbstep = atoi(m->argv[3]);
    testMode = kNormal;
    const char* mode = m->argc > 4 ? m->argv[4] : "";
    if (strcmp(mode, "badpos") == 0) testMode = kBadPos;
    if (strcmp(mode, "noslots") == 0) testMode = kNoSlots;
    if (strcmp(mode, "late") == 0) testMode = kLate;
    if (strcmp(mode, "destroy") == 0) testMode = kDestroy;
    if (strcmp(mode, "flip") == 0) testMode = kFlip;
    if (strcmp(mode, "ckpt") == 0) testMode = kCkpt;
    const bool gpu4 = strcmp(mode, "gpu4") == 0;
    delete m;

    if (gpu4) {
      // Machine information, format 4, the layout flag of a GPU build, no PEs.
      FILE* f = fopen("ugpu4.1", "w");
      if (f == nullptr) CkAbort("lb_userdata_test: cannot write ugpu4.1\n");
      {
        PUP::toDisk p(f);
        PUP::machineInfo mi = PUP::machineInfo::current();
        p((char*)&mi, sizeof(mi));
        int version = 4, gpuLayout = 2, count = 0;
        p | version;
        p | gpuLayout;
        p | count;
      }
      fclose(f);
      CkPrintf("lb_userdata_test: wrote ugpu4.1\n");
      CkExit();
      return;
    }

    checkFloatKeys();

    //Start the computation
    CkPrintf("Running Hello on %d processors for %d elements for %d steps lb %d\n",
	     CkNumPes(),nElements, nSteps, lbstep);
    mainProxy = thisProxy;

    helloProxy = CProxy_Hello::ckNew(nElements);
    helloProxy.doWork();
  };
  Main(CkMigrateMessage* m) : CBase_Main(m), fresh(false) {}

  void done(void) {
    CkPrintf("All done\n");
    CkExit();
  };

  // ckpt: after the first step, and again at a restart from the checkpoint.
  void startCkpt() {
    CkStartCheckpoint("udckpt", CkCallback(CkIndex_Main::ckptDone(), mainProxy));
  }
  void ckptDone() {
    CkPrintf("lb_userdata_test: %s\n", fresh ? "checkpoint udckpt written" : "restarted from udckpt");
    helloProxy.doWork();
  }

private:
  bool fresh = true;  // not restored from a checkpoint
};

/*array [1D]*/
class Hello : public CBase_Hello {
public:
  Hello() {
    usesAtSync = true;
    iteration = 0;
    res = 0.0;
    lastPe = CkMyPe();
  }

  Hello(CkMigrateMessage *m) {}

  void pup(PUP::er &p) override {
    p|iteration;
    p|res;
    p|lastPe;
  }

  // The step this element is in, counted from 0, while its AtSync is pending.
  int lbStep() const { return iteration / lbstep - 1; }

  bool lbPosition(float pos[3]) override {
    if (CkpvAccess(lbobjdatalayout).position() < 0)
      CkAbort("lb_userdata_test: lbPosition called with no position slot claimed\n");
    if (testMode == kBadPos && thisIndex == 0) {
      pos[0] = pos[1] = pos[2] = std::numeric_limits<float>::quiet_NaN();
      return true;
    }
    if (testMode == kDestroy && thisIndex == 1) {
      ckDestroy();
      return false;
    }
    if (!slotFromHook(thisIndex) || (testMode == kFlip && lbStep() % 2 == 1)) return false;
    slotPosition(thisIndex, pos);
    return true;
  }

  bool lbSfcKey(uint64_t& key) override {
    if (CkpvAccess(lbobjdatalayout).sfcKey() < 0)
      CkAbort("lb_userdata_test: lbSfcKey called with no key slot claimed\n");
    if (slotKind(thisIndex) != kHooks || (testMode == kFlip && lbStep() % 2 == 1)) return false;
    key = slotKey(thisIndex);
    return true;
  }

  // This element's record at offset off; null means nothing was claimed here
  // (for example a restart whose balancer did not claim again).
  void* record(int off) {
    void* r = getObjUserData(off);
    if (r == nullptr || off < 0)
      CkAbort("lb_userdata_test: element %d has no LB user data record on PE %d\n", thisIndex,
              CkMyPe());
    return r;
  }

  // The documented direct write: a slot struct with present set, at the
  // offset the claim returned. The record starts empty on a new PE, so it is
  // written before each AtSync.
  void writeSlots() {
    const int posOff = CkpvAccess(lbobjdatalayout).position();
    const int keyOff = CkpvAccess(lbobjdatalayout).sfcKey();
    if (posOff >= 0) {
      LBPositionSlot slot;
      slotPosition(thisIndex, slot.pos);
      slot.present = 1;
      memcpy(record(posOff), &slot, sizeof(slot));
    }
    if (keyOff >= 0) {
      LBSfcKeySlot slot = {slotKey(thisIndex), 1, 0};
      memcpy(record(keyOff), &slot, sizeof(slot));
    }
  }

  void doWork() {
    if (iteration < nSteps) {
      for (int i = 0; i < 1000; i++) {
        res += sqrt(i);
      }
      iteration++;
      if (iteration%lbstep == 0) {
        if (testMode != kNoSlots) {
          LBUserDataStruct udata;
          udata.idx = thisIndex;
          udata.k = lbStep();
          udata.pe = CkMyPe();
          udata.moved = lastPe != CkMyPe();
          udata.handle = myRec->getLdHandle();
          *(LBUserDataStruct *) record(CkpvAccess(_lb_obj_index)) = udata;
          lastPe = CkMyPe();
          if (slotKind(thisIndex) == kDirect) writeSlots();
        }
        AtSync();
      } else {
        thisProxy[thisIndex].doWork();
      }
    } else {
      mainProxy.done();
    }
  }

  void ResumeFromSync() override {
    if (testMode == kLate && thisIndex == 0) LBRegisterObjUserData(8);
    if (testMode == kCkpt && lbStep() == 0)
      contribute(CkCallback(CkReductionTarget(Main, startCkpt), mainProxy));
    else
      thisProxy[thisIndex].doWork();
  }
private:
  int iteration;
  double res;
  int lastPe;  // the PE of its previous step
};

#include "hello.def.h"
