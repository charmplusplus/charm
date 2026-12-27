#include <charm++.h>
#include <string.h>
#include "TestUserDataLB.h"
#include "userdata_struct.h"

CkpvExtern(int, _lb_obj_index);
extern int nElements;  // hello.C's readonly

static void lbinit()
{
  LBRegisterBalancer<TestUserDataLB>("TestUserDataLB", "to test user lbdata.");
  LBRegisterBalancer<TestNoSlotsLB>("TestNoSlotsLB", "to test objects without user data");
  LBRegisterBalancer<TestHybridUserDataLB>("TestHybridUserDataLB",
                                           "to test user lbdata in HybridBaseLB");
}

// Called from both constructors of each test balancer, so that a restart
// claims again; once per PE (_lb_obj_index is per PE and reset at startup).
// Words on the command line: "record" claims the record only; "mismatch"
// makes PE 1 claim 8 more bytes; "order" makes PE 1 claim the position slot
// before the record; either must be refused when PE 1's first statistics
// message arrives. "flip" keeps every object on its PE.
void claimTestRecords(bool& flip)
{
  bool recordOnly = false, mismatch = false, order = false;
  for (char** a = CkGetArgv(); *a != nullptr; a++) {
    if (strcmp(*a, "record") == 0) recordOnly = true;
    if (strcmp(*a, "mismatch") == 0) mismatch = true;
    if (strcmp(*a, "order") == 0) order = true;
    if (strcmp(*a, "flip") == 0) flip = true;
  }
  if (CkpvAccess(_lb_obj_index) != -1) return;
  if (order && CkMyPe() == 1) LBRegisterObjPosition();
  CkpvAccess(_lb_obj_index) = LBRegisterObjUserData(sizeof(LBUserDataStruct));
  if (!recordOnly) {
    LBRegisterObjPosition();
    LBRegisterObjSfcKey();
  }
  if (mismatch && CkMyPe() == 1) LBRegisterObjUserData(8);
}

// Object i's record carries its own identity, and its slots exactly what its
// element gave: a claimed slot holds the value, one that is not claimed is
// absent, and a hook's value lasts one step (with "flip" the hooks give
// values at even steps only).
void checkTestRecord(BaseLB::LDStats* stats, size_t i, bool flip, int& positions, int& keys)
{
  LDObjData& odata = stats->objData[i];
  LBUserDataStruct* udata = (LBUserDataStruct*)odata.getUserData(CkpvAccess(_lb_obj_index));
  if (udata == nullptr) CkAbort("lb_userdata_test: object %d has no record\n", (int)i);
  const int tag = stats->getHash(udata->handle.id, udata->handle.omhandle.id);
  if (tag != (int)i)
    CkAbort("lb_userdata_test: object %d carries the record of object %d (idx %d)\n", (int)i,
            tag, udata->idx);

  const int idx = udata->idx;
  const bool posClaimed = CkpvAccess(lbobjdatalayout).position() >= 0;
  const bool keyClaimed = CkpvAccess(lbobjdatalayout).sfcKey() >= 0;
  const bool given = !slotFromHook(idx) || !flip || udata->k % 2 == 0;
  const bool wantPos = posClaimed && slotHasPosition(idx) && given;
  const bool wantKey = keyClaimed && slotHasKey(idx) && given;
  float pos[3];
  uint64_t key;
  const bool hasPos = odata.getPosition(pos), hasKey = odata.getSfcKey(key);
  if (hasPos != wantPos || hasKey != wantKey)
    CkAbort("lb_userdata_test: element %d at its step %d: position %s, key %s; expected "
            "position %s, key %s\n",
            idx, udata->k, hasPos ? "present" : "absent", hasKey ? "present" : "absent",
            wantPos ? "present" : "absent", wantKey ? "present" : "absent");
  if (hasPos) {
    float want[3];
    slotPosition(idx, want);
    if (memcmp(want, pos, sizeof(want)) != 0)
      CkAbort("lb_userdata_test: element %d: position (%.9g, %.9g, %.9g), expected (%.9g, %.9g, "
              "%.9g)\n", idx, pos[0], pos[1], pos[2], want[0], want[1], want[2]);
    positions++;
  }
  if (hasKey) {
    if (key != slotKey(idx))
      CkAbort("lb_userdata_test: element %d: key %llx, expected %llx\n", idx,
              (unsigned long long)key, (unsigned long long)slotKey(idx));
    keys++;
  }
}

TestUserDataLB::TestUserDataLB(const CkLBOptions &opt): CBase_TestUserDataLB(opt) {
  if (CkMyPe()==0)
    CkPrintf("[%d] TestUserDataLB created\n",CkMyPe());
  init();
}

void TestUserDataLB::init() {
  lbname = "TestUserDataLB";
  claimTestRecords(flip);
}

bool TestUserDataLB::QueryBalanceNow(int _step) {
  return true;
}

// Checks every object's record and slots, and that it is where it says and
// moved as the previous step decided: every object to the next PE, unless
// "flip".
void TestUserDataLB::work(LDStats* stats) {
  CkPrintf("[%d] TestUserDataLB work\n", CkMyPe());
  stats->makeCommHash();
  int positions = 0, keys = 0;
  for (size_t i = 0; i < stats->objData.size(); i++) {
    checkTestRecord(stats, i, flip, positions, keys);
    const LBUserDataStruct* udata = (const LBUserDataStruct*)stats->objData[i].getUserData(
        CkpvAccess(_lb_obj_index));
    if (udata->pe != stats->from_proc[i])
      CkAbort("TestUserDataLB: element %d reports PE %d, the statistics PE %d\n", udata->idx,
              udata->pe, stats->from_proc[i]);
    if (udata->k >= 1 && udata->moved != (flip ? 0 : 1))
      CkAbort("TestUserDataLB: element %d at its step %d %s, expected %s\n", udata->idx, udata->k,
              udata->moved ? "moved" : "did not move", flip ? "to stay" : "to move");
    if (stats->objData[i].migratable && !flip)
      stats->assign(i, (stats->from_proc[i] + 1) % stats->nprocs());
  }
  if ((int)stats->objData.size() != nElements)
    CkAbort("TestUserDataLB: %zu objects in the statistics, expected %d\n", stats->objData.size(),
            nElements);
  CkPrintf("TestUserDataLB: slots checked: %zu objects, %d positions, %d keys, format %d\n",
           stats->objData.size(), positions, keys, _lb_args.lbversion());
}

TestHybridUserDataLB::TestHybridUserDataLB(const CkLBOptions& opt)
    : CBase_TestHybridUserDataLB(opt)
{
  init();
}

void TestHybridUserDataLB::init()
{
  lbname = "TestHybridUserDataLB";
  claimTestRecords(flip);
}

// At each level's root: every object, including those another domain sent
// (from_proc == nChildren), has its record and slots. The top level moves
// every object to the next child domain; the levels below put the objects
// from another domain on their first child and keep the others.
void TestHybridUserDataLB::work(LDStats* stats)
{
  const int nChildren = levelData[currentLevel]->nChildren;
  const bool top = currentLevel == tree->numLevels() - 1;
  stats->makeCommHash();
  int positions = 0, keys = 0, fromOutside = 0;
  for (size_t i = 0; i < stats->objData.size(); i++) {
    checkTestRecord(stats, i, false, positions, keys);
    const int from = stats->from_proc[i];
    if (from == nChildren) fromOutside++;
    if (!stats->objData[i].migratable) continue;
    if (top)
      stats->to_proc[i] = (from + 1) % nChildren;
    else if (from == nChildren)
      stats->to_proc[i] = 0;
  }
  CkPrintf("TestHybridUserDataLB: level %d: %zu objects checked, %d from another domain, %d "
           "positions, %d keys\n",
           currentLevel, stats->objData.size(), fromOutside, positions, keys);
}

TestNoSlotsLB::TestNoSlotsLB(const CkLBOptions& opt) : CBase_TestNoSlotsLB(opt)
{
  lbname = "TestNoSlotsLB";
}

// Nothing claimed: no record, no slot, on any object; moves every object.
void TestNoSlotsLB::work(LDStats* stats)
{
  if (LBObjUserDataSize() != 0)
    CkAbort("TestNoSlotsLB: record size %d, expected 0\n", LBObjUserDataSize());
  for (size_t i = 0; i < stats->objData.size(); i++) {
    const LDObjData& od = stats->objData[i];
    if (od.userData != nullptr || od.hasPosition() || od.hasSfcKey())
      CkAbort("TestNoSlotsLB: object %zu has a user data record\n", i);
    if (od.migratable) stats->assign(i, (stats->from_proc[i] + 1) % stats->nprocs());
  }
  if ((int)stats->objData.size() != nElements)
    CkAbort("TestNoSlotsLB: %zu objects in the statistics, expected %d\n", stats->objData.size(),
            nElements);
  CkPrintf("TestNoSlotsLB: no records: %zu objects, record size 0\n", stats->objData.size());
}

#include "TestUserDataLB.def.h"
