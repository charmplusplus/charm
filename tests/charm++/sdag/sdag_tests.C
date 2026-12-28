#include "charm++.h"

#include <random>
#include <vector>

// AddressSanitizer keeps freed blocks for a while (256 MB by default), so
// under it the memory test's growth is printed but not checked.
#if defined(__SANITIZE_ADDRESS__)
#define ASAN_BUILD 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ASAN_BUILD 1
#endif
#endif
#ifndef ASAN_BUILD
#define ASAN_BUILD 0
#endif

#define MIGRATION_ELEMS 64
#define SUMS 100

// 500 rounds after the warmup: a message kept per round adds 50 MB
#define MEMORY_ELEMS 8
#define MEMORY_BLOCK 25000
#define MEMORY_WARMUP 20
#define MEMORY_ROUNDS 520
#define MEMORY_LIMIT 25000000

struct RednBlock {
  int data[MEMORY_BLOCK];
  void pup(PUP::er& p) { PUParray(p, data, MEMORY_BLOCK); }
};

#include "sdag_tests.decl.h"

#define REFNUM_ELEMS 8

#define FOR_ITERATIONS 16
#define REFNUM_ITERATIONS 20

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_BasicTest basicTestProxy;
/* readonly */ CProxy_RefnumTest refnumTestProxy;
/* readonly */ CProxy_MigrationTest migrationTestProxy;
/* readonly */ CProxy_RednMemoryTest rednMemoryTestProxy;

// A contribution of i in place i of an array, and the check of the result
static std::vector<int> sumsData() {
  std::vector<int> v(SUMS);
  for (int i = 0; i < SUMS; i++) v[i] = i;
  return v;
}

static void checkSums(const int* v, int n, int elems) {
  if (n != SUMS) CkAbort("SDAG reduction test: %d reduced values, not %d\n", n, SUMS);
  for (int i = 0; i < SUMS; i++)
    if (v[i] != i * elems) CkAbort("SDAG reduction test: reduced value %d is %d\n", i, v[i]);
}

// A contribution to a target (int v[SUMS], int w[SUMS]). As for any list but an
// array alone or with its length, the reduced data is laid out as marshalled
// parameters: each parameter in order, with an array's offset and size in its
// place, then the arrays from the next multiple of 16 bytes. The reduction adds,
// so only element 0 gives the offsets and sizes.
static std::vector<int> pairData(int index) {
  const std::vector<int> v = sumsData();
  const int bytes = SUMS * sizeof(int);
  std::vector<int> data = {0, bytes, bytes, bytes};
  if (index != 0) data.assign(4, 0);
  data.insert(data.end(), v.begin(), v.end());
  data.insert(data.end(), v.begin(), v.end());
  return data;
}

class Main : public CBase_Main {
public:
  Main(CkArgMsg* m) {
    delete m;
    mainProxy = thisProxy;
    basicTestProxy = CProxy_BasicTest::ckNew(CkNumPes() - 1);
    refnumTestProxy = CProxy_RefnumTest::ckNew(REFNUM_ELEMS, REFNUM_ELEMS);
    migrationTestProxy = CProxy_MigrationTest::ckNew(MIGRATION_ELEMS);
    rednMemoryTestProxy = CProxy_RednMemoryTest::ckNew(MEMORY_ELEMS);

    thisProxy.doBasicTest();
  }

  void doBasicTest() {
    CkPrintf("Running basic SDAG tests\n");
    for (int i = 0; i < FOR_ITERATIONS / 3; i++) {
      basicTestProxy.fizz();
    }
    for (int i = 0; i < FOR_ITERATIONS / 5; i++) {
      basicTestProxy.buzz();
    }
    basicTestProxy.call1();
    basicTestProxy.call2();
    basicTestProxy.run();
  }

  void basicTestDone() {
    CkPrintf("Basic SDAG tests complete\n");
    thisProxy.doRefnumTest();
  }

  void doRefnumTest() {
    CkPrintf("Running refnum SDAG tests\n");
    refnumTestProxy.run(REFNUM_ITERATIONS);
  }

  void refnumTestDone() {
    CkPrintf("Refnum SDAG tests complete\n");
    thisProxy.doMigrationTest();
  }

  void doMigrationTest() {
    CkPrintf("Running SDAG migration tests\n");
    if (CkNumPes() > 1) {
      migrationTestProxy.call1();
      
      for (int i = 0; i < MIGRATION_ELEMS; i++) {
        migrationTestProxy[i].call2();
        migrationTestProxy[i].call3();
      }

      migrationTestProxy.run();
      CkStartQD(CkCallback(CkIndex_MigrationTest::doMigration(), migrationTestProxy));
    } else {
      thisProxy.migrationTestDone();
    }
  }

  void migrationTestDone() {
    CkPrintf("SDAG migration tests complete\n");
    CkPrintf("Running SDAG reduction memory test\n");
    rednMemoryTestProxy.run();
  }

  void rednMemoryTestDone(int* v, int* w) {
    checkSums(v, SUMS, MEMORY_ELEMS);
    checkSums(w, SUMS, MEMORY_ELEMS);
    CkPrintf("SDAG reduction memory test complete\n");
    CkExit();
  }
};

class BasicTest : public CBase_BasicTest {
private:
  BasicTest_SDAG_CODE

  int for_index;
  bool do_while, unlocked1, unlocked2, unlocked3;
public:
  BasicTest()
      : do_while(true), unlocked1(false), unlocked2(false), unlocked3(false) {
    CkPrintf("BasicTest created on PE %i\n", CkMyPe());
  }
};

class RefnumTest : public CBase_RefnumTest {
private:
  RefnumTest_SDAG_CODE
  int array_size;
  int refnum_sum, expected_refnum_sum;
  int marshall_sum, expected_marshall_sum;
  int redn_sum, expected_redn_sum;
  int cb_sum, expected_cb_sum;
  int ignored_sum, expected_ignored_sum;
  int index;
public:
  RefnumTest(int s) : array_size(s) {}
};

class TestMessage : public CMessage_TestMessage {
public:
  int* data;
  int size;
  int pe;
  TestMessage(int s, int p) : size(s), pe(p) {
    for (int i = 0; i < size - 1; i++) {
      data[i] = i;
    }
    data[size - 1] = pe;
  }
  bool validate() {
    bool result = true;
    for (int i = 0; i < size - 1; i++) {
      if (data[i] != i) {
        result = false;
        break;
      }
    }
    return result && data[size - 1] == pe;
  }
};

class PackedTestMessage : public CMessage_PackedTestMessage {
public:
  int index;
  int pe;
  PackedTestMessage() : index(-1), pe(-1) {}
  PackedTestMessage(int i, int p) : index(i), pe(p) {}

  static void* pack(PackedTestMessage* m) {
    int* buf = (int*)CkAllocBuffer(m, 2 * sizeof(int));
    buf[0] = m->index;
    buf[1] = m->pe;
    delete m;
    return buf;
  }
  static PackedTestMessage* unpack(void* buf) {
    int* in = (int*)buf;
    PackedTestMessage* m =
        new (CkAllocBuffer(in, sizeof(PackedTestMessage))) PackedTestMessage(in[0], in[1]);
    CkFreeMsg(buf);
    return m;
  }
};

class MigrationTest : public CBase_MigrationTest {
private:
  MigrationTest_SDAG_CODE
  int data;
  bool qd_reached;
  TestMessage* kept;  // the user's reference, moved by pup below

public:
  MigrationTest() : data(thisIndex), qd_reached(false), kept(nullptr) {}
  MigrationTest(CkMigrateMessage* msg) : kept(nullptr) {}
  ~MigrationTest() { if (kept) delete kept; }

  void pup(PUP::er& p) {
    p | data;
    p | qd_reached;
    bool hasKept = kept != nullptr;
    p | hasKept;
    if (hasKept) CkPupMessage(p, (void**)&kept);
  }

  void migrateToRandomPE() {
    std::default_random_engine generator;
    // CkNumPes() - 2 because if we hit ourself we go to last PE
    std::uniform_int_distribution<int> distribution(0, CkNumPes() - 2);

    int migrateToPe = distribution(generator);
    if (migrateToPe == CkMyPe()) migrateToPe = CkNumPes() - 1;
    migrateMe(migrateToPe);
  }

  // The user's part of a when body that received two messages: delete them.
  // A message that migrated in SDAG's buffers has the reference count of one
  // that did not, or one of the deletes here would be one free too many.
  void donePair(TestMessage* msg1, TestMessage* msg2) {
    int refs1 = CmiGetReference(UsrToEnv(msg1));
    int refs2 = CmiGetReference(UsrToEnv(msg2));
    if (refs1 != refs2)
      CkAbort("SDAG migration test: reference counts %d and %d of two messages in one when\n",
              refs1, refs2);
    delete msg1;
    delete msg2;
  }

  // As donePair, for messages whose pack replaces the message object
  void donePacked(PackedTestMessage* p1, PackedTestMessage* p2) {
    if (p1->index != thisIndex || p2->index != thisIndex || p1->pe == p2->pe)
      CkAbort("SDAG migration test: packed messages are wrong\n");
    int refs1 = CmiGetReference(UsrToEnv(p1));
    int refs2 = CmiGetReference(UsrToEnv(p2));
    if (refs1 != refs2)
      CkAbort("SDAG migration test: reference counts %d and %d of two packed messages in one when\n",
              refs1, refs2);
    delete p1;
    delete p2;
  }

  void contributeInts(const std::vector<int>& data, int ep) {
    contribute(data.size() * sizeof(int), data.data(), CkReduction::sum_int,
               CkCallback(ep, thisProxy));
  }

  void contributeSums() {
    const std::vector<int> v = sumsData();
    contributeInts(v, CkReductionTarget(MigrationTest, sumsBefore));
    contributeInts(v, CkReductionTarget(MigrationTest, lengthFirstBefore));
    contributeInts(v, CkReductionTarget(MigrationTest, aloneBefore));
    contributeInts(v, CkReductionTarget(MigrationTest, messageBefore));
    contributeInts(pairData(thisIndex), CkReductionTarget(MigrationTest, pairBefore));
    // a, the offset and size of v, n, then v (see pairData)
    std::vector<int> mixed = {1, 0, 0, 0};
    if (thisIndex == 0) mixed = {1, 0, (int)(SUMS * sizeof(int)), SUMS};
    mixed.insert(mixed.end(), v.begin(), v.end());
    contributeInts(mixed, CkReductionTarget(MigrationTest, mixedBefore));
  }

  // The message the element kept in a member across the synchronized migration
  void doneKept() {
    if (!kept || !kept->validate() || kept->pe == CkMyPe())
      CkAbort("SDAG migration test: kept message is wrong or did not migrate\n");
    delete kept;
    kept = nullptr;
  }

  void ckJustMigrated() {
    contribute(CkCallback(CkReductionTarget(MigrationTest, migrationDone), thisProxy));
    TestMessage* msg = new (thisIndex+1) TestMessage(thisIndex, CkMyPe());
    thisProxy[thisIndex].sentAfter(msg);
  }
};

class RednMemoryTest : public CBase_RednMemoryTest {
private:
  RednMemoryTest_SDAG_CODE
  int round;
  CmiUInt8 base;

public:
  RednMemoryTest() : round(0), base(0) {}
  RednMemoryTest(CkMigrateMessage* msg) {}

  void contributeBlocks() {
    const std::vector<int> v(MEMORY_BLOCK, round);
    const CProxyElement_RednMemoryTest root = thisProxy[0];
    contribute(v.size() * sizeof(int), v.data(), CkReduction::sum_int,
               CkCallback(CkReductionTarget(RednMemoryTest, arrayBlock), root));
    contribute(v.size() * sizeof(int), v.data(), CkReduction::sum_int,
               CkCallback(CkReductionTarget(RednMemoryTest, valueBlock), root));
  }

  void check(const int* v, int n) {
    if (n != MEMORY_BLOCK || v[0] != round * MEMORY_ELEMS || v[n - 1] != v[0])
      CkAbort("SDAG reduction memory test: wrong data in round %d\n", round);
  }

  void sample() {
    const CmiUInt8 now = CmiMemoryUsage();
    if (round == MEMORY_WARMUP) base = now;
    if (round == MEMORY_ROUNDS - 1 && now > base + MEMORY_LIMIT)
    {
      if (ASAN_BUILD)
        CkPrintf("SDAG reduction memory test: %.1f MB more in use after %d rounds, "
                 "not checked under AddressSanitizer\n",
                 (now - base) / 1e6, MEMORY_ROUNDS - 1 - MEMORY_WARMUP);
      else
        CkAbort("SDAG reduction memory test: %.1f MB more in use after %d rounds\n",
                (now - base) / 1e6, MEMORY_ROUNDS - 1 - MEMORY_WARMUP);
    }
  }

  void contributePair() {
    const std::vector<int> data = pairData(thisIndex);
    contribute(data.size() * sizeof(int), data.data(), CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, rednMemoryTestDone), mainProxy));
  }
};

#include "sdag_tests.def.h"
#include "basic.def.h"
#include "refnum.def.h"
#include "migration.def.h"
#include "redn_memory.def.h"
