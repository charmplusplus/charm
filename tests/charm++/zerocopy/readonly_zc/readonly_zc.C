// Readonly variables of at least CMK_ONESIDED_RO_THRESHOLD bytes are broadcast
// at startup by gets down the node spanning tree; smaller ones travel in the
// readonly data message. Main fills three large and two small readonlies with
// position-dependent values, and a group created in Main's constructor checks
// every byte of each on every PE. On every PE but 0 the group constructor
// runs only after startup has finished, so this also checks that startup
// waits for the gets. Every PE also checks that its process saw exactly three readonlies
// sent as zerocopy descriptors (the two small ones must not be).
#include "readonly_zc.decl.h"
#include <atomic>
#include <cstdint>

int bigInts[300000];
unsigned char bigBytes[2097165];
std::vector<double> bigVec;
int smallInts[1000];
std::vector<int> smallVec;
int answer;
CProxy_Main mainProxy;

// The number of readonlies packed as zerocopy descriptors, set on PE 0 when
// the readonly data message is sized and on the other nodes from the message.
#if CMK_SMP
extern std::atomic<UInt> numZerocopyROops;
#else
extern UInt numZerocopyROops;
#endif

static const size_t kBigVecLen = 200000;   // 1.6 MB of doubles
static const size_t kSmallVecLen = 500;
static const unsigned kExpectedZcOps = 3;

static int intValue(size_t i) { return (int)(i * 2654435761u) ^ 0x5a5a5a5a; }
static unsigned char byteValue(size_t i) { return (unsigned char)((i * 131 + 7) ^ (i >> 8)); }
static double vecValue(size_t i) { return 0.5 * (double)i + 1.0 / (double)(i + 3); }

class Main : public CBase_Main {
 public:
  Main(CkArgMsg *m) {
    delete m;
    for (size_t i = 0; i < sizeof(bigInts) / sizeof(bigInts[0]); i++) bigInts[i] = intValue(i);
    for (size_t i = 0; i < sizeof(bigBytes); i++) bigBytes[i] = byteValue(i);
    bigVec.resize(kBigVecLen);
    for (size_t i = 0; i < kBigVecLen; i++) bigVec[i] = vecValue(i);
    for (size_t i = 0; i < sizeof(smallInts) / sizeof(smallInts[0]); i++) smallInts[i] = ~(int)i;
    smallVec.resize(kSmallVecLen);
    for (size_t i = 0; i < kSmallVecLen; i++) smallVec[i] = 3 * (int)i + 1;
    answer = 42;
    mainProxy = thisProxy;
    CkPrintf("readonly_zc: %d PEs, %d processes, threshold %d bytes\n",
             CkNumPes(), CkNumNodes(), (int)CMK_ONESIDED_RO_THRESHOLD);
    CProxy_Checker::ckNew();
  }

  void done(int nGood) {
    if (nGood != CkNumPes())
      CkAbort("readonly_zc: only %d of %d PEs saw correct readonlies", nGood, CkNumPes());
#if CK_READONLY_ZC_BCAST
    if (numZerocopyROops != kExpectedZcOps)
      CkAbort("readonly_zc: PE 0 packed %u readonlies as zerocopy descriptors, expected %u",
              (unsigned)numZerocopyROops, kExpectedZcOps);
#endif
    CkPrintf("readonly_zc: all %d PEs verified every byte of 3 large and 2 small readonlies\n",
             CkNumPes());
    CkExit();
  }
};

class Checker : public CBase_Checker {
 public:
  Checker() {
    int bad = 0;
    for (size_t i = 0; i < sizeof(bigInts) / sizeof(bigInts[0]); i++)
      if (bigInts[i] != intValue(i)) { bad++; report("bigInts", i); break; }
    for (size_t i = 0; i < sizeof(bigBytes); i++)
      if (bigBytes[i] != byteValue(i)) { bad++; report("bigBytes", i); break; }
    if (bigVec.size() != kBigVecLen) { bad++; report("bigVec size", bigVec.size()); }
    else
      for (size_t i = 0; i < kBigVecLen; i++)
        if (bigVec[i] != vecValue(i)) { bad++; report("bigVec", i); break; }
    for (size_t i = 0; i < sizeof(smallInts) / sizeof(smallInts[0]); i++)
      if (smallInts[i] != ~(int)i) { bad++; report("smallInts", i); break; }
    if (smallVec.size() != kSmallVecLen) { bad++; report("smallVec size", smallVec.size()); }
    else
      for (size_t i = 0; i < kSmallVecLen; i++)
        if (smallVec[i] != 3 * (int)i + 1) { bad++; report("smallVec", i); break; }
    if (answer != 42) { bad++; report("answer", answer); }

    // PE 0 constructs its branch inside Main's constructor, before the readonly
    // data message is packed; Main::done checks its count.
    unsigned zcOps = numZerocopyROops;
#if CK_READONLY_ZC_BCAST
    if (CkMyPe() != 0 && zcOps != kExpectedZcOps) {
      bad++;
      CkPrintf("[%d] readonly_zc: %u readonlies sent as zerocopy descriptors, expected %u\n",
               CkMyPe(), zcOps, kExpectedZcOps);
    }
#endif
    if (CkMyRank() == 0 && CkMyPe() != 0)
      CkPrintf("[%d] process %d: %u readonlies took the zerocopy path\n", CkMyPe(),
               CkMyNode(), zcOps);
    int ok = bad ? 0 : 1;
    contribute(sizeof(int), &ok, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, done), mainProxy));
  }

 private:
  void report(const char *what, size_t at) {
    CkPrintf("[%d] readonly_zc: %s wrong at %zu\n", CkMyPe(), what, at);
  }
};

#include "readonly_zc.def.h"
