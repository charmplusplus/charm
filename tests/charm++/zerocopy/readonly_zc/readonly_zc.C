// Readonly variables of at least CMK_ONESIDED_RO_THRESHOLD bytes, with
// elements PUP packs as raw bytes (PUP::as_bytes), are broadcast at startup by gets down the node
// spanning tree; the others travel in the readonly data message. Main fills
// both kinds with position-dependent values, and a group created in Main's
// constructor checks every value on every PE. On every PE but 0 the group
// constructor runs only after startup has finished, so this also checks that
// startup waits for the gets. Every PE also checks how many readonlies its
// process received as zerocopy descriptors.
//
// The nodegroup's constructor argument is several MB, so its creation message
// (an init message every PE counts) tends to arrive after the gets are done
// and may be taken by any PE of the node: startup must still finish then.
#include "pup.h"
#include "pup_stl.h"
#include <string>

// Trivially copyable (a raw pointer, no copy constructor), but its pup copies
// what the pointer points to, so it must not travel as raw bytes.
struct DeepBuf {
  int n = 0;
  int *vals = nullptr;
  void pup(PUP::er &p) {
    p | n;
    if (p.isUnpacking()) vals = n ? new int[n] : nullptr;
    PUParray(p, vals, n);
  }
};

// A PUPbytes type: large arrays of it are broadcast, small ones are packed with
// PUParray.
struct Pt { double x, y, z; };
PUPbytes(Pt)

// A pup that allocates on unpacking and then dereferences. Such a readonly
// must not be pupped before its value arrives (the prepare pass skips it).
struct Inner {
  int a = 0;
  double b = 0;
  std::string name;
  void pup(PUP::er &p) { p | a; p | b; p | name; }
};
struct Box {
  Inner *in = nullptr;
  void pup(PUP::er &p) {
    if (p.isUnpacking()) in = new Inner;
    p | *in;
  }
};

#include "readonly_zc.decl.h"
#include <atomic>
#include <cstdint>
#include <string>

int bigInts[300000];
unsigned char bigBytes[2097165];
std::vector<double> bigVec;
unsigned char atThreshold[1048576];
Pt bigPts[100000];
unsigned char belowThreshold[1048575];
int smallInts[1000];
std::vector<int> smallVec;
std::vector<std::string> strVec;
std::vector<bool> boolVec;
std::vector<DeepBuf> deepVec;
Pt smallPts[1000];
int grid[30][40];
Box box;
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
static const size_t kStrVecLen = 60000;    // 60000 strings of 40 characters
static const size_t kBoolVecLen = 3001;
static const size_t kDeepVecLen = 80000;  // 1.28 MB of DeepBuf
static const size_t kBlobLen = 6u << 20;   // the nodegroup's argument
// bigInts, bigBytes, bigVec, atThreshold, bigPts
static const unsigned kExpectedZcOps = 5;
static const size_t kBigPts = sizeof(bigPts) / sizeof(bigPts[0]);
static const size_t kSmallPts = sizeof(smallPts) / sizeof(smallPts[0]);

static int intValue(size_t i) { return (int)(i * 2654435761u) ^ 0x5a5a5a5a; }
static unsigned char byteValue(size_t i) { return (unsigned char)((i * 131 + 7) ^ (i >> 8)); }
static double vecValue(size_t i) { return 0.5 * (double)i + 1.0 / (double)(i + 3); }
static std::string strValue(size_t i) {
  std::string s(40, 'a');
  for (size_t k = 0; k < 40; k++) s[k] = (char)('a' + (i * 7 + k * 13) % 26);
  return s;
}
static bool boolValue(size_t i) { return (i * 5 + 1) % 3 == 0; }
static char blobValue(size_t i) { return (char)(i * 17 + 3); }
static int deepLen(size_t i) { return 1 + (int)(i % 3); }
static int deepValue(size_t i, int k) { return (int)(i * 11) + k; }
static Pt ptValue(size_t i) { return Pt{(double)i, 0.25 * (double)i, -(double)i}; }
static bool ptEqual(const Pt &u, const Pt &v) { return u.x == v.x && u.y == v.y && u.z == v.z; }
static int gridValue(int r, int c) { return r * 1000 + c; }

class Main : public CBase_Main {
 public:
  Main(CkArgMsg *m) {
    delete m;
    for (size_t i = 0; i < sizeof(bigInts) / sizeof(bigInts[0]); i++) bigInts[i] = intValue(i);
    for (size_t i = 0; i < sizeof(bigBytes); i++) bigBytes[i] = byteValue(i);
    bigVec.resize(kBigVecLen);
    for (size_t i = 0; i < kBigVecLen; i++) bigVec[i] = vecValue(i);
    for (size_t i = 0; i < sizeof(atThreshold); i++) atThreshold[i] = byteValue(i + 1);
    for (size_t i = 0; i < sizeof(belowThreshold); i++) belowThreshold[i] = byteValue(i + 2);
    for (size_t i = 0; i < sizeof(smallInts) / sizeof(smallInts[0]); i++) smallInts[i] = ~(int)i;
    smallVec.resize(kSmallVecLen);
    for (size_t i = 0; i < kSmallVecLen; i++) smallVec[i] = 3 * (int)i + 1;
    strVec.resize(kStrVecLen);
    for (size_t i = 0; i < kStrVecLen; i++) strVec[i] = strValue(i);
    boolVec.resize(kBoolVecLen);
    for (size_t i = 0; i < kBoolVecLen; i++) boolVec[i] = boolValue(i);
    deepVec.resize(kDeepVecLen);
    for (size_t i = 0; i < kDeepVecLen; i++) {
      deepVec[i].n = deepLen(i);
      deepVec[i].vals = new int[deepVec[i].n];
      for (int k = 0; k < deepVec[i].n; k++) deepVec[i].vals[k] = deepValue(i, k);
    }
    for (size_t i = 0; i < kBigPts; i++) bigPts[i] = ptValue(i);
    for (size_t i = 0; i < kSmallPts; i++) smallPts[i] = ptValue(i + 7);
    for (int r = 0; r < 30; r++)
      for (int c = 0; c < 40; c++) grid[r][c] = gridValue(r, c);
    box.in = new Inner;
    box.in->a = 17;
    box.in->b = 2.5;
    box.in->name = "boxed readonly";
    answer = 42;
    mainProxy = thisProxy;
    CkPrintf("readonly_zc: %d PEs, %d processes, threshold %d bytes\n",
             CkNumPes(), CkNumNodes(), (int)CMK_ONESIDED_RO_THRESHOLD);
    std::vector<char> blob(kBlobLen);
    for (size_t i = 0; i < kBlobLen; i++) blob[i] = blobValue(i);
    CProxy_Holder::ckNew(blob);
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
    CkPrintf("readonly_zc: all %d PEs verified every value of %u large and 10 other readonlies\n",
             CkNumPes(), kExpectedZcOps);
    CkExit();
  }
};

class Holder : public CBase_Holder {
 public:
  Holder(std::vector<char> blob) {
    if (blob.size() != kBlobLen) CkAbort("readonly_zc: nodegroup argument has %zu bytes", blob.size());
    for (size_t i = 0; i < kBlobLen; i++)
      if (blob[i] != blobValue(i)) CkAbort("readonly_zc: nodegroup argument wrong at %zu", i);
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
    for (size_t i = 0; i < sizeof(atThreshold); i++)
      if (atThreshold[i] != byteValue(i + 1)) { bad++; report("atThreshold", i); break; }
    for (size_t i = 0; i < sizeof(belowThreshold); i++)
      if (belowThreshold[i] != byteValue(i + 2)) { bad++; report("belowThreshold", i); break; }
    for (size_t i = 0; i < sizeof(smallInts) / sizeof(smallInts[0]); i++)
      if (smallInts[i] != ~(int)i) { bad++; report("smallInts", i); break; }
    if (smallVec.size() != kSmallVecLen) { bad++; report("smallVec size", smallVec.size()); }
    else
      for (size_t i = 0; i < kSmallVecLen; i++)
        if (smallVec[i] != 3 * (int)i + 1) { bad++; report("smallVec", i); break; }
    if (strVec.size() != kStrVecLen) { bad++; report("strVec size", strVec.size()); }
    else
      for (size_t i = 0; i < kStrVecLen; i++)
        if (strVec[i] != strValue(i)) { bad++; report("strVec", i); break; }
    if (boolVec.size() != kBoolVecLen) { bad++; report("boolVec size", boolVec.size()); }
    else
      for (size_t i = 0; i < kBoolVecLen; i++)
        if (boolVec[i] != boolValue(i)) { bad++; report("boolVec", i); break; }
    if (deepVec.size() != kDeepVecLen) { bad++; report("deepVec size", deepVec.size()); }
    else
      for (size_t i = 0; i < kDeepVecLen && !bad; i++) {
        if (deepVec[i].n != deepLen(i)) { bad++; report("deepVec length", i); break; }
        for (int k = 0; k < deepVec[i].n; k++)
          if (deepVec[i].vals[k] != deepValue(i, k)) { bad++; report("deepVec", i); break; }
      }
    for (size_t i = 0; i < kBigPts; i++)
      if (!ptEqual(bigPts[i], ptValue(i))) { bad++; report("bigPts", i); break; }
    for (size_t i = 0; i < kSmallPts; i++)
      if (!ptEqual(smallPts[i], ptValue(i + 7))) { bad++; report("smallPts", i); break; }
    for (int r = 0; r < 30; r++)
      for (int c = 0; c < 40; c++)
        if (grid[r][c] != gridValue(r, c)) { bad++; report("grid", r * 40 + c); r = 30; break; }
    if (box.in == nullptr || box.in->a != 17 || box.in->b != 2.5 || box.in->name != "boxed readonly") {
      bad++;
      report("box", 0);
    }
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
