#include <cstdint>

class LBUserDataStruct {
  public:
  int idx;
  int k;      // the element's load balancing step, counted from 0
  int pe;     // its PE at that step
  int moved;  // it changed PE since its previous step
  LDObjHandle handle;

  void pup(PUP::er &p) {
    p|idx;
    p|k;
    p|pe;
    p|moved;
    p|handle;
  }
};

// What element idx gives the balancer, by idx % 4: a position and a key
// through lbPosition and lbSfcKey; the same written into its record at the
// slot offsets; a position through lbPosition only; nothing.
enum { kHooks = 0, kDirect = 1, kPositionOnly = 2, kNothing = 3 };
inline int slotKind(int idx) { return idx % 4; }
inline bool slotFromHook(int idx) { return slotKind(idx) == kHooks || slotKind(idx) == kPositionOnly; }
inline bool slotHasPosition(int idx) { return slotKind(idx) != kNothing; }
inline bool slotHasKey(int idx) { return slotKind(idx) == kHooks || slotKind(idx) == kDirect; }

// Element idx's position; the third coordinate is not exact in float.
inline void slotPosition(int idx, float pos[3])
{
  pos[0] = 0.5f + idx;
  pos[1] = -0.25f * idx;
  pos[2] = 1.0f / (idx + 3);
}

// Element idx's key, with bits set across all 64.
inline uint64_t slotKey(int idx) { return 0x9E3779B97F4A7C15ull * (uint64_t)(idx + 1); }
