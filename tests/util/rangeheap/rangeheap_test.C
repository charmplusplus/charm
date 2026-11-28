// Host-only test of the device pool's range heap (hapi_range_heap.h): no CUDA,
// no Charm++, runs anywhere. Exercises best fit, coalescing, in-place growth by
// whole chunks, the no-grow contract, and the sph2d strong shape that broke the
// buddy pool: many 10.8 MiB buffers with 8 MiB landings interleaved.
#include "hapi_range_heap.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

using hapi_pool::RangeHeap;
static const size_t MiB = 1u << 20;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

// The mapper refers to the heap it serves, so the heap is built in place by
// the caller and never copied or moved afterwards.
static const uintptr_t kBase = 0x100000000ull;
static void setMapper(RangeHeap& h, size_t* mappedCalls = nullptr,
                      size_t refuseAfterBytes = (size_t)-1) {
  RangeHeap* hp = &h;
  h.mapper = [mappedCalls, refuseAfterBytes, hp](uintptr_t addr, size_t bytes) {
    if (mappedCalls) (*mappedCalls)++;
    if (hp->mappedBytes() + bytes > refuseAfterBytes) return false;
    return addr == hp->mappedEnd() && bytes % hp->chunkBytes() == 0;
  };
}

static void testBasics() {
  size_t calls = 0;
  RangeHeap h(kBase, 64 * MiB, 8 * MiB);
  setMapper(h, &calls);
  CHECK(h.malloc(100) == nullptr);           // nothing mapped: no growth by itself
  CHECK(h.grow(100));
  CHECK(h.mappedBytes() == 8 * MiB && calls == 1);
  void* a = h.malloc(100);
  CHECK(a != nullptr);
  size_t sz = 0;
  CHECK(h.blockSize(a, &sz) && sz == 256);   // rounded to the alignment
  CHECK(h.freeBytes() == 8 * MiB - 256);
  void* b = h.malloc(3 * MiB);
  void* c = h.malloc(3 * MiB);
  CHECK(b && c && h.malloc(3 * MiB) == nullptr);   // 2 MiB - 256 left: no fit
  CHECK(h.largestFree() == 2 * MiB - 256);
  h.free(b);
  CHECK(h.largestFree() == 3 * MiB);        // b's range, not merged with the tail
  h.free(c);
  CHECK(h.largestFree() == 8 * MiB - 256);  // b + c + tail coalesced
  CHECK(h.freeRanges() == 1);
  h.free(a);
  CHECK(h.freeRanges() == 1 && h.freeBytes() == 8 * MiB && h.liveAllocations() == 0);
}

static void testGrowInPlace() {
  size_t calls = 0;
  RangeHeap h(kBase, 64 * MiB, 8 * MiB);
  setMapper(h, &calls);
  CHECK(h.grow(1));
  void* a = h.malloc(6 * MiB);
  CHECK(a);
  CHECK(h.malloc(10 * MiB) == nullptr);      // 2 MiB tail
  CHECK(h.grow(10 * MiB));                   // needs 8 more: exactly one chunk
  CHECK(h.mappedBytes() == 16 * MiB && calls == 2);
  void* b = h.malloc(10 * MiB);              // served from tail + new chunk, contiguous
  CHECK(b == (char*)a + 6 * MiB);
  CHECK(h.freeBytes() == 0);
  CHECK(h.grow(64 * MiB) == false);          // past the reserve: refused, unchanged
  CHECK(h.mappedBytes() == 16 * MiB);
  h.free(a); h.free(b);
  CHECK(h.freeRanges() == 1 && h.freeBytes() == 16 * MiB);
}

static void testMapperRefusal() {
  size_t calls = 0;
  RangeHeap h(kBase, 1024 * MiB, 8 * MiB);
  setMapper(h, &calls, 16 * MiB);
  CHECK(h.grow(8 * MiB) && h.grow(16 * MiB));
  CHECK(h.mappedBytes() == 16 * MiB);
  CHECK(h.grow(17 * MiB) == false);          // the mapper (registration cap) said no
  CHECK(h.mappedBytes() == 16 * MiB && h.freeBytes() == 16 * MiB);
}

// The shape that falsified the byte-reserving check on the buddy pool: patches
// of 2 x 10.8 MiB + 3 x 8.65 MiB + 17.3 MiB + 4 x 1.35 MiB with 8 MiB landings
// interleaved, then churn. Under buddy each patch held 121 MiB for 71 MiB.
static void testSph2dShape() {
  const size_t pcap = 11337856, ecap = 9070080, small = 1417232;
  size_t calls = 0;
  RangeHeap h(kBase, 48ull * 1024 * MiB, 256 * MiB);
  setMapper(h, &calls);
  struct Patch { std::vector<void*> b; };
  auto allocPatch = [&](Patch& p) {
    const size_t sizes[] = {pcap, pcap, ecap, ecap, ecap, 2 * ecap, small, small, small, small};
    for (size_t s : sizes) {
      void* q = h.malloc(s);
      if (!q) { CHECK(h.grow(s)); q = h.malloc(s); }
      CHECK(q != nullptr);
      p.b.push_back(q);
    }
  };
  auto freePatch = [&](Patch& p) { for (void* q : p.b) h.free(q); p.b.clear(); };
  std::vector<Patch> patches(272);
  for (auto& p : patches) allocPatch(p);
  const size_t perPatch = 2 * RangeHeap::roundUp(pcap, 256) + 3 * RangeHeap::roundUp(ecap, 256) +
                          RangeHeap::roundUp(2 * ecap, 256) + 4 * RangeHeap::roundUp(small, 256);
  const size_t held = h.mappedBytes() - h.freeBytes();
  CHECK(held == 272 * perPatch);
  printf("  sph2d shape: 272 patches hold %.1f GiB (buddy held 32.3 GiB); mapped %.1f GiB in %zu chunks\n",
         held / (1024.0 * MiB), h.mappedBytes() / (1024.0 * MiB), h.nChunks());
  CHECK(held < 20ull * 1024 * MiB);
  // Migration churn: depart 40 patches, land 40 with an 8 MiB landing each,
  // interleaved in the worst order (landing taken before the departure's
  // state is freed), and make sure the heap did not need a single new chunk
  // beyond one for the landings themselves.
  const size_t chunksBefore = h.nChunks();
  std::vector<void*> landings;
  for (int i = 0; i < 40; i++) {
    void* l = h.malloc(8 * MiB);
    if (!l) { CHECK(h.grow(8 * MiB)); l = h.malloc(8 * MiB); }
    landings.push_back(l);
    freePatch(patches[i * 6]);
    allocPatch(patches[i * 6]);
  }
  for (void* l : landings) h.free(l);
  CHECK(h.nChunks() <= chunksBefore + 2);
  printf("  churn: %zu -> %zu chunks, %zu free ranges, largest free %.1f MiB\n",
         chunksBefore, h.nChunks(), h.freeRanges(), h.largestFree() / (double)MiB);
  for (auto& p : patches) freePatch(p);
  CHECK(h.liveAllocations() == 0 && h.freeRanges() == 1 && h.freeBytes() == h.mappedBytes());
}

static void testRandomChurn() {
  srand(7);
  RangeHeap h(kBase, 4096 * MiB, 64 * MiB);
  setMapper(h);
  std::vector<std::pair<void*, size_t>> live;
  size_t liveBytes = 0;
  for (int i = 0; i < 20000; i++) {
    if (live.empty() || (rand() % 3 != 0)) {
      const size_t s = 1 + (rand() % (4 * MiB));
      void* p = h.malloc(s);
      if (!p) { if (!h.grow(s)) continue; p = h.malloc(s); }
      CHECK(p != nullptr);
      size_t blk = 0;
      CHECK(h.blockSize(p, &blk) && blk >= s && blk < s + 256);
      // no overlap with any live block
      for (const auto& l : live)
        CHECK((char*)p + blk <= (char*)l.first || (char*)l.first + l.second <= (char*)p);
      live.emplace_back(p, blk);
      liveBytes += blk;
    } else {
      const size_t k = rand() % live.size();
      h.free(live[k].first);
      liveBytes -= live[k].second;
      live[k] = live.back();
      live.pop_back();
    }
    CHECK(h.mappedBytes() - h.freeBytes() == liveBytes);
  }
  for (auto& l : live) h.free(l.first);
  CHECK(h.freeRanges() == 1 && h.freeBytes() == h.mappedBytes());
  printf("  random churn: mapped %.0f MiB, one free range at the end\n", h.mappedBytes() / (double)MiB);
}

// No block that fits in a chunk may cross a chunk boundary: each chunk is a
// separate physical allocation and the fabric cannot register a run of them
// (job 22217038). Blocks bigger than a chunk are still served (they span).
static void testChunkBoundary() {
  srand(11);
  const size_t chunk = 16 * MiB;
  RangeHeap h(kBase, 8192 * MiB, chunk);
  setMapper(h);
  // A block bigger than a chunk spans one boundary, by necessity, and grow()
  // still keeps its promise for it (checked on the fresh heap: the churn
  // below maps the whole reserve).
  CHECK(h.grow(chunk + MiB));
  void* big = h.malloc(chunk + MiB);
  CHECK(big != nullptr);
  const uintptr_t b = (uintptr_t)big - h.base();
  CHECK(b / chunk != (b + chunk + MiB - 1) / chunk);
  h.free(big);
  CHECK(h.freeRanges() == 1 && h.freeBytes() == h.mappedBytes());
  std::vector<void*> live;
  size_t placed = 0;
  for (int i = 0; i < 20000; i++) {
    if (live.empty() || rand() % 3 != 0) {
      const size_t s = 1 + (rand() % (6 * MiB));
      void* p = h.malloc(s);
      if (!p) { if (!h.grow(s)) continue; p = h.malloc(s); }
      CHECK(p != nullptr);                 // grow() promised a fit
      size_t blk = 0;
      CHECK(h.blockSize(p, &blk));
      const uintptr_t a = (uintptr_t)p - h.base();
      CHECK(a / chunk == (a + blk - 1) / chunk);
      live.push_back(p);
      placed++;
    } else {
      const size_t k = rand() % live.size();
      h.free(live[k]);
      live[k] = live.back();
      live.pop_back();
    }
  }
  for (void* p : live) h.free(p);
  CHECK(h.freeRanges() == 1 && h.freeBytes() == h.mappedBytes());
  printf("  chunk boundary: %zu blocks placed, none across a %zu MiB boundary; mapped %.0f MiB\n",
         placed, chunk / MiB, h.mappedBytes() / (double)MiB);
}

// Sizes near SIZE_MAX are refused rather than rounded around to a small
// block, and a free of anything the heap did not hand out reports false and
// changes nothing.
static void testEdges() {
  RangeHeap h(kBase, 64 * MiB, 8 * MiB);
  setMapper(h);
  CHECK(h.grow(1));
  CHECK(h.malloc((size_t)-1) == nullptr);
  CHECK(h.malloc((size_t)-1 - 100) == nullptr);
  CHECK(h.grow((size_t)-1) == false);
  CHECK(h.mappedBytes() == 8 * MiB);
  char* a = (char*)h.malloc(1 * MiB);
  CHECK(a != nullptr);
  CHECK(h.free(a + 256) == false);   // interior
  CHECK(h.liveAllocations() == 1);
  CHECK(h.free(a));
  CHECK(h.free(a) == false);         // second free
  CHECK(h.freeRanges() == 1 && h.freeBytes() == 8 * MiB);
}

int main() {
  testBasics();
  testGrowInPlace();
  testMapperRefusal();
  testSph2dShape();
  testRandomChurn();
  testChunkBoundary();
  testEdges();
  if (fails) { printf("rangeheap_test: %d FAILURE(S)\n", fails); return 1; }
  printf("rangeheap_test: all passed\n");
  return 0;
}
