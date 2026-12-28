// Host-only test of the +gpumap block and roundrobin rules, the +gpushm IPC
// event slices and the host segment names (hapi_mapping.h): no CUDA, no
// Charm++, runs anywhere.
//
// Fixed cases first: the device each process drives for 4 devices and 2
// processes (block gave both processes' device managers one device each), 2
// devices shared by 4 processes, 8 devices with 2 PEs per process, one
// process; the representatives of 4, 6 and 3 PEs over 2 devices (block gave
// the first device of a process every representative); round robin; the IPC
// event slices of PEs and the slices a device's pool holds (the slice was the
// PE's rank in its process, past the pool's end for PEs on a process's second
// device); the processes refused on hosts that run different numbers of
// processes; segment names with and without Slurm, PMIx and lcrun ids, and two
// launches in one Slurm step. Then sweeps over host shapes that check the properties
// the runtime relies on: device indices in range, a process's devices
// distinct, processes on distinct devices when there are at least as many
// devices as processes, one representative per device of a process, and, in
// both mappings, each PE's slice inside its device's pool and no two PEs of a
// device on one slice.
#include "hapi_mapping.h"

#include <cstdio>
#include <initializer_list>
#include <set>
#include <utility>
#include <string>
#include <vector>

using namespace hapi_map;

static int checks = 0, fails = 0;
#define CHECK(c)                                                          \
  do {                                                                    \
    checks++;                                                             \
    if (!(c)) {                                                           \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
      fails++;                                                            \
    }                                                                     \
  } while (0)

// The block devices of the process of local rank r.
static std::vector<int> blockDevices(int r, int visible, int procs, int pesPerProc) {
  std::vector<int> d;
  const int devices = devicesPerProcess(visible, procs, pesPerProc);
  for (int i = 0; i < devices; i++) d.push_back(blockDevice(r, i, visible, procs));
  return d;
}

static std::vector<int> v(std::initializer_list<int> l) { return std::vector<int>(l); }

// The index on its device of the PE of rank r, as hapiMapping computes it; the
// PE of index 0 represents its device.
static int blockIndex(int r, int devices, int pes) {
  return indexOnDevice(r, [devices, pes](int x) { return blockDeviceId(x, devices, pes); });
}
static int roundRobinIndex(int r, int devices) {
  return indexOnDevice(r, [devices](int x) { return roundRobinDeviceId(x, devices); });
}

static void testDevicesPerProcess() {
  CHECK(devicesPerProcess(4, 2, 4) == 2);
  CHECK(devicesPerProcess(2, 4, 4) == 1);  // fewer devices than processes
  CHECK(devicesPerProcess(8, 2, 2) == 2);  // limited by the PEs per process
  CHECK(devicesPerProcess(4, 1, 8) == 4);
  CHECK(devicesPerProcess(4, 1, 2) == 2);
  CHECK(devicesPerProcess(1, 1, 1) == 1);
}

static void testBlockDevices() {
  // 4 devices, 2 processes of 4 PEs: 2 devices each, the host's first and
  // second half
  CHECK(blockDevices(0, 4, 2, 4) == v({0, 1}));
  CHECK(blockDevices(1, 4, 2, 4) == v({2, 3}));
  // 2 devices, 4 processes: one device each, consecutive processes share
  for (int r = 0; r < 4; r++) CHECK(blockDevices(r, 2, 4, 4) == v({r / 2}));
  // 8 devices, 2 processes of 2 PEs: 2 devices each, the first of each half
  CHECK(blockDevices(0, 8, 2, 2) == v({0, 1}));
  CHECK(blockDevices(1, 8, 2, 2) == v({4, 5}));
  // one process sees 4 devices
  CHECK(blockDevices(0, 4, 1, 8) == v({0, 1, 2, 3}));
  // 6 devices, 4 processes: one each, at the start of each share
  CHECK(blockDevices(0, 6, 4, 4) == v({0}));
  CHECK(blockDevices(1, 6, 4, 4) == v({1}));
  CHECK(blockDevices(2, 6, 4, 4) == v({3}));
  CHECK(blockDevices(3, 6, 4, 4) == v({4}));
}

// Device ids and representatives of the PEs of one process.
static void pesOf(int pes, int devices, std::vector<int>& ids, std::vector<int>& reps) {
  ids.clear();
  reps.clear();
  for (int r = 0; r < pes; r++) {
    ids.push_back(blockDeviceId(r, devices, pes));
    if (blockIndex(r, devices, pes) == 0) reps.push_back(r);
  }
}

static void testBlockReps() {
  std::vector<int> ids, reps;
  pesOf(4, 2, ids, reps);
  CHECK(ids == v({0, 0, 1, 1}));
  CHECK(reps == v({0, 2}));
  pesOf(6, 2, ids, reps);
  CHECK(ids == v({0, 0, 0, 1, 1, 1}));
  CHECK(reps == v({0, 3}));
  pesOf(3, 2, ids, reps);  // uneven: 2 PEs on device 0, 1 on device 1
  CHECK(ids == v({0, 0, 1}));
  CHECK(reps == v({0, 2}));
  pesOf(4, 4, ids, reps);
  CHECK(reps == v({0, 1, 2, 3}));
  pesOf(4, 1, ids, reps);
  CHECK(reps == v({0}));
}

static void testRoundRobin() {
  CHECK(roundRobinDevice(0, 0, 2, 4) == 0 && roundRobinDevice(0, 1, 2, 4) == 1);
  CHECK(roundRobinDevice(1, 0, 2, 4) == 2 && roundRobinDevice(1, 1, 2, 4) == 3);
  for (int r = 0; r < 4; r++) CHECK(roundRobinDevice(r, 0, 1, 2) == r % 2);
  CHECK(roundRobinDevice(1, 0, 2, 8) == 2 && roundRobinDevice(1, 1, 2, 8) == 3);
  for (int r = 0; r < 4; r++) {
    CHECK(roundRobinDeviceId(r, 2) == r % 2);
    CHECK((roundRobinIndex(r, 2) == 0) == (r < 2));  // representatives
  }
}

static void testSlots() {
  std::vector<int> slots;
  for (int r = 0; r < 4; r++) slots.push_back(blockIndex(r, 2, 4));
  CHECK(slots == v({0, 1, 0, 1}));
  slots.clear();
  for (int r = 0; r < 6; r++) slots.push_back(blockIndex(r, 2, 6));
  CHECK(slots == v({0, 1, 2, 0, 1, 2}));
  slots.clear();
  for (int r = 0; r < 3; r++) slots.push_back(blockIndex(r, 2, 3));
  CHECK(slots == v({0, 1, 0}));
  slots.clear();
  for (int r = 0; r < 4; r++) slots.push_back(roundRobinIndex(r, 2));
  CHECK(slots == v({0, 0, 1, 1}));
  slots.clear();
  for (int r = 0; r < 6; r++) slots.push_back(roundRobinIndex(r, 4));
  CHECK(slots == v({0, 0, 0, 0, 1, 1}));
  // the slices a device's pool holds: the most PEs of a process on a device
  CHECK(maxPesPerDevice(4, 2) == 2);
  CHECK(maxPesPerDevice(3, 2) == 2);
  CHECK(maxPesPerDevice(5, 2) == 3);
  CHECK(maxPesPerDevice(6, 4) == 2);
  CHECK(maxPesPerDevice(4, 1) == 4);
}

// The processes of a job whose hosts run counts[h] processes each: which are
// refused by +gpumap block and +gpushm [combo M125].
static int refusedProcesses(const std::vector<int>& counts) {
  int procs = 0;
  for (int c : counts) procs += c;
  int refused = 0;
  for (int c : counts)
    for (int localRank = 0; localRank < c; localRank++)
      refused += outsideProcsPerHost(localRank, procs, (int)counts.size());
  return refused;
}

// The expected-abort test of [combo M125]: CI runs on one host, so the uneven
// layouts are checked through the predicate the refusal calls.
static void testUnevenHosts() {
  CHECK(refusedProcesses(v({2, 1})) == 1);     // srun -N 2 -n 3
  CHECK(refusedProcesses(v({3, 2})) == 1);
  CHECK(refusedProcesses(v({2, 2, 1})) == 2);
  CHECK(refusedProcesses(v({1, 3})) == 1);
  CHECK(refusedProcesses(v({2, 2})) == 0);
  CHECK(refusedProcesses(v({1, 1, 1})) == 0);
  CHECK(refusedProcesses(v({4})) == 0);
  // Over every layout of 1-4 hosts with 1-4 processes each: some process is
  // refused exactly when the counts differ, and in an accepted layout every
  // process's block devices are below the devices it sees.
  int bad = 0;
  for (int hosts = 1; hosts <= 4; hosts++) {
    int layouts = 1;
    for (int h = 0; h < hosts; h++) layouts *= 4;
    for (int code = 0; code < layouts; code++) {
      std::vector<int> counts;
      for (int h = 0, c = code; h < hosts; h++, c /= 4) counts.push_back(c % 4 + 1);
      bool even = true;
      for (int c : counts) even = even && c == counts[0];
      if ((refusedProcesses(counts) > 0) == even) bad++;
      if (even)
        for (int visible = 1; visible <= 8; visible++)
          for (int localRank = 0; localRank < counts[0]; localRank++)
            for (int d : blockDevices(localRank, visible, counts[0], 4))
              if (d >= visible) bad++;
    }
  }
  if (bad) fprintf(stderr, "uneven hosts: %d layouts wrong\n", bad);
  CHECK(bad == 0);
}

// The expected-abort test of [combo M130], through the predicate the refusal
// calls with devicesPerProcess's result and the host's process count.
static void testGpushmMultiDevice() {
  CHECK(gpushmMultiDevice(devicesPerProcess(4, 2, 4), 2));   // 2 x 4 PEs on 4 devices: 2 each
  CHECK(gpushmMultiDevice(devicesPerProcess(8, 2, 8), 2));   // 2 processes on 8 devices: 4 each
  CHECK(gpushmMultiDevice(devicesPerProcess(4, 2, 3), 2));   // 2 x 3 PEs on 4 devices
  CHECK(!gpushmMultiDevice(devicesPerProcess(4, 4, 4), 4));  // one process per device
  CHECK(!gpushmMultiDevice(devicesPerProcess(4, 1, 8), 1));  // one process drives every device
  CHECK(!gpushmMultiDevice(devicesPerProcess(1, 2, 4), 2));  // one device seen per process
  CHECK(!gpushmMultiDevice(devicesPerProcess(2, 4, 4), 4));  // processes share devices
  CHECK(!gpushmMultiDevice(devicesPerProcess(4, 2, 1), 2));  // one PE per process
}

static void testSegmentNames() {
  CHECK(shmSegmentName(3, "123", "4", nullptr, nullptr) == "charm-hapi-host3-123-4");
  CHECK(shmSegmentName(3, "123", nullptr, nullptr, nullptr) == "charm-hapi-host3-123");
  CHECK(shmSegmentName(3, nullptr, nullptr, nullptr, nullptr) == "charm-hapi-host3");
  CHECK(shmSegmentName(3, "", "", "", "") == "charm-hapi-host3");
  // Every id that is set, in the order job, step, PMIx namespace, lcrun
  CHECK(shmSegmentName(1, "123", "4", "ns", "/tmp/d") == "charm-hapi-host1-123-4-ns-d");
  CHECK(shmSegmentName(1, "123", nullptr, "ns", "/tmp/d") == "charm-hapi-host1-123-ns-d");
  CHECK(shmSegmentName(1, "123", "4", nullptr, "/tmp/d") == "charm-hapi-host1-123-4-d");
  // Without Slurm
  CHECK(shmSegmentName(0, nullptr, nullptr, "2769223681", nullptr) ==
        "charm-hapi-host0-2769223681");
  CHECK(shmSegmentName(0, nullptr, nullptr, "prterun-a/b@1", nullptr) ==
        "charm-hapi-host0-prterun-a_b_1");
  CHECK(shmSegmentName(0, nullptr, nullptr, nullptr, "/tmp/lct-pmi-file.AbC123") ==
        "charm-hapi-host0-lct-pmi-file.AbC123");
  CHECK(shmSegmentName(0, nullptr, nullptr, nullptr, "/tmp/lct-pmi-file.AbC123/") ==
        "charm-hapi-host0-lct-pmi-file.AbC123");
  CHECK(shmSegmentName(0, nullptr, nullptr, "", "lct-x") == "charm-hapi-host0-lct-x");
  // Jobs and steps on one host get different names
  CHECK(shmSegmentName(0, "123", "0", nullptr, nullptr) !=
        shmSegmentName(0, "123", "1", nullptr, nullptr));
  CHECK(shmSegmentName(0, "123", "0", nullptr, nullptr) !=
        shmSegmentName(0, "124", "0", nullptr, nullptr));
  CHECK(shmSegmentName(0, nullptr, nullptr, "a", nullptr) !=
        shmSegmentName(0, nullptr, nullptr, "b", nullptr));
  // Two launches (mpirun, lcrun) inside one Slurm job step get different names
  CHECK(shmSegmentName(0, "123", "4", "nsA", nullptr) !=
        shmSegmentName(0, "123", "4", "nsB", nullptr));
  CHECK(shmSegmentName(0, "123", "4", nullptr, "/tmp/lct-pmi-file.a") !=
        shmSegmentName(0, "123", "4", nullptr, "/tmp/lct-pmi-file.b"));
  // The suffix alone, as the CkChannel segment uses it
  CHECK(shmLaunchSuffix(nullptr, nullptr, nullptr, nullptr).empty());
  CHECK(shmLaunchSuffix("9", nullptr, nullptr, "/tmp/lct-pmi-file.x") == "-9-lct-pmi-file.x");
  CHECK("charm-chan-2" + shmLaunchSuffix("9", "0", nullptr, nullptr) == "charm-chan-2-9-0");
}

// Over host shapes: visible devices 1-16, processes per host 1-8, PEs per
// process 1-8.
static void sweepBlockDevices() {
  int bad = 0;
  for (int visible = 1; visible <= 16; visible++)
    for (int procs = 1; procs <= 8; procs++)
      for (int pes = 1; pes <= 8; pes++) {
        bool ok = true;
        std::vector<std::set<int>> used(procs);
        for (int r = 0; r < procs; r++) {
          std::vector<int> d = blockDevices(r, visible, procs, pes);
          for (size_t i = 0; i < d.size(); i++) {
            if (d[i] < 0 || d[i] >= visible) ok = false;
            used[r].insert(d[i]);
          }
          if (used[r].size() != d.size()) ok = false;  // a process's devices are distinct
          // with fewer devices than processes, consecutive processes share a
          // device: the device does not decrease with the local rank
          if (visible < procs && r > 0 && d[0] < blockDevice(r - 1, 0, visible, procs)) ok = false;
        }
        if (visible >= procs)
          for (int a = 0; a < procs; a++)
            for (int b = a + 1; b < procs; b++)
              for (int x : used[a])
                if (used[b].count(x)) ok = false;
        if (!ok) {
          if (bad < 5)
            fprintf(stderr, "sweep: block devices wrong for %d devices, %d processes, %d PEs\n",
                    visible, procs, pes);
          bad++;
        }
      }
  if (bad) fprintf(stderr, "sweep: block devices wrong for %d host shapes\n", bad);
  CHECK(bad == 0);
}

// Over 1-16 PEs per process and 1 to that many devices.
static void sweepBlockReps() {
  int bad = 0;
  for (int pes = 1; pes <= 16; pes++)
    for (int devices = 1; devices <= pes; devices++) {
      std::vector<int> repsOf(devices, 0), first(devices, -1);
      bool ok = true;
      for (int r = 0; r < pes; r++) {
        const int id = blockDeviceId(r, devices, pes);
        if (id < 0 || id >= devices) { ok = false; continue; }
        if (r > 0 && id < blockDeviceId(r - 1, devices, pes)) ok = false;
        if (first[id] < 0) first[id] = r;
        if (blockIndex(r, devices, pes) == 0) {
          repsOf[id]++;
          if (first[id] != r) ok = false;  // the representative is the device's first PE
        }
      }
      for (int d = 0; d < devices; d++)
        if (repsOf[d] != 1 || first[d] < 0) ok = false;
      if (!ok) {
        if (bad < 5)
          fprintf(stderr, "sweep: block representatives wrong for %d PEs, %d devices\n", pes,
                  devices);
        bad++;
      }
    }
  if (bad) fprintf(stderr, "sweep: block representatives wrong for %d shapes\n", bad);
  CHECK(bad == 0);
}

// Over 1-16 PEs per process and 1 to that many devices, both mappings: each
// PE's slice lies inside its device's pool, and no two PEs of a device share
// a slice.
static void sweepSlots() {
  int bad = 0;
  for (int rr = 0; rr <= 1; rr++)
    for (int pes = 1; pes <= 16; pes++)
      for (int devices = 1; devices <= pes; devices++) {
        const int slices = maxPesPerDevice(pes, devices);
        std::set<std::pair<int, int>> used;
        bool ok = true;
        for (int r = 0; r < pes; r++) {
          const int id = rr ? roundRobinDeviceId(r, devices) : blockDeviceId(r, devices, pes);
          const int slot = rr ? roundRobinIndex(r, devices) : blockIndex(r, devices, pes);
          if (slot < 0 || slot >= slices) ok = false;
          if (!used.insert(std::make_pair(id, slot)).second) ok = false;
        }
        if (!ok) {
          if (bad < 5)
            fprintf(stderr, "sweep: %s slices wrong for %d PEs, %d devices\n",
                    rr ? "roundrobin" : "block", pes, devices);
          bad++;
        }
      }
  if (bad) fprintf(stderr, "sweep: slices wrong for %d shapes\n", bad);
  CHECK(bad == 0);
}

int main() {
  testDevicesPerProcess();
  testBlockDevices();
  testBlockReps();
  testRoundRobin();
  testSlots();
  testUnevenHosts();
  testGpushmMultiDevice();
  testSegmentNames();
  sweepBlockDevices();
  sweepBlockReps();
  sweepSlots();
  printf("gpumap_test: %d checks, %d failed\n", checks, fails);
  if (fails) return 1;
  printf("gpumap_test PASS\n");
  return 0;
}
