// The LB memory contract (src/ck-ldb/LBMemoryContract.h) on synthetic stats.
//
// A single-process build cannot put two PEs in different processes, on one
// host, or on different GPUs, which is where most cases of the contract live.
// So the stats here are built by hand and the topology is substituted: the
// model, verifier and batch planner run exactly as they do inside CentralLB,
// and a checker replays each plan batch by batch to confirm it keeps the
// invariants. The communication buffers are replayed through the runtime's
// own allocator (buddy::allocator), so a plan that fits the model but not the
// allocator fails here. It needs a GPU build, and runs on a GPU machine: a
// GPU build initializes a device at startup, and the allocator takes its
// buffer from the device.

#include "charm++.h"
#include "memcontract.decl.h"
#include "LBMemoryContract.h"
// A CUDA or HIP build without CMK_GPU compiles the vendor-neutral GPU paths
// out, and this test would then only skip (#4389).
#if (CMK_CUDA || CMK_HIP) && !CMK_GPU
#error "a CUDA or HIP build must define CMK_GPU (conv-mach-cuda.h, conv-mach-hip.h)"
#endif
#if CMK_GPU
#include "buddy_allocator.h"
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#if CMK_GPU

namespace
{

const size_t MB = 1024 * 1024;
const double kHeadroom = 0.95;
// What a batch may take from a communication buffer: all of it at the
// barrier, kHeadroom of it under +LBAsync (CentralLB::batchDecision).
const double kCommBarrier = 1.0, kCommAsync = kHeadroom;

void fail(const char* test, const std::string& detail)
{
  CkPrintf("memcontract test failed: %s: %s\n", test, detail.c_str());
  CkExit(1);
}

void expect(bool condition, const char* test, const std::string& detail)
{
  if (!condition) fail(test, detail);
}

// pesPerProc PEs to a process, procsPerHost processes to a host.
struct Topo : public LBMemoryTopology
{
  int pesPerProc = 1, procsPerHost = 1;
  int nodeOf(int pe) const override { return pe / pesPerProc; }
  bool samePhysicalNode(int a, int b) const override
  {
    return nodeOf(a) / procsPerHost == nodeOf(b) / procsPerHost;
  }
};

struct Pe
{
  uint64_t gpu;
  size_t devFree, commFree;
  int slots;
};

struct Scenario
{
  BaseLB::LDStats stats;
  Topo topo;
  std::vector<Pe> pes;

  explicit Scenario(int npes) : stats(npes), pes(npes) {}

  // slots > 0 stands for +gpushm, with commFree free in the process's buffer:
  // a power of two, as the runtime sizes the buffer (+gpucommbuffer). Every
  // other process on the host opened this one's IPC handles, unless
  // notOpened() says otherwise. Set the topology first.
  void pe(int p, uint64_t gpu, size_t devFree, size_t commFree = 0, int slots = 0)
  {
    BaseLB::ProcStats& ps = stats.procs[p];
    ps.pe = p;
    ps.available = true;
    ps.gpu_device_id = gpu;
    ps.gpu_mem_remaining = devFree;
    ps.gpu_comm_free = commFree;
    ps.gpu_ipc_slots = slots;
    ps.gpu_ipc_dests.clear();
    if (slots > 0)
    {
      const int nodes = topo.nodeOf((int)pes.size() - 1) + 1;
      for (int n = 0; n < nodes; n++)
        if (n != topo.nodeOf(p) && n / topo.procsPerHost == topo.nodeOf(p) / topo.procsPerHost)
          ps.gpu_ipc_dests.push_back(n);
    }
    pes[p] = Pe{gpu, devFree, commFree, slots};
  }

  // Process toNode did not open process fromNode's IPC handles (per-task
  // GPU binding): moves between them go by RDMA (GPUManager::ipcPath).
  void notOpened(int fromNode, int toNode)
  {
    for (auto& ps : stats.procs)
      if (topo.nodeOf(ps.pe) == fromNode)
      {
        auto& d = ps.gpu_ipc_dests;
        d.erase(std::remove(d.begin(), d.end(), toNode), d.end());
      }
  }

  int obj(int from, int to, size_t bytes, double load = 0.0, bool async = false)
  {
    LDObjData od;
    od.migratable = true;
    od.wallTime = load;   // the verifier ranks refusals by load per byte
    od.gpuTime = 0;
    od.gpuPupSize = bytes;
    od.asyncArrival = async;
    stats.objData.push_back(od);
    stats.from_proc.push_back(from);
    stats.to_proc.push_back(to);
    return (int)stats.objData.size() - 1;
  }

  int verify()
  {
    std::vector<ContractVerifier::Move> moves;
    for (int i = 0; i < (int)stats.objData.size(); i++)
      if (stats.to_proc[i] != stats.from_proc[i])
        moves.push_back(ContractVerifier::Move{i, stats.from_proc[i], &stats.to_proc[i]});
    return ContractVerifier::verifyAndRepair(&stats, moves, kHeadroom, &topo);
  }

  bool moves(int i) const { return stats.to_proc[i] != stats.from_proc[i]; }
  int moved() const
  {
    int n = 0;
    for (size_t i = 0; i < stats.objData.size(); i++)
      if (moves((int)i)) n++;
    return n;
  }
};

// The contract re-derived from the stats alone, independently of the header,
// and every batch replayed in order against it. Each process's communication
// buffer is a real buddy::allocator of its free bytes: a batch's copies are
// allocated from it, and returned at the batch's end, as every PE returns
// them before the next batch's moves (hapiReclaimCommBuffer). A copy whose
// block is larger than commHeadroom of the buffer goes by RDMA and takes no
// block.
void checkPlan(const char* test, Scenario& sc, const std::vector<int>& batchOf, int nb,
               double commHeadroom = kCommBarrier)
{
  BaseLB::LDStats& st = sc.stats;
  const int P = (int)sc.pes.size();

  std::vector<uint64_t> gpus;
  std::vector<int> devOf(P);
  for (int p = 0; p < P; p++)
  {
    int d = -1;
    for (size_t k = 0; k < gpus.size(); k++)
      if (gpus[k] == sc.pes[p].gpu) d = (int)k;
    if (d < 0) { d = (int)gpus.size(); gpus.push_back(sc.pes[p].gpu); }
    devOf[p] = d;
  }
  const int D = (int)gpus.size();
  std::vector<long long> room(D, LLONG_MAX);
  for (int p = 0; p < P; p++)
    room[devOf[p]] = std::min(room[devOf[p]], (long long)(sc.pes[p].devFree * kHeadroom));
  const std::vector<long long> room0 = room;
  size_t sigmaMax = 0;
  for (size_t i = 0; i < st.objData.size(); i++)
    sigmaMax = std::max(sigmaMax, st.objData[i].gpuPupSize);

  // A process's buffer on a device, by its first PE, or -1 by RDMA.
  auto bufferOf = [&](int from, int to, size_t bytes) {
    if (sc.pes[from].slots == 0) return -1;
    size_t block = 4;
    while (block < bytes) block <<= 1;
    if ((double)block > (double)sc.pes[from].commFree * commHeadroom) return -1;
    if (sc.topo.nodeOf(from) == sc.topo.nodeOf(to) || !sc.topo.samePhysicalNode(from, to))
      return -1;
    const std::vector<int>& dests = st.procs[from].gpu_ipc_dests;
    if (std::find(dests.begin(), dests.end(), sc.topo.nodeOf(to)) == dests.end()) return -1;
    for (int p = 0; p < P; p++)
      if (sc.topo.nodeOf(p) == sc.topo.nodeOf(from) && devOf[p] == devOf[from]) return p;
    return -1;
  };

  for (size_t i = 0; i < st.objData.size(); i++)
    if (st.to_proc[i] != st.from_proc[i] && (batchOf[i] < 0 || batchOf[i] >= nb))
      fail(test, "a move has no batch");

  std::map<int, std::unique_ptr<buddy::allocator>> buffers;  // by first PE

  std::vector<long long> net(D, 0);
  for (int k = 0; k < nb; k++)
  {
    std::vector<long long> use(D, 0), change(D, 0);
    std::vector<int> ipc(P, 0);
    std::vector<std::pair<int, void*>> held;
    for (size_t i = 0; i < st.objData.size(); i++)
    {
      const int from = st.from_proc[i], to = st.to_proc[i];
      if (from == to || batchOf[i] != k) continue;
      if (st.objData[i].asyncArrival && k != nb - 1)
        fail(test, "an asynchronous arrival is not in the last batch");
      const long long sig = (long long)st.objData[i].gpuPupSize;
      if (sig == 0) continue;
      const int s = devOf[from], d = devOf[to];
      use[s] += sig;                  // the staging block
      use[d] += 2 * sig;              // the landing block and the unpacked state
      if (s != d) { change[s] -= sig; change[d] += sig; }
      const int b = bufferOf(from, to, (size_t)sig);
      if (b >= 0)
      {
        auto& a = buffers[b];
        if (!a) a.reset(new buddy::allocator(sc.pes[b].commFree, sc.pes[b].commFree));
        void* block = a->malloc((size_t)sig, true);
        if (block == nullptr)
          fail(test, "batch " + std::to_string(k) + " does not fit the buffer of PE " +
                         std::to_string(b) + " (" + std::to_string(a->get_free_size()) +
                         " bytes free for " + std::to_string(sig) + ")");
        held.emplace_back(b, block);
        ipc[from]++;
      }
    }
    for (const auto& h : held) buffers[h.first]->free(h.second);
    for (int d = 0; d < D; d++)
      if (use[d] > room[d])
        fail(test, "batch " + std::to_string(k) + " overfills device " + std::to_string(d) +
                       ": " + std::to_string(use[d]) + " > " + std::to_string(room[d]));
    for (int p = 0; p < P; p++)
    {
      if (sc.pes[p].slots > 0 && ipc[p] > sc.pes[p].slots)
        fail(test, "batch " + std::to_string(k) + " exceeds PE " + std::to_string(p) +
                       "'s IPC slots");
    }
    for (int d = 0; d < D; d++)
    {
      room[d] -= change[d];
      net[d] += change[d];
    }
  }
  for (int d = 0; d < D; d++)
    if (net[d] > room0[d] - (long long)sigmaMax)
      fail(test, "the final placement overfills device " + std::to_string(d));
}

int planAndCheck(const char* test, Scenario& sc, int* refused = nullptr,
                 double commHeadroom = kCommBarrier)
{
  std::vector<int> batchOf;
  int r = 0;
  const int nb =
      LBBatchPlanner::plan(&sc.stats, batchOf, &r, kHeadroom, &sc.topo, commHeadroom);
  checkPlan(test, sc, batchOf, nb, commHeadroom);
  if (refused) *refused = r;
  return nb;
}

// Moves without device bytes: one batch, nothing refused.
void testNoDeviceBytes()
{
  const char* t = "no device bytes";
  Scenario sc(2);
  sc.pe(0, 0, 1 * MB);
  sc.pe(1, 1, 1 * MB);
  for (int i = 0; i < 8; i++) sc.obj(0, 1, 0);
  expect(sc.verify() == 0, t, "a move was refused");
  int refused = 0;
  expect(planAndCheck(t, sc, &refused) == 1 && refused == 0, t, "split or refused");
}

// One-way moves into a device with room for two of four: the two with the
// most load per byte stay in the plan.
void testInfeasibleOneWayMoves()
{
  const char* t = "one-way moves";
  Scenario sc(2);
  sc.pe(0, 0, 1024 * MB);
  sc.pe(1, 1, 35 * MB);   // H = 0.95 * 35 - 10 = 23.25 MB
  int o[4];
  for (int i = 0; i < 4; i++) o[i] = sc.obj(0, 1, 10 * MB, 1.0 + i);
  expect(sc.verify() == 2, t, "expected 2 refusals");
  expect(!sc.moves(o[0]) && !sc.moves(o[1]) && sc.moves(o[2]) && sc.moves(o[3]), t,
         "kept the wrong moves");
  planAndCheck(t, sc);
}

// A swap between two full devices nets to zero and runs in one batch.
void testSwapOnFullDevices()
{
  const char* t = "swap";
  Scenario sc(2);
  sc.pe(0, 0, 32 * MB);   // batch room 30.4 MB: 10 staged + 20 landed
  sc.pe(1, 1, 32 * MB);
  sc.obj(0, 1, 10 * MB, 1.0);
  sc.obj(1, 0, 10 * MB, 1.0);
  expect(sc.verify() == 0, t, "a swap was refused");
  expect(planAndCheck(t, sc) == 1, t, "a swap was split");
}

// Landings take twice the payload while they unpack, so a device that can
// hold the final placement takes it in batches.
void testLandingsSplitTheStep()
{
  const char* t = "landings";
  Scenario sc(2);
  sc.pe(0, 0, 1024 * MB);
  sc.pe(1, 1, 50 * MB);   // H 37.5 MB, batch room 47.5 MB
  for (int i = 0; i < 4; i++) sc.obj(0, 1, 10 * MB, 1.0);
  expect(sc.verify() == 1, t, "expected 1 refusal");
  int refused = 0;
  expect(planAndCheck(t, sc, &refused) == 2 && refused == 0, t, "expected 2 batches");
}

// A move between PEs on one device stages and lands like any other.
void testSameDeviceStages()
{
  const char* t = "same device";
  Scenario sc(2);
  sc.topo.pesPerProc = 2;
  sc.pe(0, 0, 25 * MB);   // room 23.75 MB < 10 + 20
  sc.pe(1, 0, 25 * MB);
  sc.obj(0, 1, 10 * MB, 1.0);
  expect(sc.verify() == 1, t, "a move that cannot stage and land was kept");

  Scenario ok(2);
  ok.topo.pesPerProc = 2;
  ok.pe(0, 0, 40 * MB);
  ok.pe(1, 0, 40 * MB);
  ok.obj(0, 1, 10 * MB, 1.0);
  expect(ok.verify() == 0, t, "a move that fits was refused");
  expect(planAndCheck(t, ok) == 1, t, "expected 1 batch");
}

// Under +gpushm a move to another process on the node is copied into a block
// of the source process's communication buffer, the smallest power of two that
// holds it: a 10 MB payload takes 16 MB, so 4 fit a 64 MB buffer at the
// barrier, and 3 fit 0.95 of it under +LBAsync.
void testCommunicationBuffer()
{
  const char* t = "communication buffer";
  Scenario sc(2);
  sc.topo.procsPerHost = 2;
  sc.pe(0, 0, 1024 * MB, 64 * MB, 64);
  sc.pe(1, 1, 1024 * MB, 64 * MB, 64);
  for (int i = 0; i < 4; i++) sc.obj(0, 1, 10 * MB, 1.0);
  expect(sc.verify() == 0, t, "a move was refused");
  expect(planAndCheck(t, sc) == 1, t, "expected 1 batch at the barrier");
  expect(planAndCheck(t, sc, nullptr, kCommAsync) == 2, t, "expected 2 batches under +LBAsync");

  // The review's runs: a 2 MB buffer (+gpucommbuffer 2). Three 600 KB moves
  // fit it in bytes but take a 1 MB block each: two share a batch at the
  // barrier, and one 1 MB block is all that fits 0.95 of it.
  for (size_t bytes : {(size_t)600 * 1024, (size_t)1 * MB})
  {
    Scenario two(2);
    two.topo.procsPerHost = 2;
    two.pe(0, 0, 1024 * MB, 2 * MB, 64);
    two.pe(1, 1, 1024 * MB, 2 * MB, 64);
    for (int i = 0; i < 3; i++) two.obj(0, 1, bytes, 1.0);
    expect(two.verify() == 0, t, "a move into a 2 MB buffer was refused");
    int refused = 0;
    expect(planAndCheck(t, two, &refused) == 2 && refused == 0, t,
           "expected 2 batches into a 2 MB buffer at the barrier");
    expect(planAndCheck(t, two, &refused, kCommAsync) == 3 && refused == 0, t,
           "expected 3 batches into a 2 MB buffer under +LBAsync");
  }

  // A payload whose block the buffer cannot hold goes by RDMA, as the
  // runtime sends it, and is neither refused nor split: 4 MB elements and a
  // 2 MB buffer.
  Scenario big(2);
  big.topo.procsPerHost = 2;
  big.pe(0, 0, 1024 * MB, 2 * MB, 64);
  big.pe(1, 1, 1024 * MB, 2 * MB, 64);
  for (int i = 0; i < 3; i++) big.obj(0, 1, 4 * MB, 1.0);
  expect(big.verify() == 0, t, "a move larger than the buffer was refused");
  int refusedBig = 0;
  expect(planAndCheck(t, big, &refusedBig) == 1 && refusedBig == 0, t,
         "expected moves larger than the buffer in 1 batch, by RDMA");

  // A 40 MB payload takes a 64 MB block: it fits a 64 MB buffer at the
  // barrier and goes by RDMA under +LBAsync, where 0.95 of it is 60.8 MB.
  Scenario half(2);
  half.topo.procsPerHost = 2;
  half.pe(0, 0, 1024 * MB, 64 * MB, 64);
  half.pe(1, 1, 1024 * MB, 64 * MB, 64);
  half.obj(0, 1, 40 * MB, 1.0);
  half.obj(0, 1, 40 * MB, 1.0);
  expect(half.verify() == 0, t, "a 40 MB move was refused");
  expect(planAndCheck(t, half) == 2, t, "expected two 64 MB blocks in 2 batches at the barrier");
  expect(planAndCheck(t, half, nullptr, kCommAsync) == 1, t,
         "expected 40 MB moves by RDMA in 1 batch under +LBAsync");

  // Without +gpushm the same moves go over the network: no buffer, no slots.
  Scenario net(2);
  net.topo.procsPerHost = 2;
  net.pe(0, 0, 1024 * MB);
  net.pe(1, 1, 1024 * MB);
  for (int i = 0; i < 4; i++) net.obj(0, 1, 10 * MB, 1.0);
  expect(planAndCheck(t, net) == 1, t, "expected 1 batch without +gpushm");

  // Nor where the destination did not open the source's handles (per-task
  // GPU binding): the 2 MB buffer's three 1 MB moves go by RDMA, in one
  // batch, while the other direction still uses the buffer.
  Scenario bound(2);
  bound.topo.procsPerHost = 2;
  bound.pe(0, 0, 1024 * MB, 2 * MB, 64);
  bound.pe(1, 1, 1024 * MB, 2 * MB, 64);
  bound.notOpened(0, 1);
  for (int i = 0; i < 3; i++) bound.obj(0, 1, 1 * MB, 1.0);
  expect(planAndCheck(t, bound) == 1, t, "expected 1 batch to a process without the handles");
  for (int i = 0; i < 3; i++) bound.obj(1, 0, 1 * MB, 1.0);
  expect(planAndCheck(t, bound) == 2, t, "expected 2 batches for the moves back through the buffer");
}

// The source PE's IPC slots bound its moves to other processes per batch.
void testSlots()
{
  const char* t = "slots";
  Scenario sc(2);
  sc.topo.procsPerHost = 2;
  sc.pe(0, 0, 1024 * MB, 64 * MB, 2);
  sc.pe(1, 1, 1024 * MB, 64 * MB, 2);
  for (int i = 0; i < 5; i++) sc.obj(0, 1, 1 * MB, 1.0);
  expect(planAndCheck(t, sc) == 3, t, "expected 3 batches");
}

// Asynchronous arrivals ride the last batch; one that does not fit there is
// refused rather than run earlier.
void testAsyncArrivalsLast()
{
  const char* t = "asynchronous arrivals";
  Scenario sc(2);
  sc.pe(0, 0, 1024 * MB);
  sc.pe(1, 1, 70 * MB);   // H 56.5 MB, batch room 66.5 MB
  for (int i = 0; i < 5; i++) sc.obj(0, 1, 10 * MB, 1.0);
  const int a = sc.obj(0, 1, 1 * MB, 1.0, true);
  const int b = sc.obj(0, 1, 5 * MB, 1.0, true);
  expect(sc.verify() == 0, t, "a move was refused by the verifier");
  int refused = 0;
  std::vector<int> batchOf;
  const int nb =
      LBBatchPlanner::plan(&sc.stats, batchOf, &refused, kHeadroom, &sc.topo, kCommBarrier);
  checkPlan(t, sc, batchOf, nb);
  expect(nb == 3, t, "expected 3 batches, got " + std::to_string(nb));
  expect(sc.moves(a) && batchOf[a] == nb - 1, t, "the arrival that fits is not in the last batch");
  expect(!sc.moves(b) && refused == 1, t, "the arrival that does not fit was not refused");
}

// Two PEs on each of two devices: every move fits one batch.
void testPesSharingADevice()
{
  const char* t = "PEs sharing a device";
  Scenario sc(4);
  sc.topo.pesPerProc = 2;
  sc.pe(0, 0, 100 * MB);
  sc.pe(1, 0, 100 * MB);
  sc.pe(2, 1, 100 * MB);
  sc.pe(3, 1, 100 * MB);
  for (int i = 0; i < 4; i++) sc.obj(i % 2, 2 + i % 2, 10 * MB, 1.0);
  expect(sc.verify() == 0, t, "a move was refused");
  int refused = 0;
  expect(planAndCheck(t, sc, &refused) == 1, t, "expected 1 batch");
  expect(refused == 0, t, "a move was refused by the planner");
}

}  // namespace

class Main : public CBase_Main
{
public:
  Main(CkArgMsg* m)
  {
    delete m;
    testNoDeviceBytes();
    testInfeasibleOneWayMoves();
    testSwapOnFullDevices();
    testLandingsSplitTheStep();
    testSameDeviceStages();
    testCommunicationBuffer();
    testSlots();
    testAsyncArrivalsLast();
    testPesSharingADevice();
    CkPrintf("memcontract test passed\n");
    CkExit(0);
  }
};

#else

class Main : public CBase_Main
{
public:
  Main(CkArgMsg* m)
  {
    delete m;
    CkPrintf("memcontract test skipped: not a GPU build\n");
    CkExit(0);
  }
};

#endif

#include "memcontract.def.h"
