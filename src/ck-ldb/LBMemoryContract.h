#ifndef LB_MEMORY_CONTRACT_H
#define LB_MEMORY_CONTRACT_H

// The LB memory contract: what a central strategy's moves may ask of device
// memory, against what a move does with it (CkLocMgr::emigrate and
// CkLocMgr::immigrateGPU in cklocation.C, CkRdmaDeviceOnSender in
// ckrdmadevice.C).
//
// An object's payload sigma is the device bytes its pup packs, reported each
// step by setGPUPupSize or sized at AtSync under +MetaLB
// (LDObjData::gpuPupSize). A move of an object with a payload from a PE on
// device s to another PE on device d:
//   - the source allocates a staging block of sigma on s, packs the object's
//     device state into it and destroys the object, which frees that state;
//     the transport frees the block once it has read it;
//   - to another process on the same physical node under +gpushm, if that
//     process opened the source process's IPC handles at startup
//     (GPUManager::ipcPath, reported in ProcStats::gpu_ipc_dests), the payload
//     is first copied into a block of the source process's communication
//     buffer on s, which the destination reads through CUDA IPC, and the copy
//     holds one of the source PE's IPC event slots until then. The buffer's
//     buddy allocator serves the copy from the smallest power-of-two block
//     that holds it (beta below). A move to a process that did not open them
//     goes by RDMA and takes neither, and so does a send that finds no block
//     or no slot free (CkRdmaDeviceOnSender);
//   - the destination allocates a landing block of sigma on d, the object's
//     unpack allocates its device state there and copies the payload in, and
//     the landing block is freed.
// Every move stages this way, within one process and onto the same device
// too. An object's device state (phi below) is counted as its payload.
//
// Under +gpupool the staging and landing blocks and the objects' device state
// are blocks of the device pool, which grows into free device memory a
// segment at a time (hapi.h), and T_g also counts the bytes the pool of the
// reporting process has free on the device (hapiLBDeviceMemory). This header
// is the plan only. The destination's admission check (cklocation.C) holds an
// arrival until the pool can take its blocks -- which bytes alone cannot
// promise, since blocks have shapes -- and it is the only bound on moves no
// central strategy planned: TreeLB, DistributedLB and DiffusionLB steps, and
// migrateMe.
//
// For every device g, with T_g its free bytes when the statistics were taken
// and eps the margin (headroom = 1 - eps, 0.95 by default):
//
//   I-final:  sum_{arrive at g} phi - sum_{leave g} phi            <=  H_g
//               H_g = (1-eps) T_g - sigma_max
//   I-batch:  for each batch, in the order the batches run,
//               sum_{leave g} sigma + sum_{arrive at g} (sigma + phi)  <=  A_g
//             for each process's communication buffer b on a device (+gpushm),
//               with C_b its free bytes when the statistics were taken:
//               sum of beta over the payloads it copies for other
//               processes                                         <=  R_b
//             for each source PE p (+gpushm): its moves through
//               the buffer                                        <=  slots(p)
//
// R_b is C_b in a step at the barrier and (1-eps) C_b under +LBAsync, where
// the application's own sends use the buffer during the step. A payload
// whose beta exceeds R_b is planned as a move by RDMA: no block, no slot.
// The buffer bounds which moves share a batch, never whether a move is made.
// The plan does not reach the sender: CkRdmaDeviceOnSender tries the buffer
// for every payload, so a payload planned as RDMA takes a block if one is
// free when it is sent, and a later send that then finds the buffer full goes
// by RDMA. The path of each copy can differ from the plan; what a batch
// holds does not.
//
// sigma_max is the largest payload of a migratable object: room for one
// landing above the final placement. A_g starts at (1-eps) T_g and each batch
// moves it by its net change. A move within one device counts on g both as a
// departure and as an arrival. A departure frees its state at pack, but
// nothing orders a batch's departures before its arrivals, so a batch gets no
// credit for them. A batch boundary waits for every arrival of the batch, for
// every staging block to be freed and for every landing block to be unpacked
// and freed (CentralLB::batchLanded), so the next batch starts from the
// device memory the last one left. A staging block is freed only once its
// destination has read the copy, so by then every block the batch took from
// a communication buffer has been read too, and every PE returns all such
// blocks of its process before it starts the next batch's moves
// (hapiReclaimCommBuffer, from CentralLB::ProcessReceiveMigration): each batch
// starts with the whole of C_b. A send that still finds the buffer full, as
// the application's sends under +LBAsync can leave it, goes by RDMA.
//
// ContractVerifier repairs any strategy's moves to I-final, and LBBatchPlanner
// splits what is left into batches for I-batch. Header-only; device memory
// exists only in a GPU build, so without CMK_GPU the header declares nothing.

#include "BaseLB.h"
#include "CentralLB.h"
#include <vector>
#include <map>
#include <unordered_map>
#include <algorithm>
#include <cstdint>
#include <cstdlib>

#if CMK_GPU

// ---------------------------------------------------------------------------
// LBMemoryTopology: where PEs are, as the migration transport sees it. The
// runtime answers from Converse; a test substitutes its own to exercise
// cross-process cases in one process.
// ---------------------------------------------------------------------------
class LBMemoryTopology {
public:
  virtual ~LBMemoryTopology() {}
  virtual int nodeOf(int pe) const { return CmiNodeOf(pe); }
  virtual bool samePhysicalNode(int a, int b) const {
    return CmiPeOnSamePhysicalNode(a, b);
  }
  static const LBMemoryTopology& runtime() {
    static const LBMemoryTopology t;
    return t;
  }
};

// ---------------------------------------------------------------------------
// LBMemoryModel: the contract's inputs, from the stats every central strategy
// receives. PEs are grouped into devices by gpu_device_id, as the GPU
// strategies group them.
// ---------------------------------------------------------------------------
class LBMemoryModel {
public:
  struct Device {
    uint64_t gpu_id;
    size_t freeBytes;      // T_g: the least any of its PEs reported
    std::vector<int> pes;  // available PEs mapped to this device
  };

  void build(BaseLB::LDStats* stats, const LBMemoryTopology* topo = nullptr) {
    stats_ = stats;
    topo_ = topo ? topo : &LBMemoryTopology::runtime();
    devices_.clear();
    devToIdx_.clear();
    commFree_.clear();
    const int P = stats->nprocs();
    peToDev_.assign(P, -1);
    peSlots_.assign(P, 0);
    peComm_.assign(P, -1);
    peIpcDests_.assign(P, {});
    std::map<std::pair<int, int>, int> commOf;  // (process, device) -> buffer
    for (int pe = 0; pe < P; pe++) {
      const BaseLB::ProcStats& ps = stats->procs[pe];
      if (!ps.available) continue;
      auto it = devToIdx_.find(ps.gpu_device_id);
      int d;
      if (it == devToIdx_.end()) {
        d = (int)devices_.size();
        devToIdx_[ps.gpu_device_id] = d;
        devices_.push_back(Device{ps.gpu_device_id, ps.gpu_mem_remaining, {}});
      } else {
        d = it->second;
        // PEs report at slightly different moments; take the least.
        devices_[d].freeBytes = std::min(devices_[d].freeBytes, ps.gpu_mem_remaining);
      }
      devices_[d].pes.push_back(pe);
      peToDev_[pe] = d;
      peSlots_[pe] = ps.gpu_ipc_slots;
      peIpcDests_[pe] = ps.gpu_ipc_dests;
      std::sort(peIpcDests_[pe].begin(), peIpcDests_[pe].end());
      if (ps.gpu_ipc_slots > 0) {  // +gpushm
        auto key = std::make_pair(topo_->nodeOf(pe), d);
        auto c = commOf.find(key);
        if (c == commOf.end()) {
          c = commOf.emplace(key, (int)commFree_.size()).first;
          commFree_.push_back(ps.gpu_comm_free);
        } else {
          commFree_[c->second] = std::min(commFree_[c->second], ps.gpu_comm_free);
        }
        peComm_[pe] = c->second;
      }
    }
    sigmaMax_ = 0;
    for (int i = 0; i < (int)stats->objData.size(); i++)
      if (stats->objData[i].migratable) sigmaMax_ = std::max(sigmaMax_, stagedSize(i));
  }

  int numDevices() const { return (int)devices_.size(); }
  const Device& device(int d) const { return devices_[d]; }
  int deviceOfPe(int pe) const {
    return (pe >= 0 && pe < (int)peToDev_.size()) ? peToDev_[pe] : -1;
  }
  int deviceIndexOf(uint64_t gpu_id) const {
    auto it = devToIdx_.find(gpu_id);
    return it == devToIdx_.end() ? -1 : it->second;
  }
  const LBMemoryTopology& topology() const { return *topo_; }

  // sigma: the payload one move of object i stages and lands.
  size_t stagedSize(int i) const { return (size_t)stats_->objData[i].gpuPupSize; }
  // phi: the device state object i holds, counted as its payload.
  size_t footprint(int i) const { return stagedSize(i); }
  size_t sigmaMax() const { return sigmaMax_; }

  // The communication buffers (+gpushm), one per process and device.
  int numCommBuffers() const { return (int)commFree_.size(); }
  size_t commFree(int c) const { return commFree_[c]; }
  // beta: the block a buffer's buddy allocator serves object i's payload
  // from, the smallest power of two of at least 4 bytes that holds it
  // (buddy::allocator::malloc).
  size_t commBlock(int i) const {
    size_t b = 4;
    while (b < stagedSize(i)) b <<= 1;
    return b;
  }
  // What one batch may take from buffer c: R_b, headroom times C_b.
  long long commRoom(int c, double headroom) const {
    return (long long)((double)commFree_[c] * headroom);
  }
  // The buffer a move from fromPe to toPe copies its payload into, or -1: a
  // move, under +gpushm, to another process that opened fromPe's process's
  // IPC handles (on the same physical node, ProcStats::gpu_ipc_dests). Such a
  // move also holds one of fromPe's IPC event slots.
  int commBufferOf(int obj, int fromPe, int toPe) const {
    if (stagedSize(obj) == 0 || fromPe < 0 || fromPe >= (int)peComm_.size()) return -1;
    const int toNode = topo_->nodeOf(toPe);
    if (toNode == topo_->nodeOf(fromPe) || !topo_->samePhysicalNode(fromPe, toPe))
      return -1;
    const std::vector<int>& dests = peIpcDests_[fromPe];
    if (!std::binary_search(dests.begin(), dests.end(), toNode)) return -1;
    return peComm_[fromPe];
  }
  // The source PE's slot budget for one batch; 0 means unbounded.
  int slotsOf(int pe) const {
    return (pe >= 0 && pe < (int)peSlots_.size()) ? peSlots_[pe] : 0;
  }

  // What a batch may hold on device d before any batch has run: (1-eps) T_g.
  long long batchRoom(int d, double headroom) const {
    return (long long)((double)devices_[d].freeBytes * headroom);
  }
  // H_g: what the final placement may add to device d.
  long long finalRoom(int d, double headroom) const {
    const long long h = batchRoom(d, headroom) - (long long)sigmaMax_;
    return h > 0 ? h : 0;
  }

  // One line per device: what it has free and what the objects on it hold.
  void print(const char* who) const {
    for (int d = 0; d < numDevices(); d++) {
      const Device& dev = devices_[d];
      size_t resident = 0;
      int objs = 0;
      for (int i = 0; i < (int)stats_->objData.size(); i++)
        if (deviceOfPe(stats_->from_proc[i]) == d) {
          resident += footprint(i);
          objs++;
        }
      CkPrintf("%s device %d (gpu %llx, %zu PE(s)): T %.1f MB, sigma_max %.1f KB, "
               "%d object(s) holding %.1f MB\n",
               who, d, (unsigned long long)dev.gpu_id, dev.pes.size(),
               dev.freeBytes / 1048576.0, sigmaMax_ / 1024.0, objs, resident / 1048576.0);
    }
    for (int c = 0; c < numCommBuffers(); c++)
      CkPrintf("%s communication buffer %d: %.1f MB free\n", who, c, commFree_[c] / 1048576.0);
  }

private:
  std::vector<Device> devices_;
  std::unordered_map<uint64_t, int> devToIdx_;
  std::vector<int> peToDev_;
  std::vector<int> peSlots_;
  std::vector<int> peComm_;
  std::vector<std::vector<int>> peIpcDests_;  // sorted node numbers
  std::vector<size_t> commFree_;
  size_t sigmaMax_ = 0;
  BaseLB::LDStats* stats_ = nullptr;
  const LBMemoryTopology* topo_ = nullptr;
};

// ---------------------------------------------------------------------------
// ContractVerifier: holds ANY strategy's finished move list to I-final. Sums
// each device's net change over the whole move list, so departures credit the
// arrivals they make room for whatever order the strategy listed them in -- a
// swap between two full devices nets to zero and passes. While a device is
// over its H_g, the arrival that brings the least measured load per byte is
// refused; refusing it takes the credit back from its source, which is
// re-checked in turn. The bytes are what the device is short of and the load
// is what the strategy moved the object for, so this keeps the most of the
// plan the memory allows. Equal densities fall back to the larger footprint,
// then the object index, so the outcome is deterministic. A move that no
// batch could stage and land even alone is refused first. A refused move keeps
// its chare where it is, which is always feasible. Returns the number of
// refused moves; refused entries have to_pe set back to from_pe. The batches,
// and the communication buffers, are the planner's.
// ---------------------------------------------------------------------------
class ContractVerifier {
public:
  // moves reference objects by stats index; from/to are PEs.
  struct Move {
    int obj;
    int fromPe;
    int* toPe;  // points into the strategy's decision storage, edited on refusal
  };

  static int verifyAndRepair(BaseLB::LDStats* stats, std::vector<Move>& moves,
                             double headroom = 0.95,
                             const LBMemoryTopology* topo = nullptr) {
    LBMemoryModel model;
    model.build(stats, topo);
    const int D = model.numDevices();
    if (D == 0) return 0;

    const bool dbg = (getenv("CHARM_DEBUG_MEMCONTRACT") != NULL);
    int refused = 0;
    if (dbg) model.print("[memcontract]");

    auto refuse = [&](Move& m, const char* why) {
      if (dbg)
        CkPrintf("[%d] memcontract: refusing move of obj %d (%zu bytes) pe %d -> %d: %s\n",
                 CkMyPe(), m.obj, model.footprint(m.obj), m.fromPe, *m.toPe, why);
      *m.toPe = m.fromPe;
      refused++;
    };

    std::vector<long long> net(D, 0);
    std::vector<std::vector<int>> arrivals(D);  // indices into moves
    for (size_t k = 0; k < moves.size(); k++) {
      Move& m = moves[k];
      if (*m.toPe == m.fromPe) continue;
      const int s = model.deviceOfPe(m.fromPe), d = model.deviceOfPe(*m.toPe);
      if (s < 0 || d < 0) continue;
      const long long sig = (long long)model.stagedSize(m.obj);
      const long long phi = (long long)model.footprint(m.obj);
      if (sig == 0 && phi == 0) continue;
      const bool fits =
          (s == d) ? 2 * sig + phi <= model.batchRoom(s, headroom)
                   : sig <= model.batchRoom(s, headroom) &&
                         sig + phi <= model.batchRoom(d, headroom);
      if (!fits) {
        refuse(m, "payload larger than one batch can stage and land");
        continue;
      }
      if (s == d) continue;
      net[d] += phi;
      net[s] -= phi;
      arrivals[d].push_back((int)k);
    }
    auto loadOf = [&](int k) {
      const LDObjData& od = stats->objData[moves[k].obj];
      const double l = (double)od.wallTime + (double)od.gpuTime;
      return l > 0.0 ? l : 0.0;
    };
    for (int g = 0; g < D; g++)
      std::sort(arrivals[g].begin(), arrivals[g].end(), [&](int a, int b) {
        const size_t fa = model.footprint(moves[a].obj), fb = model.footprint(moves[b].obj);
        // load/footprint ascending, cross-multiplied so a move without a
        // footprint -- which refusing would free nothing for -- sorts last.
        const double da = loadOf(a) * (double)fb, db = loadOf(b) * (double)fa;
        if (da != db) return da < db;
        if (fa != fb) return fa > fb;
        return moves[a].obj < moves[b].obj;
      });

    std::vector<size_t> cursor(D, 0);
    for (bool again = true; again;) {
      again = false;
      for (int g = 0; g < D; g++) {
        const long long H = model.finalRoom(g, headroom);
        while (net[g] > H && cursor[g] < arrivals[g].size()) {
          Move& m = moves[arrivals[g][cursor[g]++]];
          if (*m.toPe == m.fromPe) continue;
          const int s = model.deviceOfPe(m.fromPe);
          const long long f = (long long)model.footprint(m.obj);
          refuse(m, "destination device would overfill");
          net[g] -= f;
          net[s] += f;
          if (s < g) again = true;  // a device already passed lost credit
        }
      }
    }
    if (refused)
      CkPrintf("CharmLB> memory contract: refused %d of %zu move(s) "
               "that would overfill a device\n", refused, moves.size());
    return refused;
  }
};

// ---------------------------------------------------------------------------
// LBBatchPlanner: discharges I-batch. Splits the decided moves into batches
// that run one after another (CentralLB::ReleaseNextBatch). Each batch starts
// as every move not yet placed and sheds moves, the largest share of a bound
// first, until every device, communication buffer and source PE is within its
// bound; shedding only lowers what a batch holds, so one pass over the bounds
// settles it. A move that cannot run in any batch -- which the verifier's
// first check rules out -- is refused.
//
// An arrival the barrier does not hold for (LDObjData::asyncArrival) is
// planned into the last batch, with that batch's moves, and refused if it
// does not fit there: its move can wait for the step to resume, so no batch
// boundary waits for one (CentralLB::batchDecision). Moves without device
// bytes ride the first batch, or the last when they are such arrivals.
// commHeadroom sets R_b: 1 at the barrier, headroom under +LBAsync. A move
// whose buffer block exceeds R_b is planned by RDMA, with no block or slot.
// Returns the number of batches and batchOf[i] for every object whose to !=
// from; refused moves have to_proc reset to from_proc and are counted in
// *refusedOut.
// ---------------------------------------------------------------------------
class LBBatchPlanner {
public:
  static int plan(BaseLB::LDStats* stats, std::vector<int>& batchOf,
                  int* refusedOut = nullptr, double headroom = 0.95,
                  const LBMemoryTopology* topo = nullptr, double commHeadroom = 1.0) {
    const int n = (int)stats->objData.size();
    batchOf.assign(n, 0);
    if (refusedOut) *refusedOut = 0;

    LBMemoryModel model;
    model.build(stats, topo);
    const int D = model.numDevices();
    const int C = model.numCommBuffers();
    const int P = stats->nprocs();

    struct Mv { int obj, from, s, d, comm; long long sig, phi, blk; };
    std::vector<Mv> mv;
    std::vector<int> held, async, asyncPlain;
    for (int i = 0; i < n; i++) {
      const int from = stats->from_proc[i], to = stats->to_proc[i];
      if (from == to) continue;
      const bool isAsync = stats->objData[i].asyncArrival;
      const int s = model.deviceOfPe(from), d = model.deviceOfPe(to);
      const long long sig = (long long)model.stagedSize(i);
      const long long phi = (long long)model.footprint(i);
      if (s < 0 || d < 0 || (sig == 0 && phi == 0)) {
        if (isAsync) asyncPlain.push_back(i);
        continue;  // batch 0
      }
      (isAsync ? async : held).push_back((int)mv.size());
      const long long blk = (long long)model.commBlock(i);
      int comm = model.commBufferOf(i, from, to);
      if (comm >= 0 && blk > model.commRoom(comm, commHeadroom)) comm = -1;  // by RDMA
      mv.push_back(Mv{i, from, s, d, comm, sig, phi, blk});
    }
    if (mv.empty()) return 1;

    struct Usage {
      std::vector<long long> dev, comm;
      std::vector<int> ipc;
    };
    auto zero = [&]() { return Usage{std::vector<long long>(D, 0),
                                     std::vector<long long>(C, 0), std::vector<int>(P, 0)}; };
    auto add = [&](Usage& u, const Mv& m, int sign) {
      u.dev[m.s] += sign * m.sig;
      u.dev[m.d] += sign * (m.sig + m.phi);
      if (m.comm >= 0) {
        u.comm[m.comm] += sign * m.blk;
        u.ipc[m.from] += sign;
      }
    };
    auto shareOn = [&](const Mv& m, int g) {
      return (m.s == g ? m.sig : 0) + (m.d == g ? m.sig + m.phi : 0);
    };
    std::vector<char> in(mv.size(), 0);
    // Adds the candidates to u and sheds what does not fit; in[] says which
    // stayed. Only candidates are shed: what u already held fits.
    auto fill = [&](const std::vector<int>& cand, Usage& u, const std::vector<long long>& room) {
      std::vector<std::vector<int>> onDev(D), onComm(C), onPe(P);
      for (int k : cand) {
        in[k] = 1;
        add(u, mv[k], +1);
        onDev[mv[k].s].push_back(k);
        if (mv[k].d != mv[k].s) onDev[mv[k].d].push_back(k);
        if (mv[k].comm >= 0) {
          onComm[mv[k].comm].push_back(k);
          onPe[mv[k].from].push_back(k);
        }
      }
      auto shed = [&](std::vector<int>& list, auto over, auto larger) {
        std::sort(list.begin(), list.end(), larger);
        for (size_t c = 0; c < list.size() && over(); c++)
          if (in[list[c]]) {
            in[list[c]] = 0;
            add(u, mv[list[c]], -1);
          }
      };
      auto bySig = [&](int a, int b) { return mv[a].sig > mv[b].sig; };
      for (int g = 0; g < D; g++)
        shed(onDev[g], [&]() { return u.dev[g] > room[g]; },
             [&](int a, int b) { return shareOn(mv[a], g) > shareOn(mv[b], g); });
      for (int c = 0; c < C; c++)
        shed(onComm[c], [&]() { return u.comm[c] > model.commRoom(c, commHeadroom); }, bySig);
      for (int p = 0; p < P; p++) {
        const int slots = model.slotsOf(p);
        if (slots > 0) shed(onPe[p], [&]() { return u.ipc[p] > slots; }, bySig);
      }
    };

    int refused = 0;
    auto refuse = [&](int k) {
      stats->to_proc[mv[k].obj] = stats->from_proc[mv[k].obj];
      batchOf[mv[k].obj] = 0;
      refused++;
    };

    std::vector<long long> room(D);
    for (int g = 0; g < D; g++) room[g] = model.batchRoom(g, headroom);

    int nb = 0;
    Usage last = zero();
    std::vector<long long> lastRoom = room;
    std::vector<int> remaining = held;
    while (!remaining.empty()) {
      Usage u = zero();
      fill(remaining, u, room);
      std::vector<int> later;
      std::vector<long long> change(D, 0);
      for (int k : remaining) {
        if (!in[k]) { later.push_back(k); continue; }
        const Mv& m = mv[k];
        batchOf[m.obj] = nb;
        if (m.s != m.d) {
          change[m.s] -= m.phi;
          change[m.d] += m.phi;
        }
      }
      if (later.size() == remaining.size()) {
        // Nothing left fits even alone. A chare that stays is always feasible.
        for (int k : remaining) refuse(k);
        CkPrintf("CharmLB> memory contract: %zu move(s) fit no batch and were "
                 "refused\n", remaining.size());
        break;
      }
      last = u;
      lastRoom = room;
      for (int g = 0; g < D; g++) room[g] -= change[g];
      remaining.swap(later);
      nb++;
    }
    const int lastBatch = nb > 0 ? nb - 1 : 0;
    if (!async.empty()) {
      fill(async, last, lastRoom);
      int out = 0;
      for (int k : async) {
        if (in[k]) batchOf[mv[k].obj] = lastBatch;
        else { refuse(k); out++; }
      }
      if (out)
        CkPrintf("CharmLB> memory contract: %d asynchronous arrival(s) did not fit the "
                 "last batch and were refused\n", out);
    }
    for (int i : asyncPlain) batchOf[i] = lastBatch;
    if (refusedOut) *refusedOut = refused;
    return lastBatch + 1;
  }
};

#endif  // CMK_GPU

#endif  // LB_MEMORY_CONTRACT_H
