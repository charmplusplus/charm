// The PE-to-device mapping of +gpumap block (default) or roundrobin (-rr), as
// the PEs see it, and the +gpushm state it sets up.
//
// Each PE reports its process, its rank in the process, its host, the PCI bus
// id of the device HAPI made current on it (hapiMyDevice) and whether it
// represents that device in its process (hapiIsDeviceRep). PE 0 prints one
// line per PE and checks, with V the devices a process sees, P the processes
// per host and D the devices per process (V / P, at most the PEs per process,
// at least 1):
//
// - each process uses D distinct devices, and with -dpp N, D is N (so a run
//   meant to give each process two devices fails if the launcher showed each
//   process fewer devices);
// - block: each device's PEs are consecutive ranks; roundrobin: ranks r and s
//   share a device exactly when r % D == s % D;
// - each device of a process has exactly one representative, its first PE;
// - with V >= P, the processes of a host use disjoint sets of devices.
//
// So with 2 processes x 4 PEs on a host with 4 devices, block puts ranks 0-1
// of each process on one device and ranks 2-3 on another, four devices in
// all, with representatives at ranks 0 and 2.
//
// Without -shm, each representative then enables peer access from its device
// to each other device of its process that supports it, and expects the
// vendor's "already enabled" error: HAPI enabled them at startup. With -nopeer
// (run with +gpunopeer) it expects every one of those calls to succeed.
//
// -shm (run with +gpushm):
// - each PE checks that the host's segment exists under /dev/shm with the
//   name hapi_mapping.h gives for this job;
// - the PEs of one process on one device, n of them, hold the IPC event
//   slices 0 .. n-1 (hapiIpcEventSlice), the device's pool holds at least n
//   slices, and the device has a communication buffer (hapiLBDeviceMemory
//   reports free bytes in it);
// - when processes 0 and 1 share a host, every PE of each sends one device
//   buffer to every PE of the other, with contents that depend on the sender,
//   the receiver and the position. Each receiver checks them. Each sender
//   checks that the IPC path to the other process is open, and the senders'
//   counts of sends that fell back to RDMA (CkRdmaDeviceTakeCommFallbacks)
//   must sum to 0.

#include "gpumapblock.decl.h"
#include "hapi.h"
#include "hapi_mapping.h"

#include <sys/stat.h>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Probe probeProxy;
/*readonly*/ int roundRobin;
/*readonly*/ int checkShm;
/*readonly*/ int noPeer;

static const int kSendInts = 1 << 16;

static int pattern(int src, int dst, int i) { return src * 1000003 + dst * 7919 + i; }

struct PeInfo {
  int node = -1, rank = -1, host = -1, device = -1, rep = 0, shm = -1;
  int slice = -1, slices = -1, commOk = -1;
  std::string bus;
};

class Main : public CBase_Main {
  std::vector<PeInfo> pes;
  int arrived = 0;
  int visible = 0;
  int dpp = 0;
  int errors = 0;
  int pending = 0;
  int peerPairs = 0;
  int fallbacks = 0;

 public:
  Main(CkArgMsg* m) {
    roundRobin = 0;
    checkShm = 0;
    noPeer = 0;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-rr")) roundRobin = 1;
      else if (!strcmp(m->argv[i], "-shm")) checkShm = 1;
      else if (!strcmp(m->argv[i], "-nopeer")) noPeer = 1;
      else if (!strcmp(m->argv[i], "-dpp") && i + 1 < m->argc) dpp = atoi(m->argv[++i]);
    }
    delete m;
    hapiCheck(hapiGetDeviceCount(&visible));
    pes.resize(CkNumPes());
    mainProxy = thisProxy;
    probeProxy = CProxy_Probe::ckNew();
  }

  void report(int pe, int node, int rank, int host, int device, int rep, int shm, int slice,
              int slices, int commOk, int n, char* bus) {
    PeInfo& p = pes[pe];
    p.node = node;
    p.rank = rank;
    p.host = host;
    p.device = device;
    p.rep = rep;
    p.shm = shm;
    p.slice = slice;
    p.slices = slices;
    p.commOk = commOk;
    p.bus.assign(bus, strnlen(bus, n));
    if (++arrived == CkNumPes()) check();
  }

  // Whether process node is the first process of its host.
  bool firstProcessOfHost(int node) {
    for (int n = 0; n < node; n++)
      if (pes[CkNodeFirst(n)].host == pes[CkNodeFirst(node)].host) return false;
    return true;
  }

  void fail(const char* what) {
    CkPrintf("gpumapblock FAIL: %s\n", what);
    errors++;
  }

  void check() {
    const int procsPerHost = CkNumNodes() / CkNumPhysicalNodes();
    for (int pe = 0; pe < CkNumPes(); pe++) {
      const PeInfo& p = pes[pe];
      char shmInfo[96] = "";
      if (checkShm)
        snprintf(shmInfo, sizeof(shmInfo), " slice %d of %d, %s, segment %s", p.slice, p.slices,
                 p.commOk == 1 ? "comm buffer" : "no comm buffer", p.shm == 1 ? "found" : "missing");
      CkPrintf("gpumapblock: PE %d process %d rank %d host %d device %d (%s)%s%s\n", pe, p.node,
               p.rank, p.host, p.device, p.bus.c_str(), p.rep ? " representative" : "", shmInfo);
    }

    char msg[256];
    // host -> process -> devices
    std::map<int, std::map<int, std::set<std::string>>> hostDevices;
    for (int node = 0; node < CkNumNodes(); node++) {
      const int first = CkNodeFirst(node), size = CkNodeSize(node);
      const int devices = hapi_map::devicesPerProcess(visible, procsPerHost, size);
      // device -> ranks, in rank order
      std::map<std::string, std::vector<int>> ranksOf;
      for (int r = 0; r < size; r++) ranksOf[pes[first + r].bus].push_back(r);
      if ((int)ranksOf.size() != devices) {
        snprintf(msg, sizeof(msg), "process %d uses %d device(s), expected %d", node,
                 (int)ranksOf.size(), devices);
        fail(msg);
      }
      if (dpp > 0 && (int)ranksOf.size() != dpp) {
        snprintf(msg, sizeof(msg), "process %d uses %d device(s), and -dpp asks for %d", node,
                 (int)ranksOf.size(), dpp);
        fail(msg);
      }
      for (const auto& d : ranksOf) {
        const std::vector<int>& ranks = d.second;
        const int n = (int)ranks.size();
        if (!roundRobin && ranks.back() - ranks.front() + 1 != n) {
          snprintf(msg, sizeof(msg), "process %d, device %s: its PEs are not consecutive ranks",
                   node, d.first.c_str());
          fail(msg);
        }
        if (roundRobin)
          for (int r : ranks)
            if (r % devices != ranks.front() % devices) {
              snprintf(msg, sizeof(msg), "process %d, device %s: ranks %d and %d differ modulo %d",
                       node, d.first.c_str(), ranks.front(), r, devices);
              fail(msg);
            }
        int reps = 0;
        for (int r : ranks) reps += pes[first + r].rep;
        if (reps != 1 || !pes[first + ranks.front()].rep) {
          snprintf(msg, sizeof(msg), "process %d, device %s: %d representative(s), expected one, "
                   "rank %d", node, d.first.c_str(), reps, ranks.front());
          fail(msg);
        }
        if (checkShm) {
          std::set<int> slices;
          for (int r : ranks) {
            const PeInfo& p = pes[first + r];
            slices.insert(p.slice);
            if (p.slices < n) {
              snprintf(msg, sizeof(msg), "PE %d: its device's IPC event pool holds %d slice(s) "
                       "for the %d PEs of process %d on it", first + r, p.slices, n, node);
              fail(msg);
            }
            if (p.commOk != 1) {
              snprintf(msg, sizeof(msg), "PE %d: its device has no communication buffer", first + r);
              fail(msg);
            }
          }
          if ((int)slices.size() != n || *slices.begin() != 0 || *slices.rbegin() != n - 1) {
            snprintf(msg, sizeof(msg), "process %d, device %s: the slices of its %d PEs are not "
                     "0 .. %d", node, d.first.c_str(), n, n - 1);
            fail(msg);
          }
        }
        hostDevices[pes[first].host][node].insert(d.first);
      }
      if (checkShm && firstProcessOfHost(node))
        CkPrintf("gpumapblock: host %d segment /dev/shm/%s\n", pes[first].host,
                 hapi_map::shmSegmentName(pes[first].host, getenv("SLURM_JOB_ID"),
                     getenv("SLURM_STEP_ID"), getenv("PMIX_NAMESPACE"),
                     getenv("LCT_PMI_FILE_DIR")).c_str());
      if (checkShm)
        for (int r = 0; r < size; r++)
          if (pes[first + r].shm != 1) {
            snprintf(msg, sizeof(msg), "PE %d did not find its host's +gpushm segment", first + r);
            fail(msg);
          }
    }
    if (visible >= procsPerHost)
      for (const auto& h : hostDevices) {
        std::map<std::string, int> owner;
        for (const auto& proc : h.second)
          for (const std::string& bus : proc.second) {
            auto it = owner.find(bus);
            if (it != owner.end()) {
              snprintf(msg, sizeof(msg), "host %d: processes %d and %d both use device %s",
                       h.first, it->second, proc.first, bus.c_str());
              fail(msg);
            } else {
              owner[bus] = proc.first;
            }
          }
      }

    if (!checkShm) {
      // Each representative gets its process's devices.
      for (int node = 0; node < CkNumNodes(); node++) {
        const int first = CkNodeFirst(node), size = CkNodeSize(node);
        std::set<int> devs;
        for (int r = 0; r < size; r++) devs.insert(pes[first + r].device);
        std::vector<int> list(devs.begin(), devs.end());
        for (int r = 0; r < size; r++)
          if (pes[first + r].rep) {
            pending++;
            probeProxy[first + r].checkPeers((int)list.size(), list.data());
          }
      }
      return;
    }
    if (CkNumNodes() >= 2 && pes[CkNodeFirst(1)].host == pes[0].host) {
      const int f0 = CkNodeFirst(0), n0 = CkNodeSize(0), f1 = CkNodeFirst(1), n1 = CkNodeSize(1);
      CkPrintf("gpumapblock: IPC sends between every PE of process 0 and every PE of process 1\n");
      pending = n0 + n1 + 2 * n0 * n1;
      for (int r = 0; r < n0; r++) probeProxy[f0 + r].sendAll(f1, n1);
      for (int r = 0; r < n1; r++) probeProxy[f1 + r].sendAll(f0, n0);
      return;
    }
    finish();
  }

  void peersChecked(int pe, int checked, int notEnabled) {
    char msg[192];
    peerPairs += checked;
    const int expect = noPeer ? checked : 0;
    if (notEnabled != expect) {
      snprintf(msg, sizeof(msg), "PE %d: %d of %d peer devices %s", pe, notEnabled, checked,
               noPeer ? "were already enabled (+gpunopeer)" : "were not enabled at startup");
      fail(msg);
    }
    if (--pending == 0) {
      CkPrintf("gpumapblock: peer access checked for %d device pair(s)%s\n", peerPairs,
               peerPairs == 0 ? " (no pair of a process's devices supports peer access)" : "");
      finish();
    }
  }

  void sent(int pe, int ipc, int takes) {
    char msg[128];
    if (!ipc) {
      snprintf(msg, sizeof(msg), "PE %d: the IPC path to the other process is not open", pe);
      fail(msg);
    }
    fallbacks += takes;
    done();
  }

  void received(int pe, int srcPe, int bad) {
    char msg[128];
    if (bad) {
      snprintf(msg, sizeof(msg), "PE %d received %d wrong value(s) from PE %d", pe, bad, srcPe);
      fail(msg);
    }
    done();
  }

  void done() {
    if (--pending > 0) return;
    if (fallbacks != 0) {
      char msg[96];
      snprintf(msg, sizeof(msg), "%d send(s) fell back to RDMA", fallbacks);
      fail(msg);
    } else {
      CkPrintf("gpumapblock: every IPC send arrived intact, none fell back to RDMA\n");
    }
    finish();
  }

  void finish() {
    if (errors) {
      CkPrintf("gpumapblock FAIL: %d error(s)\n", errors);
      CkExit(1);
    }
    CkPrintf("gpumapblock PASS (%s%s%s): %d process(es) of %d PEs, %d per host, %d device(s) "
             "visible\n", roundRobin ? "roundrobin" : "block", checkShm ? ", +gpushm" : "",
             noPeer ? ", +gpunopeer" : "", CkNumNodes(), CkNodeSize(0),
             CkNumNodes() / CkNumPhysicalNodes(), visible);
    CkExit();
  }
};

class Probe : public CBase_Probe {
  hapiStream_t stream = 0;
  std::vector<int*> sendBuffers;

  void openStream() {
    if (!stream) hapiCheck(hapiStreamCreate(&stream));
  }

 public:
  Probe() {
    const int device = (int)(hapiMyDevice() & 0xffffffffu);
    char bus[64];
    memset(bus, 0, sizeof(bus));
    hapiCheck(hapiDeviceGetPCIBusId(bus, sizeof(bus) - 1, device));
    const int host = CmiPhysicalNodeID(CkMyPe());
    int shm = -1, slice = -1, slices = -1, commOk = -1;
    if (checkShm) {
      const std::string name = hapi_map::shmSegmentName(host, getenv("SLURM_JOB_ID"),
          getenv("SLURM_STEP_ID"), getenv("PMIX_NAMESPACE"), getenv("LCT_PMI_FILE_DIR"));
      struct stat st;
      shm = stat(("/dev/shm/" + name).c_str(), &st) == 0;
      hapiIpcEventSlice(&slice, &slices);
      size_t devFree = 0, commFree = 0;
      int ipcSlots = 0;
      std::vector<int> ipcDests;
      hapiLBDeviceMemory(&devFree, &commFree, &ipcSlots, &ipcDests);
      commOk = commFree > 0;
    }
    mainProxy.report(CkMyPe(), CkMyNode(), CkMyRank(), host, device, hapiIsDeviceRep() ? 1 : 0,
                     shm, slice, slices, commOk, (int)strlen(bus) + 1, bus);
  }

  void checkPeers(int n, int* devs) {
    const int mine = (int)(hapiMyDevice() & 0xffffffffu);
    int checked = 0, notEnabled = 0;
    for (int k = 0; k < n; k++) {
      if (devs[k] == mine) continue;
      int can = 0;
      hapiCheck(hapiDeviceCanAccessPeer(&can, mine, devs[k]));
      if (!can) continue;
      checked++;
      const hapiError_t e = hapiDeviceEnablePeerAccess(devs[k], 0);
      (void)hapiGetLastError();
#if CMK_HIP
      if (e != hipErrorPeerAccessAlreadyEnabled) notEnabled++;
#else
      if (e != cudaErrorPeerAccessAlreadyEnabled) notEnabled++;
#endif
    }
    mainProxy.peersChecked(CkMyPe(), checked, notEnabled);
  }

  void sendAll(int firstDst, int nDst) {
    openStream();
    size_t devFree = 0, commFree = 0;
    int ipcSlots = 0;
    std::vector<int> ipcDests;
    hapiLBDeviceMemory(&devFree, &commFree, &ipcSlots, &ipcDests);
    int ipc = 0;
    for (int node : ipcDests) ipc |= (node == CkNodeOf(firstDst));
    std::vector<int> h(kSendInts);
    for (int k = 0; k < nDst; k++) {
      const int dst = firstDst + k;
      int* d = nullptr;
      hapiCheck(hapiMalloc((void**)&d, sizeof(int) * kSendInts));
      for (int i = 0; i < kSendInts; i++) h[i] = pattern(CkMyPe(), dst, i);
      hapiCheck(hapiMemcpyAsync(d, h.data(), sizeof(int) * kSendInts, hapiMemcpyHostToDevice, stream));
      hapiCheck(hapiStreamSynchronize(stream));
      sendBuffers.push_back(d);
      probeProxy[dst].recv(CkMyPe(), kSendInts, CkDeviceBuffer(d, stream));
    }
    mainProxy.sent(CkMyPe(), ipc, CkRdmaDeviceTakeCommFallbacks());
  }

  // Post entry method: the buffer the data lands in, on this PE's device.
  void recv(int& srcPe, int& n, int*& data, CkDeviceBufferPost* post) {
    openStream();
    hapiCheck(hapiMalloc((void**)&data, sizeof(int) * n));
    post[0].hapi_stream = stream;
  }

  void recv(int srcPe, int n, int* data) {
    std::vector<int> h(n);
    hapiCheck(hapiMemcpyAsync(h.data(), data, sizeof(int) * n, hapiMemcpyDeviceToHost, stream));
    hapiCheck(hapiStreamSynchronize(stream));
    hapiCheck(hapiFree(data));
    int bad = 0;
    for (int i = 0; i < n; i++) bad += (h[i] != pattern(srcPe, CkMyPe(), i));
    mainProxy.received(CkMyPe(), srcPe, bad);
  }
};

#include "gpumapblock.def.h"
