// The PE-to-device mapping of +gpumap block (default) or roundrobin (-rr), as
// the PEs see it.
//
// Each PE reports its process, its rank in the process, its host, the PCI bus
// id of the device HAPI made current on it (hapiMyDevice) and whether it
// represents that device in its process (hapiIsDeviceRep). PE 0 prints one
// line per PE and checks, with V the devices a process sees, P the processes
// per host and D the devices per process (V / P, at most the PEs per process,
// at least 1):
//
// - each process uses D distinct devices;
// - block: each device's PEs are consecutive ranks; roundrobin: ranks r and s
//   share a device exactly when r % D == s % D;
// - each device of a process has exactly one representative, its first PE;
// - with V >= P, the processes of a host use disjoint sets of devices.
//
// So with 2 processes x 4 PEs on a host with 4 devices, block puts ranks 0-1
// of each process on one device and ranks 2-3 on another, four devices in
// all, with representatives at ranks 0 and 2.
//
// -shm (run with +gpushm): each PE also checks that the host's segment exists
// under /dev/shm with the name hapi_mapping.h gives for this job. Then, when
// processes 0 and 1 share a host, the last PE of process 0 sends one device
// buffer to the last PE of process 1, which checks its contents. With 4 PEs
// per process on 2 devices that sender is rank 3, on the process's second
// device, whose slice of the device's IPC event pool is its index among that
// device's PEs (1), not its rank. The sender checks that the IPC path to the
// receiver's process is open and that the send did not fall back to RDMA.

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

struct PeInfo {
  int node = -1, rank = -1, host = -1, rep = 0, shm = -1;
  std::string bus;
};

static int pattern(int src, int i) { return src * 1000003 + i; }

class Main : public CBase_Main {
  std::vector<PeInfo> pes;
  int arrived = 0;
  int visible = 0;
  int errors = 0;
  int pending = 0;

 public:
  Main(CkArgMsg* m) {
    roundRobin = 0;
    checkShm = 0;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-rr")) roundRobin = 1;
      else if (!strcmp(m->argv[i], "-shm")) checkShm = 1;
    }
    delete m;
    hapiCheck(hapiGetDeviceCount(&visible));
    pes.resize(CkNumPes());
    mainProxy = thisProxy;
    probeProxy = CProxy_Probe::ckNew();
  }

  void report(int pe, int node, int rank, int host, int rep, int shm, int n, char* bus) {
    PeInfo& p = pes[pe];
    p.node = node;
    p.rank = rank;
    p.host = host;
    p.rep = rep;
    p.shm = shm;
    p.bus.assign(bus, strnlen(bus, n));
    if (++arrived == CkNumPes()) check();
  }

  // Whether process node is the first process of its host.
  bool firstProcessOfHost(int node) {
    for (int n = 0; n < node; n++)
      if (pes[CkNodeFirst(n)].host == pes[CkNodeFirst(node)].host) return false;
    return true;
  }

  void check() {
    const int procsPerHost = CkNumNodes() / CkNumPhysicalNodes();
    for (int pe = 0; pe < CkNumPes(); pe++) {
      const PeInfo& p = pes[pe];
      CkPrintf("gpumapblock: PE %d process %d rank %d host %d device %s%s%s\n", pe, p.node, p.rank,
               p.host, p.bus.c_str(), p.rep ? " representative" : "",
               p.shm == 1 ? " segment found" : p.shm == 0 ? " segment missing" : "");
    }

    // host -> process -> devices
    std::map<int, std::map<int, std::set<std::string>>> hostDevices;
    for (int node = 0; node < CkNumNodes(); node++) {
      const int first = CkNodeFirst(node), size = CkNodeSize(node);
      const int devices = hapi_map::devicesPerProcess(visible, procsPerHost, size);
      // device -> ranks, in rank order
      std::map<std::string, std::vector<int>> ranksOf;
      for (int r = 0; r < size; r++) ranksOf[pes[first + r].bus].push_back(r);
      if ((int)ranksOf.size() != devices) {
        CkPrintf("gpumapblock FAIL: process %d uses %d device(s), expected %d\n", node,
                 (int)ranksOf.size(), devices);
        errors++;
      }
      for (const auto& d : ranksOf) {
        const std::vector<int>& ranks = d.second;
        if (!roundRobin && ranks.back() - ranks.front() + 1 != (int)ranks.size()) {
          CkPrintf("gpumapblock FAIL: process %d, device %s: its PEs are not consecutive ranks\n",
                   node, d.first.c_str());
          errors++;
        }
        if (roundRobin)
          for (int r : ranks)
            if (r % devices != ranks.front() % devices) {
              CkPrintf("gpumapblock FAIL: process %d, device %s: ranks %d and %d differ modulo %d\n",
                       node, d.first.c_str(), ranks.front(), r, devices);
              errors++;
            }
        int reps = 0;
        for (int r : ranks) reps += pes[first + r].rep;
        if (reps != 1 || !pes[first + ranks.front()].rep) {
          CkPrintf("gpumapblock FAIL: process %d, device %s: %d representative(s), expected one, "
                   "rank %d\n", node, d.first.c_str(), reps, ranks.front());
          errors++;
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
            CkPrintf("gpumapblock FAIL: PE %d did not find its host's +gpushm segment\n", first + r);
            errors++;
          }
    }
    if (visible >= procsPerHost)
      for (const auto& h : hostDevices) {
        std::map<std::string, int> owner;
        for (const auto& proc : h.second)
          for (const std::string& bus : proc.second) {
            auto it = owner.find(bus);
            if (it != owner.end()) {
              CkPrintf("gpumapblock FAIL: host %d: processes %d and %d both use device %s\n",
                       h.first, it->second, proc.first, bus.c_str());
              errors++;
            } else {
              owner[bus] = proc.first;
            }
          }
      }

    if (checkShm && CkNumNodes() >= 2 && pes[CkNodeFirst(1)].host == pes[0].host) {
      const int src = CkNodeFirst(0) + CkNodeSize(0) - 1;
      const int dst = CkNodeFirst(1) + CkNodeSize(1) - 1;
      const int devices = hapi_map::devicesPerProcess(visible, procsPerHost, CkNodeSize(0));
      CkPrintf("gpumapblock: IPC send from PE %d (process 0, rank %d, %d device(s) per "
               "process) to PE %d (process 1)\n", src, CkNodeSize(0) - 1, devices, dst);
      pending = 2;
      probeProxy[src].send(dst);
      return;
    }
    finish();
  }

  void sent(int ipc, int fallbacks) {
    if (!ipc) {
      CkPrintf("gpumapblock FAIL: the IPC path to process 1 is not open\n");
      errors++;
    }
    if (fallbacks != 0) {
      CkPrintf("gpumapblock FAIL: the send fell back to RDMA (%d)\n", fallbacks);
      errors++;
    }
    if (--pending == 0) finish();
  }

  void received(int pe, int bad) {
    if (bad) {
      CkPrintf("gpumapblock FAIL: PE %d received %d wrong value(s)\n", pe, bad);
      errors++;
    } else {
      CkPrintf("gpumapblock: PE %d received the device buffer intact\n", pe);
    }
    if (--pending == 0) finish();
  }

  void finish() {
    if (errors) {
      CkPrintf("gpumapblock FAIL: %d error(s)\n", errors);
      CkExit(1);
    }
    CkPrintf("gpumapblock PASS (%s%s): %d process(es) of %d PEs, %d per host, %d device(s) "
             "visible\n", roundRobin ? "roundrobin" : "block", checkShm ? ", +gpushm" : "",
             CkNumNodes(), CkNodeSize(0), CkNumNodes() / CkNumPhysicalNodes(), visible);
    CkExit();
  }
};

class Probe : public CBase_Probe {
  hapiStream_t stream = 0;
  int* d_send = nullptr;
  int* d_recv = nullptr;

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
    int shm = -1;
    if (checkShm) {
      const std::string name = hapi_map::shmSegmentName(host, getenv("SLURM_JOB_ID"),
          getenv("SLURM_STEP_ID"), getenv("PMIX_NAMESPACE"), getenv("LCT_PMI_FILE_DIR"));
      struct stat st;
      shm = stat(("/dev/shm/" + name).c_str(), &st) == 0;
    }
    mainProxy.report(CkMyPe(), CkMyNode(), CkMyRank(), host, hapiIsDeviceRep() ? 1 : 0, shm,
                     (int)strlen(bus) + 1, bus);
  }

  void send(int dst) {
    const int n = 1 << 18;
    std::vector<int> h(n);
    for (int i = 0; i < n; i++) h[i] = pattern(CkMyPe(), i);
    openStream();
    hapiCheck(hapiMalloc((void**)&d_send, sizeof(int) * n));
    hapiCheck(hapiMemcpyAsync(d_send, h.data(), sizeof(int) * n, hapiMemcpyHostToDevice, stream));
    hapiCheck(hapiStreamSynchronize(stream));
    size_t devFree = 0, commFree = 0;
    int slots = 0;
    std::vector<int> ipcDests;
    hapiLBDeviceMemory(&devFree, &commFree, &slots, &ipcDests);
    int ipc = 0;
    for (int node : ipcDests) ipc |= (node == CkNodeOf(dst));
    CkRdmaDeviceTakeCommFallbacks();
    probeProxy[dst].recv(CkMyPe(), n, CkDeviceBuffer(d_send, stream));
    mainProxy.sent(ipc, CkRdmaDeviceTakeCommFallbacks());
  }

  // Post entry method: the buffer the data lands in, on this PE's device.
  void recv(int& srcPe, int& n, int*& data, CkDeviceBufferPost* post) {
    openStream();
    hapiCheck(hapiMalloc((void**)&d_recv, sizeof(int) * n));
    data = d_recv;
    post[0].hapi_stream = stream;
  }

  void recv(int srcPe, int n, int* data) {
    std::vector<int> h(n);
    hapiCheck(hapiMemcpyAsync(h.data(), data, sizeof(int) * n, hapiMemcpyDeviceToHost, stream));
    hapiCheck(hapiStreamSynchronize(stream));
    int bad = 0;
    for (int i = 0; i < n; i++) bad += (h[i] != pattern(srcPe, i));
    mainProxy.received(CkMyPe(), bad);
  }
};

#include "gpumapblock.def.h"
