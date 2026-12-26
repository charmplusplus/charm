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
// under /dev/shm with the name hapi_mapping.h gives for this job.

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
/*readonly*/ int roundRobin;
/*readonly*/ int checkShm;

struct PeInfo {
  int node = -1, rank = -1, host = -1, rep = 0, shm = -1;
  std::string bus;
};

class Main : public CBase_Main {
  std::vector<PeInfo> pes;
  int arrived = 0;
  int visible = 0;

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
    CProxy_Probe::ckNew();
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

  void check() {
    const int procsPerHost = CkNumNodes() / CkNumPhysicalNodes();
    for (int pe = 0; pe < CkNumPes(); pe++) {
      const PeInfo& p = pes[pe];
      CkPrintf("gpumapblock: PE %d process %d rank %d host %d device %s%s%s\n", pe, p.node, p.rank,
               p.host, p.bus.c_str(), p.rep ? " representative" : "",
               p.shm == 1 ? " segment found" : p.shm == 0 ? " segment missing" : "");
    }

    int errors = 0;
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

    if (errors) {
      CkPrintf("gpumapblock FAIL: %d error(s)\n", errors);
      CkExit(1);
    }
    CkPrintf("gpumapblock PASS (%s%s): %d process(es) of %d PEs, %d per host, %d device(s) "
             "visible\n", roundRobin ? "roundrobin" : "block", checkShm ? ", +gpushm" : "",
             CkNumNodes(), CkNodeSize(0), procsPerHost, visible);
    CkExit();
  }
};

class Probe : public CBase_Probe {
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
};

#include "gpumapblock.def.h"
