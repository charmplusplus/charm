#ifndef HAPI_MAPPING_H
#define HAPI_MAPPING_H

// The PE-to-device rules of +gpumap block and +gpumap roundrobin, the PEs'
// slices of a device's +gpushm IPC event pool, and the name of a host's
// +gpushm shared-memory segment, as pure functions with no CUDA or Charm++
// dependence. hapi_impl.cpp uses them; tests/util/gpumap
// checks them on any host.
//
// Terms: `visible` is the number of devices a process sees on its host,
// `procsPerHost` the number of processes on a host, `localRank` a process's
// rank among them, `pesPerProc` the PEs of a process, `rank` a PE's rank in
// its process, and `devices` the devices a process drives (devicesPerProcess).

#include <string>
#include <vector>

namespace hapi_map {

// Devices each process drives: the host's visible devices divided among its
// processes, at most one per PE, and at least one. With fewer devices than
// processes, processes share devices.
inline int devicesPerProcess(int visible, int procsPerHost, int pesPerProc) {
  int devices = visible / procsPerHost;
  if (devices > pesPerProc) devices = pesPerProc;
  if (devices < 1) devices = 1;
  return devices;
}

// +gpumap block: the host index of device i (0 <= i < devices) of the process
// of local rank localRank. The visible devices are cut into procsPerHost equal
// shares in process order, and a process drives the first `devices` devices of
// its share, which starts at localRank * visible / procsPerHost. With fewer
// devices than processes, consecutive processes share one device.
inline int blockDevice(int localRank, int i, int visible, int procsPerHost) {
  return (int)((long long)localRank * visible / procsPerHost) + i;
}

// +gpumap block: the device (0 .. devices-1, among the process's devices) of
// the PE of rank `rank`. Each device gets a run of consecutive ranks; the runs
// differ in length by at most one.
inline int blockDeviceId(int rank, int devices, int pesPerProc) {
  return (int)((long long)rank * devices / pesPerProc);
}

// +gpumap block: the first rank of device id's run.
inline int blockFirstRank(int id, int devices, int pesPerProc) {
  return (int)(((long long)id * pesPerProc + devices - 1) / devices);
}

// +gpumap block: whether the PE of rank `rank` represents its device in its
// process, as the first PE of the device's run.
inline bool blockIsRep(int rank, int devices, int pesPerProc) {
  return rank == 0 ||
         blockDeviceId(rank - 1, devices, pesPerProc) != blockDeviceId(rank, devices, pesPerProc);
}

// +gpumap block: the index of the PE of rank `rank` among its process's PEs
// on its device, which selects its slice of the device's IPC event pool.
inline int blockSlot(int rank, int devices, int pesPerProc) {
  return rank - blockFirstRank(blockDeviceId(rank, devices, pesPerProc), devices, pesPerProc);
}

// +gpumap roundrobin: the host index of device i of the process of local rank
// localRank; the device of the PE of rank `rank` (PE r on device r % devices);
// and whether that PE represents its device (ranks 0 .. devices-1 do).
inline int roundRobinDevice(int localRank, int i, int devices, int visible) {
  return (devices * localRank + i) % visible;
}
inline int roundRobinDeviceId(int rank, int devices) { return rank % devices; }
inline bool roundRobinIsRep(int rank, int devices) { return rank < devices; }
// +gpumap roundrobin: the index of the PE of rank `rank` among its process's
// PEs on its device (its IPC event slice).
inline int roundRobinSlot(int rank, int devices) { return rank / devices; }

// The most PEs of one process on one device, in both mappings: the runs of
// PEs per device differ in length by at most one. A device's IPC event pool
// holds this many slices.
inline int maxPesPerDevice(int pesPerProc, int devices) {
  return (pesPerProc + devices - 1) / devices;
}

// The devices (host indices) a device representative enables peer access to:
// the other devices its process drives (processDevices, host indices).
inline std::vector<int> peerDevices(const std::vector<int>& processDevices, int myDevice) {
  std::vector<int> peers;
  for (int d : processDevices)
    if (d != myDevice) peers.push_back(d);
  return peers;
}

// An id for use in a segment name: characters other than letters, digits,
// '.', '_' and '-' become '_'.
inline std::string shmNamePart(const std::string& id) {
  std::string out(id);
  for (char& c : out) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                    c == '.' || c == '_' || c == '-';
    if (!ok) c = '_';
  }
  return out;
}

// The name of the +gpushm segment of host hostId (a file under /dev/shm). The
// arguments are the values of the environment variables SLURM_JOB_ID,
// SLURM_STEP_ID, PMIX_NAMESPACE and LCT_PMI_FILE_DIR (lcrun's rendezvous
// directory), null or empty when unset. The name is "charm-hapi-host<hostId>",
// then "-<Slurm job id>" when set, then "-<launch id>" for the first of these
// that is set: the Slurm step id, the PMIx namespace, the last component of the
// lcrun directory. With none set it is the host part alone.
inline std::string shmSegmentName(int hostId, const char* slurmJobId, const char* slurmStepId,
                                  const char* pmixNamespace, const char* lctPmiFileDir) {
  auto set = [](const char* s) { return s != nullptr && s[0] != '\0'; };
  std::string name = "charm-hapi-host" + std::to_string(hostId);
  if (set(slurmJobId)) name += "-" + shmNamePart(slurmJobId);
  if (set(slurmStepId)) {
    name += "-" + shmNamePart(slurmStepId);
  } else if (set(pmixNamespace)) {
    name += "-" + shmNamePart(pmixNamespace);
  } else if (set(lctPmiFileDir)) {
    std::string dir(lctPmiFileDir);
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    const size_t slash = dir.find_last_of('/');
    name += "-" + shmNamePart(slash == std::string::npos ? dir : dir.substr(slash + 1));
  }
  return name;
}

}  // namespace hapi_map

#endif
