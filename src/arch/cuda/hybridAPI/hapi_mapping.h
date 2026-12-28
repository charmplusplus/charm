#ifndef HAPI_MAPPING_H
#define HAPI_MAPPING_H

// The PE-to-device rules of +gpumap block and +gpumap roundrobin, the PEs'
// slices of a device's +gpushm IPC event pool, and the names of a host's
// shared-memory segments (+gpushm, CkChannel), as pure functions with no CUDA
// or Charm++ dependence. hapi_impl.cpp and ckdevicechannel.C use them;
// tests/util/gpumap checks them on any host.
//
// Terms: `visible` is the number of devices a process sees on its host,
// `procsPerHost` the number of processes on a host, `localRank` a process's
// rank among them, `pesPerProc` the PEs of a process, `rank` a PE's rank in
// its process, and `devices` the devices a process drives (devicesPerProcess).

#include <string>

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
// devices than processes, consecutive processes share one device. The index
// is below `visible` when localRank < procsPerHost, that is, when every host
// runs the same number of processes (outsideProcsPerHost).
inline int blockDevice(int localRank, int i, int visible, int procsPerHost) {
  return (int)((long long)localRank * visible / procsPerHost) + i;
}

// Whether the process of local rank localRank lies outside the job's
// processes per host, numProcesses / numHosts: true exactly when the hosts run
// different numbers of processes. Its block devices (blockDevice) and its
// +gpushm slots would then lie past the host's devices and segment, so
// +gpumap block and +gpushm refuse it [combo M125].
inline bool outsideProcsPerHost(int localRank, int numProcesses, int numHosts) {
  return localRank >= numProcesses / numHosts;
}

// Whether +gpushm is refused [combo M130]: a process drives two or more
// devices (devicesPerProcess) and its host runs two or more processes. One
// process per host, or one device per process, is accepted.
inline bool gpushmMultiDevice(int devices, int procsPerHost) {
  return devices >= 2 && procsPerHost >= 2;
}

// +gpumap block: the device (0 .. devices-1, among the process's devices) of
// the PE of rank `rank`. Each device gets a run of consecutive ranks; the runs
// differ in length by at most one.
inline int blockDeviceId(int rank, int devices, int pesPerProc) {
  return (int)((long long)rank * devices / pesPerProc);
}

// +gpumap roundrobin: the host index of device i of the process of local rank
// localRank, and the device of the PE of rank `rank` (PE r on device
// r % devices).
inline int roundRobinDevice(int localRank, int i, int devices, int visible) {
  return (devices * localRank + i) % visible;
}
inline int roundRobinDeviceId(int rank, int devices) { return rank % devices; }

// The index of the PE of rank `rank` among its process's PEs on its device,
// deviceOf(r) giving the device of rank r (blockDeviceId or
// roundRobinDeviceId). It selects the PE's slice of the device's IPC event
// pool, and the PE of index 0 represents the device in its process.
template <class DeviceOf>
inline int indexOnDevice(int rank, DeviceOf deviceOf) {
  const int mine = deviceOf(rank);
  int index = 0;
  for (int r = 0; r < rank; r++) index += (deviceOf(r) == mine);
  return index;
}

// The most PEs of one process on one device, in both mappings: the runs of
// PEs per device differ in length by at most one. A device's IPC event pool
// holds this many slices.
inline int maxPesPerDevice(int pesPerProc, int devices) {
  return (pesPerProc + devices - 1) / devices;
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

// The part of a host segment's name that tells one launch from another. The
// arguments are the values of the environment variables SLURM_JOB_ID,
// SLURM_STEP_ID, PMIX_NAMESPACE and LCT_PMI_FILE_DIR (lcrun's rendezvous
// directory), null or empty when unset: "-<id>" for each that is set, in that
// order, the lcrun directory by its last component. Every process of one
// launch on a host reads the same values, from the launcher or a common
// parent.
inline std::string shmLaunchSuffix(const char* slurmJobId, const char* slurmStepId,
                                   const char* pmixNamespace, const char* lctPmiFileDir) {
  auto set = [](const char* s) { return s != nullptr && s[0] != '\0'; };
  std::string suffix;
  if (set(slurmJobId)) suffix += "-" + shmNamePart(slurmJobId);
  if (set(slurmStepId)) suffix += "-" + shmNamePart(slurmStepId);
  if (set(pmixNamespace)) suffix += "-" + shmNamePart(pmixNamespace);
  if (set(lctPmiFileDir)) {
    std::string dir(lctPmiFileDir);
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    const size_t slash = dir.find_last_of('/');
    suffix += "-" + shmNamePart(slash == std::string::npos ? dir : dir.substr(slash + 1));
  }
  return suffix;
}

// The name of the +gpushm segment of host hostId (a file under /dev/shm):
// "charm-hapi-host<hostId>" and the launch suffix.
inline std::string shmSegmentName(int hostId, const char* slurmJobId, const char* slurmStepId,
                                  const char* pmixNamespace, const char* lctPmiFileDir) {
  return "charm-hapi-host" + std::to_string(hostId) +
         shmLaunchSuffix(slurmJobId, slurmStepId, pmixNamespace, lctPmiFileDir);
}

}  // namespace hapi_map

#endif
