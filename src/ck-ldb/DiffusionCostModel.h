#ifndef _DIFFUSION_COST_MODEL_H
#define _DIFFUSION_COST_MODEL_H

// The transfer-cost table MetisLB prices its cut and its migrations with, and
// DiffusionLB its moves between processes (+LBCostConfig), and the tiers a
// transfer between two PEs resolves to.
//
// Migration is paid once and a cut edge every interval until the next
// balance, so per interval a mapping is charged its communication plus its
// migrations divided by the intervals the placement is expected to last.

#include "lbdb.h"

// Transport tiers a transfer can resolve to.
enum DiffusionTier
{
  DIFF_TIER_INTRA_PROCESS = 0,  // same process, same device: device-to-device memcpy
  DIFF_TIER_INTRA_PROCESS_PEER, // same process, different devices: a peer copy over PCIe/NVLink
  DIFF_TIER_IPC_SAME_GPU,       // separate processes sharing one device
  DIFF_TIER_IPC_CROSS_GPU,      // separate processes, different devices, one host
  DIFF_TIER_INTER_NODE,         // separate hosts: network RDMA
  DIFF_TIER_COUNT
};

// Per-tier linear transfer cost: alpha seconds per message, beta seconds per
// byte.
struct DiffusionTierCost
{
  double alpha = 0.0;
  double beta = 0.0;
};

// Loaded once from the file named by +LBCostConfig: `key = value` lines, a
// <tier>_alpha and <tier>_beta for every tier (tierName), migrate_alpha,
// migrate_beta_host, migrate_beta_device and optionally
// placement_lifetime_intervals.
class DiffusionCostConfig
{
public:
  // True once a table has been read successfully. Without one nothing is
  // priced: the cut is weighed in bytes.
  bool calibrated = false;

  DiffusionTierCost tier[DIFF_TIER_COUNT];
  // Seconds per byte of device state a migration must pack, ship and unpack.
  double migrateBetaDevice = 0.0;
  // Same, for the host-side pupped bytes.
  double migrateBetaHost = 0.0;
  // Fixed per-migration overhead: the location update, the barrier the move
  // participates in, and the pack/unpack call itself.
  double migrateAlpha = 0.0;

  // How many balancer intervals a placement is assumed to survive, used to
  // amortise the one-off migration cost.
  double placementLifetimeIntervals = 4.0;

  // Reads the table from path. Returns
  // false (leaving calibrated == false) if the file cannot be read or omits a
  // required key; the reason is printed once on PE 0.
  bool load(const char* path);
  // The table named by +LBCostConfig, when one is named.
  void loadDefault(const char* path);

  // Which tier a transfer between two PEs uses, given the devices they drive
  // (ProcStats::gpu_device_id): one process is a copy, one host splits on
  // whether the two processes drive the same device, otherwise the network.
  static DiffusionTier tierBetween(int pe1, int pe2, uint64_t dev1, uint64_t dev2);
  // The same without the devices: one process is a copy on one device, two
  // processes on one host are taken to drive different devices.
  static DiffusionTier tierBetween(int pe1, int pe2);

  static const char* tierName(DiffusionTier t);
};

// Prices one object's migration, and the change in communication a move
// from a group that communicates over localTier leaves behind.
class DiffusionCostModel
{
public:
  explicit DiffusionCostModel(const DiffusionCostConfig& cfg,
                              DiffusionTier localTier = DIFF_TIER_INTRA_PROCESS)
      : cfg_(cfg), localTier_(localTier)
  {
  }

  // One-off cost of moving the object, in seconds. Sizes the application
  // never declared are zero (LBObj), so such an object is priced at the
  // per-migration constant alone.
  double migrateCost(const LDObjData& o) const
  {
    const double hostBytes = (double)pup_decodeSize(o.pupSize);
    double devBytes = 0.0;
#if CMK_GPU
    devBytes = (double)o.gpuPupSize;
#endif
    return cfg_.migrateAlpha + cfg_.migrateBetaHost * hostBytes +
           cfg_.migrateBetaDevice * devBytes;
  }

  // Change in per-interval communication time when an object moves to a
  // group reached over destTier: its traffic with objects that stay
  // (internal) becomes cut, its traffic with the destination's objects
  // (external) becomes local. Both are incident figures, both directions of
  // each edge. Positive: the move makes communication slower.
  double commDelta(double internalBytes, double internalMsgs, double externalBytes,
                   double externalMsgs, DiffusionTier destTier) const
  {
    const double dAlpha = cfg_.tier[destTier].alpha - cfg_.tier[localTier_].alpha;
    const double dBeta = cfg_.tier[destTier].beta - cfg_.tier[localTier_].beta;
    return dBeta * (internalBytes - externalBytes) + dAlpha * (internalMsgs - externalMsgs);
  }

  // What shedding an object of load objLoad is worth to a group that still has
  // loadStillToShed to give: load past that buys nothing.
  static double loadBenefit(double objLoad, double loadStillToShed)
  {
    return (objLoad < loadStillToShed) ? objLoad : loadStillToShed;
  }

private:
  const DiffusionCostConfig& cfg_;
  DiffusionTier localTier_;
};

#endif
