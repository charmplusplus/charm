// The transfer-cost table's loader and tier resolution. Compiled into libck:
// MetisLB and DiffusionLB, separate modules, price transfers from it.

#include "DiffusionCostModel.h"
#include <string>
#include "charm++.h"

const char* DiffusionCostConfig::tierName(DiffusionTier t)
{
  switch (t)
  {
    case DIFF_TIER_INTRA_PROCESS: return "intra_process";
    case DIFF_TIER_INTRA_PROCESS_PEER: return "intra_process_peer";
    case DIFF_TIER_IPC_SAME_GPU: return "ipc_same_gpu";
    case DIFF_TIER_IPC_CROSS_GPU: return "ipc_cross_gpu";
    case DIFF_TIER_INTER_NODE: return "inter_node";
    default: return "unknown";
  }
}

// The tier between two PEs, from their device identities
// (ProcStats::gpu_device_id). A PE beyond this run's (+LBSimProcs) has no
// place in the topology here, and is priced at the network.
DiffusionTier DiffusionCostConfig::tierBetween(int pe1, int pe2, uint64_t dev1, uint64_t dev2)
{
  if (pe1 < 0 || pe2 < 0 || pe1 >= CmiNumPes() || pe2 >= CmiNumPes() ||
      !CmiPeOnSamePhysicalNode(pe1, pe2))
    return DIFF_TIER_INTER_NODE;
  if (CmiNodeOf(pe1) == CmiNodeOf(pe2))
    return (dev1 != dev2) ? DIFF_TIER_INTRA_PROCESS_PEER : DIFF_TIER_INTRA_PROCESS;
  return (dev1 == dev2) ? DIFF_TIER_IPC_SAME_GPU : DIFF_TIER_IPC_CROSS_GPU;
}

DiffusionTier DiffusionCostConfig::tierBetween(int pe1, int pe2)
{
  if (pe1 < 0 || pe2 < 0 || pe1 >= CmiNumPes() || pe2 >= CmiNumPes() ||
      !CmiPeOnSamePhysicalNode(pe1, pe2))
    return DIFF_TIER_INTER_NODE;
  if (CmiNodeOf(pe1) == CmiNodeOf(pe2)) return DIFF_TIER_INTRA_PROCESS;
  return DIFF_TIER_IPC_CROSS_GPU;
}

bool DiffusionCostConfig::load(const char* path)
{
  calibrated = false;
  if (path == NULL || path[0] == '\0') return false;

  FILE* f = fopen(path, "r");
  if (f == NULL)
  {
    if (CkMyPe() == 0)
      CkPrintf("CharmLB> transfer-cost model: cannot open '%s'; running "
               "without one.\n",
               path);
    return false;
  }

  // Which of the eight alpha/beta values have been seen. All are required: a
  // partially specified model silently prices one tier at zero, which is the
  // cheapest possible answer and would wave through exactly the moves the model
  // is meant to stop.
  bool seen[DIFF_TIER_COUNT][2] = {};
  bool seenMigHost = false, seenMigDev = false, seenMigAlpha = false;

  char line[512];
  int lineNo = 0;
  while (fgets(line, sizeof(line), f) != NULL)
  {
    lineNo++;
    char* p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '#' || *p == '\n' || *p == '\0') continue;

    char key[128];
    double val;
    if (sscanf(p, "%127[^= \t] = %lf", key, &val) != 2 &&
        sscanf(p, "%127[^= \t]=%lf", key, &val) != 2)
    {
      if (CkMyPe() == 0)
        CkPrintf("CharmLB> transfer-cost model: ignoring unparsable line %d "
                 "of '%s'\n", lineNo, path);
      continue;
    }

    if (strcmp(key, "migrate_alpha") == 0) { migrateAlpha = val; seenMigAlpha = true; continue; }
    if (strcmp(key, "migrate_beta_host") == 0) { migrateBetaHost = val; seenMigHost = true; continue; }
    if (strcmp(key, "migrate_beta_device") == 0) { migrateBetaDevice = val; seenMigDev = true; continue; }
    if (strcmp(key, "placement_lifetime_intervals") == 0) { placementLifetimeIntervals = val; continue; }

    bool matched = false;
    for (int t = 0; t < DIFF_TIER_COUNT && !matched; t++)
    {
      char ka[160], kb[160];
      snprintf(ka, sizeof(ka), "%s_alpha", tierName((DiffusionTier)t));
      snprintf(kb, sizeof(kb), "%s_beta", tierName((DiffusionTier)t));
      if (strcmp(key, ka) == 0) { tier[t].alpha = val; seen[t][0] = matched = true; }
      else if (strcmp(key, kb) == 0) { tier[t].beta = val; seen[t][1] = matched = true; }
    }
    if (!matched && CkMyPe() == 0)
      CkPrintf("CharmLB> transfer-cost model: unknown key '%s' at line %d of "
               "'%s'\n", key, lineNo, path);
  }
  fclose(f);

  // A table that does not name the peer tier: a same-process peer copy crosses the same link as
  // a cross-process cross-GPU transfer, so that tier stands in (the loader still insists on the
  // cross-GPU tier itself below).
  const bool peerGiven = seen[DIFF_TIER_INTRA_PROCESS_PEER][0] && seen[DIFF_TIER_INTRA_PROCESS_PEER][1];
  if (!peerGiven)
  {
    tier[DIFF_TIER_INTRA_PROCESS_PEER] = tier[DIFF_TIER_IPC_CROSS_GPU];
    seen[DIFF_TIER_INTRA_PROCESS_PEER][0] = seen[DIFF_TIER_INTRA_PROCESS_PEER][1] = true;
  }
  for (int t = 0; t < DIFF_TIER_COUNT; t++)
  {
    if (!seen[t][0] || !seen[t][1])
    {
      if (CkMyPe() == 0)
        CkPrintf("CharmLB> transfer-cost model: '%s' does not give both "
                 "%s_alpha and %s_beta; refusing to run a partial model.\n",
                 path, tierName((DiffusionTier)t), tierName((DiffusionTier)t));
      return false;
    }
  }
  if (!seenMigAlpha || !seenMigHost || !seenMigDev)
  {
    if (CkMyPe() == 0)
      CkPrintf("CharmLB> transfer-cost model: '%s' is missing one of "
               "migrate_alpha, migrate_beta_host, migrate_beta_device.\n", path);
    return false;
  }

  calibrated = true;
  if (CkMyPe() == 0)
  {
    CkPrintf("CharmLB> transfer-cost model loaded from '%s'"
             " (placement lifetime %.1f intervals)\n",
             path, placementLifetimeIntervals);
    if (!peerGiven)
      CkPrintf("CharmLB>   intra_process_peer not in the table: priced as ipc_cross_gpu\n");
    for (int t = 0; t < DIFF_TIER_COUNT; t++)
      CkPrintf("CharmLB>   %-14s alpha=%.6es beta=%.6es/byte\n",
               tierName((DiffusionTier)t), tier[t].alpha, tier[t].beta);
  }
  return true;
}

void DiffusionCostConfig::loadDefault(const char* path)
{
  if (path != NULL && path[0] != '\0') load(path);
}
