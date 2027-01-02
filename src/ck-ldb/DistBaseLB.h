/**
 * Author: gplkrsh2@illinois.edu (Harshitha Menon)
 * Base class for distributed load balancer.
*/

#ifndef _DISTBASELB_H
#define _DISTBASELB_H

#include "BaseLB.h"
#include "DistBaseLB.decl.h"


void CreateDistBaseLB();

class DistBaseLB : public CBase_DistBaseLB {
public:
  DistBaseLB(const CkLBOptions &);
  DistBaseLB(CkMigrateMessage *m) : CBase_DistBaseLB(m) {}
  ~DistBaseLB();
  void pup(PUP::er &p);

  void InvokeLB(void);
  void barrierDone(); // Everything is at the PE barrier
  // Second half of barrierDone: runs once the process's per-object GPU loads
  // for this round exist (immediately on a non-CUDA build).
  void gpuLoadsReady();
  void LoadBalance();
  // Reduction target of a step resumed together: the sum of every PE's
  // migrations.
  void StepLanded(int migrations);
  void ResumeClients(int balancing);
  // Migrated-element callback
  void Migrated(int waitBarrier);

  struct LDStats {  // Passed to Strategy
    int from_pe;
    LBRealType total_walltime;
    LBRealType idletime;
    LBRealType bg_walltime;
    LBRealType obj_walltime;
#if CMK_LB_CPUTIMER
    LBRealType total_cputime;
    LBRealType bg_cputime;
    LBRealType obj_cputime;
#endif
    int pe_speed;
    bool available;
    bool move;

    std::vector<LDObjData> objData;
    std::vector<LDCommData> commData;

    inline void clearBgLoad() {
      bg_walltime = idletime = 0.0;
#if CMK_LB_CPUTIMER
      bg_cputime = 0.0;
#endif
    }
  };

protected:
  virtual void Strategy(const LDStats* const myStats);
  void ProcessMigrationDecision(LBMigrateMsg* migrateMsg);
  void MigrationDone(int balancing);  // Call when migration is complete

  LDStats myStats;
  int migrates_expected;

private:
	bool lb_started;
  double start_lb_time;
  double strat_start_time;
  double strat_end_time;  // when this PE's decisions were final
  int step_migrations = 0;  // this PE's migrations in the step

  int migrates_completed;
  LBMigrateMsg** mig_msgs;

  void initLB();
  void AssembleStats();
};

#endif /* _DISTBASELB_H */
