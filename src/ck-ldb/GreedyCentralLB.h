/**
 * \addtogroup CkLdb
*/
/*@{*/

#ifndef _GreedyCentralLB_H_
#define _GreedyCentralLB_H_

#include "CentralLB.h"
#include "GreedyCentralLB.decl.h"

class GreedyCentralLB : public CBase_GreedyCentralLB {

public:
  GreedyCentralLB(const CkLBOptions &);
  GreedyCentralLB(CkMigrateMessage *m):CBase_GreedyCentralLB(m) { lbname = "GreedyCentralLB"; }
  void work(LDStats* stats);
private:
  class ProcLoadGreater;
  class ObjLoadGreater;

  bool QueryBalanceNow(int step);
};

#endif /* _GreedyCentralLB_H_ */

/*@}*/
