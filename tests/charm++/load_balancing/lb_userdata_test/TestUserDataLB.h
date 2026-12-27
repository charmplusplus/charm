#ifndef _TESTUSERDATALB_H_
#define _TESTUSERDATALB_H_

#include "CentralLB.h"
#include "HybridBaseLB.h"
#include "TestUserDataLB.decl.h"

// Claims the test's record and, unless "record" is on the command line, both
// slots, once per PE; sets flip when "flip" is on the command line.
void claimTestRecords(bool& flip);
// Checks object i's record and slots (userdata_struct.h); counts slots given.
void checkTestRecord(BaseLB::LDStats* stats, size_t i, bool flip, int& positions, int& keys);

// Claims a user data record and, unless "record" is on the command line,
// the position and key slots; checks them.
class TestUserDataLB : public CBase_TestUserDataLB {

public:

  TestUserDataLB(const CkLBOptions &);
  TestUserDataLB(CkMigrateMessage *m) : CBase_TestUserDataLB(m) { init(); }
  void work(LDStats* stats);
private:	
  bool flip = false;  // keep every object on its PE
  void init();
  bool        QueryBalanceNow(int step);
};

// A HybridBaseLB balancer that claims like TestUserDataLB and checks the
// records at every level of its tree: the top level moves every object to the
// next domain, the level below places the objects that came from another
// domain on its first child.
class TestHybridUserDataLB : public CBase_TestHybridUserDataLB {
public:
  TestHybridUserDataLB(const CkLBOptions &);
  TestHybridUserDataLB(CkMigrateMessage *m) : CBase_TestHybridUserDataLB(m) { init(); }
protected:
  void work(LDStats* stats) override;
private:
  bool flip = false;
  void init();
};

// Claims nothing; checks that the objects have no records.
class TestNoSlotsLB : public CBase_TestNoSlotsLB {
public:
  TestNoSlotsLB(const CkLBOptions &);
  TestNoSlotsLB(CkMigrateMessage *m) : CBase_TestNoSlotsLB(m) { lbname = "TestNoSlotsLB"; }
  void work(LDStats* stats);
private:
  bool QueryBalanceNow(int step) { return true; }
};

#endif /* _TESTUSERDATALB_H_ */
