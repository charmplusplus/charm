#ifndef _ARRAYMAPS_H
#define _ARRAYMAPS_H

#include <vector>
#include "megatest.h"

#include "arraymaps.decl.h"

// An array listener that does nothing; the decoy array is created with it
class arraymaps_listener : public CkArrayListener
{
public:
  arraymaps_listener() : CkArrayListener(0) {}
  arraymaps_listener(CkMigrateMessage* m) : CkArrayListener(m) {}
  PUPable_decl(arraymaps_listener);
};

// Flat (row-major) index of an element, for the 1D to 6D shapes used here.
int arraymaps_flat(int caseId, int i);
int arraymaps_flat(int caseId, const CkIndex2D& i);
int arraymaps_flat(int caseId, const CkIndex3D& i);
int arraymaps_flat(int caseId, const CkIndex4D& i);
int arraymaps_flat(int caseId, const CkIndex5D& i);
int arraymaps_flat(int caseId, const CkIndex6D& i);
// Number of index slots a case reports on (initial plus inserted elements).
int arraymaps_slots(int caseId);
// Whether an element of this case must sit on its homePe.
bool arraymaps_checkHome(int caseId, bool initial);
const char* arraymaps_mapName(int caseId);
int arraymaps_dims(int caseId);

class arraymaps_driver : public CBase_arraymaps_driver
{
 public:
  arraymaps_driver(void);
  arraymaps_driver(CkMigrateMessage* m) {}
  void phaseDone(int n, int* v);
  void inserted(int flat, int pe);
  void emptyCreated(void) { afterCreate(); }
  void decoyReady(void);

 private:
  enum Phase { CREATE, INSERT, SHARECHECK, MIGRATE, PING, DESTROY };
  int caseId;
  Phase phase;
  int nInserted;
  std::vector<int> insertedSeen;
  std::vector<int> expected;  // expected PE per flat index, -1 when not known
  CProxy_arraymaps_inserter inserter;
  CkArrayID arr;
  CkGroupID mapId;
  CkArrayID decoy;  // the SHARE case's second array, destroyed with the case

  void startCase(void);
  void afterCreate(void);
  void nextCase(void);
  void startMigrate(void);
  void pingByIndex(int flat);
  void checkPhase(int n, const int* v, bool withInserted);
};

class arraymaps_inserter : public CBase_arraymaps_inserter
{
 public:
  arraymaps_inserter(void) {}
  arraymaps_inserter(CkMigrateMessage* m) {}
  void insert(CkArrayID arr, CProxy_arraymaps_driver driver, int caseId,
              int first, int n, std::vector<int> expected);
};

// Element logic shared by the 1D to 6D arrays.
template <class Base>
class arraymaps_elt : public Base
{
 protected:
  CProxy_arraymaps_driver driver;
  int caseId;
  int destPe;
  std::vector<int> expected;

  void checkPlacement(bool initial);
  void report(void);  // contribute this element's slot to the current phase

 public:
  arraymaps_elt(CProxy_arraymaps_driver driver_, int caseId_, bool initial,
                const std::vector<int>& expected_)
      : driver(driver_), caseId(caseId_), destPe(-1), expected(expected_)
  {
    checkPlacement(initial);
    if (initial)
      report();
    else
      driver.inserted(arraymaps_flat(caseId, this->thisIndex), CkMyPe());
  }
  arraymaps_elt(CkMigrateMessage* m) : Base(m) {}

  void pup(PUP::er& p)
  {
    Base::pup(p);
    p | driver;
    p | caseId;
    p | destPe;
    p | expected;
  }

  void migrate(void)
  {
    destPe = (CkMyPe() + 1) % CkNumPes();
    if (destPe == CkMyPe())
      this->thisProxy[this->thisIndex].afterMigrate();
    else
      this->migrateMe(destPe);
  }
  void ckJustMigrated(void)
  {
    Base::ckJustMigrated();
    this->thisProxy[this->thisIndex].afterMigrate();
  }
  void afterMigrate(void) { checkPe("after migration"); report(); }
  void ping(void) { checkPe("on broadcast"); report(); }
  // Before any migration: the element's home must still be where it was built.
  void checkHome(void)
  {
    checkPlacement(true);
    report();
  }
  void destroy(void)
  {
    report();
    this->ckDestroy();
  }

 private:
  void checkPe(const char* when)
  {
    if (CkMyPe() != destPe)
      CkAbort("arraymaps: %s %dD element %d is on PE %d %s, expected PE %d\n",
              arraymaps_mapName(caseId), arraymaps_dims(caseId),
              arraymaps_flat(caseId, this->thisIndex), CkMyPe(), when, destPe);
  }
};

class arraymaps_1d : public arraymaps_elt<CBase_arraymaps_1d>
{
 public:
  arraymaps_1d(CProxy_arraymaps_driver d, int c, bool initial, std::vector<int> e)
      : arraymaps_elt<CBase_arraymaps_1d>(d, c, initial, e) {}
  arraymaps_1d(CkMigrateMessage* m) : arraymaps_elt<CBase_arraymaps_1d>(m) {}
};

class arraymaps_2d : public arraymaps_elt<CBase_arraymaps_2d>
{
 public:
  arraymaps_2d(CProxy_arraymaps_driver d, int c, bool initial, std::vector<int> e)
      : arraymaps_elt<CBase_arraymaps_2d>(d, c, initial, e) {}
  arraymaps_2d(CkMigrateMessage* m) : arraymaps_elt<CBase_arraymaps_2d>(m) {}
};

class arraymaps_3d : public arraymaps_elt<CBase_arraymaps_3d>
{
 public:
  arraymaps_3d(CProxy_arraymaps_driver d, int c, bool initial, std::vector<int> e)
      : arraymaps_elt<CBase_arraymaps_3d>(d, c, initial, e) {}
  arraymaps_3d(CkMigrateMessage* m) : arraymaps_elt<CBase_arraymaps_3d>(m) {}
};

class arraymaps_4d : public arraymaps_elt<CBase_arraymaps_4d>
{
 public:
  arraymaps_4d(CProxy_arraymaps_driver d, int c, bool initial, std::vector<int> e)
      : arraymaps_elt<CBase_arraymaps_4d>(d, c, initial, e) {}
  arraymaps_4d(CkMigrateMessage* m) : arraymaps_elt<CBase_arraymaps_4d>(m) {}
};

class arraymaps_5d : public arraymaps_elt<CBase_arraymaps_5d>
{
 public:
  arraymaps_5d(CProxy_arraymaps_driver d, int c, bool initial, std::vector<int> e)
      : arraymaps_elt<CBase_arraymaps_5d>(d, c, initial, e) {}
  arraymaps_5d(CkMigrateMessage* m) : arraymaps_elt<CBase_arraymaps_5d>(m) {}
};

class arraymaps_6d : public arraymaps_elt<CBase_arraymaps_6d>
{
 public:
  arraymaps_6d(CProxy_arraymaps_driver d, int c, bool initial, std::vector<int> e)
      : arraymaps_elt<CBase_arraymaps_6d>(d, c, initial, e) {}
  arraymaps_6d(CkMigrateMessage* m) : arraymaps_elt<CBase_arraymaps_6d>(m) {}
};

class arraymaps_decoy : public CBase_arraymaps_decoy
{
 public:
  arraymaps_decoy(void) {}
  arraymaps_decoy(CkMigrateMessage* m) {}
  void destroy(void) { ckDestroy(); }
};

#endif
