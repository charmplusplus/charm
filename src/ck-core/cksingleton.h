#ifndef CK_SINGLETON_H
#define CK_SINGLETON_H

// Singleton chares by object id: minting, the per-PE table of local chares and
// home entries, routing. doc/internals/object-ids.md, section 8.

#include <vector>
#include "charm.h"
#include "objid.h"

class Chare;
class envelope;

namespace ck { namespace singleton {

struct Entry {
  enum { NOT_PLACED = -1, DEAD = -2, NOT_HOME = -3 };
  CmiUInt8 id = 0;                        // 0: free slot
  Chare* obj = nullptr;                   // the chare, if it is on this PE
  std::vector<envelope*>* held = nullptr; // NOT_PLACED: messages waiting for a location
  int pe = NOT_HOME;                      // at the home: the chare's PE, NOT_PLACED or DEAD
  int type = -1;                          // chare type, if obj is set
};

/// Open addressing with linear probing; an erase closes the gap, so the table
/// holds live entries only. An insert or erase invalidates Entry pointers.
class Table {
  Entry* slots;
  int log2;
  size_t used = 0;

  size_t mask() const { return ((size_t)1 << log2) - 1; }
  size_t start(CmiUInt8 id) const {
    id ^= id >> 32;  // the key sits at bit 33: bring it down to where the multiplier spreads it
    return (size_t)((id * 0x9e3779b97f4a7c15ull) >> (64 - log2));
  }
  void resize(int newLog2);

 public:
  enum { MIN_LOG2 = 6 };
  Table() : slots(new Entry[(size_t)1 << MIN_LOG2]), log2(MIN_LOG2) {}
  ~Table() { delete[] slots; }
  Table(const Table&) = delete;
  Table& operator=(const Table&) = delete;

  Entry* find(CmiUInt8 id) {
    for (size_t i = start(id);; i = (i + 1) & mask()) {
      if (slots[i].id == id) return &slots[i];
      if (slots[i].id == 0) return nullptr;
    }
  }
  /// id must not be in the table.
  Entry* insert(CmiUInt8 id) {
    if (2 * (used + 1) > mask() + 1) resize(log2 + 1);
    size_t i = start(id);
    while (slots[i].id != 0) i = (i + 1) & mask();
    slots[i] = Entry();
    slots[i].id = id;
    used++;
    return &slots[i];
  }
  void erase(Entry* e);
  size_t size() const { return used; }
  size_t capacity() const { return mask() + 1; }
  template <class F> void each(F f) {
    for (size_t i = 0; i <= mask(); i++)
      if (slots[i].id != 0) f(slots[i]);
  }
};

/// The chare whose constructor runs: every Chare base inside its memory takes
/// its id (Chare::ckSetHandle; a chare that inherits from two has two bases).
struct Constructing {
  CmiUInt8 id = 0;
  char *lo = nullptr, *hi = nullptr;
};

struct PeState {
  Table table;
  CmiUInt8 nextSerial = 1;
  // Where chares with another home are, for handles without a PE: direct mapped;
  // a displaced entry costs one more trip through the home, and the cache doubles
  // once a quarter of its size has been displaced, in total, since it last grew.
  struct CacheSlot { CmiUInt8 id = 0; int pe = -1; };  // pe -1: the home was asked
  enum { CACHE_MIN_LOG2 = 10, CACHE_MAX_LOG2 = 16 };
  std::vector<CacheSlot> cache;  // allocated at the first question
  size_t displaced = 0;          // since the cache last grew
  Constructing constructing;
  // Counted for tests:
  CmiUInt8 homeForwards = 0;  // messages this PE forwarded as a home
  CmiUInt8 deathsFirst = 0;   // death notices ahead of the location notice
  CmiUInt8 repairs = 0;       // location notices this PE got as a sender
};

}}  // namespace ck::singleton

CkpvExtern(ck::singleton::PeState, _singletons);

// Every id holds a key, and its home is the PE that made it: keys are handed out
// as base + PE, with a new base at a restart and at a rescale that changes the
// PEs, so that no id is made twice. Every process has the same list of bases.
/// The bases, to and from the RO file of a checkpoint. Restoring takes a new base.
void CkSingletonSaveKeys(PUP::er& p);
void CkSingletonRestoreKeys(FILE* f, int savedPes);
/// On a PE that stays, after PEs left or joined; oldPes: CkNumPes() before.
void CkSingletonRescale(int oldPes);
/// To a PE that joins, from PE 0 after its CkSingletonRescale.
void CkSingletonPupKeys(PUP::er& p);

/// The PE that made id.
int CkSingletonHome(CmiUInt8 id);
/// ckNew: an id for a chare that is not placed yet, with this PE as its home.
CmiUInt8 CkSingletonReserve();
/// obj, of this type, is about to be constructed on this PE. id: the one its
/// creator reserved, or 0 to mint one here. Returns the id.
CmiUInt8 CkSingletonPlaced(CmiUInt8 id, Chare* obj, int type);
/// Around the call of a singleton chare's constructor. The constructor may run
/// the scheduler, and so another chare's, or delete the chare.
class CkSingletonConstruction {
  ck::singleton::Constructing outer;
 public:
  CkSingletonConstruction(CmiUInt8 id, Chare* obj, int type);
  ~CkSingletonConstruction();
};
/// From ~Chare, whose this is base.
void CkSingletonDestroyed(CmiUInt8 id, Chare* base);

inline Chare* CkSingletonLocal(CmiUInt8 id)
{
  ck::singleton::Entry* e = CkpvAccess(_singletons).table.find(id);
  return e ? e->obj : nullptr;
}
/// The PE to send a message for the chare id to; hint: the handle's onPE. Sets
/// *ask if the message should ask the home for a location notice (null: a
/// preview, which must not ask).
int CkSingletonDest(CmiUInt8 id, int hint, bool* ask);
/// env reached this PE, and the chare id is not here: pass env on or hold it.
void CkSingletonForward(CmiUInt8 id, envelope* env);
/// A FillVidMsg (a chare's location) and a DeleteVidMsg (its death).
void CkSingletonLocationNotice(envelope* env);
void CkSingletonDeathNotice(envelope* env);

/// Aborts: a message for entry ep of a chare that does not exist.
CMK_NORETURN void CkSingletonGone(int ep, CmiUInt8 id);

#endif
