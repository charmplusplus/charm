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
  enum { NOT_PLACED = -1 };
  CmiUInt8 id = 0;                        // 0: free slot
  Chare* obj = nullptr;                   // the chare, if it is on this PE
  std::vector<envelope*>* held = nullptr; // NOT_PLACED: messages waiting for a location
  int pe = NOT_PLACED;                    // obj set: the home; else, at the home: the chare's PE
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
  // Where chares with another home are, for handles from ckNew: direct mapped; a
  // displaced entry costs one more trip through the home.
  struct CacheSlot { CmiUInt8 id = 0; int pe = -1; };  // pe -1: the home was asked
  enum { CACHE_SLOTS = 1024 };   // a power of 2
  std::vector<CacheSlot> cache;  // allocated at the first question
  Constructing constructing;
  // Counted for tests:
  CmiUInt8 holds = 0;         // messages this PE held as a home
  CmiUInt8 homeForwards = 0;  // messages this PE forwarded as a home
  CmiUInt8 deathsFirst = 0;   // death notices ahead of the location notice
  CmiUInt8 repairs = 0;       // location notices this PE got as a sender
};

}}  // namespace ck::singleton

CkpvExtern(ck::singleton::PeState, _singletons);

// Every id holds a key: base + the PE that made it, with a new base at a restart
// and at a rescale that changes the PEs, so that no id is made twice. That PE is
// the chare's home. The id does not tell it: ckNew's handle, the creation message
// and the chare's table entry do.
/// The first unused key, to and from the end of the RO file of a checkpoint.
void CkSingletonSaveKeys(PUP::er& p);
void CkSingletonRestoreKeys(FILE* f, int savedPes);
/// On a PE that stays, after PEs left or joined; oldPes: CkNumPes() before.
void CkSingletonRescale(int oldPes);
/// To a PE that joins, from PE 0 after its CkSingletonRescale.
void CkSingletonPupKeys(PUP::er& p);

/// ckNew: an id for a chare that is not placed yet, with this PE as its home.
CmiUInt8 CkSingletonReserve();
/// obj, of this type, is about to be constructed on this PE. id: the one its
/// creator, PE home, reserved, or 0 to mint one here. Returns the id.
CmiUInt8 CkSingletonPlaced(CmiUInt8 id, int home, Chare* obj, int type);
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
int CkSingletonRoute(CmiUInt8 id, int hint, bool* ask);
inline int CkSingletonDest(CmiUInt8 id, int hint, bool* ask)
{
  // A chare stays where it was constructed, so a handle that names its PE is
  // right. When chares can move, the table and the cache must come first.
  return hint >= 0 && hint < CkNumPes() ? hint : CkSingletonRoute(id, hint, ask);
}
/// Holds env, a message from this PE, if it is for a chare that this PE created
/// and that is not placed yet. It must be held at once: in this PE's queue it
/// could be overtaken by the location notice and the next message to the chare.
bool CkSingletonHold(envelope* env);
/// env reached this PE, and the chare id is not here: as its home, pass env on or
/// hold it. Aborts if the chare does not exist.
void CkSingletonForward(CmiUInt8 id, envelope* env);
/// A FillVidMsg (a chare's location) and a DeleteVidMsg (its death).
void CkSingletonLocationNotice(envelope* env);
void CkSingletonDeathNotice(envelope* env);

/// Aborts: a message for entry ep of a chare that does not exist.
CMK_NORETURN void CkSingletonGone(int ep, CmiUInt8 id);

#endif
