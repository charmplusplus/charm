#ifndef CKPERSISTENT_IMPL_H
#define CKPERSISTENT_IMPL_H

/* The runtime's records behind ckpersistent.h (doc/internals/persistent-family.md).
 * Each is touched by one PE only; the Converse objects are the only state other
 * threads or processes read. */

#include "charm++.h"
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct CkPersistentObj;
class LBManager;

// An origin object's key for one target it uses: the owner (its incarnation,
// unique in the job, so that an owner set up again after a destroy and a
// migration, or re-created, gets new keys), and the region, piece and counter
// the target names. Copies of a target share one entry.
struct CkTargetKey {
  CmiUInt8 ownerInc;
  int32_t ownerKind, ownerMgr;
  CmiUInt8 ownerId;
  uint32_t regionId;
  int32_t piece;
  uint32_t counterId;
  int32_t pad;
  bool operator==(const CkTargetKey& o) const {
    return ownerInc == o.ownerInc && ownerKind == o.ownerKind && ownerMgr == o.ownerMgr &&
           ownerId == o.ownerId && regionId == o.regionId && piece == o.piece && counterId == o.counterId;
  }
};

struct CkTargetKeyHash {
  size_t operator()(const CkTargetKey& k) const {
    uint64_t h = (k.ownerInc ^ k.ownerId) * 0x9e3779b97f4a7c15ull;
    h ^= ((uint64_t)(uint32_t)k.ownerMgr << 32 | (uint32_t)k.ownerKind) + 0x632be59bd9b4e019ull + (h << 6) + (h >> 2);
    h ^= ((uint64_t)k.regionId << 32 | k.counterId) + 0x8cb92ba72f3d8dd7ull + (h << 6) + (h >> 2);
    h ^= (uint64_t)(uint32_t)k.piece + (h << 6) + (h >> 2);
    return (size_t)h;
  }
};

// What an origin object reports for one target in a detach reply or when it
// is deleted: its transfers since its last report.
struct CkTargetCount {
  CkTargetKey key;
  uint64_t issued, staged;
  uint32_t issue;  // the largest issue number among the copies this object registered
  uint32_t pad;
};

// An origin object's entry for one target; the put path reads only this.
struct CkTargetCache {
  enum State : uint8_t { Unattached, Attached, Staging, Destroyed };
  State state = Unattached;
  uint32_t countIt = 0;          // 1 when Converse counts this target's transfers: a
                                 // counter, or an owner in another process
  uint32_t epoch = 0;            // the owner's epoch of conv
  CmiTarget conv;                // the current access
  CmiAttachment handle = nullptr;  // Attached: this object's Converse handle
  uint64_t issued = 0;           // direct transfers since the last reply
  uint64_t staged = 0;           // staged messages since the last reply (milestone 2)
  LBManager* lbmgr = nullptr;    // an array owner's: this PE's load-balancing manager (recordEdge)
  CkPersistentObj* obj = nullptr;
  uint32_t refs = 0;             // copies of the target whose cache points here; a
                                 // Destroyed entry is erased when it reaches 0
  uint32_t issue = 0;            // the largest issue number among those copies
  CkTargetKey key;
};

enum class CkPersistentState : uint8_t { Live, Destroying, Destroyed };

struct CkCounterImpl {
  CmiCounter conv = nullptr;
  CkCallback action;             // ignore: no action
  int flags = 0;                 // CkCounter::AutoRearm, CheckRounds
  CkEntryOptions* prio = nullptr;  // the action's priority, or null
  uint32_t id = 0;
  uint32_t round = 0;            // rounds whose action has started
  uint32_t armed = 1;            // rounds armed (counters without AutoRearm)
  CkObjId owner;                 // for messages
  int ownerPe = -1;
  CkPersistentState state = CkPersistentState::Live;
  bool handleGone = false;       // the CkCounter was destroyed: free this once Destroyed
  bool destroySent = false;      // a nodegroup's destroy, sent to the owner's PE
  bool ownedByRegion = false;    // the simple form's counter
  int repliesPending = 0;        // detach replies the destroy waits for
  uint64_t token = 0;            // the destroy's entry in the PE's teardown table
  uint64_t expected = 0;         // transfers the detach replies reported
  uint64_t stagedExpected = 0;
  CkCallback destroyCb;
  CkPersistentObj* obj = nullptr;
};

struct CkRegionImpl {
  CmiRegion conv = nullptr;
  void* base = nullptr;
  size_t bytes = 0;
  bool runtimeAllocated = false;  // CkRegion::alloc
  std::vector<std::pair<size_t, size_t>> pieces;  // offset, bytes
  uint32_t id = 0;               // never reused within the owner object
  CkCounterImpl* own = nullptr;  // the simple form's counter, or null
  CkObjId owner;                 // for messages
  int ownerPe = -1;
  CkPersistentState state = CkPersistentState::Live;
  bool destroySent = false;      // a nodegroup's destroy, sent to the owner's PE
  bool handleGone = false;
  int repliesPending = 0;
  int convPending = 0;           // Converse destroys (the region, its own counter) not yet done
  uint64_t token = 0;
  uint64_t expectedUncounted = 0;
  uint64_t stagedExpected = 0;
  CkCallback destroyCb;
  CkPersistentObj* obj = nullptr;
};

// The owner's record of a target it made.
struct CkOriginRec {
  CkObjId origin;
  uint32_t regionId;
  int32_t piece;
  uint32_t counterId;
  mutable uint32_t issue;  // the latest target made for it (not part of the key)
};

struct CkOriginRecHash {
  size_t operator()(const CkOriginRec& o) const;
};
struct CkOriginRecEq {
  bool operator()(const CkOriginRec& a, const CkOriginRec& b) const;
};

// One per object that owns a region or counter, or has used a target. An
// array element's records hang from its CkLocRec (one per bound array); other
// objects' are found by id in their PE's table. Every record is also found by
// its incarnation in its PE's table, for the messages of deleted origins.
struct CkPersistentObj {
  CkLocRec* rec = nullptr;       // null for other objects, and once the element is gone
  int pe = -1;                   // the PE whose tables hold this record
  CkPersistentObj* next = nullptr;  // the next bound array's record on the same CkLocRec
  CkObjId self;                  // self.inc: unique in the job; with nextRegionId and
                                 // nextCounterId it must travel with a migration (milestone 2)
  uint32_t epoch = 0;            // migrations so far, as an owner
  uint32_t nextRegionId = 0, nextCounterId = 0;
  uint32_t nextIssue = 0;        // targets made, as an owner
  int live = 0;                  // regions and counters not yet destroyed
  int handles = 0;               // entries holding a Converse attachment
  int pendingDetaches = 0;       // detach callbacks not yet run
  uint64_t copies = 0;           // references of target copies to entries (CkTargetCache::refs)
  bool inTable = false;          // in the PE's table (not an array element)
  // owner side
  std::unordered_set<CkOriginRec, CkOriginRecHash, CkOriginRecEq> origins;
  std::unordered_map<uint32_t, CkRegionImpl*> regions;    // not yet destroyed, by id
  std::unordered_map<uint32_t, CkCounterImpl*> counters;  // not yet destroyed, by id
  std::vector<uint64_t> teardowns;  // this owner's destroys waiting for replies
  // origin side
  std::unordered_map<CkTargetKey, CkTargetCache, CkTargetKeyHash> used;
};

#endif
