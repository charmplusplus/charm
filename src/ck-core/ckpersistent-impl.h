#ifndef CKPERSISTENT_IMPL_H
#define CKPERSISTENT_IMPL_H

/* The runtime's records behind ckpersistent.h (doc/internals/persistent-family.md).
 * Each is touched by one PE only; the Converse objects are the only state other
 * threads or processes read. */

#include "charm++.h"
#include <memory>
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

// Object ids as hash keys: array elements by index (an origin's id carries no
// element id or incarnation), other objects by id.
struct CkObjIdHash {
  size_t operator()(const CkObjId& o) const;
};
struct CkObjIdEq {
  bool operator()(const CkObjId& a, const CkObjId& b) const;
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

// What an origin object reports for one target in a detach reply: its
// transfers since its last report, direct and, under +region_messages, by
// message.
struct CkTargetCount {
  CkTargetKey key;
  uint64_t issued;
  uint64_t staged;
};

// An origin object's entry for one target; the put path reads only this.
struct CkTargetCache {
  enum State : uint8_t { Unattached, Attached, Destroyed };
  State state = Unattached;
  uint32_t countIt = 0;          // 1 when Converse counts this target's transfers: a
                                 // counter, or an owner in another process
  uint32_t epoch = 0;            // the owner's epoch of conv (its migrations so far)
  int ownerPe = -1;              // the owner's PE, conv's
  CmiTarget conv;                // the current access
  CmiAttachment handle = nullptr;  // Attached: this object's Converse handle; detached
                                   // when the object migrates
  uint64_t issued = 0;           // direct transfers since the last report; they travel
                                 // with the object
  uint64_t staged = 0;           // +region_messages: puts, signals and gets sent as
                                 // messages since the last report; they travel too
  bool awaitUpdate = false;      // answered the owner's count request at its step
                                 // migration: not ready (CkTarget::ready) until the
                                 // access of an epoch above waitEpoch arrives
  uint32_t waitEpoch = 0;
  uint32_t waitReq = 0;          // the request's number, which its cancel names
  std::unique_ptr<std::vector<CkCallback>> readyCbs;  // CkTarget::whenReady, while awaitUpdate
  LBManager* lbmgr = nullptr;    // an array owner's: this PE's load-balancing manager (recordEdge)
  CkPersistentObj* obj = nullptr;
  uint32_t refs = 0;             // copies of the target whose cache points here; a
                                 // Destroyed entry is erased when it reaches 0
  CkTargetKey key;
  CkObjId owner;                 // with an array owner's index, for messages to it and
                                 // the abort at the origin's deletion
  // CHARM_PERSISTENT_STATS: set when an access update gives a new access,
  // cleared by the first attach after it: the owner's arrival (its
  // CkWallTimer) and the update's arrival here
  double statArrived = 0, statUpdated = 0;
};

// Moved: packed by its owner's migration; the handle left on the old PE frees it.
enum class CkPersistentState : uint8_t { Live, Destroying, Destroyed, Moved };

struct CkCounterImpl {
  CmiCounter conv = nullptr;
  CkCallback action;             // ignore: no action
  int flags = 0;                 // CkCounter::AutoRearm, CheckRounds
  CkEntryOptions* prio = nullptr;  // the action's priority, or null
  uint32_t id = 0;
  uint32_t round = 0;            // rounds whose action has started
  uint32_t armed = 1;            // rounds armed (counters without AutoRearm)
  int32_t armedN = 0;            // the armed round's N: while CmiCounterValue equals it, nothing
                                 // has landed since the last re-arm
  uint32_t rearms = 0;           // rearm calls, and an AutoRearm counter's rounds
  CkObjId owner;                 // for messages
  int ownerPe = -1;
  CkPersistentState state = CkPersistentState::Live;
  bool handleGone = false;       // the CkCounter was destroyed: free this once Destroyed
  bool destroySent = false;      // a nodegroup's destroy, sent to the owner's PE
  bool ownedByRegion = false;    // the simple form's counter
  bool convDestroying = false;   // CmiCounterDestroy called: conv may be freed any time
  int repliesPending = 0;        // detach replies the destroy waits for
  uint64_t token = 0;            // the destroy's entry in the PE's teardown table
  uint64_t expected = 0;         // transfers the origins reported (detach and count replies),
                                 // and messages applied here (+region_messages)
  uint64_t localIssued = 0;      // transfers that named it in .local; CmiCounterLanded counts
                                 // their completions, and its destroy and migration wait for them
  uint32_t queued = 0;           // QueuedActions of its rounds not yet handled; its owner's
                                 // migration aborts while one is
  // +region_messages (Message mode): messages its origins reported in detach
  // replies and not yet applied here (CkPersistentObj::msgBal); 0 at every pack,
  // which a destroy in progress refuses or delays
  int64_t stagedOwed = 0;
  CkCallback destroyCb;
  CkPersistentObj* obj = nullptr;
  CmiCounterState migrated;      // written by CmiCounterMove at the pack
};

struct CkRegionImpl {
  CmiRegion conv = nullptr;
  void* base = nullptr;
  size_t bytes = 0;
  bool runtimeAllocated = false;  // CkRegion::alloc
  CkMem kind = CkMem::Host;
  int device = 0;                 // CkMem::Device: the device, as this process numbers them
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
  uint64_t expectedUncounted = 0;  // puts without a counter the origins reported
  int64_t stagedOwed = 0;        // as CkCounterImpl's, for its targets without a counter
  std::vector<uint32_t> counterIds;  // the counters its targets name, for the destroy's wait
  CkCallback destroyCb;
  CkPersistentObj* obj = nullptr;
  char* packed = nullptr;        // Moved, CkRegion::alloc: the contents, copied at the pack
  bool awaitingReopen = false;   // unpacked by a migration, user memory: reopen() not yet called
  bool skipDeadContents = false; // CkRegion::SkipDeadContents: an alloc region's dead contents
                                 // do not travel (without it they always do)
  bool uncountedTargets = false; // a target without a counter was made for it
  bool contentsLive = true;      // Moved: the pack found its contents live (contentsLive())
  int msgCopies = 0;             // +region_messages: copies of messages into or out of it in
                                 // flight (its destroy waits for them: regionLanded)
};

// +region_messages: an origin's get waiting for its reply (Message mode).
struct CkMsgGet {
  void* dst;
  size_t bytes;
  CkCounterImpl* local;          // .local's counter, or null
  CkCallback done;               // .done's callback
  CkTargetKey key;               // the target's entry (CkPersistentArrayGone)
  int dstDev = -1;               // dst's device, for a get through a device region; or -1
};

// The owner's record of a target it made.
struct CkOriginRec {
  CkObjId origin;
  uint32_t regionId;
  int32_t piece;
  uint32_t counterId;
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
// its incarnation in its PE's table, for the acknowledgements of an owner's
// access updates.
struct CkPersistentObj {
  CkLocRec* rec = nullptr;       // null for other objects, and once the element is gone
  int pe = -1;                   // the PE whose tables hold this record
  CkPersistentObj* next = nullptr;  // the next bound array's record on the same CkLocRec
  CkObjId self;                  // self.inc: unique in the job; with nextRegionId and
                                 // nextCounterId it must travel with an owner's migration
  uint32_t epoch = 0;            // migrations so far, as an owner
  uint32_t nextRegionId = 0, nextCounterId = 0;
  int live = 0;                  // regions and counters not yet destroyed
  int handles = 0;               // entries holding a Converse attachment
  int pendingDetaches = 0;       // detach callbacks not yet run
  int detachInFlight = 0;        // transfers in flight on handles those detaches took
  uint64_t copies = 0;           // references of target copies to entries (CkTargetCache::refs)
  bool inTable = false;          // in the PE's table (not an array element)
  // an owner's migration (doc/internals/persistent-family.md, Owner migration)
  bool moved = false;            // packed: its regions and counters left with the element
  bool arrived = false;          // unpacked; CkPersistentArrived has not run yet
  std::vector<uint32_t> arrivingRegions, arrivingCounters;  // ids the element's pup must bring
  std::unordered_set<CkObjId, CkObjIdHash, CkObjIdEq> acksWaiting;  // origin objects whose
                                 // acknowledgement of the access update has not come; the
                                 // arrival is reported to the balancer once it is empty
  CkHeldArrival* held = nullptr;  // the arrival acksWaiting holds, shared with the other
                                 // records of the location record that wait (CkPersistentArrived)
  // destroys started while acksWaiting or countsWaiting is not empty (by the
  // destruction of the element's whole array): their detaches go once both
  // are, after every origin has the new access or has replied
  std::vector<std::pair<CkRegionImpl*, CkCounterImpl*>> deferredDestroys;
  bool stepArrived = false;      // migrated at a step, ResumeFromSync not reached: owner
                                 // destroys and the element's deletion abort (Kale's
                                 // decisions Q36, Q41)
  double arrivedAt = 0;          // CHARM_PERSISTENT_STATS: CkPersistentArrived's CkWallTimer
  double heldSince = 0, heldWarned = 0;  // a held arrival's or deferred destroy's wait (heldWatch)
  // a migration hold of the element at its load-balancing step (Step holds):
  // a transfer in flight, a queued or pending action, contributions in flight
  bool stepHeld = false;
  bool heldAsync = false;        // the held migration is outside a step (Message mode):
                                 // a destroy in progress holds it too
  uint8_t heldCause = 0;         // for tests: the cause last counted (countHold)
  int stepHeldIdx = -1;          // its index in the PE's list of held records
  double stepHeldSince = 0;
  // the owner's request for its origins' counts at a step migration (Step
  // holds, contributions in flight): made (until the pack), and the origin
  // objects that have not replied
  bool countsAsked = false;
  uint32_t countsReq = 0;        // the request's number, from the PE's nextToken
  std::unordered_set<CkObjId, CkObjIdHash, CkObjIdEq> countsWaiting;
  // owner side
  std::unordered_set<CkOriginRec, CkOriginRecHash, CkOriginRecEq> origins;
  // +region_messages (Message mode): per origin object and target, the messages
  // applied here minus those the origin reported (in its detach replies); a
  // negative balance is owed by the counter, or the region for a target
  // without one (stagedOwed). Kept apart per origin, so that messages of an
  // origin no destroy asked cannot make up for another's. Travels with the owner.
  // An array's destruction erases its elements' positive balances
  // (CkPersistentArrayGone).
  std::unordered_map<CkOriginRec, int64_t, CkOriginRecHash, CkOriginRecEq> msgBal;
  // Message mode: it stopped waiting for the origins of an array that was
  // destroyed (CkPersistentArrayGone, sendDetaches), so a late message is
  // dropped wherever it has migrated (dataLate). Travels with the owner.
  bool originsGone = false;
  std::unordered_map<uint32_t, CkRegionImpl*> regions;    // not yet destroyed, by id
  std::unordered_map<uint32_t, CkCounterImpl*> counters;  // not yet destroyed, by id
  std::vector<uint64_t> teardowns;  // this owner's destroys waiting for replies
  // origin side
  std::unordered_map<CkTargetKey, CkTargetCache, CkTargetKeyHash> used;
  // +region_messages: gets waiting for their replies, by token; the element's
  // migration is held while one is (heldBy)
  std::unordered_map<uint64_t, CkMsgGet> msgGets;
  uint64_t nextGet = 1;
  // +region_messages: device copies in flight whose completion needs this
  // record on this PE (a put's source staged at the origin, an owner's copy
  // into or out of a device region); the element's migration is held while
  // one is (heldBy)
  int msgCopies = 0;
  // of those and of the copies of gets' replies into device memory, the
  // origin's: they read the program's source or write its destination, so
  // the destruction of the element's array aborts while one is in flight
  // (CkPersistentElementDeleted), the program's .local or .done not yet fired
  int originCopies = 0;
};

// For tests (tests/charm++/persistent), which check that the case under test
// happened: per-PE counts of the owner migration's events, and the state of
// the running object's entry for a target (a CkTargetCache::State, or -1 when
// it has none) and its epoch.
struct CkPersistentMigrationCounts {
  uint64_t moved;          // owner: records packed by a migration
  uint64_t updates;        // origin: access updates handled
  uint64_t acked;          // owner: access updates acknowledged
  uint64_t heldArrivals;   // owner: arrivals reported to the balancer only after the acknowledgements
  uint64_t localHeld;      // owner: counter destroys that waited for .local completions
  uint64_t contentsSkipped;  // owner: CkRegion::alloc regions whose contents a migration did not carry
  uint64_t deferredDestroys;  // owner: destroys whose detaches waited for the access updates' acknowledgements
  uint64_t heldAfterDelete;   // owner: held arrivals reported after the element's deletion, at the last
                              // acknowledgement
  // step holds raised (Step holds), by the cause found when each was raised
  uint64_t holdTransfers;     // origin or owner: transfers in flight
  uint64_t holdQueued;        // owner: an action queued at its counter's priority
  uint64_t holdPending;       // owner: a round fired whose action has not started
  uint64_t holdCounts;        // owner: its origins' counts of contributions, or those contributions,
                              // not yet in
  uint64_t countRequests;     // owner: step migrations that asked their origins for their counts
  uint64_t countsReported;    // owner: origin objects' replies to those requests applied
  uint64_t repliesDeferred;   // origin: count replies sent once the owner applied its detach (a transfer
                              // through the asked entries was in flight)
  uint64_t holdsReleased;     // step holds released (the element then migrated or stays for its own reasons)
  uint64_t packsExact;        // owner: packs after a count request at which every reported transfer had
                              // landed and no other
  uint64_t packsOver;         // owner: such packs with more landed than reported
  uint64_t deviceCopiesOut;   // owner: device regions' contents copied to host memory at the pack
  uint64_t deviceCopiesIn;    // owner: device regions' contents copied to the device at the unpack
  uint64_t originsErased;     // owner: origin records erased because their origin's array was destroyed
  // +region_messages (Message mode)
  uint64_t msgSent;           // origin: puts, signals and gets sent as messages
  uint64_t msgApplied;        // owner: such puts and signals applied, and gets answered
  uint64_t msgDropped;        // messages dropped: for a deleted owner (at its home, or an index
                              // reused since), or from an origin whose array is gone
  uint64_t msgReplies;        // origin: get replies received
  uint64_t holdGets;          // origin: migration holds raised for gets waiting for their replies
  uint64_t holdDestroys;      // owner: migrations outside a step held for a destroy in progress
  uint64_t packsAsync;        // owner: records packed by a migration outside a load-balancing step
  uint64_t msgToDestroying;   // owner: puts and signals applied through a region to a counter whose
                              // Converse destroy had begun (not contributed)
  uint64_t msgDeviceCopies;   // device copies of message mode issued: a put's source or a get's wait at
                              // the origin, the owner's copy into or out of a device region, a reply
                              // into device memory
  uint64_t msgCopiesParked;   // such copies whose completion the test gate held (CkPersistentGateCopiesForTest)
};
CkPersistentMigrationCounts& CkPersistentMigrationCountsHere();
// For tests: whether +region_messages is on (Message mode).
bool CkPersistentMessageMode();
// For tests: the bytes of the header of a put or get by message, which one
// message's limit leaves room for, with 1 KiB more (M121).
size_t CkPersistentMsgHeaderBytes();
// For tests: the message balances (msgBal entries) of the records on the
// calling PE (Message mode).
size_t CkPersistentMsgBalancesHere();
// For tests: called on the origin's PE once an origin object has answered an
// owner's count request, with the object and the owner (CkTarget::ready is
// then false for the owner's targets).
extern void (*CkPersistentCountReplyHookForTest)(const CkObjId& origin, const CkObjId& owner);
// For tests: the same, once an origin object has sent its reply to an owner's
// detach (a destroy).
extern void (*CkPersistentDetachReplyHookForTest)(const CkObjId& origin, const CkObjId& owner);
// For tests: called on the origin's PE as an owner's count request reaches the
// origin object, before it is answered.
extern void (*CkPersistentCountRequestHookForTest)(const CkObjId& origin, const CkObjId& owner);
int CkTargetStateForTest(const CkTarget& t, uint32_t* epoch = nullptr);
// For tests only, not a user option: in a build without CUDA or HIP, device
// regions and streams use reconverse's mock device operations
// (CmiDeviceOpsMock: device memory is host memory). Call it on every process
// (an initnode routine) before any region is created; aborts in a CUDA or HIP
// build, which installs the native operations.
void CkPersistentUseMockDeviceForTest();
// For tests only, as CkPersistentUseMockDeviceForTest with a table of the
// test's own, usually the mock's with a member replaced (region_errors
// device_noreg: allocationId fails, refusal P37). The table must outlive the
// run; aborts in a CUDA or HIP build.
void CkPersistentUseDeviceOpsForTest(const CmiDeviceOps* ops);
// For tests only, with the mock device operations: fn() gives the calling
// PE's device, as its process numbers them, or -1 for a PE whose process
// sees no device; an owner's device regions migrate to that device. Call it
// on every process (an initnode routine); aborts in a CUDA or HIP build.
void CkPersistentSetPeDeviceForTest(int (*fn)());
// For tests only (+region_messages, device regions): the kinds of message
// mode's device copies, and a gate. The steps that follow the completion of
// a copy of a kind in `kinds` (a bit per CkPersistentCopyKind) are held on
// its PE (the copy itself has completed), and the hook is called for each,
// on that PE, with the object whose record the copy belongs to (the origin
// for a source or a get, the owner for a copy into or out of its region).
// A later call releases those of the kinds it leaves out; 0 releases all.
// They then run from the scheduler. Per PE.
enum CkPersistentCopyKind { CkCopyPutSource, CkCopyGetWait, CkCopyOwnerPut, CkCopyOwnerGet, CkCopyGetDst };
void CkPersistentGateCopiesForTest(unsigned kinds);
extern void (*CkPersistentCopyParkedHookForTest)(const CkObjId& obj, int kind);

// CHARM_PERSISTENT_STATS (doc/internals/persistent-family.md, Statistics):
// one quantity's samples on one PE.
struct CkPersistentStat {
  uint64_t n = 0;
  double sum = 0, min = 0, max = 0;
  void add(double v) {
    if (n == 0 || v < min) min = v;
    if (n == 0 || v > max) max = v;
    n++;
    sum += v;
  }
  void merge(const CkPersistentStat& o) {
    if (o.n == 0) return;
    if (n == 0 || o.min < min) min = o.min;
    if (n == 0 || o.max > max) max = o.max;
    n += o.n;
    sum += o.sum;
  }
  double mean() const { return n ? sum / n : 0.0; }
};

// What CHARM_PERSISTENT_STATS records on a PE; times in seconds. Per owner
// migration, on its new PE: the wait for its origins' acknowledgements of the
// access update, and the origin objects updated. Per access update that gave
// an origin entry a new access: the re-attach, on the origin's PE, at its
// first transfer.
struct CkPersistentStats {
  CkPersistentStat ackWait;        // CkPersistentArrived to the last acknowledgement
  CkPersistentStat origins;        // origin objects the access updates went to
  CkPersistentStat reattach;       // the owner's arrival (CkPersistentArrived) to the
                                   // attach of the first transfer, as the two
                                   // processes' CkWallTimer read them
  CkPersistentStat reattachLocal;  // the access update's arrival here to that attach
  void merge(const CkPersistentStats& o) {
    ackWait.merge(o.ackWait);
    origins.merge(o.origins);
    reattach.merge(o.reattach);
    reattachLocal.merge(o.reattachLocal);
  }
};
// For tests and benchmarks: this PE's statistics. Empty when
// CHARM_PERSISTENT_STATS is unset.
CkPersistentStats& CkPersistentStatsHere();

#endif
