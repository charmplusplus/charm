#ifndef CKPERSISTENT_H
#define CKPERSISTENT_H

/* Included by charm++.h (and ckdevicechannel.h); it needs CkCallback,
 * CkArrayIndexBase and PUP::er complete, so include charm++.h rather than this
 * header directly. */

/* Regions, counters and targets: the Charm++ layer of the persistent family
 * (doc/persistent-family-design.md), over Converse's conv-region.h.
 *
 * An owner object registers memory once (a CkRegion, optionally divided into
 * pieces) and a count with an action (a CkCounter). For each origin object it
 * makes a CkTarget naming a piece, a counter or both, and that origin object,
 * which alone may use it, and sends it there. The origin writes into the piece
 * with CkPut (reads with CkGet, or counts without data with CkSignal); each
 * counted transfer lowers the counter by one, and the transfer that brings it
 * to zero runs the counter's action on the owner's PE, a CkCallback (see
 * CkCounter for the message it gets). The owner re-arms the counter for the
 * next round with rearm(n), or the counter re-arms itself
 * (CkCounter::AutoRearm).
 *
 * Owner calls (the constructors, addPiece, target, rearm, destroy) run in the
 * owner object, on its PE: in an entry method or constructor, or for an array
 * element in its ckJustMigrated or ResumeFromSync (in ckAboutToMigrate a
 * destroy not yet complete, a round completed there, or a CkPut or CkGet
 * made there that is still in flight when the element is packed, aborts the
 * migration). A nodegroup's region or
 * counter belongs to the PE that created it, and its owner calls must run on
 * that PE (an entry method of a nodegroup may run on any PE of its node).
 * Origin
 * calls run in the origin object the target was made for: the first use of
 * each copy of a target checks this and attaches to the owner's memory; later
 * transfers check nothing. Origin calls (CkPut, CkGet, CkSignal) and copies of
 * a target run on the origin object's own PE thread, never in a CkLoop or
 * OpenMP helper (error-checking builds abort on a registered copy used on
 * another PE). The check covers copies that arrive by message or
 * migration; a copy handed to another object by a C++ call (a [local] entry
 * method, an [inline] entry method of an array element on the same PE, a
 * pointer) is not checked, and must not be used there. Readiness is
 * the program's: an origin puts into a piece only when the program's logic
 * says the owner no longer needs its previous contents. Misuse aborts.
 *
 * A target travels only as an entry method parameter or through PUP (a
 * member of a pupped object); it must not be copied by bytes (a member of a
 * message class, a PUPbytes struct, an array parameter such as CkTarget ts[n],
 * which is copied with memcpy, or memcpy itself), since a copy refers to its
 * origin's record on its PE; send several as a std::vector<CkTarget>. Such a
 * copy, and one given to an [inline] entry method of an element on the same
 * PE, is not registered in the element.
 *
 * The checks rely on the runtime's record of the running object, which a
 * [threaded] entry method that suspends and resumes keeps only where a thread
 * listener restores it (array elements in builds with load balancing, and
 * groups): make owner calls and first uses before a [threaded] method
 * suspends, or in other entry methods. TRAM (NDMeshStreamer) calls local
 * elements without making them the running object: owner calls and first
 * uses there are not supported.
 *
 * destroy(cb) ends a region or counter: the runtime asks each origin object of
 * its targets to detach, waits for every reply and until every transfer the
 * replies report has landed (for a counter, also every transfer that named it
 * in CkPutOpts::local has completed), and then runs cb, after which the memory
 * of a region may be freed. Call it once no origin will transfer through its
 * targets again; to keep the last round's action, after that action has
 * started (a queued action counts as started when it is queued; see
 * CkCounter). A counter's destroy completes after the regions it counts are
 * destroyed: destroy both, in either order, without waiting for one before
 * the other. Deleting an owner element starts the teardown of its live regions
 * and counters with no callback; if a region uses the element's own memory,
 * destroy it and wait for the callback before deleting the element (or use
 * CkRegion::alloc), since a put still in flight could land in freed memory.
 *
 * A target delivered to its origin object (as an entry method parameter,
 * including a constructor's, or with the object at a migration) is registered
 * there. Deleting an array element that holds targets of live regions or
 * counters is an error, and aborts: at the deletion for a target registered
 * there, or when the owner's destroy reaches the element's home for one never
 * delivered to it. Before deleting an element, wait for the destroy callback
 * of every region and counter whose targets went to it (an owner's destructor
 * may destroy its own). Destroying the whole array (CProxy_CkArray(id).
 * ckDestroy()) detaches its elements' targets, and the owners' destroys stop
 * waiting for them; do not destroy an array whose elements hold targets while
 * any owner can be between its AtSync() and ResumeFromSync(), or before their
 * last transfers have completed (it aborts where the runtime can see it).
 * Under +region_messages a transfer has completed once its .local or .done
 * has fired; a message still in flight from the destroyed array is applied
 * if its region or counter still exists at the owner, and dropped if that has
 * been destroyed, wherever the owner has migrated.
 *
 * A region, counter or target restored from a disk checkpoint aborts when
 * used: tear down before checkpointing, and set up again after a restart.
 * Regions and counters are outside record-replay (+record warns).
 *
 * An array element that owns regions or counters not yet destroyed, or holds
 * attachments made by its targets' first uses, migrates only at a
 * load-balancing step it joined with a blocking AtSync() (not AtSync(0),
 * AtSyncStart(0) or +LBAsync); any other migration of it (migrateMe,
 * ckMigrate) aborts, except under +region_messages (below): destroy first,
 * and set up again after the migration. At
 * the step, its transfers in flight, an action of its counters queued or not
 * started, and the contributions its origins report having issued into it
 * delay its migration until they complete (a warning names a delay that
 * persists); a partly filled round travels with it; a destroy in progress
 * aborts it, and so does, for an owner whose targets other objects hold,
 * ReadyMigrate(false) between its AtSync() and ResumeFromSync();
 * and no object uses its targets or regions until the step's
 * ResumeFromSync. Load-balancing steps resume every PE together by default
 * (regions and counters abort under +LBNoSyncResume). The owner's arrival is
 * counted once every origin object has the new access, so the step resumes no
 * object before that. Every element bound to it joins the step too, with a
 * blocking AtSync(). Until its ResumeFromSync an owner that migrated destroys
 * nothing and is not deleted alone (both abort); the destruction of its whole
 * array there is allowed, and its destroys wait for every origin in another
 * array to have the new access.
 *
 * A quiet step (CkStartQuietStep) counts as such a step for every element,
 * whether or not it uses AtSync: its migrations follow the rules above, and an
 * owner that migrated at it may destroy and be deleted again from the step's
 * done callback on. The program calls it once every write, signal and get has
 * landed, every counter's round has fired and each put's and get's done
 * callback has run. From the call until done, no object writes, reads,
 * signals, destroys or makes a region or counter. Error-checking builds abort
 * such a call on a PE whose quiet step is in flight, and under
 * +region_messages a put, signal or get request by message that reaches its
 * owner during the step.
 *
 * Under +region_messages the targets of an array element's host regions and
 * counters go as messages to the owner element (the manual's "Message Mode";
 * doc/internals/persistent-family.md, Message mode). Such an owner (one with
 * no device region), and an origin that holds no attachment, migrate at any
 * time (migrateMe, ckMigrate, +LBAsync, AtSync by one element); the
 * migration waits while a counter action is pending or queued, a get waits
 * for its reply, or (outside a step) a destroy is in progress. The step rules
 * above for owners whose targets other objects hold (ReadyMigrate(false) in
 * the step, no destroy and no use of their targets before ResumeFromSync) do
 * not apply to them, except the destroy in its unpacking pup (Q36: refused
 * until its arrival completes, at a step or outside one); +LBNoSyncResume
 * still aborts.
 * An origin's targets travel with it and attach again at their first use; the
 * counts of its transfers travel too, so the owners' destroys wait for the
 * transfers it made before it left. A copy in its state of a target whose
 * region or counter was destroyed aborts when used, as it would have before
 * the migration. An owner's regions and counters travel with it (pup each
 * CkRegion and CkCounter member). A region of user memory is
 * registered again by r.reopen(buf) in the owner's pup, after the buffer is
 * unpacked; a region from CkRegion::alloc carries its contents unless they
 * are dead and it was made with CkRegion::SkipDeadContents (see
 * CkRegion::contentsLive), which pup can ask of a region of user
 * memory too. In the destructor of the copy a migration leaves behind,
 * destroy() does nothing.
 * Regions take host or device memory (CkMem); device memory needs a CUDA
 * or HIP build. Layouts are refused. The live contents of a device region
 * from CkRegion::alloc travel as host bytes, copied at the pack and the
 * unpack, and are on the new PE's device before ckJustMigrated; an owner of
 * a device region migrates only to PEs with a device. */

#include "conv-region.h"
#include <cstddef>
#include <stddef.h>
#include <stdint.h>
#include <type_traits>

// The kind of memory a region or a channel's buffer is. Regions take either,
// device memory with the device it is on (as this process numbers them) in a
// CUDA or HIP build; managed memory is refused. CkChannel takes device memory
// only.
enum class CkMem : int { Host = 0, Device = 1 };

class CkCounter;
class CkRegion;
class CkTarget;
class CkEntryOptions;
class CProxyElement_ArrayBase;
class CProxyElement_Group;
class CProxyElement_NodeGroup;
class CProxy_Chare;
class Chare;
struct CkRegionImpl;
struct CkCounterImpl;
struct CkPersistentObj;
struct CkTargetCache;

// The identity of an owner or origin object, as targets and the runtime's
// messages carry it.
struct CkObjId {
  enum Kind : int32_t { None = 0, ArrayElement = 1, GroupBranch = 2, NodeGroupBranch = 3, Chare = 4 };
  int32_t kind;
  int32_t mgr;           // array or group id; a chare's PE
  CmiUInt8 id;           // an owner element's id; a branch's PE; a chare's object
  CmiUInt8 inc;          // an owner's incarnation, unique in the job; 0 for an origin
  CkArrayIndexBase idx;  // an array element's index
};

// The one object that may use a target: an array element proxy (thisProxy[i]),
// a group element proxy (proxy[pe]) or a chare's proxy. A chare is named by
// its own thisProxy, which the chare sends to the owner: the proxy ckNew
// returns, and the CkChareID that ckNew with a CkChareID* fills in, do not
// say which PE the chare is on, and abort here. Nodegroup origins are not supported in phase
// 4: a target made for one aborts.
class CkOrigin {
public:
  CkOrigin(const CProxyElement_ArrayBase& p);
  CkOrigin(const CProxyElement_Group& p);
  CkOrigin(const CProxyElement_NodeGroup& p);
  CkOrigin(const CProxy_Chare& p);
  CkObjId id;
};

// What CkPut and CkGet take beyond the target, the buffer and the size. For a
// target: offset within the piece, and one way to learn when the source (for
// CkGet, the destination) may be used again. For CkChannel: the stream, done
// and tag, as before.
class CkPutOpts {
public:
  CkPutOpts() : stream_(nullptr), done_(CkCallback::ignore), tag_(0), offset_(0), local_(nullptr) {}
  // Within the target's piece; default 0.
  CkPutOpts& offset(size_t o) { offset_ = o; return *this; }
  // A CkCounter of the calling object, lowered by one once the source of a
  // CkPut (the destination of a CkGet) may be used again. The counter's
  // destroy (by destroy(), by assigning over it, or by deleting the object
  // that holds it) waits until every transfer that names it has completed;
  // destroy's callback runs after that. At a load-balancing step its owner's
  // migration waits while one has not; that check can miss a transfer when
  // the counter also receives contributions through targets (the manual's
  // "Migration, Load Balancing and Checkpoints"), so the program must keep
  // the rule: no such transfer in flight when the owner migrates.
  CkPutOpts& local(CkCounter* c) { local_ = c; return *this; }
  // The one-transfer form of local(): cb is invoked on this PE once the
  // source (destination) may be used again. Each holds one of the PE's
  // Converse counters until cb runs; use local() for many at once.
  CkPutOpts& done(const CkCallback& cb) { done_ = cb; return *this; }
  // A cudaStream_t or hipStream_t (hapiStream_t), or void*. A target: the
  // transfer starts after the work queued on the stream, and a put into a
  // device region without one uses the default stream. A source or
  // destination in device memory needs a stream or a device region; a
  // stream into a host region of another process aborts, as does one with an
  // array element's host region under +region_messages (the manual's Message
  // Mode, Streams). CkChannel: the stream that produces the data.
  template <class S> CkPutOpts& stream(S s) {
    static_assert(std::is_pointer<S>::value, "CkPutOpts::stream takes a stream (a pointer)");
    stream_ = (void*)s;
    return *this;
  }
  CkPutOpts& stream(std::nullptr_t) {  // the default stream
    stream_ = nullptr;
    return *this;
  }
  // CkChannel only: the tag the receiver's event carries.
  CkPutOpts& tag(uint64_t t) { tag_ = t; return *this; }
  void* stream_;
  CkCallback done_;
  uint64_t tag_;
  size_t offset_;
  CkCounter* local_;
};

// A count kept on the owner's PE. Each counted CkPut or CkSignal through a
// target with this counter is one contribution; the n-th of a round runs the
// action on this PE (once the scheduler takes the counter's message). An
// action entry method that takes a CkDataMsg* (or a CkMessage*) gets one
// holding the round (a uint32_t, 1 for the first round) with the round as its
// reference number, so SDAG can match rounds: `when halosDone[r](CkDataMsg*
// m)`. An entry method without parameters also runs once per round, but
// carries no round: SDAG cannot match it by reference number. An entry method
// taking other parameters or messages is refused. By default an action that is
// an entry method of an object on this PE runs ahead of every queued entry
// method (inline, in the scheduler entry that handles the round); with opts it
// is queued with their priority, except a callback delivered inline
// (forceInline, or an [inline] entry method), which still runs at once on this
// PE. Other callbacks are sent as they send. A queued action counts as started
// when it is queued: round() counts it, rearm is accepted, and a later destroy
// does not drop it.
class CkCounter {
public:
  enum : int { AutoRearm = 0x1, CheckRounds = 0x2 };
  CkCounter() : impl(nullptr), restored(false) {}
  CkCounter(int n, const CkCallback& action, int flags = 0, const CkEntryOptions* opts = nullptr);
  explicit CkCounter(int n);  // no action: the owner reads value()
  CkCounter(CkCounter&& o) noexcept : impl(o.impl), restored(o.restored) { o.impl = nullptr; o.restored = false; }
  CkCounter& operator=(CkCounter&& o) noexcept;
  CkCounter(const CkCounter&) = delete;
  CkCounter& operator=(const CkCounter&) = delete;
  ~CkCounter();  // a live counter starts its teardown, with no callback

  void rearm(int n);        // legal once the round's action has started
  int value() const;        // contributions still expected; 0 or less once complete
  unsigned round() const;   // rounds whose action has started (or was queued)
  CkTarget target(const CkOrigin& origin) const;  // this counter and no region (CkSignal)
  void destroy(const CkCallback& cb = CkCallback(CkCallback::ignore));
  bool valid() const { return impl != nullptr; }
  void pup(PUP::er& p);

private:
  CkCounterImpl* impl;
  bool restored;
  friend class CkRegion;
  friend struct CkTargetPath;
};

void CkTargetAddRef(CkTargetCache* e);
void CkTargetRelease(CkTargetCache* e);

// Memory of the owner that origins write into (and read from) directly.
class CkRegion {
public:
  // SkipDeadContents (alloc): the region only receives transfers, and its
  // contents are dead once a round has fired and its counters have been
  // re-armed with nothing landed since; a migration then leaves them out
  // (contentsLive()). Without it an alloc region's contents always travel.
  enum : int { SkipDeadContents = 0x1 };
  CkRegion() : impl(nullptr), restored(false) {}
  CkRegion(void* buf, size_t bytes, CkMem kind = CkMem::Host, int device = 0);
  // The simple form: the region and a counter of 1 that re-arms itself and
  // invokes cb after each put through r.target(origin).
  CkRegion(void* buf, size_t bytes, const CkCallback& cb);
  CkRegion(void* buf, size_t bytes, CkMem kind, int device, const CkCallback& cb);
  // The runtime allocates the memory (data() returns it); destroy frees it.
  static CkRegion alloc(size_t bytes, CkMem kind = CkMem::Host, int device = 0, int flags = 0);
  static CkRegion alloc(size_t bytes, int flags) { return alloc(bytes, CkMem::Host, 0, flags); }
  CkRegion(CkRegion&& o) noexcept : impl(o.impl), restored(o.restored) { o.impl = nullptr; o.restored = false; }
  CkRegion& operator=(CkRegion&& o) noexcept;
  CkRegion(const CkRegion&) = delete;
  CkRegion& operator=(const CkRegion&) = delete;
  ~CkRegion();  // a live region starts its teardown, with no callback

  void* data() const;
  size_t size() const;
  int addPiece(size_t offset, size_t bytes);  // 0, 1, ... in the order added
  CkTarget target(int piece, const CkCounter& c, const CkOrigin& origin) const;
  CkTarget target(const CkCounter& c, const CkOrigin& origin) const;  // the whole region, counted by c
  CkTarget target(int piece, const CkOrigin& origin) const;  // a piece whose puts are not counted
  CkTarget target(const CkOrigin& origin) const;  // the simple form: the whole region and its own counter
  // In the owner's pup, after a migration has unpacked the region and the
  // program its buffer (a region of user memory; one from alloc needs none).
  // Does nothing on an empty handle (destroyed before the migration or the
  // checkpoint, or restored from a checkpoint).
  void reopen(void* buf);
  // In the owner's pup at a migration, when packing or sizing: false when the
  // contents are dead, so the buffer need not travel (the new PE's contents
  // are then unspecified): every target of the region names a counter, and
  // each such counter has been re-armed (by rearm, or for AutoRearm by a
  // round) with no contribution since. For a region of user memory the rule applies as is
  // and the pup decides; a region from alloc is dead, and not carried, only
  // if made with SkipDeadContents. True at any other time.
  bool contentsLive() const;
  void destroy(const CkCallback& cb = CkCallback(CkCallback::ignore));
  bool valid() const { return impl != nullptr; }
  void pup(PUP::er& p);

private:
  CkRegionImpl* impl;
  bool restored;
  CkTarget makeTarget(int piece, const CkCounterImpl* c, const CkOrigin& origin, const char* call) const;
};

// A piece, a counter or both of one owner, for one origin object. Plain data:
// copy it, send it as an entry method parameter. Copies inside the origin
// object share its attachment; they count references to it on the origin's
// PE, and must not be copied or destroyed on another PE.
class CkTarget {
public:
  CkTarget();
  CkTarget(const CkTarget& o);
  CkTarget& operator=(const CkTarget& o);
  ~CkTarget() {
    if (cache != nullptr) CkTargetRelease(cache);
  }
  bool valid() const { return conv.magic == CMI_TARGET_MAGIC; }
  size_t capacity() const;  // the piece's bytes; 0 for a counter-only target
  bool hasRegion() const;
  bool hasCounter() const;
  // In the origin object: false from its answer to the count request of the
  // target's owner, migrating between its AtSync() and ResumeFromSync(), until
  // the owner's new access reaches it; a transfer meanwhile can write or read
  // the owner's freed old buffer, or be lost (it aborts in builds with error
  // checking). True otherwise. An array element origin that calls AtSync()
  // uses no target until its ResumeFromSync() and need not check; one between
  // AtSyncStart(1) and AtSyncWait() keeps running and must check.
  bool ready() const;
  // Sends cb once ready() is true: at once if it is; when the target's region
  // or counter is destroyed, then. The callback travels with a migrating origin.
  void whenReady(const CkCallback& cb) const;
  void pup(PUP::er& p);

  enum : uint32_t { kNone = 0xffffffffu };
  enum : uint32_t { SimpleForm = 0x1, RestoredFromCheckpoint = 0x2 };
  // Registers a copy just unpacked in its origin object (ckpersistent.C).
  friend void CkTargetUnpacked(const CkTarget& t);
  friend CkTargetCache* CkTargetRegister(const CkTarget& t, CkPersistentObj* po);

private:
  void copyData(const CkTarget& o);
  CmiTarget conv;
  CkObjId owner;
  CkObjId origin;
  uint32_t regionId;  // kNone for a counter-only target
  int32_t piece;      // CMI_PIECE_ALL for the whole region
  uint32_t counterId; // kNone for a target without a counter
  uint32_t epoch;     // the owner's migrations when conv was made
  uint32_t flags;
  // +region_messages: the priority of the action of the target's counter,
  // which a put or signal by message carries (doc/internals/persistent-family.md,
  // Message mode); prioSet 0: none. A bitvector priority keeps its first 64 bits.
  uint8_t prioSet;
  uint8_t prioQueueing;
  uint16_t prioBits;
  uint32_t prioWords[2];
  mutable CkTargetCache* cache;  // not packed: this object's entry for the target

  friend class CkRegion;
  friend class CkCounter;
  friend void CkPut(const CkTarget&, const void*, size_t, const CkPutOpts&);
  friend void CkPut(const CkTarget&, const void*, size_t);
  friend void CkGet(void*, size_t, const CkTarget&, const CkPutOpts&);
  friend void CkGet(void*, size_t, const CkTarget&);
  friend void CkSignal(const CkTarget&);
  friend CkTargetCache* CkTargetFirstUse(const CkTarget&, const char*);
  friend struct CkTargetPath;
  friend int CkTargetStateForTest(const CkTarget& t, uint32_t* epoch);
};

// Origin calls, in the origin object the target was made for. They return
// once the transfer is issued; misuse aborts.
void CkPut(const CkTarget& t, const void* src, size_t bytes);
void CkPut(const CkTarget& t, const void* src, size_t bytes, const CkPutOpts& opts);
void CkGet(void* dst, size_t bytes, const CkTarget& t);
void CkGet(void* dst, size_t bytes, const CkTarget& t, const CkPutOpts& opts);
void CkSignal(const CkTarget& t);

// Runtime hooks (ckpersistent.C).
class CkLocRec;
class CkMigratable;
void CkPersistentInit(char** argv);
// CkLocMgr::emigrate, first: aborts unless an element that owns live regions
// or counters, or holds attachments, is migrating at a load-balancing step it
// joined with a blocking AtSync, or at a quiet step (atSync,
// CkLocMgr::migratesAtSyncStep);
// under +region_messages, also an owner whose targets all go by messages and
// an origin with no attachment, at any time. At such a step, or for such a
// migration outside one, raises a migration hold of rec while the element has
// transfers, actions, rounds, gets or (outside a step) a destroy in progress
// (emigrate then defers the migration). absent: the arrays whose element of
// rec did not join the step with a blocking AtSync, when that is why atSync is
// false.
void CkPersistentBeforeMigrate(CkLocRec* rec, bool atSync, const int* absent = nullptr, int nAbsent = 0);
// The number of regions and counters not yet destroyed, of attachments
// (targets) held and of destroys in progress, of the objects on this PE; a
// step postpones a rescale request while it is not 0 on some PE.
int CkPersistentLiveCount();
// CkLocMgr::emigrate, after ckAboutToMigrate, before the pack: an owner's
// Converse regions and counters end (CmiCounterMove keeps the counters'
// state for the pack), the element's attachments are detached; aborts for an
// owner with a destroy in progress, and for a transfer, round or action that
// began in ckAboutToMigrate, after CkPersistentBeforeMigrate's hold. True when the arrival is to be
// reported to the balancer only once the owner's origins have acknowledged
// their access updates (CkLocRec::arrivalReportHeld).
bool CkPersistentPack(CkLocRec* rec, bool atSync);
// CkLocMgr::immigrate, after the element's pup, before ckJustMigrated: an
// owner's regions and counters are all here (and regions of user memory
// reopened), or it aborts; its origin objects get their access updates, and
// a held arrival is reported once they have all acknowledged.
void CkPersistentArrived(CkLocRec* rec);
// Before the runtime calls an element's ResumeFromSync: an owner that migrated
// at the step may destroy regions and counters again (Kale's decision Q36).
void CkPersistentResumeFromSync(CkMigratable* elt);
// ~CkLocRec: the element's records lose their location record.
void CkPersistentRecGone(CkLocRec* rec);
// ~ArrayElement, after the element's own destructor (deleted, or migrated
// away): its record leaves the location record, which bound elements keep.
void CkPersistentElementDestroyed(CkMigratable* elt);
// ArrayElement::ckDestroy, before the element is deleted (not at migration):
// aborts if it holds targets of live regions or counters of other objects;
// when its array is destroyed whole, its attachments are detached instead.
void CkPersistentElementDeleted(CkMigratable* elt);
// CkMigratable::ReadyMigrate(false) between a blocking AtSync and its
// ResumeFromSync: aborts if an element of its location record owns live
// regions or counters with origins other than itself (Kale's decision Q63).
void CkPersistentReadyMigrateOff(CkMigratable* elt);
// This PE's quiet step resumes (CkSyncBarrier::resumeClients, before its flag
// clears): the owners that arrived here at the step may destroy and be deleted
// again, as at ResumeFromSync.
void CkPersistentQuietStepResumed();
// A delivery to array element elt during its PE's quiet step
// (CkLocRec::invokeEntry): true for the regions' control entry
// (ckPersistentControl), which the step's migrations need; aborts for
// ckPersistentData, a write still in flight at the call; false otherwise.
bool CkPersistentQuietEntry(int epIdx, const char* elt);
// A load-balancing migration that CkPersistentBeforeMigrate let through is dropped
// without a pack: the counts its owners asked for are let go.
void CkPersistentMigrationDropped(CkLocRec* rec);
// CkArray::ckDestroy, on each PE, after the PE's elements are deleted: destroys
// and arrivals of owners here stop waiting for origins of that array.
void CkPersistentArrayGone(CkArrayID aid);
// Startup, rank 0, after the built-in modules are registered: the ifDeleted
// hooks (CkRegisterIfDeleted) of the control entry, which aborts with its own
// text, and of ckPersistentData, which counts the drop of a put or signal to a
// deleted owner (a get aborts, M120).
void CkPersistentRegister();
// The end of the exit sequence on this PE: handles released later (static
// objects) touch nothing.
void CkPersistentExit();
// ArrayElement::ckPersistentControl: a control message for this element.
void CkPersistentControl(CkMigratable* elt, void* msg);
// ArrayElement::ckPersistentData: under +region_messages, a put, signal or get
// through a target of this element.
void CkPersistentData(CkMigratable* elt, void* msg);
// CkLocMgr::pupElementsFor at a migration, before the element's own pup: an
// int, then the entries it counts. When packing it is called only for an
// element with a record (CkLocRec::persistent); the caller packs 0 otherwise.
void CkPersistentPupElement(PUP::er& p, CkMigratable* elt);
// Around the runtime's calls of an element's methods (ckJustMigrated,
// ckAboutToMigrate, ResumeFromSync, its pup at arrival, its ckDestroy when the
// array is destroyed whole or from ckDestroyLater, ...), made while one of the
// runtime's groups, or no object, is the running object: owner calls and first
// uses there belong to the element. Load-balancer timing is not changed. It is
// a saved pair, not a stack per thread: a [threaded] method that suspends
// inside one may see another set and restored around the suspension, which is
// harmless where the scope's element is the running object itself.
// For the post API (ckrdma.C): the object a call is made for, or null; and a
// description of an object for messages.
Chare* CkPostCurrentObject();
const char* CkDescribeObject(Chare* obj, char* buf, size_t n);

struct CkPersistentScope {
  explicit CkPersistentScope(Chare* el);
  ~CkPersistentScope();
  Chare* prevObj;
  Chare* prevActive;
};

#endif
