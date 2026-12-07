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
 * region, counter or attachment made there, or a destroy not yet complete,
 * aborts the migration until milestone 2 of phase 4). A nodegroup's region or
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
 * its targets to detach, waits for every reply and for every transfer the
 * origins' processes report, and then runs cb, after which the memory of a
 * region may be freed. Call it once no origin will transfer through its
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
 * there; an origin array element that is deleted detaches what it attached
 * and tells each owner of a registered target, whose destroys then do not wait
 * for it. A target made for an element and not delivered to it before the
 * element is deleted (still on its way, or never sent) is not covered: its
 * owner's destroy waits for that element's reply forever (error-checking
 * builds say so after 10 s).
 *
 * A region, counter or target restored from a disk checkpoint aborts when
 * used: tear down before checkpointing, and set up again after a restart.
 * Regions and counters are outside record-replay (+record warns).
 *
 * Until milestone 2 of phase 4, an array element that owns a region or counter
 * not yet destroyed, or holds an attachment made by a target's first use,
 * cannot migrate: the migration aborts. Destroy before migrating (wait for
 * destroy's callback), and set up again after it. An origin with no
 * attachment may migrate; the entries of the targets it registered travel
 * with it, those of destroyed regions and counters included, so a copy in its
 * state of a target whose region or counter was destroyed aborts when used,
 * in this layer, as it would have before the migration.
 * Device memory and layouts are refused. */

#include "conv-region.h"
#include <cstddef>
#include <stddef.h>
#include <stdint.h>
#include <type_traits>

// The kind of memory a region or a channel's buffer is. Regions take host
// memory only until phase 6; CkChannel takes device memory only.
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
// returns, and the CkChareID that ckNew with a CkChareID* fills in, name a
// virtual id, which aborts here. Nodegroup origins are not supported in phase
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
  // CkPut (the destination of a CkGet) may be used again. The counter must
  // not be destroyed until every transfer that names it has completed (its
  // action has run, or its value shows the completions): not by destroy(),
  // not by assigning over it, and not by deleting the object that holds it,
  // whose deletion destroys its counters.
  CkPutOpts& local(CkCounter* c) { local_ = c; return *this; }
  // The one-transfer form of local(): cb is invoked on this PE once the
  // source (destination) may be used again. Each holds one of the PE's
  // Converse counters until cb runs; use local() for many at once.
  CkPutOpts& done(const CkCallback& cb) { done_ = cb; return *this; }
  // The stream that produces device data (CkChannel): a cudaStream_t or
  // hipStream_t (hapiStream_t), or void*.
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
  CkRegion() : impl(nullptr), restored(false) {}
  CkRegion(void* buf, size_t bytes, CkMem kind = CkMem::Host, int device = 0);
  // The simple form: the region and a counter of 1 that re-arms itself and
  // invokes cb after each put through r.target(origin).
  CkRegion(void* buf, size_t bytes, const CkCallback& cb);
  CkRegion(void* buf, size_t bytes, CkMem kind, int device, const CkCallback& cb);
  // The runtime allocates the memory (data() returns it); destroy frees it.
  static CkRegion alloc(size_t bytes, CkMem kind = CkMem::Host, int device = 0);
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
  void reopen(void* buf);  // after a migration (milestone 2 of phase 4)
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
  uint32_t issue;     // the owner's number for this target, increasing (origin records)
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
// CkLocMgr::emigrate: aborts for an element that owns live regions or
// counters or holds an attachment (milestone 1).
void CkPersistentBeforeMigrate(CkLocRec* rec);
// ~CkLocRec: the element's records lose their location record.
void CkPersistentRecGone(CkLocRec* rec);
// ~ArrayElement, after the element's own destructor (deleted, or migrated
// away): its record leaves the location record, which bound elements keep.
void CkPersistentElementDestroyed(CkMigratable* elt);
// ArrayElement::ckDestroy, before the element is deleted (not at migration):
// its attachments are detached and the owners of its targets told.
void CkPersistentElementDeleted(CkMigratable* elt);
// The end of the exit sequence on this PE: handles released later (static
// objects) touch nothing.
void CkPersistentExit();
// ArrayElement::ckPersistentControl: a control message for this element.
void CkPersistentControl(CkMigratable* elt, void* msg);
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
struct CkPersistentScope {
  explicit CkPersistentScope(Chare* el);
  ~CkPersistentScope();
  Chare* prevObj;
  Chare* prevActive;
};

#endif
