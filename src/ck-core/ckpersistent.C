/* Regions, counters and targets: the Charm++ layer (ckpersistent.h).
 * doc/internals/persistent-family.md describes the protocol. */

#include "ckpersistent-impl.h"
#include "ck.h"
#include "qd.h"
#include "register.h"
#include "cksyncbarrier.h"
#if CMK_GPU
#include "hapi.h"  // hapiDevPoolOn
#endif
#if CMK_LBDB_ON
#include "BaseLB.h"
#include "LBManager.h"
#endif
#include <algorithm>
#include <cinttypes>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <string>

namespace {

/****************************** object ids ******************************/

// The same object. An origin's id carries no element id or incarnation, so
// array elements compare by index.
bool sameObj(const CkObjId& a, const CkObjId& b) {
  if (a.kind != b.kind || a.mgr != b.mgr) return false;
  if (a.kind == CkObjId::ArrayElement) return a.idx == b.idx;
  return a.id == b.id;
}

using ObjHash = CkObjIdHash;
using ObjEq = CkObjIdEq;

}  // namespace

size_t CkObjIdHash::operator()(const CkObjId& o) const {
  uint64_t h = ((uint64_t)(uint32_t)o.kind << 32 | (uint32_t)o.mgr) * 0x9e3779b97f4a7c15ull;
  if (o.kind == CkObjId::ArrayElement) {
    for (int i = 0; i < o.idx.nInts; i++) h ^= (uint64_t)(uint32_t)o.idx.index[i] + (h << 6) + (h >> 2);
  } else {
    h ^= o.id + (h << 6) + (h >> 2);
  }
  return (size_t)h;
}

bool CkObjIdEq::operator()(const CkObjId& a, const CkObjId& b) const { return sameObj(a, b); }

size_t CkOriginRecHash::operator()(const CkOriginRec& o) const {
  uint64_t h = ((uint64_t)o.regionId << 32 | o.counterId) * 0x9e3779b97f4a7c15ull;
  h ^= (uint64_t)(uint32_t)o.piece + (h << 6) + (h >> 2);
  return (size_t)(h ^ ObjHash()(o.origin));
}

bool CkOriginRecEq::operator()(const CkOriginRec& a, const CkOriginRec& b) const {
  return a.regionId == b.regionId && a.piece == b.piece && a.counterId == b.counterId &&
         sameObj(a.origin, b.origin);
}

namespace {

/****************************** per-PE state ******************************/

// A destroy waiting for the replies of its origin objects.
using OriginSet = std::unordered_set<CkObjId, ObjHash, ObjEq>;

struct Teardown {
  CkRegionImpl* region;
  CkCounterImpl* counter;
  CkPersistentObj* owner;
  OriginSet waiting;  // origin objects that have not replied
};

// A pooled counter of N = 1 behind CkPutOpts::done.
struct DoneSlot {
  CmiCounter conv;
  CkCallback cb;
};

struct MsgCopy;
struct PersistentPe {
  // +region_messages: message mode's device copies that have completed, whose
  // next steps copyHandler runs; those the test gate holds; whether a
  // copyHandler message is on its way
  std::vector<MsgCopy*> copiesDone, copiesParked;
  unsigned copyGate = 0;  // the kinds held (CkPersistentGateCopiesForTest), a bit each
  bool copyHandlerSent = false;
  // the records of objects that are not array elements, by object
  std::unordered_map<CkObjId, CkPersistentObj*, ObjHash, ObjEq> objs;
  // every record on this PE, by incarnation
  std::unordered_map<CmiUInt8, CkPersistentObj*> byInc;
  uint64_t nextInc = 1;
  // destroys waiting for detach replies, by token
  std::unordered_map<uint64_t, Teardown> teardowns;
  uint64_t nextToken = 1;
  std::vector<DoneSlot*> freeDone;
  // CkPersistentScope: the element the runtime calls, while scopeActive runs
  Chare* scopeObj = nullptr;
  Chare* scopeActive = nullptr;
  // Projections user events (builds with tracing)
  int evPut = -1, evGet = -1, evSignal = -1, evRound = -1;
  bool replayWarned = false;
  CkPersistentMigrationCounts counts{};  // for tests
  CkPersistentStats stats;               // CHARM_PERSISTENT_STATS
  bool heldWatchOn = false;              // heldWatch is scheduled
  std::vector<CkPersistentObj*> stepHeld;  // the records with stepHeld set (CkPersistentObj::stepHeldIdx)
  std::vector<CkPersistentObj*> stepScratch;  // stepHoldPoll's copy of stepHeld
  bool stepPollOn = false;               // stepHoldPoll is scheduled
  double stepPollMs = 0;                 // its next interval
  double stepWarned = -1e9;              // its last warning (none yet: the first comes kStepHoldFirst after the hold)
};

CkpvStaticDeclare(PersistentPe*, persistentPe);
std::atomic<bool> g_exited{false};  // CkPersistentExit
// CHARM_PERSISTENT_STATS, read once at start-up; every statistic is recorded
// behind this flag (doc/internals/persistent-family.md, Statistics)
const bool g_stats = getenv("CHARM_PERSISTENT_STATS") != nullptr;
}  // namespace
void (*CkPersistentCountReplyHookForTest)(const CkObjId& origin, const CkObjId& owner) = nullptr;
void (*CkPersistentDetachReplyHookForTest)(const CkObjId& origin, const CkObjId& owner) = nullptr;
void (*CkPersistentCountRequestHookForTest)(const CkObjId& origin, const CkObjId& owner) = nullptr;
void (*CkPersistentCopyParkedHookForTest)(const CkObjId& obj, int kind) = nullptr;
namespace {
// +persistent_test_no_count_hold: an owner's step migration does not wait for
// contributions in flight (tests show that they reach the case)
bool g_noCountHold = false;
// +region_messages: the targets of array elements' host regions and counters
// go by messages (doc/internals/persistent-family.md, Message mode)
bool g_messages = false;
// The device operations installed in this process (CkPersistentInit, or the
// test hook), or null: then device regions and streams abort.
std::atomic<const CmiDeviceOps*> g_deviceOps{nullptr};

// (a CUDA or HIP build always has them: CkPersistentInit)
const CmiDeviceOps* needDeviceOps(const char* call, const char* what) {
  const CmiDeviceOps* ops = g_deviceOps.load(std::memory_order_acquire);
  if (ops == nullptr) CkAbort("%s: %s: device regions need a CUDA or HIP build [combo P34]\n", call, what);
  return ops;
}
// CkPersistentSetPeDeviceForTest: this PE's device under the mock, or null
int (*g_peDeviceForTest)() = nullptr;
CkpvStaticDeclare(int, persistentCtlHandlerIdx);
CkpvStaticDeclare(int, persistentActionHandlerIdx);
CkpvStaticDeclare(int, persistentDataHandlerIdx);
CkpvStaticDeclare(int, persistentCopyHandlerIdx);

inline PersistentPe& pe() { return *CkpvAccess(persistentPe); }

inline void qdCreate(int n) { CpvAccess(_qd)->create(n); }
inline void qdProcess(int n) { CpvAccess(_qd)->process(n); }

// A step hold of the record with this incarnation is released if its cause
// has cleared (Step holds, below).
void stepHoldRecheck(CmiUInt8 inc);
void dropStepHold(CkPersistentObj* po);

// Converse's quiescence counts (conv-region.h), on the PE thread where they happen.
void qdHook(int created, int processed) {
  if (created) CpvAccess(_qd)->create(created);
  if (processed) CpvAccess(_qd)->process(processed);
}

void objIdOf(Chare* obj, CkObjId& id) {
  memset(&id, 0, sizeof(id));
  if (ArrayElement* ae = dynamic_cast<ArrayElement*>(obj)) {
    id.kind = CkObjId::ArrayElement;
    id.mgr = ((CkGroupID)ae->ckGetArrayID()).idx;
    id.id = ae->getCkLocRec()->getID();
    id.idx = ae->ckGetArrayIndex();
  } else if (IrrGroup* g = dynamic_cast<IrrGroup*>(obj)) {
    // a nodegroup owner is the PE that created the region or counter
    id.kind = g->isNodeGroup() ? CkObjId::NodeGroupBranch : CkObjId::GroupBranch;
    id.mgr = g->ckGetGroupID().idx;
    id.id = (CmiUInt8)CkMyPe();
  } else {
    id.kind = CkObjId::Chare;
    id.mgr = obj->ckGetChareID().onPE;
    id.id = (CmiUInt8)(uintptr_t)obj->ckGetChareID().objPtr;
  }
}

const char* describe(const CkObjId& o, char* buf, size_t n) {
  switch (o.kind) {
    case CkObjId::ArrayElement: {
      int len = snprintf(buf, n, "array %d element (", o.mgr);
      for (int i = 0; i < o.idx.nInts && len < (int)n; i++)
        len += snprintf(buf + len, n - len, i ? ",%d" : "%d", o.idx.index[i]);
      if (len < (int)n) snprintf(buf + len, n - len, ")");
      break;
    }
    case CkObjId::GroupBranch:
      snprintf(buf, n, "group %d branch on PE %d", o.mgr, (int)o.id);
      break;
    case CkObjId::NodeGroupBranch:
      snprintf(buf, n, "nodegroup %d branch (PE or node %d)", o.mgr, (int)o.id);
      break;
    case CkObjId::Chare:
      snprintf(buf, n, "chare %#" PRIx64 " on PE %d", (uint64_t)o.id, o.mgr);
      break;
    default:
      snprintf(buf, n, "no object");
  }
  return buf;
}

/****************************** records ******************************/

CkPersistentObj* newRecord(const CkObjId& id) {
  if (pe().nextInc >= ((CmiUInt8)1 << 40))
    CkAbort("ckpersistent: PE %d made 2^40 records of objects with regions or targets\n", CkMyPe());
  auto* po = new CkPersistentObj();
  po->pe = CkMyPe();
  po->self = id;
  po->self.inc = ((CmiUInt8)CkMyPe() << 40) | pe().nextInc++;
  pe().byInc[po->self.inc] = po;
  return po;
}

CkPersistentObj* recordOfArray(CkLocRec* rec, const CkObjId& id, bool create) {
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next)
    if (po->self.mgr == id.mgr) return po;
  if (!create) return nullptr;
  CkPersistentObj* po = newRecord(id);
  po->rec = rec;
  po->next = rec->persistent;
  rec->persistent = po;
  return po;
}

CkPersistentObj* recordOfOther(const CkObjId& id, bool create) {
  auto& objs = pe().objs;
  auto it = objs.find(id);
  if (it != objs.end()) return it->second;
  if (!create) return nullptr;
  CkPersistentObj* po = newRecord(id);
  po->inTable = true;
  objs[po->self] = po;
  return po;
}

CkPersistentObj* recordOf(Chare* obj, const CkObjId& id, bool create) {
  if (id.kind == CkObjId::ArrayElement) return recordOfArray(obj->getCkLocRec(), id, create);
  return recordOfOther(id, create);
}

// One of the runtime's groups that call an element's methods. (Every Group
// is a reduction manager, so that is not a sign.)
const char* runtimeGroup(Chare* obj) {
  IrrGroup* g = dynamic_cast<IrrGroup*>(obj);
  if (g == nullptr) return nullptr;
  if (g->isLocMgr()) return "location manager";
  if (g->isArrMgr()) return "array manager";
  if (dynamic_cast<CkSyncBarrier*>(g) != nullptr) return "sync barrier";
#if CMK_LBDB_ON
  if (dynamic_cast<LBManager*>(g) != nullptr) return "load balancer manager";
  if (dynamic_cast<BaseLB*>(g) != nullptr) return "load balancer";
#endif
  return nullptr;
}

// The object a call is made for: the running object, or the element the
// runtime is calling (CkPersistentScope). raw: the running object is memory
// whose constructor has not run yet (its parameters are being unpacked), which
// must not be touched.
Chare* currentObject(bool& raw) {
  Chare* a = CkActiveObj();
  raw = false;
  if (pe().scopeObj != nullptr && a == pe().scopeActive) return pe().scopeObj;
  if (a != nullptr && !a->ckInitialized) raw = true;
  return a;
}

// The same, for an owner call or a first use: a runtime group is never an
// owner or origin, and an object not yet constructed is none.
Chare* runningObject(const char* call) {
  Chare* a = CkActiveObj();
  if (pe().scopeObj != nullptr && a == pe().scopeActive) return pe().scopeObj;
  if (a != nullptr && !a->ckInitialized) return nullptr;
  if (a != nullptr) {
    if (const char* g = runtimeGroup(a))
      CkAbort("%s: called while the runtime's %s is the running object; call it from an entry method or "
              "constructor of the owner or origin object, or from an array element's ckJustMigrated, "
              "ckAboutToMigrate or ResumeFromSync\n",
              call, g);
  }
  return a;
}

// The record of the running object, which makes an owner call.
CkPersistentObj* runningRecord(const char* call) {
  Chare* obj = runningObject(call);
  if (obj == nullptr)
    CkAbort("%s: called outside an entry method or constructor of the owner object\n", call);
  CkObjId id;
  objIdOf(obj, id);
  return recordOf(obj, id, true);
}

void releaseHeld(CkPersistentObj* po);

// A record that holds nothing more is freed: an array element's once its
// location record is gone, another object's once it is empty.
void maybeFree(CkPersistentObj* po) {
  if (po->live != 0 || po->handles != 0 || po->pendingDetaches != 0 || po->copies != 0 || !po->teardowns.empty())
    return;
  if (po->inTable) {
    if (!po->used.empty() || !po->origins.empty() || !po->msgGets.empty()) return;
    pe().objs.erase(po->self);
  } else if (po->rec != nullptr) {
    return;
  }
  // a record an owner's migration took out of the table, whose incarnation
  // the owner may hold here again, is not there
  auto it = pe().byInc.find(po->self.inc);
  if (it != pe().byInc.end() && it->second == po) pe().byInc.erase(it);
  releaseHeld(po);
  if (po->stepHeld) dropStepHold(po);  // not expected: the sites that clear rec drop the hold
  delete po;
}

// Owner calls run on the owner's PE in every build, and in the owner object
// in error-checking builds.
void checkOwnerCall(const CkPersistentObj* po, int ownerPe, const char* call) {
  char b[96];
  if (CkMyPe() != ownerPe)
    CkAbort("%s: called on PE %d; the owner, %s, is on PE %d\n", call, CkMyPe(),
            describe(po->self, b, sizeof(b)), ownerPe);
#if CMK_ERROR_CHECKING
  Chare* obj = runningObject(call);
  CkObjId me;
  if (obj != nullptr) objIdOf(obj, me);
  if (obj == nullptr || !sameObj(me, po->self))
    CkAbort("%s: called outside the owner object, %s\n", call, describe(po->self, b, sizeof(b)));
#endif
}

CkTargetKey keyOf(const CkObjId& owner, uint32_t regionId, int32_t piece, uint32_t counterId) {
  CkTargetKey k;
  memset(&k, 0, sizeof(k));
  k.ownerInc = owner.inc;
  k.ownerKind = owner.kind;
  k.ownerMgr = owner.mgr;
  k.ownerId = owner.id;
  k.regionId = regionId;
  k.piece = piece;
  k.counterId = counterId;
  return k;
}

/****************************** control messages ******************************/

// The runtime's messages (doc/internals/persistent-family.md):
// - a detach and an access update, from an owner to an origin object: an
//   expedited array message to ArrayElement::ckPersistentControl, which the
//   location manager routes, or an urgent Converse message to the PE of a
//   group branch or chare;
// - the reply to a detach and the acknowledgement of an update, urgent
//   Converse messages to the owner's PE, where the destroy or the arrival
//   waits (an owner does not migrate while either waits);
// - a release of a region or counter handle dropped on another PE, and a
//   nodegroup's destroy called on another PE of its node, to the owner's PE;
// - at an owner's step migration, a request for an origin object's counts of
//   contributions, sent as a detach is, and its reply, sent as a detach's is
//   (Step holds, contributions in flight); a cancel of the request, sent as
//   the request is, when the migration is dropped without a pack.
// A detach or update that finds its origin element deleted aborts at
// the element's home (CkArray_IfNotThere_abortdeleted). No message goes to an
// element of an array destroyed, or being destroyed, on the sending PE, and one
// that reaches a PE where its array is destroyed is dropped there, as any
// message for a group destroyed on its PE (_lookupGroupAndBufferIfNotThere, ck.C).
enum CtlOp : int32_t {
  OpDetach = 1, OpDetachReply = 2, OpRelease = 4, OpDestroy = 5, OpUpdate = 8, OpUpdateAck = 9,
  OpCountRequest = 10, OpCountReply = 11, OpCountCancel = 12
};

struct CtlHdr {
  int32_t op;
  int32_t ownerPe;    // detach, update, count request: where the reply or acknowledgement goes
  uint64_t token;     // detach and reply: the owner's destroy; update: the owner's new
                      // epoch; release: the record; count request and cancel: the
                      // request's number; count reply: the owner's epoch
  CmiUInt8 ownerInc;  // update, acknowledgement, count request and reply: the owner record
  CkObjId dest;       // detach, update, count request: the receiving object; replies,
                      // acknowledgement: the sender
  CkObjId owner;      // detach, update, count request: the owner, with an element's index
  int32_t n;          // detach, count request: CkTargetKeys that follow; replies:
                      // CkTargetCounts; update: AccessItems
  int32_t aux;        // release: 1 for a region, 2 for a counter; count request and cancel: the owner's epoch
  double t;           // update: the owner's CkWallTimer at its arrival (CHARM_PERSISTENT_STATS), else 0
};

// An access update's entry: a target's key and its owner's new CmiTarget.
struct AccessItem {
  CkTargetKey key;
  CmiTarget conv;
};

void handleDetach(CkPersistentObj* po, const CtlHdr* h, const CkTargetKey* keys);
void handleUpdate(CkPersistentObj* po, const CtlHdr* h, const AccessItem* items);
void handleCountRequest(CkPersistentObj* po, const CtlHdr* h, const CkTargetKey* keys);
void handleCountCancel(CkPersistentObj* po, const CtlHdr* h, const CkTargetKey* keys);

// A detach or update from an owner element to its own targets is
// handled at once, not sent: as a message it could reach the element after its
// deletion and abort there (CkPersistentElementDeleted ends those entries).
inline bool toSelf(const CkPersistentObj* po, const CkObjId& dest) {
  return po->rec != nullptr && dest.kind == CkObjId::ArrayElement && sameObj(dest, po->self);
}

void sendConverse(int destPe, const void* payload, size_t bytes) {
  size_t size = CmiMsgHeaderSizeBytes + bytes;
  char* m = (char*)CmiAlloc(size);
  memcpy(m + CmiMsgHeaderSizeBytes, payload, bytes);
  CmiSetHandler(m, CkpvAccess(persistentCtlHandlerIdx));
  qdCreate(1);  // the handler processes it
  CmiSyncSendAndFreeUrgent(destPe, (int)size, m);
}

// An element of an array destroyed, or being destroyed, on this PE.
inline bool arrayGoneHere(const CkObjId& o) {
  if (o.kind != CkObjId::ArrayElement) return false;
  CkGroupID g;
  g.idx = o.mgr;
  return CkArrayGoneHere(CkArrayID(g));
}

// Message mode: the owner stops waiting for the origins of an array destroyed
// here; their messages still in flight are late wherever the owner is
// (dataLate).
void noteOriginsGone(CkPersistentObj* po) {
  if (g_messages) po->originsGone = true;
}

// An expedited array message to an element's ckPersistentControl. A detach or
// update to an origin aborts at the element's home if the element was deleted
// (deleting it with targets of live regions or counters is an error), and waits
// for an element not there yet (in transit to the PE, which the process's table
// names already); it never creates one. The array goes on every PE; a message
// that reaches a PE where it is gone already is dropped there (ck.C).
void sendToElement(const CkObjId& dest, CkDataMsg* m) {
  if (arrayGoneHere(dest)) {
    delete m;
    return;
  }
  CkGroupID g;
  g.idx = dest.mgr;
  // CkSendMsgArray leaves the envelope's policy as allocated
  CkSetMsgArrayIfNotThere(m, CkArray_IfNotThere_abortdeleted);
  CkSendMsgArray(CkIndex_ArrayElement::ckPersistentControl((CkMessage*)NULL), m, CkArrayID(g), dest.idx.asChild(),
                 CK_MSG_EXPEDITED);
}

void sendToObject(const CkObjId& dest, const void* payload, size_t bytes) {
  switch (dest.kind) {
    case CkObjId::ArrayElement:
      sendToElement(dest, CkDataMsg::buildNew((int)bytes, payload));
      break;
    case CkObjId::GroupBranch:
    case CkObjId::NodeGroupBranch:
      sendConverse((int)dest.id, payload, bytes);
      break;
    case CkObjId::Chare:
      sendConverse(dest.mgr, payload, bytes);
      break;
    default:
      CkAbort("ckpersistent: a control message for no object\n");
  }
}

/****************************** message mode ******************************/

// +region_messages (doc/internals/persistent-family.md, Message mode): every
// target of an array element goes by messages, of its host and its device
// regions alike. Owners that never migrate stay direct.
inline bool msgKind(int32_t ownerKind) { return g_messages && ownerKind == CkObjId::ArrayElement; }

// An owner whose targets go by messages: it may migrate at any time.
inline bool msgOwner(const CkPersistentObj* po) { return msgKind(po->self.kind); }

// A put, signal or get through a target, or a get's reply, after which a
// put's bytes, or the reply's, follow.
enum DataOp : int32_t { OpPut = 1, OpSignal = 2, OpGet = 3, OpGetReply = 4 };
struct DataHdr {
  int32_t op;
  int32_t piece;
  uint32_t regionId;   // kNone: a signal through a counter-only target
  uint32_t counterId;  // kNone: an uncounted put or get
  int32_t replyPe;     // a get: the PE that issued it, where its reply goes
  int32_t pad;
  CmiUInt8 ownerInc;   // the owner record the target names
  uint64_t offset, bytes;
  uint64_t token;      // a get and its reply: the origin's request
  CkObjId origin;      // the origin object (origin.inc: its record, for a reply)
};

// The priority a put or signal by message carries (Q206): its counter's
// action's, from the target (CkTarget::prioSet); bits 0 and queueing 0: none.
struct MsgPrio {
  int queueing = 0;
  int bits = 0;
  const uint32_t* words = nullptr;
};

// One message carries at most this many bytes of a put, or of a get's reply
// (a message's size is an int; 1 KiB for the envelope, the priority and the
// Converse header).
constexpr size_t kMsgMaxBytes = (size_t)INT_MAX - sizeof(DataHdr) - 1024;

void checkMsgBytes(size_t n, const char* call) {
  if (n > kMsgMaxBytes)
    CkAbort("%s: %zu bytes do not fit in one message under +region_messages [combo M121]: one put or get moves at "
            "most %zu bytes there. Split the transfer into several, or run without +region_messages\n",
            call, n, kMsgMaxBytes);
}

CkDataMsg* newDataMsg(const DataHdr& h, const void* data, size_t n, const char* call, const MsgPrio& prio = {}) {
  checkMsgBytes(n, call);
  int len = (int)(sizeof(h) + n);
  CkDataMsg* m = new (&len, prio.bits) CkDataMsg;
  m->length = len;
  if (prio.bits > 0) memcpy(CkPriorityPtr(m), prio.words, UsrToEnv(m)->getPrioBytes());
  if (prio.queueing != 0) CkSetQueueing(m, prio.queueing);
#if CMK_ERROR_CHECKING
  m->checkTag = 0x7ed2beef;  // as CkDataMsg::buildNew
#endif
  memcpy(m->data, &h, sizeof(h));
  if (n > 0) memcpy(m->data + sizeof(h), data, n);
  return m;
}

// To an array element's ckPersistentData: not expedited, so data keeps the
// order and priority of ordinary messages; the location manager forwards it
// to wherever the element is, and its home drops one for an element deleted
// (dataDeleted), since deleting an owner is legal.
void sendData(const CkObjId& dest, CkDataMsg* m) {
  if (arrayGoneHere(dest)) {
    delete m;
    pe().counts.msgDropped++;
    return;
  }
  CkGroupID g;
  g.idx = dest.mgr;
  CkSetMsgArrayIfNotThere(m, CkArray_IfNotThere_abortdeleted);
  CkSendMsgArray(CkIndex_ArrayElement::ckPersistentData((CkMessage*)NULL), m, CkArrayID(g), dest.idx.asChild());
}

// An origin's put, signal or get by message, whose header stagedHdr made:
// sent to the owner.
void sendStaged(const CkObjId& owner, CkDataMsg* m) {
  sendData(owner, m);
  pe().counts.msgSent++;
}

// A get's reply: a Converse message to the PE that issued the get
// (dataHandler). The origin's migration is held until the reply comes (Gets),
// so it is still there, unless it was deleted.
void sendDataConverse(int destPe, const DataHdr& h, const void* data, size_t n) {
  size_t size = CmiMsgHeaderSizeBytes + sizeof(h) + n;
  char* m = (char*)CmiAlloc(size);
  memcpy(m + CmiMsgHeaderSizeBytes, &h, sizeof(h));
  if (n > 0) memcpy(m + CmiMsgHeaderSizeBytes + sizeof(h), data, n);
  CmiSetHandler(m, CkpvAccess(persistentDataHandlerIdx));
  qdCreate(1);  // dataHandler processes it
  CmiSyncSendAndFree(destPe, (int)size, m);
}

void recheckStepHold(CkPersistentObj* po);
CmiCounter doneCounter(const CkCallback& cb);
// Message mode's device copies (below, before the origin calls)
void ownerCopy(CkPersistentObj* po, CkRegionImpl* r, size_t at, const DataHdr* h);
void getDstCopy(CkPersistentObj* po, const CkMsgGet& g, const DataHdr* h);

// At the origin, once a get's destination holds its bytes: the get leaves
// msgGets, and .local's counter or .done's callback completes, from the
// scheduler as a direct get's completion does.
void getComplete(CkPersistentObj* po, decltype(CkPersistentObj::msgGets)::iterator it) {
  const CkMsgGet g = it->second;
  po->msgGets.erase(it);
  if (g.local != nullptr) CmiCounterContribute(g.local->conv, 1);
  else if (g.done.type != CkCallback::ignore && g.done.type != CkCallback::invalid)
    CmiCounterContribute(doneCounter(g.done), 1);
  if (po->stepHeld) recheckStepHold(po);  // a get held its migration
}

// At the origin: a get's reply, to the record it names by incarnation. The
// destination is written, then the get completes (getComplete).
void handleGetReply(CkPersistentObj* po, const DataHdr* h) {
  // none: the origin was deleted, and its gets with it (CkPersistentElementDeleted)
  if (po == nullptr || po->msgGets.count(h->token) == 0) {
    pe().counts.msgDropped++;
    return;
  }
  auto it = po->msgGets.find(h->token);
  const CkMsgGet& g = it->second;
  CkAssert(h->bytes == g.bytes);  // the reply's header is a copy of the request's
  pe().counts.msgReplies++;
  if (g.dstDev >= 0 && g.bytes > 0) return getDstCopy(po, g, h);  // completes at the copy's completion
  if (g.bytes > 0) memcpy(g.dst, h + 1, g.bytes);
  getComplete(po, it);
}

// The owed count of a target's key: its counter's, or its region's for a
// target without a counter; null when that is destroyed.
int64_t* stagedOwedOf(CkPersistentObj* po, const CkOriginRec& k) {
  if (k.counterId != CkTarget::kNone) {
    auto it = po->counters.find(k.counterId);
    return it != po->counters.end() ? &it->second->stagedOwed : nullptr;
  }
  auto it = po->regions.find(k.regionId);
  return it != po->regions.end() ? &it->second->stagedOwed : nullptr;
}

// Message mode: d messages of origin k.origin through target k applied here
// (d > 0) or reported by it (d < 0). The part of the balance below zero is
// owed (stagedOwed), so a destroy waits for exactly the messages the origins
// it asked reported and that have not arrived.
void stagedBalance(CkPersistentObj* po, const CkOriginRec& k, int64_t d) {
  auto it = po->msgBal.try_emplace(k, 0).first;  // no node made when the key is there
  const int64_t before = it->second, after = before + d;
  const int64_t owed = std::max<int64_t>(0, -after) - std::max<int64_t>(0, -before);
  if (owed != 0)
    if (int64_t* o = stagedOwedOf(po, k)) *o += owed;
  if (after == 0) po->msgBal.erase(it);
  else it->second = after;
}

// A destroyed region's or counter's balances (an origin whose report never
// came, deleted with its array) go with it; what a negative one owed leaves
// the counter that still lives.
template <class Match>
void dropBalances(CkPersistentObj* po, Match match) {
  for (auto it = po->msgBal.begin(); it != po->msgBal.end();) {
    if (!match(it->first)) {
      ++it;
      continue;
    }
    if (it->second < 0)
      if (int64_t* o = stagedOwedOf(po, it->first)) *o += it->second;
    it = po->msgBal.erase(it);
  }
}

// A message for a region or counter that is not here, or whose Converse
// destroy has begun: one from an origin whose array is destroyed here, or
// from any origin once the owner stopped waiting for a destroyed array's
// origins (originsGone, which keeps no array ids), is dropped; any other is a
// runtime error.
void dataLate(const CkPersistentObj* po, const DataHdr* h, const char* what, uint32_t id) {
  if (arrayGoneHere(h->origin) || po->originsGone) {
    pe().counts.msgDropped++;
    return;
  }
  char b[96], o[96];
  CkAbort("ckpersistent: a message from %s for %s %u of %s, which is destroyed (+region_messages)\n",
          describe(h->origin, o, sizeof(o)), what, id, describe(po->self, b, sizeof(b)));
}

// A get whose owner element was deleted, or whose array was destroyed,
// before the get was answered: its reply may never come, and the origin's
// destination would stay unwritten (M120, Q207).
[[noreturn]] void getUnanswered(const CkObjId& origin, const char* how) {
  char b[96];
  CkAbort("CkGet: by %s, through a target of an array element %s (+region_messages) [combo M120]: the get may "
          "never be answered. Delete an owner, or destroy its array, only after the destroy callbacks of its "
          "regions, which wait for the gets issued before the destroy\n",
          describe(origin, b, sizeof(b)), how);
}

// At the element's home.
[[noreturn]] void getToDeleted(const DataHdr* h) { getUnanswered(h->origin, "deleted before the get reached it"); }

// At the owner, once a put's bytes are in the region or a get's reply is
// sent: a counted put or a signal contributes to the counter c
// (CmiCounterContribute, whose round fires from the scheduler), and the
// message is counted in its origin's balance.
void ownerApply(CkPersistentObj* po, CkCounterImpl* c, const DataHdr& h) {
  pe().counts.msgApplied++;
  if (h.op != OpGet) {
    if (c != nullptr && c->convDestroying) {
      pe().counts.msgToDestroying++;
    } else if (c != nullptr) {
      c->stagedHere++;
      CmiCounterContribute(c->conv, 1);
    }
  }
  stagedBalance(po, CkOriginRec{h.origin, h.regionId, h.piece, h.counterId}, 1);
  if (po->stepHeld) recheckStepHold(po);
}

// At the owner: a put, signal or get. The region and the piece are found by
// id, wherever the owner is now, and the bounds checked against the piece;
// then the bytes are copied (ownerApply).
void handleOwnerData(CkPersistentObj* po, const DataHdr* h) {
  char b[96];
  if (po == nullptr || po->self.inc != h->ownerInc) {  // an earlier owner at this index, deleted
    if (h->op == OpGet)
      getUnanswered(h->origin, "deleted, and a new element made at its index, before the get reached it");
    pe().counts.msgDropped++;
    return;
  }
  CkRegionImpl* r = nullptr;
  CkCounterImpl* c = nullptr;
  if (h->regionId != CkTarget::kNone) {
    auto it = po->regions.find(h->regionId);
    if (it == po->regions.end() || it->second->convPending > 0) return dataLate(po, h, "region", h->regionId);
    r = it->second;
    CkAssert(r->base != nullptr);
  }
  // A counter whose Converse destroy has begun still takes a message through
  // a region not yet destroyed: Converse keeps the counter until the regions
  // paired with it are destroyed (makeTarget; sendUpdates at each arrival),
  // and the message, applied without its contribution, lowers what that
  // region's destroy waits for. A counter-only target's message is late.
  if (h->counterId != CkTarget::kNone) {
    auto it = po->counters.find(h->counterId);
    if (it != po->counters.end() && (!it->second->convDestroying || r != nullptr)) c = it->second;
    else if (h->op != OpGet) return dataLate(po, h, "counter", h->counterId);
  }
  size_t off = 0, len = 0;
  if (r != nullptr) {
    len = r->bytes;
    if (h->piece != CMI_PIECE_ALL) {
      if (h->piece < 0 || (size_t)h->piece >= r->pieces.size())
        CkAbort("ckpersistent: a message for piece %d of region %u of %s, which has %zu pieces\n", h->piece,
                h->regionId, describe(po->self, b, sizeof(b)), r->pieces.size());
      off = r->pieces[h->piece].first;
      len = r->pieces[h->piece].second;
    }
    if (h->bytes > len || h->offset > len - h->bytes)
      CkAbort("ckpersistent: a message of %" PRIu64 " bytes at offset %" PRIu64 " past its piece of %zu bytes, of %s\n",
              h->bytes, h->offset, len, describe(po->self, b, sizeof(b)));
  }
  // a device region's bytes are copied on its device's runtime stream, and
  // the message applied at the copy's completion
  if (r != nullptr && r->kind == CkMem::Device && h->op != OpSignal && h->bytes > 0)
    return ownerCopy(po, r, off + h->offset, h);
  if (h->op == OpGet) {
    DataHdr a = *h;
    a.op = OpGetReply;
    sendDataConverse(h->replyPe, a, (const char*)r->base + off + h->offset, h->bytes);
  } else if (h->op == OpPut && h->bytes > 0) {
    memcpy((char*)r->base + off + h->offset, h + 1, h->bytes);
  }
  ownerApply(po, c, *h);
}

// Converse handler: a get's reply, on the PE that issued the get.
void dataHandler(void* msg) {
  qdProcess(1);
  auto* h = reinterpret_cast<const DataHdr*>((char*)msg + CmiMsgHeaderSizeBytes);
  auto it = pe().byInc.find(h->origin.inc);
  handleGetReply(it != pe().byInc.end() ? it->second : nullptr, h);
  CmiFree(msg);
}

// The ifDeleted hook of ckPersistentData: the element's home knows it was
// deleted. A put or signal is dropped (CkArray::abortDeleted frees it on return).
void dataDeleted(void* msg) {
  const DataHdr* h = static_cast<const DataHdr*>(static_cast<CkDataMsg*>(msg)->getData());
  if (h->op == OpGet) getToDeleted(h);
  pe().counts.msgDropped++;
}

void sendCounts(int op, int destPe, uint64_t token, CmiUInt8 ownerInc, const CkObjId& from,
                const std::vector<CkTargetCount>& counts) {
  CtlHdr h;
  memset(&h, 0, sizeof(h));
  h.op = op;
  h.token = token;
  h.ownerInc = ownerInc;
  h.dest = from;
  h.n = (int32_t)counts.size();
  std::vector<char> buf(sizeof(h) + counts.size() * sizeof(CkTargetCount));
  memcpy(buf.data(), &h, sizeof(h));
  if (!counts.empty()) memcpy(buf.data() + sizeof(h), counts.data(), counts.size() * sizeof(CkTargetCount));
  sendConverse(destPe, buf.data(), buf.size());
}

// Sends one detach to each origin object of the owner's records that `match`
// selects, removes those records, and returns the objects. An element of an
// array destroyed on this PE gets none and is not waited for: its array's
// destruction detached its handles (CkPersistentElementDeleted).
template <class Match>
OriginSet sendDetaches(CkPersistentObj* po, uint64_t token, int ownerPe, Match match) {
  std::unordered_map<CkObjId, std::vector<CkTargetKey>, ObjHash, ObjEq> byObj;
  auto& o = po->origins;
  for (auto it = o.begin(); it != o.end();) {
    if (match(*it)) {
      if (!arrayGoneHere(it->origin))
        byObj[it->origin].push_back(keyOf(po->self, it->regionId, it->piece, it->counterId));
      else if (it->origin.kind == CkObjId::ArrayElement)
        noteOriginsGone(po);
      it = o.erase(it);
    } else {
      ++it;
    }
  }
  OriginSet sent;
  std::vector<char> buf;
  for (auto& kv : byObj) {
    sent.insert(kv.first);
    CtlHdr h;
    memset(&h, 0, sizeof(h));
    h.op = OpDetach;
    h.ownerPe = ownerPe;
    h.token = token;
    h.owner = po->self;  // for the abort if the origin was deleted
    h.dest = kv.first;
    h.n = (int32_t)kv.second.size();
    buf.resize(sizeof(h) + kv.second.size() * sizeof(CkTargetKey));
    memcpy(buf.data(), &h, sizeof(h));
    memcpy(buf.data() + sizeof(h), kv.second.data(), kv.second.size() * sizeof(CkTargetKey));
    if (toSelf(po, h.dest))
      handleDetach(po, reinterpret_cast<const CtlHdr*>(buf.data()),
                   reinterpret_cast<const CkTargetKey*>(buf.data() + sizeof(h)));
    else
      sendToObject(h.dest, buf.data(), buf.size());
  }
  return sent;
}

// The counts origin `from` reports, by counter or, for puts without a
// counter, by region; a destroy waits on them. Its messages are owed per
// origin and target (stagedBalance), while the target's region (or counter,
// without a region) exists: a destroyed one's balances were dropped, and ids
// are never reused, so a report that comes later (an origin deleted with its
// array) owes nothing.
bool balanceLive(const CkPersistentObj* po, const CkTargetKey& k) {
  return k.regionId != CkTarget::kNone ? po->regions.count(k.regionId) > 0 : po->counters.count(k.counterId) > 0;
}

void applyCounts(CkPersistentObj* po, const CkObjId& from, const CkTargetCount* c, int n) {
  for (int i = 0; i < n; i++) {
    if (c[i].staged > 0 && balanceLive(po, c[i].key))
      stagedBalance(po, CkOriginRec{from, c[i].key.regionId, c[i].key.piece, c[i].key.counterId},
                    -(int64_t)c[i].staged);
    if (c[i].key.counterId != CkTarget::kNone) {
      auto it = po->counters.find(c[i].key.counterId);
      if (it == po->counters.end()) continue;
      it->second->expected += c[i].issued;
    } else {
      auto it = po->regions.find(c[i].key.regionId);
      if (it == po->regions.end()) continue;
      it->second->expectedUncounted += c[i].issued;
    }
  }
}

/****************************** owner: teardown ******************************/

void deleteCounterImpl(CkCounterImpl* c) {
  delete c->prio;
  delete c;
}

void deleteRegionImpl(CkRegionImpl* r) {
  if (r->own) deleteCounterImpl(r->own);
  free(r->packed);
  delete r;
}

void regionConvDone(void* arg) {
  auto* r = static_cast<CkRegionImpl*>(arg);
  if (--r->convPending > 0) return;
  CkPersistentObj* po = r->obj;
  r->state = CkPersistentState::Destroyed;
  r->obj = nullptr;
  po->regions.erase(r->id);
  po->live--;
  const uint32_t rid = r->id;
  dropBalances(po, [rid](const CkOriginRec& k) { return k.regionId == rid; });
  if (r->own) {
    r->own->state = CkPersistentState::Destroyed;
    r->own->obj = nullptr;
    po->counters.erase(r->own->id);
    po->live--;
  }
  if (po->stepHeld) recheckStepHold(po);  // a migration outside a step waited for it
  maybeFree(po);
  CkCallback cb = r->destroyCb;
  if (r->handleGone) deleteRegionImpl(r);
  cb.send();
  qdProcess(1);  // the destroy, counted when it started
}

// The transfers the origin objects reported (applyCounts) have landed:
// contributions by the counter's landed count (which also counts the
// completions of transfers that named the counter in .local), puts without a
// counter by the region's. The origins' counts travel with them, so this
// covers transfers made from a process an origin has left, whose registration
// may not have reached this PE, which Converse's destroy cannot wait for; and
// .local completions, which no notice reports.
// Under +region_messages the messages reported and not yet applied
// (stagedOwed, per origin: stagedBalance) are counted apart (Message mode):
// none is owed, or none will come, since they go to the owner element and one
// deleted drops them (its record has lost its location record).
// CmiCounterLanded counts their contributions too (stagedHere).
inline bool stagedDone(int64_t owed, const CkPersistentObj* po) {
  return owed <= 0 || po == nullptr || po->rec == nullptr;
}

// The counter's landed count without the contributions of messages applied
// here (stagedHere): what direct transfers and .local completions landed.
inline int64_t directLanded(const CkCounterImpl* c) { return CmiCounterLanded(c->conv) - c->stagedHere; }

bool counterLanded(const CkCounterImpl* c) {
  return directLanded(c) >= (int64_t)(c->expected + c->localIssued) &&
         stagedDone(c->stagedOwed, c->obj);
}

bool regionLanded(const CkRegionImpl* r) {
  if (r->msgCopies > 0) return false;  // also for a deleted owner: the copies write or read r
  if (CmiRegionLandedUncounted(r->conv) < r->expectedUncounted ||
      !stagedDone(r->stagedOwed, r->obj))
    return false;
  for (uint32_t id : r->counterIds) {
    auto it = r->obj->counters.find(id);
    if (it != r->obj->counters.end() && !counterLanded(it->second)) return false;
  }
  return true;
}

void counterConvDone(void* arg);

// The counter's reported transfers have landed: Converse's destroy, which
// completes after the destroys of the regions paired with it.
void counterConvDestroy(CkCounterImpl* c) {
  c->convDestroying = true;
  CmiCounterDestroy(c->conv, 0, counterConvDone, c);
}

void regionConvDestroy(CkRegionImpl* r) {
  r->convPending = r->own ? 2 : 1;
  CmiRegionDestroy(r->conv, 0, regionConvDone, r);
  if (r->own) {
    r->own->state = CkPersistentState::Destroying;
    r->own->convDestroying = true;
    CmiCounterDestroy(r->own->conv, 0, regionConvDone, r);
  }
}

// A destroy whose reported transfers have not all landed looks again every
// 50 us; they land at poll time, on threads that know nothing of it.
struct LandWait {
  CkRegionImpl* r;  // or
  CkCounterImpl* c;
  double t0;
  bool reported;
};

void landWaitPoll(void* arg, double) {
  auto* w = static_cast<LandWait*>(arg);
  if (w->r ? regionLanded(w->r) : counterLanded(w->c)) {
    if (w->r) regionConvDestroy(w->r);
    else counterConvDestroy(w->c);
    delete w;
    return;
  }
  if (!w->reported && CkWallTimer() - w->t0 > 30.0) {
    w->reported = true;
    char b[96];
    if (w->r)
      CkPrintf("ckpersistent: PE %d: a destroy of a region of %s still waits after 30 s for the transfers its "
               "origins reported to land (puts without a counter: %" PRIu64 " of %" PRIu64 "; by message: %" PRId64
               " not yet applied; device copies of messages in flight: %d)\n",
               CkMyPe(), describe(w->r->owner, b, sizeof(b)), (uint64_t)CmiRegionLandedUncounted(w->r->conv),
               w->r->expectedUncounted, w->r->stagedOwed, w->r->msgCopies);
    else
      CkPrintf("ckpersistent: PE %d: a destroy of a counter of %s still waits after 30 s for the contributions "
               "its origins reported, and the completions of transfers that named it in .local, to land (%" PRId64
               " of %" PRIu64 ", of which %" PRIu64 " .local; by message: %" PRId64 " not yet applied)\n",
               CkMyPe(), describe(w->c->owner, b, sizeof(b)),
               directLanded(w->c), w->c->expected + w->c->localIssued,
               w->c->localIssued, w->c->stagedOwed);
  }
  CcdCallFnAfter(landWaitPoll, w, 0.05);
}

// Every origin object has replied: once what they reported has landed,
// Converse's destroy, which also waits for the transfers the notices of the
// processes it knows report.
void regionDetached(CkRegionImpl* r) {
  if (regionLanded(r)) regionConvDestroy(r);
  else CcdCallFnAfter(landWaitPoll, new LandWait{r, nullptr, CkWallTimer(), false}, 0.05);
}

void counterConvDone(void* arg) {
  auto* c = static_cast<CkCounterImpl*>(arg);
  CkPersistentObj* po = c->obj;
  c->state = CkPersistentState::Destroyed;
  c->obj = nullptr;
  po->counters.erase(c->id);
  po->live--;
  const uint32_t cid = c->id;
  dropBalances(po, [cid](const CkOriginRec& k) { return k.regionId == CkTarget::kNone && k.counterId == cid; });
  if (po->stepHeld) recheckStepHold(po);  // a migration outside a step waited for it
  maybeFree(po);
  CkCallback cb = c->destroyCb;
  if (c->handleGone) deleteCounterImpl(c);
  cb.send();
  qdProcess(1);
}

void counterDetached(CkCounterImpl* c) {
  if (counterLanded(c)) {
    counterConvDestroy(c);
    return;
  }
  // for tests: the wait includes .local completions not yet landed
  if (c->localIssued > 0 && directLanded(c) < (int64_t)(c->expected + c->localIssued))
    pe().counts.localHeld++;
  CcdCallFnAfter(landWaitPoll, new LandWait{nullptr, c, CkWallTimer(), false}, 0.05);
}

#if CMK_ERROR_CHECKING
// A destroy still waiting after 10 s says for whom (a reply that cannot come,
// for example from a bound element deleted with a target it never used).
void teardownWatch(void* arg, double) {
  auto it = pe().teardowns.find((uint64_t)(uintptr_t)arg);
  if (it == pe().teardowns.end()) return;
  char b[96], o[96];
  CkPrintf("ckpersistent: PE %d: a destroy of %s still waits after 10 s for %zu origin objects:", CkMyPe(),
           describe(it->second.owner->self, o, sizeof(o)), it->second.waiting.size());
  for (const CkObjId& w : it->second.waiting) CkPrintf(" %s;", describe(w, b, sizeof(b)));
  CkPrintf("\n");
}
#endif

// Registers a destroy that waits for `waiting`, or finishes it at once.
void startTeardown(CkPersistentObj* po, CkRegionImpl* r, CkCounterImpl* c, uint64_t token,
                   OriginSet&& waiting) {
  if (waiting.empty()) {
    if (r) regionDetached(r); else counterDetached(c);
    return;
  }
  Teardown& td = pe().teardowns[token];
  td.region = r;
  td.counter = c;
  td.owner = po;
  td.waiting = std::move(waiting);
  po->teardowns.push_back(token);
#if CMK_ERROR_CHECKING
  CcdCallFnAfter(teardownWatch, (void*)(uintptr_t)token, 10000.0);
#endif
}

void finishTeardown(uint64_t token) {
  auto it = pe().teardowns.find(token);
  Teardown td = it->second;
  pe().teardowns.erase(it);
  auto& t = td.owner->teardowns;
  t.erase(std::find(t.begin(), t.end(), token));
  if (td.region) regionDetached(td.region); else counterDetached(td.counter);
}


void regionSendDetaches(CkRegionImpl* r) {
  const uint32_t id = r->id;
  startTeardown(r->obj, r, nullptr, r->token,
                sendDetaches(r->obj, r->token, r->ownerPe, [id](const CkOriginRec& o) { return o.regionId == id; }));
}

void counterSendDetaches(CkCounterImpl* c) {
  const uint32_t id = c->id;
  startTeardown(c->obj, nullptr, c, c->token, sendDetaches(c->obj, c->token, c->ownerPe, [id](const CkOriginRec& o) {
                  return o.regionId == CkTarget::kNone && o.counterId == id;
                }));
}

void armHeldWatch();

// A destroy while the owner's access updates are not all acknowledged (the
// destruction of the array of an owner that has just migrated), or its count
// requests not all answered (an owner deleted while its migration is held),
// sends its detaches once they are, so that no detach reaches an origin
// before its update or request (doc/internals/persistent-family.md, Owner
// migration).
inline bool detachesWait(const CkPersistentObj* po) {
  return !po->acksWaiting.empty() || !po->countsWaiting.empty();
}

// The destroy waits (detachesWait); heldWatch reports the wait.
void deferDestroy(CkPersistentObj* po, CkRegionImpl* r, CkCounterImpl* c) {
  if (po->deferredDestroys.empty() && po->acksWaiting.empty()) {  // count replies: the wait starts now
    po->heldSince = CkWallTimer();
    po->heldWarned = 0;
  }
  po->deferredDestroys.emplace_back(r, c);
  pe().counts.deferredDestroys++;
  armHeldWatch();
}

void regionStartDestroy(CkRegionImpl* r, const CkCallback& cb) {
  r->state = CkPersistentState::Destroying;
  if (r->own) r->own->state = CkPersistentState::Destroying;
  r->destroyCb = cb;
  qdCreate(1);
  r->token = pe().nextToken++;
  if (detachesWait(r->obj)) {
    deferDestroy(r->obj, r, nullptr);
    return;
  }
  regionSendDetaches(r);
}

void counterStartDestroy(CkCounterImpl* c, const CkCallback& cb) {
  c->state = CkPersistentState::Destroying;
  c->destroyCb = cb;
  qdCreate(1);
  c->token = pe().nextToken++;
  if (detachesWait(c->obj)) {
    deferDestroy(c->obj, nullptr, c);
    return;
  }
  counterSendDetaches(c);
}

// The owner's last acknowledgement or count reply has come: the destroys that
// waited for it. May free the record.
void startDeferredDestroys(CkPersistentObj* po) {
  if (detachesWait(po)) return;
  std::vector<std::pair<CkRegionImpl*, CkCounterImpl*>> d;
  d.swap(po->deferredDestroys);
  for (auto& rc : d) {
    if (rc.first) regionSendDetaches(rc.first);
    else counterSendDetaches(rc.second);
  }
}

// Kale's decision Q36: an owner that migrated at a load-balancing step makes
// no destroy from its unpacking pup (arrived; until CkPersistentArrived, so
// also while its zero-copy pup data is in flight) to its ResumeFromSync
// (stepArrived). Its deletion clears stepArrived. An owner in message mode
// (msgOwner) has no such window after CkPersistentArrived (no access update),
// but is refused until then too, at a step or outside one: in its unpacking
// pup, or in an [inline] or [local] call while its pup_buffer data is still
// being fetched (multi-process only). A counter destroyed there would
// complete its Converse destroy at once, and the pairing at the arrival
// (sendUpdates) would read it.
void checkNotArriving(const CkPersistentObj* po, const char* call) {
  if (!po->stepArrived && !po->arrived) return;
  char b[96];
  if (po->arrived && msgOwner(po))
    CkAbort("%s: %s is arriving at its new PE by a migration and its arrival has not completed. Under "
            "+region_messages an owner destroys no region or counter, and releases no live handle, before its "
            "arrival completed (in its unpacking pup, or in an [inline] or [local] call while its pup_buffer data "
            "is still being fetched), at a load-balancing step or outside one (Q36) [combo P3]: its arrival pairs "
            "each region again with the counters it names. Destroy before the migration, or from ckJustMigrated "
            "on. An owner deleted before its arrival completed (its array destroyed while its zero-copy pup data "
            "was in flight) reaches this too\n",
            call, describe(po->self, b, sizeof(b)));
  CkAbort("%s: %s migrated at a load-balancing step and has not reached its ResumeFromSync. An owner destroys no "
          "region or counter between its arrival at the step and its ResumeFromSync, its pup and ckJustMigrated "
          "included (Q36) [combo M4]: destroy before AtSync, or from ResumeFromSync on. A destroy another object "
          "asks for meanwhile waits in the owner until its ResumeFromSync (for example, set a flag and destroy "
          "there). An owner deleted before its arrival completed (its array destroyed while its zero-copy pup "
          "data was in flight) reaches this too\n",
          call, describe(po->self, b, sizeof(b)));
}

// A reply that answers no waiting destroy (the origin's array was destroyed on
// this PE meanwhile, CkPersistentArrayGone) is dropped.
void handleReply(const CtlHdr* h, const CkTargetCount* counts) {
  auto it = pe().teardowns.find(h->token);
  if (it == pe().teardowns.end() || it->second.waiting.erase(h->dest) == 0) return;
  applyCounts(it->second.owner, h->dest, counts, h->n);
  if (it->second.waiting.empty()) finishTeardown(h->token);
}

/****************************** origin: detach ******************************/

// A reply to the owner: to a destroy's detach, or to a count request at the
// owner's step migration.
struct DetachCtx {
  CkPersistentObj* po;
  int32_t op;          // OpDetachReply or OpCountReply
  int ownerPe;
  uint64_t token;      // the destroy's token, or the owner's epoch
  CmiUInt8 ownerInc;   // count reply: the owner's record
  CkObjId owner;       // count reply: for the test hook
  std::vector<CkTargetCount> counts;
  int inFlight;        // the handles' transfers in flight at the detach (heldBy)
};

void sendReply(const DetachCtx& c) {
  sendCounts(c.op, c.ownerPe, c.token, c.ownerInc, c.po->self, c.counts);
  if (c.op == OpCountReply && CkPersistentCountReplyHookForTest) CkPersistentCountReplyHookForTest(c.po->self, c.owner);
  if (c.op == OpDetachReply && CkPersistentDetachReplyHookForTest) CkPersistentDetachReplyHookForTest(c.po->self, c.owner);
}

void detachDone(void* arg) {
  auto* ctx = static_cast<DetachCtx*>(arg);
  sendReply(*ctx);
  if (ctx->op == OpCountReply) pe().counts.repliesDeferred++;
  ctx->po->pendingDetaches--;
  ctx->po->detachInFlight -= ctx->inFlight;
  maybeFree(ctx->po);
  delete ctx;
  qdProcess(1);  // the pending callback, counted at the detach
}

// Detaches the handles and sends the reply: at once, or from detachDone once
// the owner has applied this process's detach. A destroy's reply waits for
// that whenever handles were detached; a count reply only while a transfer
// through them is in flight, which the detach notice waits for (a get reads
// the owner's memory until its data is here), so the owner, held until every
// reply comes, is not packed under it.
void detachAndReply(DetachCtx&& c, std::vector<CmiAttachment>& handles) {
  int inFlight = 0;
  for (CmiAttachment a : handles) inFlight += CmiAttachmentInFlight(a);
  if (handles.empty() || (c.op == OpCountReply && inFlight == 0)) {
    if (!handles.empty()) CmiDetachTargets(handles.data(), (int)handles.size(), nullptr, nullptr);
    sendReply(c);
    return;
  }
  // their sources are read until the notice goes; the handles cannot be asked
  // after the detach, so the pack counts these until detachDone
  c.inFlight = inFlight;
  c.po->detachInFlight += inFlight;
  qdCreate(1);
  c.po->pendingDetaches++;
  auto* ctx = new DetachCtx(std::move(c));
  CmiDetachTargets(handles.data(), (int)handles.size(), detachDone, ctx);
}

// Handles detached with no reply to send (CkPersistentElementDeleted): counted
// for quiescence, and the record kept, until the owners have applied this
// process's detach.
void localDetachDone(void* arg) {
  auto* po = static_cast<CkPersistentObj*>(arg);
  po->pendingDetaches--;
  maybeFree(po);
  qdProcess(1);  // counted in detachLocally
}

void detachLocally(CkPersistentObj* po, std::vector<CmiAttachment>& handles) {
  if (handles.empty()) return;
  qdCreate(1);
  po->pendingDetaches++;
  CmiDetachTargets(handles.data(), (int)handles.size(), localDetachDone, po);
}

CkTargetCache* newEntry(CkPersistentObj* po, const CkTargetKey& key, bool& created) {
  auto ins = po->used.emplace(key, CkTargetCache());
  created = ins.second;
  CkTargetCache* e = &ins.first->second;
  if (created) {
    memset(&e->conv, 0, sizeof(e->conv));
    e->obj = po;
    e->key = key;
  }
  return e;
}

// The entry's handle, if it has one, goes to `handles`; it attaches again at
// its next use.
void takeHandle(CkPersistentObj* po, CkTargetCache& e, std::vector<CmiAttachment>& handles) {
  if (e.state != CkTargetCache::Attached) return;
  handles.push_back(e.handle);
  e.handle = nullptr;
  e.state = CkTargetCache::Unattached;
  po->handles--;
}

// An entry ends: its handle (if any) goes to `handles`, its counts to `out`;
// it stays as long as copies of its target refer to it.
template <class It>
It endEntry(CkPersistentObj* po, It it, std::vector<CmiAttachment>& handles, std::vector<CkTargetCount>& out) {
  CkTargetCache& e = it->second;
  takeHandle(po, e, handles);
  out.push_back(CkTargetCount{e.key, e.issued, e.staged});
  e.issued = e.staged = 0;
  e.state = CkTargetCache::Destroyed;
  // whenReady callbacks go now: a transfer through the target would abort
  std::unique_ptr<std::vector<CkCallback>> cbs = std::move(e.readyCbs);
  It next = e.refs == 0 ? po->used.erase(it) : ++it;
  if (cbs)
    for (CkCallback& cb : *cbs) cb.send();
  return next;
}

// The owner destroyed the region or counter of these targets: they end here,
// and the reply goes at once, or once the owner has applied this process's
// detach of handles.
void handleDetach(CkPersistentObj* po, const CtlHdr* h, const CkTargetKey* keys) {
  std::vector<CmiAttachment> handles;
  DetachCtx c{po, OpDetachReply, h->ownerPe, h->token, 0, h->owner, {}, 0};
  for (int i = 0; i < h->n; i++) {
    auto it = po->used.find(keys[i]);
    if (it == po->used.end()) {
      c.counts.push_back(CkTargetCount{keys[i], 0, 0});  // never registered here
      continue;
    }
    endEntry(po, it, handles, c.counts);
  }
  detachAndReply(std::move(c), handles);
}

void initEntry(CkTargetCache* e, const CkObjId& owner);

// The owner migrates at its step and asks for this object's transfers
// through its targets since its last report: each entry's count, which
// restarts, as at a detach. Each entry is then not ready (CkTarget::ready)
// until the access update; an object the step does not stop gets an entry
// for a target it has not used yet. The owner's own entries (the owner asks
// itself, handled at once) stay ready: its own pack and unpack, and the self
// path of sendUpdates, give them its new access. The element uses none of its
// own targets from its AtSync until the step's ResumeFromSync (a rule of the
// program, in the manual's Regions section). Every asked entry's
// handle is detached (it attaches again at its next use, with the access it
// has then), and the reply goes as a detach's does.
void handleCountRequest(CkPersistentObj* po, const CtlHdr* h, const CkTargetKey* keys) {
  if (CkPersistentCountRequestHookForTest) CkPersistentCountRequestHookForTest(po->self, h->owner);
  const bool self = toSelf(po, h->owner);
  std::vector<CmiAttachment> handles;
  // the owner's epoch, by which the owner accepts the reply
  DetachCtx c{po, OpCountReply, h->ownerPe, (uint64_t)(uint32_t)h->aux, h->ownerInc, h->owner, {}, 0};
  c.counts.reserve(h->n);
  for (int i = 0; i < h->n; i++) {
    auto it = po->used.find(keys[i]);
    CkTargetCache* e = it != po->used.end() ? &it->second : nullptr;
    if (e == nullptr && !self) {  // an origin that has not used the target yet is not ready either
      bool created;
      e = newEntry(po, keys[i], created);
      initEntry(e, h->owner);
    }
    uint64_t issued = 0;
    if (e != nullptr && e->state != CkTargetCache::Destroyed) {
      if (!self) {
        e->awaitUpdate = true;
        e->waitEpoch = (uint32_t)h->aux;
        e->waitReq = (uint32_t)h->token;
      }
      takeHandle(po, *e, handles);
      issued = e->issued;
      e->issued = 0;
    }
    c.counts.push_back(CkTargetCount{keys[i], issued, 0});
  }
  if (self) {  // the owner's own transfers have landed (one process)
    if (!handles.empty()) CmiDetachTargets(handles.data(), (int)handles.size(), nullptr, nullptr);
    applyCounts(po, po->self, c.counts.data(), (int)c.counts.size());
    pe().counts.countsReported++;
    return;
  }
  detachAndReply(std::move(c), handles);
}

void sendReady(CkTargetCache* e);

// The owner's migration was dropped after its count request
// (CkPersistentMigrationDropped): the entries that request marked are ready.
// A later request at the same epoch has another number.
void handleCountCancel(CkPersistentObj* po, const CtlHdr* h, const CkTargetKey* keys) {
  std::vector<CkTargetKey> readied;
  for (int i = 0; i < h->n; i++) {
    auto it = po->used.find(keys[i]);
    if (it == po->used.end() || !it->second.awaitUpdate || it->second.waitEpoch != (uint32_t)h->aux ||
        it->second.waitReq != (uint32_t)h->token)
      continue;
    it->second.awaitUpdate = false;
    if (it->second.readyCbs) readied.push_back(keys[i]);
  }
  // by key: an inline callback can change the entries
  for (const CkTargetKey& k : readied) {
    auto it = po->used.find(k);
    if (it != po->used.end()) sendReady(&it->second);
  }
}

inline bool entryReady(const CkTargetCache* e) {
  return e->state == CkTargetCache::Destroyed || !e->awaitUpdate;
}

// The entry's whenReady callbacks, once it is ready.
void sendReady(CkTargetCache* e) {
  if (!e->readyCbs || !entryReady(e)) return;
  std::unique_ptr<std::vector<CkCallback>> cbs = std::move(e->readyCbs);
  for (CkCallback& cb : *cbs) cb.send();
}

#if CMK_LBDB_ON
inline LBManager* lbmgrOf(int ownerKind);
#endif

// A new entry's owner fields; for an array owner also this PE's
// load-balancing manager.
void initEntry(CkTargetCache* e, const CkObjId& owner) {
  e->owner = owner;
#if CMK_LBDB_ON
  e->lbmgr = lbmgrOf(owner.kind);
#endif
}

uint32_t countItOf(const CmiTarget& conv, uint32_t counterId);

// The owner's access at its epoch, from its access update or from a copy of a
// target made since its migration: an entry takes it if the epoch is newer
// than its own. An attached entry first detaches its handle on the old Converse
// region or counter (whose destroy at the old PE waits for this process's
// notice), and its counts restart, since the migration came when every
// transfer it reported had landed (doc/internals/persistent-family.md, Owner
// migration). A Destroyed entry keeps its state. True if the entry took it.
bool takeAccess(CkTargetCache* e, const CmiTarget& conv, uint32_t epoch) {
  if (e->state == CkTargetCache::Destroyed) return false;
  // a copy the origin kept from before a migration of the owner, re-registered
  // by the origin's own pup at a later migration, is older (Q37)
  if (epoch <= e->epoch && e->conv.magic == CMI_TARGET_MAGIC) return false;
  if (e->state == CkTargetCache::Attached) {
    CmiDetachTarget(e->handle, nullptr, nullptr);
    e->handle = nullptr;
    e->obj->handles--;
  }
  e->issued = 0;
  e->conv = conv;
  e->epoch = epoch;
  if (e->awaitUpdate && epoch > e->waitEpoch) e->awaitUpdate = false;
  e->ownerPe = conv.ownerPe;
  e->countIt = countItOf(conv, e->key.counterId);
  e->state = CkTargetCache::Unattached;
  return true;
}

// The owner has arrived at its new PE: each named entry gets its new
// CmiTarget (created if missing, for a copy of a target still on its way),
// and attaches at its next use. The acknowledgement holds the owner's
// arrival, which its balancer counts only once every origin object has
// answered, so that the step's resume follows every update.
void handleUpdate(CkPersistentObj* po, const CtlHdr* h, const AccessItem* items) {
  pe().counts.updates++;
  std::vector<CkTargetKey> readied;
  for (int i = 0; i < h->n; i++) {
    bool created;
    CkTargetCache* e = newEntry(po, items[i].key, created);
    if (created) initEntry(e, h->owner);
    if (takeAccess(e, items[i].conv, (uint32_t)h->token) && g_stats) {  // the re-attach starts
      e->statArrived = h->t;
      e->statUpdated = CkWallTimer();
    }
    if (e->readyCbs && entryReady(e)) readied.push_back(e->key);
  }
  if (!toSelf(po, h->owner)) {  // to itself: handled at once (sendUpdates), nothing to answer
    CtlHdr a;
    memset(&a, 0, sizeof(a));
    a.op = OpUpdateAck;
    a.ownerInc = h->ownerInc;
    a.dest = po->self;
    sendConverse(h->ownerPe, &a, sizeof(a));
  }
  // by key: an inline callback can change the entries
  for (const CkTargetKey& k : readied) {
    auto it = po->used.find(k);
    if (it != po->used.end()) sendReady(&it->second);
  }
}

void dispatch(CkPersistentObj* po, const CtlHdr* h) {
  switch (h->op) {
    case OpDetach:
      handleDetach(po, h, reinterpret_cast<const CkTargetKey*>(h + 1));
      break;
    case OpUpdate:
      handleUpdate(po, h, reinterpret_cast<const AccessItem*>(h + 1));
      break;
    case OpCountRequest:
      handleCountRequest(po, h, reinterpret_cast<const CkTargetKey*>(h + 1));
      break;
    case OpCountCancel:
      handleCountCancel(po, h, reinterpret_cast<const CkTargetKey*>(h + 1));
      break;
    default:
      CkAbort("ckpersistent: unknown control message %d for an object\n", h->op);
  }
  maybeFree(po);
}

void handleUpdateAck(const CtlHdr* h);
void handleCountReply(const CtlHdr* h, const CkTargetCount* counts);

void releaseRegion(CkRegionImpl* r);
void releaseCounter(CkCounterImpl* c);
void checkLiveRegion(const CkRegionImpl* r, bool restored, const char* call);
void checkLiveCounter(const CkCounterImpl* c, bool restored, const char* call);

// Converse handler: a reply, an acknowledgement, a release or a nodegroup's
// destroy, for an owner's PE, or a detach or update for a group branch or chare.
void ctlHandler(void* msg) {
  qdProcess(1);
  auto* h = reinterpret_cast<const CtlHdr*>((char*)msg + CmiMsgHeaderSizeBytes);
  auto* counts = reinterpret_cast<const CkTargetCount*>(h + 1);
  switch (h->op) {
    case OpDetachReply: handleReply(h, counts); break;
    case OpUpdateAck: handleUpdateAck(h); break;
    case OpCountReply: handleCountReply(h, counts); break;
    case OpRelease:
      if (h->aux == 1) releaseRegion((CkRegionImpl*)(uintptr_t)h->token);
      else releaseCounter((CkCounterImpl*)(uintptr_t)h->token);
      break;
    case OpDestroy: {
      CkCallback cb;
      PUP::fromMem p(h + 1);
      p | cb;
      if (h->aux == 1) {
        auto* r = (CkRegionImpl*)(uintptr_t)h->token;
        checkLiveRegion(r, false, "CkRegion::destroy");
        regionStartDestroy(r, cb);
      } else {
        auto* c = (CkCounterImpl*)(uintptr_t)h->token;
        checkLiveCounter(c, false, "CkCounter::destroy");
        counterStartDestroy(c, cb);
      }
      break;
    }
    default: dispatch(recordOfOther(h->dest, true), h);
  }
  CmiFree(msg);
}

/****************************** counters ******************************/

inline bool takesDataMsg(int ep) {
  const int m = _entryTable[ep]->msgIdx;
  return m == CMessage_CkDataMsg::__idx || m == -1;  // CkDataMsg* or CkMessage*
}

// Delivers a counter's action message inline to an object on this PE (an
// array element, a group branch, this node's nodegroup branch, a chare or the
// main chare); false, with nothing done, for any other callback.
bool sendActionInline(const CkCallback& cb, int ep, void* msg) {
  if (ep < 0 || _entryTable[ep]->isImmediate) return false;
  if (cb.type == CkCallback::sendArray || cb.type == CkCallback::isendArray) {
    // as CkCallback::send, inline
    if (cb.d.array.hasRefnum) CkSetRefNum(msg, cb.d.array.refnum);
    CkSetMsgArrayIfNotThere(msg, _entryTable[ep]->ifNotThere);
    CProxyElement_ArrayBase(cb.d.array.id, cb.d.array.idx.asChild())
        .ckSend((CkArrayMessage*)msg, ep, CK_MSG_INLINE);
  } else if ((cb.type == CkCallback::sendNodeGroup || cb.type == CkCallback::isendNodeGroup) &&
             cb.d.group.onPE == CkMyNode()) {
    // a nodegroup's action runs here, on the owner's PE, where owner calls may be made
    if (cb.d.group.hasRefnum) CkSetRefNum(msg, cb.d.group.refnum);
    CkSendMsgNodeBranchInline(ep, msg, CkMyNode(), cb.d.group.id, 0);
  } else if ((cb.type == CkCallback::sendGroup || cb.type == CkCallback::isendGroup) &&
             cb.d.group.onPE == CkMyPe()) {
    if (cb.d.group.hasRefnum) CkSetRefNum(msg, cb.d.group.refnum);
    CkSendMsgBranchInline(ep, msg, CkMyPe(), cb.d.group.id, 0);
  } else if ((cb.type == CkCallback::sendChare || cb.type == CkCallback::isendChare) &&
             cb.d.chare.id.onPE == CkMyPe()) {
    // CkSendMsgInline does not record the call in Projections; the round's
    // user event does
    if (cb.d.chare.hasRefnum) CkSetRefNum(msg, cb.d.chare.refnum);
    CkSendMsgInline(ep, msg, &cb.d.chare.id, 0);
  } else {
    return false;
  }
  return true;
}

// Whether a prioritized action is queued for an object on this PE: an array
// element here, this PE's group branch or a chare on this PE. A nodegroup's is
// queued for the node, an inline kind (isend*) is delivered inline by
// CkCallback::send, and an object elsewhere keeps CkCallback::send.
bool actionHere(const CkCallback& cb, int ep) {
  if (ep < 0 || _entryTable[ep]->isImmediate) return false;
  switch (cb.type) {
    case CkCallback::sendArray: {
      CkArray* a = (CkArray*)CkLocalBranch(cb.d.array.id);
      return a != nullptr && a->lookup(cb.d.array.idx.asChild()) != nullptr;
    }
    case CkCallback::sendGroup: return cb.d.group.onPE == CkMyPe();
    case CkCallback::sendChare: return cb.d.chare.id.onPE == CkMyPe();
    default: return false;
  }
}

// A prioritized action for an object on the owner's PE, queued at the action's
// priority: delivered by queuedActionHandler, which drops it if its counter
// was destroyed meanwhile (doc/internals/persistent-family.md, Counters).
struct QueuedAction {
  char header[CmiMsgHeaderSizeBytes];
  CmiUInt8 ownerInc;  // the owner's record (PersistentPe::byInc)
  void* msg;          // the action's message
  uint32_t id;        // the counter's id in the owner's record
  uint32_t round;     // the round the action is for
};

void queuedActionHandler(void* arg) {
  auto* q = static_cast<QueuedAction*>(arg);
  qdProcess(1);
  CkCounterImpl* c = nullptr;
  auto it = pe().byInc.find(q->ownerInc);
  if (it != pe().byInc.end()) {
    auto ci = it->second->counters.find(q->id);
    if (ci != it->second->counters.end()) {
      c = ci->second;
      if (c->queued > 0) c->queued--;
      if (c->state != CkPersistentState::Live) c = nullptr;
    }
  }
  if (c == nullptr) {
    CkFreeMsg(q->msg);  // the counter was destroyed: the action is dropped
  } else if (!sendActionInline(c->action, c->action.epIndex(), q->msg)) {
    c->action.send(q->msg);
  }
  if (!pe().stepHeld.empty()) stepHoldRecheck(q->ownerInc);  // the action has run
  CmiFree(q);
}

// The action of a counter's round, from Converse's counter handler on the
// owner's PE: the callback's message carries the round as its reference
// number. Without a priority, an action for an object on this PE is delivered
// inline, so the round costs one scheduler entry; with one, it is queued at
// that priority (queuedActionHandler, then inline).
void ckCounterFired(void* arg, CmiCounter) {
  auto* c = static_cast<CkCounterImpl*>(arg);
  if (c->state != CkPersistentState::Live) return;  // a destroy drops the round
  const CmiUInt8 inc = c->obj->self.inc;  // the inline action may free c
  const uint32_t round = ++c->round;
  const bool autoRearm = (c->flags & CkCounter::AutoRearm) != 0;
  if (autoRearm) c->rearms++;  // Converse re-armed it before this call
#if CMK_TRACE_ENABLED
  traceUserEvent(pe().evRound);  // before the action's entry method, on the owner's PE
#endif
  const CkCallback& cb = c->action;
  const int ep = cb.epIndex();
  void* msg;
  if (ep >= 0 && takesDataMsg(ep))
    msg = CkDataMsg::buildNew((int)sizeof(round), &round, c->prio);
  else
    msg = CkAllocSysMsg(c->prio);
  CkSetRefNum(msg, (CMK_REFNUM_TYPE)round);
  if (c->prio == nullptr) {
    if (!sendActionInline(cb, ep, msg)) cb.send(msg);
  } else if (actionHere(cb, ep)) {
    auto* q = (QueuedAction*)CmiAlloc(sizeof(QueuedAction));
    q->ownerInc = c->obj->self.inc;
    q->msg = msg;
    q->id = c->id;
    q->round = round;
    CmiSetHandler(q, CkpvAccess(persistentActionHandlerIdx));
    c->queued++;  // the owner's migration at a step waits for it (stepHoldCause)
    qdCreate(1);  // queuedActionHandler processes it
    CsdEnqueueGeneral(q, c->prio->getQueueing(), c->prio->getPriorityBits(),
                      (unsigned int*)c->prio->getPriorityPtr());
  } else {
    cb.send(msg);
  }
  if (!pe().stepHeld.empty()) stepHoldRecheck(inc);  // the round has fired and its action started
}

CkEntryOptions* copyOptions(const CkEntryOptions* o) {
  auto* c = new CkEntryOptions();
  const int q = o->getQueueing(), bits = o->getPriorityBits();
  if (bits > 0 && o->getPriorityPtr() != nullptr) {
    if ((q == CK_QUEUEING_IFIFO || q == CK_QUEUEING_ILIFO) && bits == 8 * (int)sizeof(unsigned int))
      c->setPriority(*o->getPriorityPtr());
    else
      c->setPriority(bits, o->getPriorityPtr());
  }
  c->setQueueing(q);
  return c;
}

bool hasAction(const CkCallback& cb) {
  return cb.type != CkCallback::ignore && cb.type != CkCallback::invalid;
}

CkCounterImpl* newCounter(CkPersistentObj* po, int n, const CkCallback& action, int flags,
                          const CkEntryOptions* opts, const char* call) {
  if (flags & ~(CkCounter::AutoRearm | CkCounter::CheckRounds))
    CkAbort("%s: unknown flags %#x\n", call, flags);
  const int ep = action.epIndex();
  if (ep >= 0) {
    const EntryInfo* e = _entryTable[ep];
    if (e->marshallUnpack != nullptr || (e->msgIdx != 0 && !takesDataMsg(ep)))
      CkAbort("%s: the action's entry method %s must take no parameters, a CkDataMsg* or a CkMessage*\n", call,
              e->name);
  }
  auto* c = new CkCounterImpl();
  c->obj = po;
  c->owner = po->self;
  c->ownerPe = CkMyPe();
  c->id = po->nextCounterId++;
  c->action = action;
  c->flags = flags;
  c->armedN = n;
  if (opts != nullptr) c->prio = copyOptions(opts);
  int cflags = 0;
  if (flags & CkCounter::AutoRearm) cflags |= CMI_COUNTER_AUTO_REARM;
  if (flags & CkCounter::CheckRounds) cflags |= CMI_COUNTER_CHECK_ROUNDS;
  c->conv = CmiCounterCreate(n, hasAction(action) ? CmiCounterActionFn(ckCounterFired, c)
                                                  : CmiCounterActionNone(),
                             cflags);
  po->counters[c->id] = c;
  po->live++;
  return c;
}

void doneFired(void* arg, CmiCounter) {
  auto* s = static_cast<DoneSlot*>(arg);
  CkCallback cb = s->cb;
  s->cb = CkCallback(CkCallback::ignore);
  pe().freeDone.push_back(s);  // re-armed already (CMI_COUNTER_AUTO_REARM)
  cb.send();
}

CmiCounter doneCounter(const CkCallback& cb) {
  DoneSlot* s;
  if (!pe().freeDone.empty()) {
    s = pe().freeDone.back();
    pe().freeDone.pop_back();
  } else {
    s = new DoneSlot();
    s->conv = CmiCounterCreate(1, CmiCounterActionFn(doneFired, s), CMI_COUNTER_AUTO_REARM);
  }
  s->cb = cb;
  return s->conv;
}

// .local's counter is live and of this PE.
void checkLocal(const CkCounterImpl* c, const char* call) {
  if (c == nullptr || c->state != CkPersistentState::Live)
    CkAbort("%s: .local names a counter that is not live\n", call);
  if (c->ownerPe != CkMyPe())
    CkAbort("%s: .local names a counter of PE %d; it must be the calling object's (PE %d)\n", call, c->ownerPe,
            CkMyPe());
}

// The local counter a transfer names: .local's (c), a pooled one for .done, or none.
CmiCounter localOf(const CkPutOpts& opts, CkCounterImpl* c, const char* call) {
  const bool done = hasAction(opts.done_);
  if (opts.local_ != nullptr) {
    if (done) CkAbort("%s: give .local or .done, not both\n", call);
    checkLocal(c, call);
    c->localIssued++;  // the counter's destroy and migration wait for its completion
    return c->conv;
  }
  if (done) return doneCounter(opts.done_);
  return nullptr;
}

/****************************** checks ******************************/

void checkLiveRegion(const CkRegionImpl* r, bool restored, const char* call) {
  char b[96];
  if (r == nullptr)
    CkAbort(restored ? "%s: a region restored from a checkpoint cannot be used; set it up again\n"
                     : "%s: an empty region (default-constructed, moved from, or unpacked)\n",
            call);
  if (r->state == CkPersistentState::Moved)
    CkAbort("%s: the region of %s left with its owner's migration; this copy is the one left behind\n", call,
            describe(r->owner, b, sizeof(b)));
  if (r->awaitingReopen)
    CkAbort("%s: the region of %s has migrated and is not reopened yet: call r.reopen(buf) in pup\n", call,
            describe(r->owner, b, sizeof(b)));
  if (r->state != CkPersistentState::Live)
    CkAbort("%s: the region of %s is destroyed\n", call, describe(r->owner, b, sizeof(b)));
}

void checkLiveCounter(const CkCounterImpl* c, bool restored, const char* call) {
  char b[96];
  if (c == nullptr)
    CkAbort(restored ? "%s: a counter restored from a checkpoint cannot be used; set it up again\n"
                     : "%s: an empty counter (default-constructed, moved from, or unpacked)\n",
            call);
  if (c->state == CkPersistentState::Moved)
    CkAbort("%s: the counter of %s left with its owner's migration; this copy is the one left behind\n", call,
            describe(c->owner, b, sizeof(b)));
  if (c->state != CkPersistentState::Live)
    CkAbort("%s: the counter of %s, round %u, is destroyed\n", call, describe(c->owner, b, sizeof(b)), c->round);
}

void checkOrigin(const CkOrigin& origin, const char* call) {
  if (origin.id.kind == CkObjId::NodeGroupBranch)
    CkAbort("%s: a nodegroup cannot be a target's origin in phase 4; a nodegroup may own regions "
            "and counters\n",
            call);
  if (origin.id.kind == CkObjId::None) CkAbort("%s: no origin object\n", call);
}

// Records a target made for origin.
void addOrigin(CkPersistentObj* po, const CkObjId& origin, uint32_t regionId, int32_t piece, uint32_t counterId) {
  po->origins.insert(CkOriginRec{origin, regionId, piece, counterId});
}

void attach(CkTargetCache* e) {
  e->handle = CmiAttachTarget(&e->conv);
  e->state = CkTargetCache::Attached;
  e->obj->handles++;
}

void abortDestroyed(const char* call, const CkObjId& owner) {
  char b[96];
  CkAbort("%s: through a target whose owner, %s, destroyed its region or counter\n", call,
          describe(owner, b, sizeof(b)));
}

// A transfer through an entry that is not attached: Unattached attaches,
// Destroyed aborts; so does one not ready, in builds with error checking.
void prepare(CkTargetCache* e, const CkObjId& owner, const char* call) {
#if CMK_ERROR_CHECKING
  if (e->awaitUpdate && e->state != CkTargetCache::Destroyed) {
    char b[96], o[96];
    CkAbort("%s: %s used a target of %s after answering its count request (the owner migrates between its AtSync "
            "and ResumeFromSync) and before its new access came (the target is not ready); check t.ready() "
            "before the transfer, or use t.whenReady(cb)\n",
            call, describe(e->obj->self, o, sizeof(o)), describe(owner, b, sizeof(b)));
  }
#endif
  switch (e->state) {
    case CkTargetCache::Unattached:
      attach(e);
      if (g_stats && e->statUpdated != 0) {  // the first transfer since an access update
        const double now = CkWallTimer();
        if (e->statArrived != 0) pe().stats.reattach.add(now - e->statArrived);
        pe().stats.reattachLocal.add(now - e->statUpdated);
        e->statArrived = e->statUpdated = 0;
      }
      break;
    case CkTargetCache::Destroyed:
      abortDestroyed(call, owner);
      break;
    case CkTargetCache::Attached:
      break;
  }
}

// 1 when Converse counts the target's transfers: it has a counter, or its
// owner is in another process.
inline uint32_t countItOf(const CmiTarget& conv, uint32_t counterId) {
  return (counterId != CkTarget::kNone || conv.ownerNode != CmiMyNode()) ? 1 : 0;
}

#if CMK_LBDB_ON
// This PE's load-balancing manager for an entry whose owner is an array
// element, else null.
inline LBManager* lbmgrOf(int ownerKind) {
  return ownerKind == CkObjId::ArrayElement ? LBManager::Object() : nullptr;
}

// recordEdge while the manager collects: the owner's array is looked up now,
// since it may be destroyed on this PE before the detach arrives.
void recordEdgeCollecting(const CkObjId& owner, int ownerPe, size_t bytes) {
  CkGroupID g;
  g.idx = owner.mgr;
  CkArray* a = (CkArray*)CkLocalBranch(g);
  if (a == nullptr || CkArrayGoneHere(CkArrayID(g))) return;
  CkLocMgr* m = a->getLocMgr();
  m->getLBMgr()->Send(m->getOMHandle(), m->lbObjID(owner.id), (unsigned int)bytes, ownerPe, 1);
}
#endif

// The transfer's bytes on the origin's edge to an array owner, for the load
// balancers' communication graph, when this PE's manager collects it.
inline void recordEdge(const CkTargetCache* e, const CkObjId& owner, int ownerPe, size_t bytes) {
#if CMK_LBDB_ON
  if (e->lbmgr != nullptr && e->lbmgr->CollectingCommStats()) recordEdgeCollecting(owner, ownerPe, bytes);
#else
  (void)e; (void)owner; (void)ownerPe; (void)bytes;
#endif
}

#if CMK_ERROR_CHECKING
// A registered copy is used on the PE of its entry's record: origin calls run
// on the origin object's own PE thread.
void checkOriginPe(const CkTargetCache* e, const char* call) {
  if (e->obj->pe == CkMyPe()) return;
  char b[96];
  CkAbort("%s: called on PE %d through a target of %s, an origin on PE %d; CkPut, CkGet, CkSignal and copies of "
          "a target run on the origin object's own PE thread, never in a CkLoop or OpenMP helper\n",
          call, CkMyPe(), describe(e->obj->self, b, sizeof(b)), e->obj->pe);
}
#endif

}  // namespace

/****************************** origin: first use ******************************/

// The object's entry for t, created if needed; t's cache points to it.
CkTargetCache* CkTargetRegister(const CkTarget& t, CkPersistentObj* po) {
  bool created;
  CkTargetCache* e = newEntry(po, keyOf(t.owner, t.regionId, t.piece, t.counterId), created);
  if (created) {
    initEntry(e, t.owner);
    e->conv = t.conv;
    e->epoch = t.epoch;
    e->ownerPe = t.conv.ownerPe;
    e->countIt = countItOf(t.conv, t.counterId);
  } else {
    // a copy of a target made after a migration of its owner that the entry
    // has not heard of gives the access, as the update will
    takeAccess(e, t.conv, t.epoch);
  }
  t.cache = e;
  CkTargetAddRef(e);
  sendReady(e);  // after AddRef: an inline callback may use a copy of the target
  return e;
}

// A copy of a target used for the first time: the running object must be its
// origin. The entry for the target's key is created if needed; copies in the
// object share it.
CkTargetCache* CkTargetFirstUse(const CkTarget& t, const char* call) {
  char b1[96], b2[96];
  if (!t.valid()) CkAbort("%s: an invalid (default-constructed) target\n", call);
  if (t.flags & CkTarget::RestoredFromCheckpoint)
    CkAbort("%s: a target restored from a checkpoint cannot be used; set it up again\n", call);
  Chare* obj = runningObject(call);
  if (obj == nullptr)
    CkAbort("%s: a target can be used only by the origin object it was made for, %s, in one of its "
            "entry methods; no object is running\n",
            call, describe(t.origin, b1, sizeof(b1)));
  CkObjId me;
  objIdOf(obj, me);
  if (!sameObj(me, t.origin))
    CkAbort("%s: a target can be used only by the origin object it was made for, %s; it was used by "
            "%s\n",
            call, describe(t.origin, b1, sizeof(b1)), describe(me, b2, sizeof(b2)));
  return CkTargetRegister(t, recordOf(obj, me, true));
}

// A copy unpacked while its origin object is the current one (an entry method
// parameter, or the object's own pup at a migration) is registered at once,
// so that the element's deletion finds it even if the copy is never used
// (CkPersistentElementDeleted). One comparison at unpacking, none per transfer.
// An object not yet constructed is not touched: an array element (a target
// passed to insert) is known from its location record, which exists already;
// a group or chare is not registered (no deletion of theirs needs it).
// A copy of a target restored from a checkpoint is never registered, so that
// its use reaches CkTargetFirstUse, which aborts: its key and Converse slots
// can match those of a target made in this run.
void CkTargetUnpacked(const CkTarget& t) {
  if (t.flags & CkTarget::RestoredFromCheckpoint) return;
  bool raw;
  Chare* obj = currentObject(raw);
  if (obj == nullptr) return;
  CkObjId me;
  if (raw) {
    CkLocRec* rec;
    CkArrayID aid;
    if (!CkArrayElementConstructing(obj, rec, aid)) return;
    memset(&me, 0, sizeof(me));
    me.kind = CkObjId::ArrayElement;
    me.mgr = ((CkGroupID)aid).idx;
    me.id = rec->getID();
    me.idx = rec->getIndex();
    if (sameObj(me, t.origin)) CkTargetRegister(t, recordOfArray(rec, me, true));
    return;
  }
  objIdOf(obj, me);
  if (sameObj(me, t.origin)) CkTargetRegister(t, recordOf(obj, me, true));
}

void CkTargetAddRef(CkTargetCache* e) {
  e->refs++;
  e->obj->copies++;
}

// A Destroyed entry stays while a copy refers to it, so that the copy's use
// aborts; once erased, a copy that was never registered (none legally exists
// in the origin) would attach again and be caught only by Converse.
void CkTargetRelease(CkTargetCache* e) {
  if (g_exited.load(std::memory_order_relaxed)) return;
  CkPersistentObj* po = e->obj;
  po->copies--;
  if (--e->refs == 0 && e->state == CkTargetCache::Destroyed) po->used.erase(e->key);
  maybeFree(po);
}

/****************************** message mode: device copies ******************************/

namespace {
// Message mode's copies between host and device memory (doc/internals/
// persistent-family.md, Message mode, "Device regions"). Each is a
// CmiDeviceCopyNotify in the PE's device batch, whose completion (copyDone)
// only queues it, since a batch can complete inside a poll of the device
// table (deviceCopyWait's at a pack or unpack); copyHandler then runs its
// next step (runCopy) from the scheduler. A copy is counted for quiescence
// detection from its issue until that step has run.
struct MsgCopy {
  CkPersistentCopyKind kind;
  CkObjId self;            // the record it belongs to: the origin's, or the owner's
  CkObjId owner;           // CkCopyPutSource, CkCopyGetWait: where the message goes
  DataHdr h;               // the header made at the call, or the message's
  int prioQueueing = 0;    // CkCopyPutSource: the message's priority (MsgPrio)
  int prioBits = 0;
  uint32_t prioWords[2] = {0, 0};
  const void* src = nullptr;  // CkCopyPutSource from host memory: the source
  void* bounce = nullptr;     // the pinned buffer (CmiDeviceStagingAcquire), or null
  CkCounterImpl* local = nullptr;  // CkCopyPutSource: .local's counter, or null
  CkCallback done;            // CkCopyPutSource: .done's callback
};

// Only queues: a batch can complete inside deviceCopyWait's poll, during
// another device owner's pack or unpack on this PE, where nothing may run an
// action or apply a message. No test makes the next step fail inline: the
// put's message comes from the origin's copyHandler, so nothing orders the
// pack of another owner right behind the owner's copy without a hook in
// handleOwnerData; the queue is kept by this rule, not by a test.
void copyDone(void* arg) {
  PersistentPe& p = pe();
  p.copiesDone.push_back(static_cast<MsgCopy*>(arg));
  if (p.copyHandlerSent) return;
  p.copyHandlerSent = true;
  char* msg = (char*)CmiAlloc(CmiMsgHeaderSizeBytes);
  CmiSetHandler(msg, CkpvAccess(persistentCopyHandlerIdx));
  CmiSyncSendAndFree(CkMyPe(), CmiMsgHeaderSizeBytes, msg);
}

// Issues m's copy (n = 0: a wait for the work queued on stream).
void issueCopy(MsgCopy* m, void* dst, const void* src, size_t n, void* stream) {
  qdCreate(1);  // runCopy processes it
  pe().counts.msgDeviceCopies++;
  CmiDeviceCopyNotify(dst, src, n, stream, copyDone, m);
}

// A put's source may be used again: .local's counter gets its contribution
// (localIssued was counted at the call), or .done's callback is sent, both
// from the scheduler, as a direct put's completion is.
void putSourceDone(CkCounterImpl* local, const CkCallback* done) {
  if (local != nullptr) CmiCounterContribute(local->conv, 1);
  else if (done != nullptr && hasAction(*done)) CmiCounterContribute(doneCounter(*done), 1);
}

// An owner copy's record and region: kept there by the migration hold
// (heldBy) and by the region's destroy (regionLanded), so their absence is
// a runtime error.
CkRegionImpl* copyRegion(CkPersistentObj* po, const MsgCopy* m) {
  if (po != nullptr) {
    auto it = po->regions.find(m->h.regionId);
    if (it != po->regions.end()) return it->second;
  }
  char b[96];
  CkAbort("ckpersistent: a device copy of a message for region %u of %s completed on PE %d, where the %s is gone "
          "(+region_messages)\n",
          m->h.regionId, describe(m->self, b, sizeof(b)), CkMyPe(), po == nullptr ? "owner's record" : "region");
}

// The step after m's copy: at the origin, the put's message is sent from the
// pinned buffer (or its host source) and its source completes, a get's
// request is sent, or a get into device memory completes; at the owner, the
// put is applied (ownerApply), or the get's reply is sent from the buffer.
void runCopy(MsgCopy* m) {
  PersistentPe& p = pe();
  auto pi = p.byInc.find(m->self.inc);
  CkPersistentObj* po = pi != p.byInc.end() ? pi->second : nullptr;
  switch (m->kind) {
    case CkCopyPutSource: {
      const MsgPrio prio{m->prioQueueing, m->prioBits, m->prioWords};
      sendStaged(m->owner, newDataMsg(m->h, m->bounce ? m->bounce : m->src, m->h.bytes, "CkPut", prio));
      putSourceDone(m->local, &m->done);
      if (po != nullptr) {  // none: the origin was deleted
        po->msgCopies--;
        po->originCopies--;
        if (po->stepHeld) recheckStepHold(po);
      }
      break;
    }
    case CkCopyGetWait:  // sent also for a deleted origin, whose reply is dropped
      sendStaged(m->owner, newDataMsg(m->h, nullptr, 0, "CkGet"));
      break;
    case CkCopyOwnerPut:
    case CkCopyOwnerGet: {
      CkRegionImpl* r = copyRegion(po, m);
      r->msgCopies--;
      po->msgCopies--;
      CkCounterImpl* c = nullptr;
      if (m->kind == CkCopyOwnerGet) {
        DataHdr a = m->h;
        a.op = OpGetReply;
        sendDataConverse(m->h.replyPe, a, m->bounce, m->h.bytes);
      } else if (m->h.counterId != CkTarget::kNone) {
        // a counter paired with a region outlives the region's destroy
        auto ci = po->counters.find(m->h.counterId);
        CkAssert(ci != po->counters.end());
        c = ci->second;
      }
      ownerApply(po, c, m->h);
      break;
    }
    case CkCopyGetDst: {
      if (po != nullptr) po->originCopies--;
      auto g = po != nullptr ? po->msgGets.find(m->h.token) : decltype(po->msgGets)::iterator();
      if (po != nullptr && g != po->msgGets.end()) getComplete(po, g);
      else p.counts.msgDropped++;  // the origin was deleted, and its gets with it
      break;
    }
  }
  if (m->bounce != nullptr) CmiDeviceStagingRelease(m->bounce, m->h.bytes);
  delete m;
  qdProcess(1);
}

// Converse handler, on the PE whose copies completed.
void copyHandler(void* msg) {
  CmiFree(msg);
  PersistentPe& p = pe();
  p.copyHandlerSent = false;
  if (g_exited.load(std::memory_order_relaxed)) return;
  std::vector<MsgCopy*> run;
  run.swap(p.copiesDone);
  for (MsgCopy* m : run) {
    if (p.copyGate & (1u << m->kind)) {  // for tests (CkPersistentGateCopiesForTest)
      p.copiesParked.push_back(m);
      p.counts.msgCopiesParked++;
      if (CkPersistentCopyParkedHookForTest != nullptr) CkPersistentCopyParkedHookForTest(m->self, m->kind);
      continue;
    }
    runCopy(m);
  }
}

// At the owner: a put into its device region (copied from the message into a
// pinned buffer, then into the region), or a get from it (copied out into a
// pinned buffer), on the runtime stream of the region's device; at offset at
// of the region. The message is applied at the copy's completion.
void ownerCopy(CkPersistentObj* po, CkRegionImpl* r, size_t at, const DataHdr* h) {
  const CmiDeviceOps* ops = needDeviceOps("A message to a device region", "a device region");
  auto* m = new MsgCopy();
  m->kind = h->op == OpPut ? CkCopyOwnerPut : CkCopyOwnerGet;
  m->self = po->self;
  m->h = *h;
  m->bounce = CmiDeviceStagingAcquire(h->bytes);
  r->msgCopies++;
  po->msgCopies++;
  char* p = (char*)r->base + at;
  void* stream = ops->runtimeStream(r->device);
  if (h->op == OpPut) {
    memcpy(m->bounce, h + 1, h->bytes);
    issueCopy(m, p, m->bounce, h->bytes, stream);
  } else {
    issueCopy(m, m->bounce, p, h->bytes, stream);
  }
}

// At the origin: a get's reply into device memory, through a pinned buffer
// and a copy on the runtime stream of dst's device; the get completes at the
// copy's completion (its migration hold, Gets, lasts until then).
void getDstCopy(CkPersistentObj* po, const CkMsgGet& g, const DataHdr* h) {
  const CmiDeviceOps* ops = needDeviceOps("CkGet", "device memory as its destination");
  auto* m = new MsgCopy();
  m->kind = CkCopyGetDst;
  m->self = po->self;
  m->h = *h;
  m->bounce = CmiDeviceStagingAcquire(g.bytes);
  memcpy(m->bounce, h + 1, g.bytes);
  po->originCopies++;
  issueCopy(m, g.dst, m->bounce, g.bytes, ops->runtimeStream(g.dstDev));
}
}  // namespace

/****************************** origin calls ******************************/

// The paths of CkPut, CkGet and CkSignal; the overloads without options build
// no CkPutOpts.
struct CkTargetPath {
  static CkTargetCache* enter(const CkTarget& t, size_t bytes, size_t offset, const char* call) {
    CkTargetCache* e = t.cache;
    if (e == nullptr) e = CkTargetFirstUse(t, call);
#if CMK_ERROR_CHECKING
    else checkOriginPe(e, call);
#endif
    char b[96];
    if (t.regionId == CkTarget::kNone)
      CkAbort("%s: through a target of %s with no region (CkCounter::target)\n", call,
              describe(t.owner, b, sizeof(b)));
    if (bytes > t.conv.pieceBytes || offset > t.conv.pieceBytes - bytes)
      CkAbort("%s: %zu bytes at offset %zu do not fit in the target's piece of %" PRIu64 " bytes, of %s\n",
              call, bytes, offset, (uint64_t)t.conv.pieceBytes, describe(t.owner, b, sizeof(b)));
    if (msg(t)) {  // never attaches (Message mode); the array layer records the edge
      if (e->state == CkTargetCache::Destroyed) abortDestroyed(call, t.owner);
      return e;
    }
    if (e->state != CkTargetCache::Attached) prepare(e, t.owner, call);
    recordEdge(e, t.owner, e->ownerPe, bytes);
    return e;
  }
  static bool msg(const CkTarget& t) { return msgKind(t.owner.kind); }
  // The priority of the action of t's counter c, which a put or signal by
  // message carries (Q206): set where the owner makes the target.
  static void setPrio(CkTarget& t, const CkCounterImpl* c) {
    if (c == nullptr || !hasAction(c->action) || c->prio == nullptr) return;
    const CkEntryOptions* o = c->prio;
    t.prioSet = 1;
    t.prioQueueing = (uint8_t)o->getQueueing();
    const int bits = o->getPriorityPtr() != nullptr ? std::min(o->getPriorityBits(), 64) : 0;
    t.prioBits = (uint16_t)bits;
    if (bits > 0) memcpy(t.prioWords, o->getPriorityPtr(), (size_t)(bits + 31) / 32 * sizeof(uint32_t));
  }
  static MsgPrio prioOf(const CkTarget& t) {
    MsgPrio p;
    if (t.prioSet) {
      p.queueing = t.prioQueueing;
      p.bits = t.prioBits;
      p.words = t.prioWords;
    }
    return p;
  }
  static bool streamGiven(const CkPutOpts* opts) { return opts != nullptr && opts->stream_ != nullptr; }
  // A message-mode transfer through a host region with a stream is refused
  // (P35's message).
  static void msgStream(const CkTarget& t, const CkPutOpts* opts, const char* call) {
    if (opts == nullptr || opts->stream_ == nullptr || t.conv.memKind == CMI_MEM_DEVICE) return;
    char b[96];
    if (msgKind(t.owner.kind))
      CkAbort("%s: a stream with a host region of an array element under +region_messages (%s) cannot be "
              "carried [combo P35]; give no stream and a host source (a host destination for a get), or make the "
              "region device memory, or run without +region_messages, or use a group or nodegroup owner\n",
              call, describe(t.owner, b, sizeof(b)));
    CkAbort("%s: a stream with a host region of another process (%s) cannot be carried [combo P35]; give no "
            "stream, or make the region device memory\n",
            call, describe(t.owner, b, sizeof(b)));
  }
#if CMK_ERROR_CHECKING
  // A message-mode transfer through a host region copies with memcpy, so its
  // source (a get's destination) must be host memory; direct mode makes the
  // same check in reconverse (CmiPut, CmiGet).
  static void msgHostPointer(const CkTarget& t, const void* p, size_t bytes, const char* call, const char* what) {
    const CmiDeviceOps* ops = g_deviceOps.load(std::memory_order_acquire);
    if (ops == nullptr || bytes == 0 || t.conv.memKind == CMI_MEM_DEVICE) return;
    const int dev = ops->pointerDevice(p);
    if (dev < 0) return;
    char b[96];
    CkAbort("%s: %s %p is memory of device %d; with a host region, device memory needs a stream, and under "
            "+region_messages a target of an array element's host region carries none [combo P35]: copy the "
            "data through host memory, or make the region device memory, or run without +region_messages (region "
            "of %s)\n",
            call, what, p, dev, describe(t.owner, b, sizeof(b)));
  }
#endif
  // The message's header for a transfer through t by entry e, made at the
  // call and counted there in e->staged, which the origin reports at the
  // target's detach; the message may be sent later (sendStaged).
  static DataHdr stagedHdr(CkTargetCache* e, const CkTarget& t, int32_t op, size_t offset, size_t bytes) {
    e->staged++;
    DataHdr h;
    memset(&h, 0, sizeof(h));
    h.op = op;
    h.piece = t.piece;
    h.regionId = t.regionId;
    h.counterId = t.counterId;
    h.ownerInc = t.owner.inc;
    h.offset = offset;
    h.bytes = bytes;
    h.origin = e->obj->self;
    return h;
  }
  // A put by message: its source is free once copied into the message, so it
  // completes at once (putSourceDone). Through a device region the message is
  // made once the work queued on the stream (the NULL stream if none) has
  // completed, from a pinned copy of a device source (putStaged).
  static void putMsg(CkTargetCache* e, const CkTarget& t, const void* src, size_t bytes, size_t offset,
                     const CkPutOpts* opts) {
    msgStream(t, opts, "CkPut");
#if CMK_ERROR_CHECKING
    msgHostPointer(t, src, bytes, "CkPut", "src");
#endif
    CkCounterImpl* local = nullptr;
    if (opts != nullptr && opts->local_ != nullptr) {
      if (hasAction(opts->done_)) CkAbort("CkPut: give .local or .done, not both\n");
      local = opts->local_->impl;
      checkLocal(local, "CkPut");
    }
    if (local != nullptr) local->localIssued++;  // as a direct put's: its destroy counts the completion
    const DataHdr h = stagedHdr(e, t, OpPut, offset, bytes);
    if (t.conv.memKind == CMI_MEM_DEVICE && (bytes > 0 || streamGiven(opts)))
      return putStaged(e, t, h, src, opts, local);
    sendStaged(t.owner, newDataMsg(h, src, bytes, "CkPut", prioOf(t)));
    putSourceDone(local, opts != nullptr ? &opts->done_ : nullptr);
  }
  // A put through a device region: the message waits for the stream, and a
  // source in device memory is copied on it to a pinned buffer first; the
  // origin's migration is held until the message is sent (heldBy).
  static void putStaged(CkTargetCache* e, const CkTarget& t, const DataHdr& h, const void* src,
                        const CkPutOpts* opts, CkCounterImpl* local) {
    const CmiDeviceOps* ops = needDeviceOps("CkPut", "a device region");
    checkMsgBytes(h.bytes, "CkPut");
    auto* m = new MsgCopy();
    m->kind = CkCopyPutSource;
    m->self = e->obj->self;
    m->owner = t.owner;
    m->h = h;
    const MsgPrio prio = prioOf(t);
    m->prioQueueing = prio.queueing;
    m->prioBits = prio.bits;
    if (prio.bits > 0) memcpy(m->prioWords, prio.words, sizeof(m->prioWords));
    m->local = local;
    if (opts != nullptr) m->done = opts->done_;
    void* stream = opts != nullptr ? opts->stream_ : nullptr;
    e->obj->msgCopies++;
    e->obj->originCopies++;
    if (h.bytes > 0 && ops->pointerDevice(src) >= 0) {
      m->bounce = CmiDeviceStagingAcquire(h.bytes);
      issueCopy(m, m->bounce, src, h.bytes, stream);
    } else {  // host (or managed) memory, read once the stream's work is done
      m->src = src;
      issueCopy(m, nullptr, nullptr, 0, stream);
    }
  }
  // A get by message: a request to the owner and a reply to this object
  // (handleGetReply); the object's migration is held until it comes (heldBy),
  // since dst is its memory. Through a device region the request waits for
  // the stream (the NULL stream if none), and a reply into device memory is
  // copied in at the origin (getDstCopy).
  static void getMsg(CkTargetCache* e, void* dst, size_t bytes, const CkTarget& t, size_t offset,
                     const CkPutOpts* opts) {
    msgStream(t, opts, "CkGet");
#if CMK_ERROR_CHECKING
    msgHostPointer(t, dst, bytes, "CkGet", "dst");
#endif
    checkMsgBytes(bytes, "CkGet");  // its reply carries them
    // sendData would drop the request
    if (arrayGoneHere(t.owner)) getUnanswered(e->obj->self, "whose array is destroyed where the get is issued");
    CkMsgGet g{dst, bytes, nullptr, CkCallback(CkCallback::ignore), e->key};
    if (opts != nullptr) {
      if (opts->local_ != nullptr && hasAction(opts->done_)) CkAbort("CkGet: give .local or .done, not both\n");
      if (opts->local_ != nullptr) {
        g.local = opts->local_->impl;
        checkLocal(g.local, "CkGet");
        g.local->localIssued++;  // the reply contributes
      }
      g.done = opts->done_;
    }
    CkPersistentObj* po = e->obj;
    DataHdr h = stagedHdr(e, t, OpGet, offset, bytes);
    h.token = po->nextGet++;
    h.replyPe = CkMyPe();
    const bool device = t.conv.memKind == CMI_MEM_DEVICE && (bytes > 0 || streamGiven(opts));
    if (device && bytes > 0) {
      const int dev = needDeviceOps("CkGet", "a device region")->pointerDevice(dst);
      g.dstDev = dev >= 0 ? dev : -1;  // host or managed memory: copied in with memcpy
    }
    po->msgGets.emplace(h.token, g);
    if (!device) return sendStaged(t.owner, newDataMsg(h, nullptr, 0, "CkGet"));
    auto* m = new MsgCopy();
    m->kind = CkCopyGetWait;
    m->self = po->self;
    m->owner = t.owner;
    m->h = h;
    issueCopy(m, nullptr, nullptr, 0, opts != nullptr ? opts->stream_ : nullptr);
  }
  // The stream, or null; a stream or a device region needs device operations.
  static void* streamOf(const CkTarget& t, const CkPutOpts* opts, const char* call) {
    void* s = opts ? opts->stream_ : nullptr;
    if (s != nullptr) needDeviceOps(call, "a stream");
    else if (t.conv.memKind == CMI_MEM_DEVICE) needDeviceOps(call, "a device region");
    return s;
  }
  static void failed(const CkTarget& t, void* stream, int rc, const char* call, const char* conv) {
    char b[96];
    if (rc == CMI_REGION_EUNSUPPORTED && t.conv.memKind != CMI_MEM_DEVICE && stream != nullptr)
      CkAbort("%s: a stream with a host region of another process (%s) cannot be carried [combo P35]; give no "
              "stream, or make the region device memory\n",
              call, describe(t.owner, b, sizeof(b)));
    if (rc == CMI_REGION_EUNSUPPORTED)
      CkAbort("%s: the device transfer cannot be carried [combo P37]; see the notice above (region of %s)\n", call,
              describe(t.owner, b, sizeof(b)));
    CkAbort("%s: %s failed (%d)\n", call, conv, rc);
  }
  static void put(const CkTarget& t, const void* src, size_t bytes, size_t offset, const CkPutOpts* opts) {
    CkTargetCache* e = enter(t, bytes, offset, "CkPut");
#if CMK_TRACE_ENABLED
    traceUserEvent(pe().evPut);
#endif
    if (msg(t)) return putMsg(e, t, src, bytes, offset, opts);
    void* stream = streamOf(t, opts, "CkPut");
    CmiCounter local = opts ? localOf(*opts, opts->local_ ? opts->local_->impl : nullptr, "CkPut") : nullptr;
    int rc = CmiPut(e->handle, offset, src, bytes, NULL, local, stream);
    if (rc != CMI_REGION_OK) failed(t, stream, rc, "CkPut", "CmiPut");
    e->issued += e->countIt;
  }
  static void get(void* dst, size_t bytes, const CkTarget& t, size_t offset, const CkPutOpts* opts) {
    CkTargetCache* e = enter(t, bytes, offset, "CkGet");
#if CMK_TRACE_ENABLED
    traceUserEvent(pe().evGet);
#endif
    if (msg(t)) return getMsg(e, dst, bytes, t, offset, opts);
    void* stream = streamOf(t, opts, "CkGet");
    CmiCounter local = opts ? localOf(*opts, opts->local_ ? opts->local_->impl : nullptr, "CkGet") : nullptr;
    int rc = CmiGet(dst, bytes, NULL, e->handle, offset, local, stream);
    if (rc != CMI_REGION_OK) failed(t, stream, rc, "CkGet", "CmiGet");
  }
};

void CkPut(const CkTarget& t, const void* src, size_t bytes) { CkTargetPath::put(t, src, bytes, 0, nullptr); }
void CkPut(const CkTarget& t, const void* src, size_t bytes, const CkPutOpts& opts) {
  CkTargetPath::put(t, src, bytes, opts.offset_, &opts);
}
void CkGet(void* dst, size_t bytes, const CkTarget& t) { CkTargetPath::get(dst, bytes, t, 0, nullptr); }
void CkGet(void* dst, size_t bytes, const CkTarget& t, const CkPutOpts& opts) {
  CkTargetPath::get(dst, bytes, t, opts.offset_, &opts);
}

void CkSignal(const CkTarget& t) {
  CkTargetCache* e = t.cache;
  if (e == nullptr) e = CkTargetFirstUse(t, "CkSignal");
#if CMK_ERROR_CHECKING
  else checkOriginPe(e, "CkSignal");
#endif
  char b[96];
  if (t.counterId == CkTarget::kNone)
    CkAbort("CkSignal: through a target of %s with no counter\n", describe(t.owner, b, sizeof(b)));
  if (CkTargetPath::msg(t)) {  // Message mode
    if (e->state == CkTargetCache::Destroyed) abortDestroyed("CkSignal", t.owner);
#if CMK_TRACE_ENABLED
    traceUserEvent(pe().evSignal);
#endif
    const DataHdr h = CkTargetPath::stagedHdr(e, t, OpSignal, 0, 0);
    sendStaged(t.owner, newDataMsg(h, nullptr, 0, "CkSignal", CkTargetPath::prioOf(t)));
    return;
  }
  if (e->state != CkTargetCache::Attached) prepare(e, t.owner, "CkSignal");
  recordEdge(e, t.owner, e->ownerPe, 0);
#if CMK_TRACE_ENABLED
  traceUserEvent(pe().evSignal);
#endif
  int rc = CmiSignal(e->handle);
  if (rc != CMI_REGION_OK) CkAbort("CkSignal: CmiSignal failed (%d)\n", rc);
  e->issued += 1;
}

/****************************** CkOrigin ******************************/

CkOrigin::CkOrigin(const CProxyElement_ArrayBase& p) {
  memset(&id, 0, sizeof(id));
  id.kind = CkObjId::ArrayElement;
  id.mgr = ((CkGroupID)p.ckGetArrayID()).idx;
  id.idx = p.ckGetIndex();
}

CkOrigin::CkOrigin(const CProxyElement_Group& p) {
  memset(&id, 0, sizeof(id));
  id.kind = CkObjId::GroupBranch;
  id.mgr = p.ckGetGroupID().idx;
  id.id = (CmiUInt8)p.ckGetGroupPe();
}

CkOrigin::CkOrigin(const CProxyElement_NodeGroup& p) {
  memset(&id, 0, sizeof(id));
  id.kind = CkObjId::NodeGroupBranch;
  id.mgr = p.ckGetGroupID().idx;
  id.id = (CmiUInt8)p.ckGetGroupPe();
}

CkOrigin::CkOrigin(const CProxy_Chare& p) {
  const CkChareID& c = p.ckGetChareID();
  if (c.onPE < 0)
    CkAbort("CkOrigin: this chare proxy names a virtual chare id (the proxy ckNew returns, or the CkChareID "
            "ckNew fills in); name a chare origin by the chare's own thisProxy, which the chare sends to the "
            "owner\n");
  memset(&id, 0, sizeof(id));
  id.kind = CkObjId::Chare;
  id.mgr = c.onPE;
  id.id = (CmiUInt8)(uintptr_t)c.objPtr;
}

/****************************** CkCounter ******************************/

namespace {
// A nodegroup's destroy called on another PE of its node is carried out on the
// owner's PE (owner calls must run there; a nodegroup's entry methods run on
// any PE of its node). The record's flag (destroySent), set before the message
// is sent, keeps a release that overtakes the message from starting another
// teardown.
bool forwardDestroy(const CkObjId& owner, int ownerPe, void* impl, bool& destroySent, int what,
                    const CkCallback& cb, const char* call) {
  if (owner.kind != CkObjId::NodeGroupBranch || CkMyPe() == ownerPe || CkNodeOf(ownerPe) != CkMyNode())
    return false;
#if CMK_ERROR_CHECKING
  char b[96];
  Chare* obj = runningObject(call);
  CkObjId me;
  if (obj != nullptr) objIdOf(obj, me);
  if (obj == nullptr || me.kind != owner.kind || me.mgr != owner.mgr)
    CkAbort("%s: called outside the owner object, %s\n", call, describe(owner, b, sizeof(b)));
#else
  (void)call;
#endif
  CkCallback c = cb;
  PUP::sizer sz;
  sz | c;
  CtlHdr h;
  memset(&h, 0, sizeof(h));
  h.op = OpDestroy;
  h.token = (uint64_t)(uintptr_t)impl;
  h.aux = what;
  std::vector<char> buf(sizeof(h) + sz.size());
  memcpy(buf.data(), &h, sizeof(h));
  PUP::toMem pm(buf.data() + sizeof(h));
  pm | c;
  destroySent = true;
  sendConverse(ownerPe, buf.data(), buf.size());
  return true;
}

void forwardRelease(int ownerPe, void* impl, int what) {
  CtlHdr h;
  memset(&h, 0, sizeof(h));
  h.op = OpRelease;
  h.token = (uint64_t)(uintptr_t)impl;
  h.aux = what;
  sendConverse(ownerPe, &h, sizeof(h));
}

// A CkCounter or CkRegion handle goes: a live object starts its teardown with
// no callback, on the owner's PE, and is freed once destroyed.
void releaseCounter(CkCounterImpl* c) {
  if (c == nullptr || g_exited.load(std::memory_order_relaxed)) return;
  if (c->state == CkPersistentState::Moved) {  // the copy a migration left behind
    deleteCounterImpl(c);
    return;
  }
  if (c->ownerPe != CkMyPe()) {
    forwardRelease(c->ownerPe, c, 2);
    return;
  }
  if (c->state == CkPersistentState::Live && !c->destroySent) {
    checkNotArriving(c->obj, "CkCounter (its handle released: assigned over or destroyed)");
    counterStartDestroy(c, CkCallback(CkCallback::ignore));
  }
  if (c->state == CkPersistentState::Destroyed)
    deleteCounterImpl(c);
  else
    c->handleGone = true;
}

void releaseRegion(CkRegionImpl* r) {
  if (r == nullptr || g_exited.load(std::memory_order_relaxed)) return;
  if (r->state == CkPersistentState::Moved) {
    deleteRegionImpl(r);
    return;
  }
  if (r->ownerPe != CkMyPe()) {
    forwardRelease(r->ownerPe, r, 1);
    return;
  }
  if (r->state == CkPersistentState::Live && !r->destroySent) {
    checkNotArriving(r->obj, "CkRegion (its handle released: assigned over or destroyed)");
    regionStartDestroy(r, CkCallback(CkCallback::ignore));
  }
  if (r->state == CkPersistentState::Destroyed)
    deleteRegionImpl(r);
  else
    r->handleGone = true;
}
}  // namespace

CkCounter::CkCounter(int n, const CkCallback& action, int flags, const CkEntryOptions* opts)
    : impl(nullptr), restored(false) {
  impl = newCounter(runningRecord("CkCounter"), n, action, flags, opts, "CkCounter");
}

CkCounter::CkCounter(int n) : impl(nullptr), restored(false) {
  impl = newCounter(runningRecord("CkCounter"), n, CkCallback(CkCallback::ignore), 0, nullptr, "CkCounter");
}

CkCounter& CkCounter::operator=(CkCounter&& o) noexcept {
  if (this != &o) {
    releaseCounter(impl);
    impl = o.impl;
    restored = o.restored;
    o.impl = nullptr;
    o.restored = false;
  }
  return *this;
}

CkCounter::~CkCounter() { releaseCounter(impl); }

void CkCounter::rearm(int n) {
  checkLiveCounter(impl, restored, "CkCounter::rearm");
  checkOwnerCall(impl->obj, impl->ownerPe, "CkCounter::rearm");
  char b[96];
  if (impl->flags & AutoRearm)
    CkAbort("CkCounter::rearm: the counter of %s re-arms itself (CkCounter::AutoRearm)\n",
            describe(impl->owner, b, sizeof(b)));
  if (hasAction(impl->action)) {
    if (impl->round < impl->armed)
      CkAbort("CkCounter::rearm: the counter of %s, round %u: re-armed before the round's action started; "
              "re-arm in the action or after it\n",
              describe(impl->owner, b, sizeof(b)), impl->armed);
    impl->armed++;
  }
  impl->armedN = n;
  impl->rearms++;
  CmiCounterRearm(impl->conv, n);
}

int CkCounter::value() const {
  checkLiveCounter(impl, restored, "CkCounter::value");
  checkOwnerCall(impl->obj, impl->ownerPe, "CkCounter::value");  // CmiCounterValue runs on the owner PE only
  return CmiCounterValue(impl->conv);
}

unsigned CkCounter::round() const { return impl ? impl->round : 0; }

CkTarget CkCounter::target(const CkOrigin& origin) const {
  checkLiveCounter(impl, restored, "CkCounter::target");
  checkOwnerCall(impl->obj, impl->ownerPe, "CkCounter::target");
  checkOrigin(origin, "CkCounter::target");
  CkTarget t;
  t.conv = CmiTargetMake(nullptr, CMI_PIECE_ALL, impl->conv);
  t.owner = impl->obj->self;
  t.origin = origin.id;
  t.regionId = CkTarget::kNone;
  t.piece = CMI_PIECE_ALL;
  t.counterId = impl->id;
  t.epoch = impl->obj->epoch;
  CkTargetPath::setPrio(t, impl);
  addOrigin(impl->obj, origin.id, CkTarget::kNone, CMI_PIECE_ALL, impl->id);
  return t;
}

void CkCounter::destroy(const CkCallback& cb) {
  // in the destructor of the copy a migration leaves behind: the counter lives on
  if (impl != nullptr && impl->state == CkPersistentState::Moved) return;
  checkLiveCounter(impl, restored, "CkCounter::destroy");
  char b[96];
  if (impl->destroySent)
    CkAbort("CkCounter::destroy: the counter of %s is destroyed\n", describe(impl->owner, b, sizeof(b)));
  if (forwardDestroy(impl->owner, impl->ownerPe, impl, impl->destroySent, 2, cb, "CkCounter::destroy"))
    return;
  checkOwnerCall(impl->obj, impl->ownerPe, "CkCounter::destroy");
  checkNotArriving(impl->obj, "CkCounter::destroy");
  counterStartDestroy(impl, cb);
}

namespace {

// The fields of a counter that travel with its owner element (CkCounter::pup,
// and a simple-form region's own counter): its state from CmiCounterMove,
// written at the pack (CkPersistentPack).
void pupCounterFields(PUP::er& p, CkCounterImpl* c) {
  p | c->id;
  p | c->action;
  p | c->flags;
  p | c->round;
  p | c->armed;
  p | c->armedN;
  p | c->rearms;
  p | c->ownedByRegion;
  p | c->stagedOwed;  // Message mode: it travels with the owner
  int hasPrio = c->prio != nullptr;
  p | hasPrio;
  if (hasPrio) {
    int q = c->prio ? c->prio->getQueueing() : 0, bits = c->prio ? c->prio->getPriorityBits() : 0;
    p | q;
    p | bits;
    std::vector<unsigned int> w((bits + 31) / 32, 0);
    if (!p.isUnpacking() && c->prio->getPriorityPtr() != nullptr && !w.empty())
      memcpy(w.data(), c->prio->getPriorityPtr(), w.size() * sizeof(unsigned int));
    if (!w.empty()) p(w.data(), w.size());
    if (p.isUnpacking()) {
      CkEntryOptions o;
      if (bits > 0) o.setPriority(bits, w.data());
      o.setQueueing(q);
      c->prio = copyOptions(&o);
    }
  }
  p((char*)&c->migrated, sizeof(c->migrated));
}

// A counter unpacked by its owner's migration continues here.
void counterArrived(CkCounterImpl* c, CkPersistentObj* po) {
  c->obj = po;
  c->owner = po->self;
  c->ownerPe = CkMyPe();
  c->state = CkPersistentState::Live;
  int cflags = 0;
  if (c->flags & CkCounter::AutoRearm) cflags |= CMI_COUNTER_AUTO_REARM;
  if (c->flags & CkCounter::CheckRounds) cflags |= CMI_COUNTER_CHECK_ROUNDS;
  c->conv = CmiCounterCreateFrom(&c->migrated, hasAction(c->action) ? CmiCounterActionFn(ckCounterFired, c)
                                                                    : CmiCounterActionNone(),
                                 cflags);
  po->counters[c->id] = c;
  po->live++;
}

// The record of the element whose pup unpacks a region or counter at its
// arrival (CkPersistentPupElement made it).
CkPersistentObj* arrivingRecord(const char* call) {
  bool raw;
  ArrayElement* ae = dynamic_cast<ArrayElement*>(currentObject(raw));
  CkPersistentObj* po = nullptr;
  if (ae != nullptr && !raw) {
    CkObjId me;
    objIdOf(ae, me);
    po = recordOfArray(ae->getCkLocRec(), me, false);
  }
  if (po == nullptr || !po->arrived)
    CkAbort("%s: a region or counter unpacked by a migration outside the pup of the array element that owns it\n",
            call);
  return po;
}

// At a migration's pack only the copy CkPersistentPack moved may be packed;
// a sizing pass (the load balancer's size of the element, too) sizes a live
// one as it would pack.
template <class Impl>
int migratingKind(PUP::er& p, const Impl* impl, const char* cls, const char* what) {
  if (impl == nullptr || impl->state == CkPersistentState::Destroyed) return 0;
  if (p.isPacking() && impl->state != CkPersistentState::Moved) {
    char b[96];
    CkAbort("%s::pup: a live %s of %s is packed by the migration of an object that is not its owner (a handle "
            "moved into another object)\n",
            cls, what, describe(impl->owner, b, sizeof(b)));
  }
  return 1;
}

}  // namespace

// At a migration a live counter travels with its owner element (its state is
// taken at the pack, CmiCounterMove) and continues at the new PE
// (CmiCounterCreateFrom). Otherwise a live counter is packed only for a
// checkpoint: it comes back empty, and marked so for a checkpoint.
void CkCounter::pup(PUP::er& p) {
  if (p.isMigration() && !p.isCheckpoint()) {
    // 0 empty, 1 live, 2 restored from a checkpoint (stays so)
    int kind = p.isUnpacking() ? 0 : restored ? 2 : migratingKind(p, impl, "CkCounter", "counter");
    p | kind;
    if (!p.isUnpacking()) {
      if (kind == 1) pupCounterFields(p, impl);
      return;
    }
    releaseCounter(impl);
    impl = nullptr;
    restored = kind == 2;
    if (kind == 1) {
      CkPersistentObj* po = arrivingRecord("CkCounter::pup");
      impl = new CkCounterImpl();
      pupCounterFields(p, impl);
      counterArrived(impl, po);
    }
    return;
  }
  int live = (impl != nullptr && impl->state != CkPersistentState::Destroyed) || restored;
  p | live;
  if (p.isUnpacking()) {
    releaseCounter(impl);
    impl = nullptr;
    restored = live != 0 && p.isCheckpoint();
  }
}

/****************************** CkRegion ******************************/

namespace {
CmiMemKind convKind(CkMem kind) { return kind == CkMem::Device ? CMI_MEM_DEVICE : CMI_MEM_HOST; }

CkRegionImpl* newRegion(void* buf, size_t bytes, CkMem kind, int device, bool alloc, const CkCallback* simple,
                        const char* call, int flags = 0) {
  if (flags & ~CkRegion::SkipDeadContents) CkAbort("%s: unknown flags %#x\n", call, flags);
  if (kind != CkMem::Host && kind != CkMem::Device) CkAbort("%s: unknown memory kind %d\n", call, (int)kind);
  if (kind == CkMem::Device) needDeviceOps(call, "a device region");
  else device = 0;
  if (simple != nullptr && !hasAction(*simple))
    CkAbort("%s: the simple form needs a callback\n", call);
#if CMK_REPLAYSYSTEM
  if (_ckRecordReplay && !pe().replayWarned) {
    pe().replayWarned = true;
    CkPrintf("Charm++> Warning: PE %d: regions and counters are outside record-replay; a put lands without a "
             "message, so a replay can differ from the recorded run\n",
             CkMyPe());
  }
#endif
  CkPersistentObj* po = runningRecord(call);
#if CMK_GPU
  // P41 (Q140): HAPI's pool does not count this memory when it admits an
  // arriving element (needsReservation), so a new PE could lack it. Every
  // array element is refused, also one that called setMigratable(false),
  // which a later setMigratable(true) undoes.
  if (alloc && kind == CkMem::Device && hapiDevPoolOn() && po->self.kind == CkObjId::ArrayElement) {
    char b[96];
    CkAbort("%s: device memory from CkRegion::alloc under +gpupool (owner %s) [combo P41]; give the region memory "
            "from CkDeviceMalloc instead (CkRegion(buf, bytes, CkMem::Device, device), pup_buffer_device and reopen "
            "in pup), or run without +gpupool\n",
            call, describe(po->self, b, sizeof(b)));
  }
#endif
  auto* r = new CkRegionImpl();
  r->obj = po;
  r->owner = po->self;
  r->ownerPe = CkMyPe();
  r->id = po->nextRegionId++;
  r->bytes = bytes;
  r->runtimeAllocated = alloc;
  r->skipDeadContents = (flags & CkRegion::SkipDeadContents) != 0;
  r->kind = kind;
  r->device = device;
  if (alloc) {
    r->base = CmiRegionAlloc(bytes, convKind(kind), device, 0, &r->conv);
  } else {
    r->base = buf;
    r->conv = CmiRegionCreate(buf, bytes, convKind(kind), device, 0);
  }
  po->regions[r->id] = r;
  po->live++;
  if (simple != nullptr) {
    r->own = newCounter(po, 1, *simple, CkCounter::AutoRearm, nullptr, call);
    r->own->ownedByRegion = true;
  }
  return r;
}
}  // namespace

CkRegion::CkRegion(void* buf, size_t bytes, CkMem kind, int device) : impl(nullptr), restored(false) {
  impl = newRegion(buf, bytes, kind, device, false, nullptr, "CkRegion");
}

CkRegion::CkRegion(void* buf, size_t bytes, const CkCallback& cb) : impl(nullptr), restored(false) {
  impl = newRegion(buf, bytes, CkMem::Host, 0, false, &cb, "CkRegion");
}

CkRegion::CkRegion(void* buf, size_t bytes, CkMem kind, int device, const CkCallback& cb)
    : impl(nullptr), restored(false) {
  impl = newRegion(buf, bytes, kind, device, false, &cb, "CkRegion");
}

CkRegion CkRegion::alloc(size_t bytes, CkMem kind, int device, int flags) {
  CkRegion r;
  r.impl = newRegion(nullptr, bytes, kind, device, true, nullptr, "CkRegion::alloc", flags);
  return r;
}

CkRegion& CkRegion::operator=(CkRegion&& o) noexcept {
  if (this != &o) {
    releaseRegion(impl);
    impl = o.impl;
    restored = o.restored;
    o.impl = nullptr;
    o.restored = false;
  }
  return *this;
}

CkRegion::~CkRegion() { releaseRegion(impl); }

void* CkRegion::data() const { return impl ? impl->base : nullptr; }
size_t CkRegion::size() const { return impl ? impl->bytes : 0; }

int CkRegion::addPiece(size_t offset, size_t bytes) {
  checkLiveRegion(impl, restored, "CkRegion::addPiece");
  checkOwnerCall(impl->obj, impl->ownerPe, "CkRegion::addPiece");
  int p = CmiRegionAddPiece(impl->conv, offset, bytes, NULL, 0);
  impl->pieces.emplace_back(offset, bytes);
  return p;
}

CkTarget CkRegion::makeTarget(int piece, const CkCounterImpl* c, const CkOrigin& origin, const char* call) const {
  checkLiveRegion(impl, restored, call);
  checkOwnerCall(impl->obj, impl->ownerPe, call);
  if (c != nullptr && c->state != CkPersistentState::Live) CkAbort("%s: the counter is destroyed\n", call);
  if (c != nullptr && c->obj != impl->obj) {
    char b1[96], b2[96];
    CkAbort("%s: a target's region and counter must belong to one object (design 10.3 step 3); the region is "
            "%s's, the counter %s's\n",
            call, describe(impl->owner, b1, sizeof(b1)), describe(c->owner, b2, sizeof(b2)));
  }
  checkOrigin(origin, call);
  CkTarget t;
  t.conv = CmiTargetMake(impl->conv, piece, c ? c->conv : nullptr);
  t.owner = impl->obj->self;
  t.origin = origin.id;
  t.regionId = impl->id;
  t.piece = piece;
  t.counterId = c ? c->id : CkTarget::kNone;
  t.epoch = impl->obj->epoch;
  t.flags = (c != nullptr && c == impl->own) ? CkTarget::SimpleForm : 0;
  CkTargetPath::setPrio(t, c);
  addOrigin(impl->obj, origin.id, t.regionId, piece, t.counterId);
  if (c == nullptr) impl->uncountedTargets = true;
  else if (std::find(impl->counterIds.begin(), impl->counterIds.end(), c->id) == impl->counterIds.end())
    impl->counterIds.push_back(c->id);
  return t;
}

CkTarget CkRegion::target(int piece, const CkCounter& c, const CkOrigin& origin) const {
  checkLiveCounter(c.impl, c.restored, "CkRegion::target");
  return makeTarget(piece, c.impl, origin, "CkRegion::target");
}

CkTarget CkRegion::target(const CkCounter& c, const CkOrigin& origin) const {
  checkLiveCounter(c.impl, c.restored, "CkRegion::target");
  return makeTarget(CMI_PIECE_ALL, c.impl, origin, "CkRegion::target");
}

CkTarget CkRegion::target(int piece, const CkOrigin& origin) const {
  return makeTarget(piece, nullptr, origin, "CkRegion::target");
}

CkTarget CkRegion::target(const CkOrigin& origin) const {
  checkLiveRegion(impl, restored, "CkRegion::target");
  if (impl->own == nullptr)
    CkAbort("CkRegion::target(origin): only for a region made with a callback (the simple form); "
            "for an uncounted whole region add one piece covering it and use target(0, origin)\n");
  return makeTarget(CMI_PIECE_ALL, impl->own, origin, "CkRegion::target");
}

// In the owner's pup, after a migration has unpacked a region of user memory
// and the program has unpacked its buffer: the region is registered again
// there, with its pieces. On an empty handle (a region destroyed before the
// migration or the checkpoint, never created, or restored from a checkpoint)
// it does nothing, as CkChannel::reopen on a destroyed channel, so that pup
// can call it on every unpack.
void CkRegion::reopen(void* buf) {
  char b[96];
  if (impl == nullptr) return;
  checkOwnerCall(impl->obj, impl->ownerPe, "CkRegion::reopen");
  if (!impl->awaitingReopen)
    CkAbort("CkRegion::reopen: the region of %s is not waiting for a buffer: call reopen once, in pup, when a "
            "migration has unpacked a region of user memory (one from CkRegion::alloc needs none)\n",
            describe(impl->owner, b, sizeof(b)));
  if (buf == nullptr)
    CkAbort("CkRegion::reopen: a null buffer for the region of %s\n", describe(impl->owner, b, sizeof(b)));
  if (impl->kind == CkMem::Device) {  // the device the buffer is on here
    int dev = needDeviceOps("CkRegion::reopen", "a device region")->pointerDevice(buf);
    if (dev == CMI_DEVICE_MANAGED)
      CkAbort("CkRegion::reopen: the region of %s is device memory, and %p is managed (unified) memory\n",
              describe(impl->owner, b, sizeof(b)), buf);
    if (dev < 0)
      CkAbort("CkRegion::reopen: the region of %s is device memory, and %p is not device memory\n",
              describe(impl->owner, b, sizeof(b)), buf);
    impl->device = dev;
  }
  impl->base = buf;
  impl->conv = CmiRegionCreate(buf, impl->bytes, convKind(impl->kind), impl->device, 0);
  for (const auto& pc : impl->pieces) CmiRegionAddPiece(impl->conv, pc.first, pc.second, NULL, 0);
  impl->awaitingReopen = false;
}

bool CkRegion::contentsLive() const {
  return impl == nullptr || impl->state != CkPersistentState::Moved || impl->contentsLive;
}

void CkRegion::destroy(const CkCallback& cb) {
  if (impl != nullptr && impl->state == CkPersistentState::Moved) return;  // as CkCounter::destroy
  checkLiveRegion(impl, restored, "CkRegion::destroy");
  char b[96];
  if (impl->destroySent)
    CkAbort("CkRegion::destroy: the region of %s is destroyed\n", describe(impl->owner, b, sizeof(b)));
  if (forwardDestroy(impl->owner, impl->ownerPe, impl, impl->destroySent, 1, cb, "CkRegion::destroy"))
    return;
  checkOwnerCall(impl->obj, impl->ownerPe, "CkRegion::destroy");
  checkNotArriving(impl->obj, "CkRegion::destroy");
  regionStartDestroy(impl, cb);
}

namespace {
// Device contents (doc/internals/persistent-family.md, Owner migration): the
// live contents of a CkRegion::alloc region of device memory travel as host
// bytes in the migration message, copied from the device at the pack and to
// the new PE's device at the unpack. Each copy runs on the device's runtime
// stream and the PE waits for it, running the table's poll: the only other
// completions registered with the table are reconverse's own batch
// completions, which only enqueue messages or issue network operations
// (message mode's copies, copyDone, only queue themselves for copyHandler),
// so no entry method or action runs inside the wait.
void deviceCopyWait(void* dst, const void* src, size_t n, int dev, const CkPersistentObj* po, const CkRegionImpl* r) {
  const CmiDeviceOps* ops = needDeviceOps("Migration", "the contents of a device region");
  char b[96];
  if (ops->poll == nullptr)
    CkAbort("Migration of %s: the device operations have no poll, which the copy of a device region's contents "
            "waits with\n",
            describe(po->self, b, sizeof(b)));
  void* stream = ops->runtimeStream(dev);
  const int sdev = stream != nullptr ? ops->copyAsync(dst, src, n, stream) : -1;
  if (sdev < 0)
    CkAbort("Migration of %s: the copy of %zu bytes of device region %u %s device %d could not be issued\n",
            describe(po->self, b, sizeof(b)), n, r->id, dst == r->base ? "to" : "from", dev);
  bool done = false;
  ops->onComplete(stream, sdev, [](void* arg) { *static_cast<bool*>(arg) = true; }, &done);
  while (!done) ops->poll();
}

// The device of this PE, for an arriving device region (Kale's decision Q103:
// a PE whose process sees no device aborts): the device current on this PE,
// which copyAsync returns for a copy of 0 bytes on the NULL stream. Under
// +gpumap block or roundrobin it is the one HAPI made current; under +gpumap
// none, the one the program made current (device 0 if none).
int arrivalDevice(const CkPersistentObj* po, const CkRegionImpl* r) {
  const CmiDeviceOps* ops = needDeviceOps("Migration", "an arriving device region");
  int dev;
  if (g_peDeviceForTest != nullptr) dev = g_peDeviceForTest();
  else if (ops->numDevices != nullptr && ops->numDevices() == 0) dev = -1;
  else dev = ops->copyAsync(nullptr, nullptr, 0, nullptr);
  if (dev < 0) {
    char b[96];
    CkAbort("Migration of %s to PE %d: an owner of a device region migrates only to PEs with a device (region %u "
            "is device memory, and this PE's process sees none) [combo P36]: map and balance the element only onto "
            "PEs with a device\n",
            describe(po->self, b, sizeof(b)), CkMyPe(), r->id);
  }
  return dev;
}
}  // namespace

// As CkCounter::pup. At a migration a region of user memory waits for
// reopen(buf) in the owner's pup; a region from CkRegion::alloc carries its
// contents, unless the pack found them dead (copied at the pack, since the
// pack ends the Converse region before the element's pup), and is allocated
// again at the new PE; one of device memory on the new PE's device, with its
// contents copied there before the unpack returns (Device contents).
void CkRegion::pup(PUP::er& p) {
  if (p.isMigration() && !p.isCheckpoint()) {
    int kind = p.isUnpacking() ? 0 : restored ? 2 : migratingKind(p, impl, "CkRegion", "region");
    p | kind;
    if (p.isUnpacking()) {
      releaseRegion(impl);
      impl = nullptr;
      restored = kind == 2;
      if (kind != 1) return;
    } else if (kind != 1) {
      return;
    }
    CkPersistentObj* po = p.isUnpacking() ? arrivingRecord("CkRegion::pup") : nullptr;
    CkRegionImpl* r = p.isUnpacking() ? new CkRegionImpl() : impl;
    p | r->id;
    p | r->bytes;
    p | r->runtimeAllocated;
    int memKind = (int)r->kind;
    p | memKind;
    r->kind = (CkMem)memKind;
    p | r->device;
    uint32_t np = (uint32_t)r->pieces.size();
    p | np;
    if (p.isUnpacking()) r->pieces.resize(np);
    for (auto& pc : r->pieces) {
      p | pc.first;
      p | pc.second;
    }
    p | r->counterIds;
    p | r->skipDeadContents;
    p | r->uncountedTargets;
    p | r->stagedOwed;  // Message mode: it travels with the owner
    int own = r->own != nullptr;
    p | own;
    if (own && p.isUnpacking()) r->own = new CkCounterImpl();
    if (own) pupCounterFields(p, r->own);
    if (p.isUnpacking()) {
      r->obj = po;
      r->owner = po->self;
      r->ownerPe = CkMyPe();
      if (r->kind == CkMem::Device) r->device = arrivalDevice(po, r);  // this PE's (Q103: aborts if none)
      if (r->runtimeAllocated) {
        r->base = CmiRegionAlloc(r->bytes, convKind(r->kind), r->device, 0, &r->conv);
        for (const auto& pc : r->pieces) CmiRegionAddPiece(r->conv, pc.first, pc.second, NULL, 0);
      } else {
        r->awaitingReopen = true;  // reopen(buf), later in this pup
      }
      po->regions[r->id] = r;
      po->live++;
      if (own) counterArrived(r->own, po);
      impl = r;
    }
    if (!r->runtimeAllocated) return;
    int carry = p.isUnpacking() ? 0 : r->contentsLive;
    p | carry;
    if (carry && p.isUnpacking() && r->kind == CkMem::Device && r->bytes > 0) {
      char* tmp = (char*)malloc(r->bytes);  // the message's bytes, then the device
      if (tmp == nullptr) {
        char b[96];
        CkAbort("Migration of %s: no memory for a region's %zu bytes\n", describe(po->self, b, sizeof(b)), r->bytes);
      }
      p(tmp, r->bytes);
      deviceCopyWait(r->base, tmp, r->bytes, r->device, po, r);
      free(tmp);
      pe().counts.deviceCopiesIn++;
    } else if (carry)
      p((char*)r->base, r->bytes);  // the copy at the pack, or the new memory
#if CMK_ERROR_CHECKING
    else if (p.isUnpacking() && r->kind == CkMem::Host)
      memset(r->base, 0xdb, r->bytes);  // unspecified: a program reading them sees 0xdb
#endif
    return;
  }
  int live = (impl != nullptr && impl->state != CkPersistentState::Destroyed) || restored;
  p | live;
  if (p.isUnpacking()) {
    releaseRegion(impl);
    impl = nullptr;
    restored = live != 0 && p.isCheckpoint();
  }
}

/****************************** CkTarget ******************************/

CkTarget::CkTarget()
    : regionId(kNone), piece(CMI_PIECE_ALL), counterId(kNone), epoch(0), flags(0), prioSet(0), prioQueueing(0),
      prioBits(0), prioWords{0, 0}, cache(nullptr) {
  memset(&conv, 0, sizeof(conv));
  memset(&owner, 0, sizeof(owner));
  memset(&origin, 0, sizeof(origin));
}

void CkTarget::copyData(const CkTarget& o) {
  conv = o.conv;
  owner = o.owner;
  origin = o.origin;
  regionId = o.regionId;
  piece = o.piece;
  counterId = o.counterId;
  epoch = o.epoch;
  flags = o.flags;
  prioSet = o.prioSet;
  prioQueueing = o.prioQueueing;
  prioBits = o.prioBits;
  prioWords[0] = o.prioWords[0];
  prioWords[1] = o.prioWords[1];
}

CkTarget::CkTarget(const CkTarget& o) : cache(o.cache) {
  copyData(o);
  if (cache != nullptr) CkTargetAddRef(cache);
}

CkTarget& CkTarget::operator=(const CkTarget& o) {
  if (this != &o) {
    if (o.cache != nullptr) CkTargetAddRef(o.cache);
    CkTargetCache* old = cache;
    copyData(o);
    cache = o.cache;
    if (old != nullptr) CkTargetRelease(old);
  }
  return *this;
}

size_t CkTarget::capacity() const { return regionId == kNone ? 0 : (size_t)conv.pieceBytes; }
bool CkTarget::hasRegion() const { return valid() && regionId != kNone; }
bool CkTarget::hasCounter() const { return valid() && counterId != kNone; }

namespace {
// The running object's entry for t, or null: none yet, or not its origin.
CkTargetCache* readyEntry(const CkObjId& origin, CkTargetCache* cache, const CkTargetKey& key) {
  if (cache != nullptr) return cache;
  bool raw;
  Chare* obj = currentObject(raw);
  if (obj == nullptr || raw) return nullptr;
  CkObjId me;
  objIdOf(obj, me);
  if (!sameObj(me, origin)) return nullptr;
  CkPersistentObj* po = recordOf(obj, me, false);
  if (po == nullptr) return nullptr;
  auto it = po->used.find(key);
  return it == po->used.end() ? nullptr : &it->second;
}
}  // namespace

// A copy not yet registered that carries an access newer than the request
// is ready: its first use takes that access (takeAccess).
bool CkTarget::ready() const {
  if (!valid()) return true;
  const CkTargetCache* e = readyEntry(origin, cache, keyOf(owner, regionId, piece, counterId));
  return e == nullptr || entryReady(e) || (cache == nullptr && epoch > e->waitEpoch);
}

void CkTarget::whenReady(const CkCallback& cb) const {
  if (ready()) {
    cb.send();
    return;
  }
  CkTargetCache* e = readyEntry(origin, cache, keyOf(owner, regionId, piece, counterId));
  if (!e->readyCbs) e->readyCbs.reset(new std::vector<CkCallback>());
  e->readyCbs->push_back(cb);
}

void CkTarget::pup(PUP::er& p) {
  p((char*)&conv, sizeof(conv));
  p((char*)&owner, sizeof(owner));
  p((char*)&origin, sizeof(origin));
  p | regionId;
  p | piece;
  p | counterId;
  p | epoch;
  p | flags;
  p | prioSet;
  p | prioQueueing;
  p | prioBits;
  p(prioWords, 2);
  if (p.isUnpacking()) {
    if (cache != nullptr) CkTargetRelease(cache);
    cache = nullptr;
    if (p.isCheckpoint()) flags |= RestoredFromCheckpoint;
    else if (valid()) CkTargetUnpacked(*this);
  }
}

/****************************** runtime hooks ******************************/

void CkPersistentInit(char** argv) {
  if (CmiGetArgFlagDesc(argv, "+persistent_test_no_count_hold",
                        "test only: an owner's migration between AtSync and ResumeFromSync does not wait for contributions in flight"))
    g_noCountHold = true;
  if (CmiGetArgFlagDesc(argv, "+region_messages",
                        "transfers through targets of array elements' host regions and counters go as messages, "
                        "so that such elements may migrate at any time"))
    g_messages = true;
  CkpvInitialize(PersistentPe*, persistentPe);
  CkpvAccess(persistentPe) = new PersistentPe();
  CkpvInitialize(int, persistentCtlHandlerIdx);
  CkpvAccess(persistentCtlHandlerIdx) = CmiRegisterHandler((CmiHandler)ctlHandler);
  CkpvInitialize(int, persistentActionHandlerIdx);
  CkpvAccess(persistentActionHandlerIdx) = CmiRegisterHandler((CmiHandler)queuedActionHandler);
  CkpvInitialize(int, persistentDataHandlerIdx);
  CkpvAccess(persistentDataHandlerIdx) = CmiRegisterHandler((CmiHandler)dataHandler);
  CkpvInitialize(int, persistentCopyHandlerIdx);
  CkpvAccess(persistentCopyHandlerIdx) = CmiRegisterHandler((CmiHandler)copyHandler);
  // process-wide; before any contribution
  CmiRegionSetQdHook(qdHook);
#if CMK_GPU
  // process-wide; before any device region or stream
  if (CkMyRank() == 0) {
    const CmiDeviceOps* ops = CmiDeviceOpsNative();
    CkAssert(ops != nullptr);  // reconverse is built with CUDA or HIP whenever charm is (its CMakeLists.txt)
    CmiRegionSetDeviceOps(ops);
    g_deviceOps.store(ops, std::memory_order_release);
  }
#endif
#if CMK_TRACE_ENABLED
  // the same order on every PE, so the same ids
  pe().evPut = traceRegisterUserEvent("CkPut", -1);
  pe().evGet = traceRegisterUserEvent("CkGet", -1);
  pe().evSignal = traceRegisterUserEvent("CkSignal", -1);
  pe().evRound = traceRegisterUserEvent("counter round", -1);
#endif
}

namespace {

// What an origin must not have when it is packed: transfers in flight, whose
// sources and destinations the pack frees, including those on handles an
// owner's detach took (until its callback). A detach callback pending keeps
// the record on this PE after the element leaves (maybeFree); its reply
// needs only the record's id and the counts it carries.
int heldBy(const CkPersistentObj* po) {
  // gets by message, and message mode's device copies (Message mode)
  int n = po->detachInFlight + (int)po->msgGets.size() + po->msgCopies;
  for (const auto& kv : po->used)
    if (kv.second.state == CkTargetCache::Attached) n += CmiAttachmentInFlight(kv.second.handle);
  return n;
}

// The owner made direct targets for objects other than itself (whose access
// updates it then waits for); targets in message mode get none.
bool hasOtherOrigins(const CkPersistentObj* po) {
  if (msgOwner(po)) return false;
  for (const CkOriginRec& o : po->origins)
    if (!toSelf(po, o.origin) && !arrayGoneHere(o.origin)) return true;
  return false;
}

// Whether a region's contents must travel with its owner's migration
// (doc/internals/persistent-family.md, Owner migration, "Dead contents"): an
// alloc region's always do unless made with SkipDeadContents; they are dead
// when every target of the region names a counter, and each of those
// counters has been re-armed and has had no contribution since (its value is
// still the N it was armed with; a fired round not re-armed makes it smaller).
bool regionContentsLive(const CkPersistentObj* po, const CkRegionImpl* r) {
  if ((r->runtimeAllocated && !r->skipDeadContents) || r->uncountedTargets || r->counterIds.empty()) return true;
  for (uint32_t id : r->counterIds) {
    auto it = po->counters.find(id);
    if (it == po->counters.end()) return true;
    const CkCounterImpl* c = it->second;
    if (c->rearms == 0 || c->armedN <= 0 || CmiCounterValue(c->conv) != c->armedN) return true;
  }
  return false;
}

// A destroy of the owner's is in progress: its migration aborts (packOwner).
bool destroyInProgress(const CkPersistentObj* po) {
  if (!po->teardowns.empty()) return true;
  for (const auto& kv : po->regions)
    if (kv.second->state != CkPersistentState::Live) return true;
  for (const auto& kv : po->counters)
    if (kv.second->state != CkPersistentState::Live) return true;
  return false;
}

// What delays an element's migration at its load-balancing step until it
// clears (doc/internals/persistent-family.md, Step holds), described in buf.
enum class StepHold { None, Transfers, Queued, Pending, Counts, Contributions, Gets, Destroying };

// Once the owner has asked its origins for their counts (requestCounts):
// Counts while a reply has not come, Contributions while a region has fewer
// puts without a counter landed than reported (counters: ownerHoldCause).
StepHold countsCause(const CkPersistentObj* po, char* buf, size_t n) {
  if (!po->countsAsked) return StepHold::None;
  if (!po->countsWaiting.empty()) {
    char b[96];
    snprintf(buf, n, "the counts of contributions issued by %zu of its origin objects have not come, among them %s "
             "(an array element never inserted never answers)",
             po->countsWaiting.size(), describe(*po->countsWaiting.begin(), b, sizeof(b)));
    return StepHold::Counts;
  }
  for (const auto& kv : po->regions) {
    const CkRegionImpl* r = kv.second;
    const uint64_t landed = CmiRegionLandedUncounted(r->conv);
    if (landed < r->expectedUncounted) {
      snprintf(buf, n, "contributions in flight: %" PRIu64 " of the %" PRIu64 " puts without a counter into region "
               "%u that its origins reported have landed", landed, r->expectedUncounted, r->id);
      return StepHold::Contributions;
    }
  }
  return StepHold::None;
}

// The owner's part, for a record with no destroy in progress: a round that
// has fired and whose action has not started or is queued, a counter with
// fewer contributions landed than are owed (counterLanded: those its origins
// reported, and its .local completions), and the causes of countsCause. A partly
// filled round travels with the owner (Kale's decision Q62).
StepHold ownerHoldCause(const CkPersistentObj* po, char* buf, size_t n) {
  for (const auto& kv : po->counters) {
    const CkCounterImpl* c = kv.second;
    if (hasAction(c->action) && CmiCounterActionPending(c->conv)) {
      snprintf(buf, n, "round %u of counter %u has fired and its action has not started", c->round + 1, c->id);
      return StepHold::Pending;
    }
    if (c->queued > 0) {
      snprintf(buf, n, "the action of round %u of counter %u is queued (at its priority) and has not run", c->round,
               c->id);
      return StepHold::Queued;
    }
    if (!counterLanded(c)) {
      snprintf(buf, n, "counter %u: %" PRId64 " of %" PRIu64 " owed have landed (%" PRIu64 " reported by origins, %"
               PRIu64 " .local completions); by message %" PRId64 " not yet applied", c->id,
               directLanded(c), c->expected + c->localIssued, c->expected,
               c->localIssued, c->stagedOwed);
      return StepHold::Contributions;
    }
  }
  return countsCause(po, buf, n);
}

// The element's direct transfers in flight (heldBy), the owner's part, then
// its gets by message waiting for their replies.
StepHold stepHoldCause(const CkPersistentObj* po, char* buf, size_t n) {
  if (const int k = heldBy(po) - (int)po->msgGets.size()) {
    snprintf(buf, n, "%d of its transfers are in flight (counting those through targets whose owner is destroying "
             "them, until the destroy is confirmed done)", k);
    return StepHold::Transfers;
  }
  const StepHold k = ownerHoldCause(po, buf, n);
  if (k != StepHold::None || po->msgGets.empty()) return k;
  snprintf(buf, n, "%zu of its gets by message have not completed (their replies, or the replies' copies into "
           "device memory)", po->msgGets.size());
  return StepHold::Gets;
}

// What makes an owner not quiet when it is packed at its load-balancing step,
// or null: a destroy in progress, or a cause of a step hold that arose after
// the hold was checked (in ckAboutToMigrate).
// A destroy in progress of po's, in words: a counter's destroy ends only
// after the destroys of the regions whose targets name it, so a live such
// region is named.
void destroyText(const CkPersistentObj* po, char* buf, size_t n) {
  for (const auto& c : po->counters) {
    if (c.second->state == CkPersistentState::Live) continue;
    for (const auto& r : po->regions) {
      const std::vector<uint32_t>& ids = r.second->counterIds;
      if (r.second->state == CkPersistentState::Live && std::find(ids.begin(), ids.end(), c.first) != ids.end()) {
        snprintf(buf, n,
                 "a destroy is in progress: that of its counter %u, which waits for the destroy of its region %u, "
                 "whose targets name it; destroy that region before the migration, or together with the counter",
                 c.first, r.first);
        return;
      }
    }
  }
  snprintf(buf, n, "a destroy is in progress (of one of its regions or counters)");
}

const char* ownerNotQuiet(const CkPersistentObj* po, char* buf, size_t n) {
  if (destroyInProgress(po)) {
    destroyText(po, buf, n);
    return buf;
  }
  return ownerHoldCause(po, buf, n) != StepHold::None ? buf : nullptr;
}

// Aborts when the owner is not quiet (ownerNotQuiet) at its pack; cell: the
// matrix cell of the migration (M4 at a step; P3, M24 or M40 outside one).
void abortIfNotQuiet(const CkPersistentObj* po, const char* cell) {
  char b[96], why[256];
  if (const char* w = ownerNotQuiet(po, why, sizeof(why)))
    CkAbort("Migration of %s: %s [combo %s]. A destroy in progress at a load-balancing step aborts the migration "
            "of an element that owns regions or counters (outside a step, under +region_messages, it delays it); "
            "an action or a transfer in progress delays it until complete, but one begun in ckAboutToMigrate, "
            "after that check, aborts it\n",
            describe(po->self, b, sizeof(b)), w, cell);
}

// At the pack: the owner's regions and counters leave their Converse objects.
// Contents of CkRegion::alloc regions are copied first, unless dead (only with
// SkipDeadContents), since CmiRegionDestroy may free the memory at once, and it
// must come before CmiCounterMove, which refuses a counter paired with a live
// region. Every origin detached at the count request (requestCounts), unless
// +persistent_test_no_count_hold turned the request off.
void packOwner(CkPersistentObj* po, const char* cell) {
  char b[96];
  abortIfNotQuiet(po, cell);
  for (auto& kv : po->regions) {
    CkRegionImpl* r = kv.second;
    r->contentsLive = regionContentsLive(po, r);
    if (r->runtimeAllocated && !r->contentsLive) {
      r->base = nullptr;  // not carried; the new PE's memory has unspecified contents
      pe().counts.contentsSkipped++;
    } else if (r->runtimeAllocated) {
      r->packed = (char*)malloc(r->bytes);
      if (r->packed == nullptr) CkAbort("Migration of %s: no memory for a region's %zu bytes\n",
                                        describe(po->self, b, sizeof(b)), r->bytes);
      if (r->kind == CkMem::Device && r->bytes > 0) {  // from the device, waited for (Device contents)
        CmiRegionLandedUncounted(r->conv);  // flushes landed uncounted network writes for the copy
        deviceCopyWait(r->packed, r->base, r->bytes, r->device, po, r);
        pe().counts.deviceCopiesOut++;
      } else {
        memcpy(r->packed, r->base, r->bytes);
      }
      r->base = r->packed;
    }
  }
  abortIfNotQuiet(po, cell);  // a round that fired while deviceCopyWait polled
  if (po->countsAsked) {  // for tests: what landed matches what is owed
    bool exact = true, over = false;
    for (const auto& kv : po->counters) {
      const int64_t landed = directLanded(kv.second), owed = (int64_t)(kv.second->expected + kv.second->localIssued);
      exact = exact && landed == owed;
      over = over || landed > owed;
    }
    for (const auto& kv : po->regions) {
      const uint64_t landed = CmiRegionLandedUncounted(kv.second->conv);
      exact = exact && landed == kv.second->expectedUncounted;
      over = over || landed > kv.second->expectedUncounted;
    }
    pe().counts.packsExact += exact;
    pe().counts.packsOver += over;
  }
  for (auto& kv : po->regions) {
    CmiRegionDestroy(kv.second->conv, 0, nullptr, nullptr);
    kv.second->conv = nullptr;
    kv.second->state = CkPersistentState::Moved;
  }
  for (auto& kv : po->counters) {
    CmiCounterMove(kv.second->conv, &kv.second->migrated);
    kv.second->conv = nullptr;
    kv.second->state = CkPersistentState::Moved;
  }
  po->countsAsked = false;
  po->countsWaiting.clear();
  po->epoch++;
  po->live = 0;
  po->moved = true;
  pe().counts.moved++;
  // acknowledgements by incarnation no longer find it here
  auto it = pe().byInc.find(po->self.inc);
  if (it != pe().byInc.end() && it->second == po) pe().byInc.erase(it);
}

// The access update: to each origin object, its targets' new CmiTargets. The
// objects other than the owner itself are waited for (acksWaiting).
void sendUpdates(CkPersistentObj* po, double arrived) {
  // Each region is paired again with the counters its targets name
  // (counterIds), as makeTarget paired them, also when no origin record of the
  // pair is left (the origins' array was destroyed), so that a counter's
  // Converse destroy completes after those regions' destroys: regionLanded
  // reads the counter (doc/internals/persistent-family.md, Owner migration).
  // In message mode a message through them that comes after the counter's
  // destroy began needs the counter too (handleOwnerData).
  for (const auto& kv : po->regions)
    for (uint32_t id : kv.second->counterIds) {
      auto it = po->counters.find(id);
      if (it != po->counters.end()) CmiTargetMake(kv.second->conv, CMI_PIECE_ALL, it->second->conv);
    }
  std::unordered_map<CkObjId, std::vector<AccessItem>, ObjHash, ObjEq> byObj;
  for (const CkOriginRec& o : po->origins) {
    if (msgOwner(po)) break;  // its origins' transfers find it by message: no update
    // every region and counter its records name has arrived (CkPersistentArrived)
    CkRegionImpl* r = o.regionId != CkTarget::kNone ? po->regions.at(o.regionId) : nullptr;
    CkCounterImpl* c = o.counterId != CkTarget::kNone ? po->counters.at(o.counterId) : nullptr;
    AccessItem it;
    it.key = keyOf(po->self, o.regionId, o.piece, o.counterId);
    it.conv = CmiTargetMake(r ? r->conv : nullptr, o.piece, c ? c->conv : nullptr);
    byObj[o.origin].push_back(it);
  }
  std::vector<char> buf;
  for (auto& kv : byObj) {
    CtlHdr h;
    memset(&h, 0, sizeof(h));
    h.op = OpUpdate;
    h.ownerPe = CkMyPe();
    h.token = po->epoch;
    h.t = arrived;
    h.ownerInc = po->self.inc;
    h.owner = po->self;
    h.dest = kv.first;
    h.n = (int32_t)kv.second.size();
    buf.resize(sizeof(h) + kv.second.size() * sizeof(AccessItem));
    memcpy(buf.data(), &h, sizeof(h));
    memcpy(buf.data() + sizeof(h), kv.second.data(), kv.second.size() * sizeof(AccessItem));
    if (toSelf(po, h.dest)) {
      handleUpdate(po, reinterpret_cast<const CtlHdr*>(buf.data()),
                   reinterpret_cast<const AccessItem*>(buf.data() + sizeof(h)));
    } else if (!arrayGoneHere(h.dest)) {
      po->acksWaiting.insert(h.dest);
      sendToObject(h.dest, buf.data(), buf.size());
    }
  }
  if (!po->acksWaiting.empty()) {  // the wait heldWatch reports
    po->heldSince = CkWallTimer();
    po->heldWarned = 0;
  }
  if (g_stats) pe().stats.origins.add((double)po->acksWaiting.size());
}

// The record waits no more: the held arrival goes to the balancer once no
// record that shares it waits, whether or not the element and its location
// record still exist (CkPersistentArrived).
void releaseHeld(CkPersistentObj* po) {
  CkHeldArrival* h = po->held;
  if (h == nullptr) return;
  po->held = nullptr;
  if (--h->waiting > 0) return;
  if (po->rec == nullptr) pe().counts.heldAfterDelete++;
  h->report();
  delete h;
}

// No origin object of the record waits any more: its held arrival is
// reported, then the destroys that waited start (they may free the record).
void acksDone(CkPersistentObj* po) {
  releaseHeld(po);
  startDeferredDestroys(po);
}

// One origin object fewer to wait for; the last records the wait.
void handleUpdateAck(const CtlHdr* h) {
  auto it = pe().byInc.find(h->ownerInc);
  if (it == pe().byInc.end()) return;
  CkPersistentObj* po = it->second;
  pe().counts.acked++;
  if (po->acksWaiting.erase(h->dest) == 0 || !po->acksWaiting.empty()) return;
  if (g_stats) pe().stats.ackWait.add(CkWallTimer() - po->arrivedAt);
  acksDone(po);
}

// The origins an owner asks for counts, and their targets' keys: every origin
// whose array is not gone (requestCounts).
std::unordered_map<CkObjId, std::vector<CkTargetKey>, ObjHash, ObjEq> askedOrigins(const CkPersistentObj* po) {
  std::unordered_map<CkObjId, std::vector<CkTargetKey>, ObjHash, ObjEq> byObj;
  if (msgOwner(po)) return byObj;
  for (const CkOriginRec& o : po->origins)
    if (!arrayGoneHere(o.origin)) byObj[o.origin].push_back(keyOf(po->self, o.regionId, o.piece, o.counterId));
  return byObj;
}

// A count request or its cancel to each asked origin, with the owner's epoch
// and the request's number; the owner's own is handled at once.
void sendToAsked(CkPersistentObj* po, int32_t op,
                 const std::unordered_map<CkObjId, std::vector<CkTargetKey>, ObjHash, ObjEq>& byObj) {
  std::vector<char> buf;
  for (auto& kv : byObj) {
    CtlHdr h;
    memset(&h, 0, sizeof(h));
    h.op = op;
    h.ownerPe = CkMyPe();
    h.token = po->countsReq;
    h.aux = (int32_t)po->epoch;
    h.ownerInc = po->self.inc;
    h.owner = po->self;
    h.dest = kv.first;
    h.n = (int32_t)kv.second.size();
    buf.resize(sizeof(h) + kv.second.size() * sizeof(CkTargetKey));
    memcpy(buf.data(), &h, sizeof(h));
    memcpy(buf.data() + sizeof(h), kv.second.data(), kv.second.size() * sizeof(CkTargetKey));
    const auto* hp = reinterpret_cast<const CtlHdr*>(buf.data());
    const auto* keys = reinterpret_cast<const CkTargetKey*>(buf.data() + sizeof(h));
    if (toSelf(po, h.dest)) {
      if (op == OpCountRequest) handleCountRequest(po, hp, keys);
      else handleCountCancel(po, hp, keys);
    } else {
      if (op == OpCountRequest) po->countsWaiting.insert(h.dest);
      sendToObject(h.dest, buf.data(), buf.size());
    }
  }
}

// Contributions in flight (doc/internals/persistent-family.md, Step holds):
// when the balancer migrates an owner whose targets other objects hold, it
// asks each of them for its transfers through those targets since its last
// report, which add to those of earlier destroys (applyCounts), and its
// migration is held until as many have landed (counterLanded, countsCause).
// Every origin is asked, whatever the number of processes. Its answer makes
// its targets not ready until the access update (CkTarget::ready), also for
// an array element whose array does not join the step, which would otherwise
// put into the old buffer while the owner is in transit. A reply that waits
// for a transfer in flight waits for this process's detach notice
// (CmiDetachTargets), which goes once every attachment of the process to the
// region or counter is detached, so an origin not asked would keep it from
// coming.
void requestCounts(CkPersistentObj* po) {
  if (po->countsAsked || po->live == 0 || g_noCountHold || !hasOtherOrigins(po)) return;
  const auto byObj = askedOrigins(po);
  if (byObj.empty()) return;
  po->countsAsked = true;
  po->countsReq = (uint32_t)pe().nextToken++;
  pe().counts.countRequests++;
  sendToAsked(po, OpCountRequest, byObj);
}

void recheckStepHold(CkPersistentObj* po);
void stepHoldSoon(CkPersistentObj* po);
void countsIn(CkPersistentObj* po);

// An origin's counts restarted when it replied, so a reply is applied
// whenever its owner record is here, unpacked since the request (by
// incarnation and epoch); after the pack it is not (the owner was packed
// only once every reply had come, or is gone). A reply that answers no
// request carries the counts of an origin deleted with its array.
void handleCountReply(const CtlHdr* h, const CkTargetCount* counts) {
  auto it = pe().byInc.find(h->ownerInc);
  if (it == pe().byInc.end() || it->second->epoch != (uint32_t)h->token) return;
  CkPersistentObj* po = it->second;
  applyCounts(po, h->dest, counts, h->n);
  if (po->countsWaiting.erase(h->dest) == 0) {
    pe().counts.countsUnasked++;
    return;
  }
  pe().counts.countsReported++;
  if (po->countsWaiting.empty()) countsIn(po);
}

// Every asked origin has replied, or its array is gone: the hold is checked
// again, then the destroys that waited start (they may free the record).
void countsIn(CkPersistentObj* po) {
  if (po->stepHeld) {
    recheckStepHold(po);
    if (po->stepHeld) stepHoldSoon(po);  // the contributions land at poll time
  }
  startDeferredDestroys(po);
}

// Step holds (doc/internals/persistent-family.md, Step holds). A held
// element's causes are checked again as actions run (ckCounterFired,
// queuedActionHandler) and by stepHoldPoll while a hold waits on this PE: a
// transfer's completion and a round of a counter without an action call
// nothing here. The poll's interval starts at kStepPollFirstMs when a hold
// is raised and doubles up to kStepPollMaxMs. Each hold is counted for
// quiescence detection until it is dropped. Holds that persist are reported
// once per PE, first after kStepHoldFirst seconds, then every kStepHoldEvery.
const double kStepPollFirstMs = 0.05, kStepPollMaxMs = 1.0, kStepHoldFirst = 5.0, kStepHoldEvery = 10.0;

void stepHoldPoll(void*, double);

void dropStepHold(CkPersistentObj* po) {
  std::vector<CkPersistentObj*>& v = pe().stepHeld;
  const int k = po->stepHeldIdx;
  v[k] = v.back();
  v[k]->stepHeldIdx = k;
  v.pop_back();
  po->stepHeld = false;
  po->heldAsync = false;
  po->stepHeldIdx = -1;
  qdProcess(1);
}

// For tests: a hold's cause, counted when the hold is raised and, outside a
// step, when a recheck finds another cause.
void countHold(CkPersistentObj* po, StepHold k) {
  if ((uint8_t)k == po->heldCause) return;
  po->heldCause = (uint8_t)k;
  CkPersistentMigrationCounts& c = pe().counts;
  switch (k) {
    case StepHold::Transfers: c.holdTransfers++; break;
    case StepHold::Queued: c.holdQueued++; break;
    case StepHold::Pending: c.holdPending++; break;
    case StepHold::Gets: c.holdGets++; break;
    case StepHold::Destroying: c.holdDestroys++; break;
    default: c.holdCounts++; break;
  }
}

void raiseStepHold(CkLocRec* rec, CkPersistentObj* po, StepHold k) {
  PersistentPe& p = pe();
  po->stepHeld = true;
  po->stepHeldSince = CkWallTimer();
  po->stepHeldIdx = (int)p.stepHeld.size();
  p.stepHeld.push_back(po);
  qdCreate(1);  // dropStepHold processes it
  po->heldCause = 0;
  countHold(po, k);
  rec->noteMigrationHold(CkMigrationHoldKind::RegionWork);
  p.stepPollMs = kStepPollFirstMs;
  if (!p.stepPollOn) {
    p.stepPollOn = true;
    CcdCallFnAfter(stepHoldPoll, nullptr, p.stepPollMs);
  }
}

// rec is set while a record is held: the sites that clear it drop the hold.
void recheckStepHold(CkPersistentObj* po) {
  char why[200];
  // a destroy begun meanwhile aborts a step's migration at its pack, and holds
  // a migration outside a step (Message mode)
  if (destroyInProgress(po)) {
    if (po->heldAsync) return;
  } else {
    const StepHold k = stepHoldCause(po, why, sizeof(why));
    if (k != StepHold::None) {
      if (po->heldAsync) countHold(po, k);  // (a step's hold counts its first cause only)
      return;
    }
  }
  dropStepHold(po);
  pe().counts.holdsReleased++;
  // posts the migration's resume, once no other hold remains; never inline
  po->rec->noteMigrationRelease();
}

void stepHoldRecheck(CmiUInt8 inc) {
  auto it = pe().byInc.find(inc);
  if (it != pe().byInc.end() && it->second->stepHeld) recheckStepHold(it->second);
}

// The last count reply left a hold for contributions: one recheck at the
// first poll interval, and the poll's back-off starts again.
void stepHoldSoon(CkPersistentObj* po) {
  pe().stepPollMs = kStepPollFirstMs;
  CcdCallFnAfter([](void* a, double) { stepHoldRecheck((CmiUInt8)(uintptr_t)a); }, (void*)(uintptr_t)po->self.inc,
                 kStepPollFirstMs);
}

// What a held migration waits for, in words, for stepHoldPoll's warning:
// outside a step a destroy in progress holds it (Message mode), which
// stepHoldCause does not describe.
void holdText(const CkPersistentObj* po, char* buf, size_t n) {
  buf[0] = '\0';
  if (po->heldAsync && destroyInProgress(po)) return destroyText(po, buf, n);
  if (stepHoldCause(po, buf, n) == StepHold::None) snprintf(buf, n, "nothing now; released at the next check");
}

void stepHoldPoll(void*, double) {
  PersistentPe& p = pe();
  p.stepScratch.assign(p.stepHeld.begin(), p.stepHeld.end());  // recheck changes stepHeld
  for (CkPersistentObj* po : p.stepScratch) recheckStepHold(po);
  const double now = CkWallTimer();
  double oldest = now;
  for (CkPersistentObj* po : p.stepHeld) oldest = std::min(oldest, po->stepHeldSince);
  if (!p.stepHeld.empty() && now - oldest >= kStepHoldFirst && now - p.stepWarned >= kStepHoldEvery) {
    p.stepWarned = now;
    std::string list;
    for (size_t k = 0; k < p.stepHeld.size() && k < 3; k++) {
      char b[96], why[256], line[480];
      CkPersistentObj* po = p.stepHeld[k];
      holdText(po, why, sizeof(why));
      snprintf(line, sizeof(line), "%s%s%s, for %.0f s: %s", k > 0 ? "; " : "", describe(po->self, b, sizeof(b)),
               po->heldAsync ? " (outside a step, +region_messages)" : "", now - po->stepHeldSince, why);
      list += line;
    }
    CkPrintf("[%d] Warning: %zu migration(s) of owners or origins of regions are held, among them %s. A "
             "load-balancing step does not end until its migrations are made\n",
             CkMyPe(), p.stepHeld.size(), list.c_str());
    fflush(stdout);  // the warning outlasts an abort that may follow
  }
  p.stepPollOn = !p.stepHeld.empty();
  if (!p.stepPollOn) return;
  CcdCallFnAfter(stepHoldPoll, nullptr, p.stepPollMs);
  p.stepPollMs = std::min(2 * p.stepPollMs, kStepPollMaxMs);
}

}  // namespace

// Whether this PE has an array element that owns live regions or counters with
// origins other than itself: the balancer then resumes the step on every PE
// together (LBManager::stepSyncBit), so that no origin resumes before it has
// the owner's new access. One pass over the PE's records, once per step.
bool CkPersistentStepNeedsSync() {
  for (const auto& kv : pe().byInc) {
    const CkPersistentObj* po = kv.second;
    if (po->rec != nullptr && po->live > 0 && hasOtherOrigins(po)) return true;
  }
  return false;
}

int CkPersistentLiveCount() {
  if (!CkpvInitialized(persistentPe) || CkpvAccess(persistentPe) == nullptr) return 0;
  int n = (int)pe().teardowns.size();
  for (const auto& kv : pe().byInc) n += kv.second->live + kv.second->handles;
  return n;
}

namespace {

// Which migration to toPe outside a blocking step this is, as a cell id of
// the feature matrix (doc/internals/feature-combinations.md): one the
// balancer did not order, or to another PE than the one it ordered
// (migrateMe, ckMigrate: P3), an asynchronous step (+LBAsync, AtSync(0),
// AtSyncStart(0): M24), or a step the element or a bound element did not
// join (AtSync by one element, nAbsent > 0: M40).
const char* asyncCell(CkLocRec* rec, int toPe, int nAbsent) {
#if CMK_LBDB_ON
  if (!rec->isLBOrderedMigrate() || rec->lbOrderedTo != toPe) return "P3";
  if (_lb_args.lbAsync() || rec->lbOrderedAsync) return "M24";
  return nAbsent > 0 ? "M40" : "M24";
#else
  (void)rec;
  (void)toPe;
  (void)nAbsent;
  return "P3";
#endif
}

bool ownsDeviceRegion(const CkPersistentObj* po) {
  for (const auto& kv : po->regions)
    if (kv.second->kind == CkMem::Device) return true;
  return false;
}

// The element of po's record on this PE (rec's), or null.
CkMigratable* elementOf(CkLocRec* rec, const CkPersistentObj* po) {
  CkGroupID g;
  g.idx = po->self.mgr;
  auto* a = static_cast<CkArray*>(CkLocalBranch(g));
  return a != nullptr ? a->lookup(rec->getID()) : nullptr;
}

// M122 (Kale's decisions Q224 and Q228): under +region_messages, an owner of
// a device region that the balancer migrates (rec's move to toPe is its
// order) at a step it did not join (it had not called AtSync or AtSync(0)
// when the order came; M40's step, also under +LBAsync) cannot have finished
// its device work on the region before the migration (rule P32), which the
// runtime's copies do not wait for, unless the move leaves from the element's
// own safe point (atSafePoint): its window was closed (ReadyMigrate(false))
// when the order came, or when the move was parked later, and its
// ReadyMigrate(true) let the move go (CkLocRec::checkBufferedMigration), the
// point at which the program says its device work is done (Q228; the runtime
// cannot check that). Whether it joined is the element's at the order
// (CkMigratable::lbOrderJoined, recorded for every element of rec whatever
// records it had), since a move held past the step's resume no longer sees
// the element in the step, and its first region may come after the order.
bool unjoinedDeviceMove(CkLocRec* rec, int toPe, const CkPersistentObj* po, bool atSafePoint) {
#if CMK_LBDB_ON
  if (atSafePoint || !rec->isLBOrderedMigrate() || rec->lbOrderedTo != toPe || !ownsDeviceRegion(po)) return false;
  const CkMigratable* el = elementOf(rec, po);
  CkAssert(el != nullptr);  // the element is the one migrating
  return el->lbOrderJoined == 0;
#else
  (void)rec;
  (void)toPe;
  (void)po;
  (void)atSafePoint;
  return false;
#endif
}

// The remedy +region_messages offers a record that a migration outside a
// step refuses, or why it does not: under the option only direct
// attachments are refused, and an owner of a device region that did not join
// the step that moves it is refused there too, unless the move leaves from
// its safe point (M122).
const char* msgRemedy(CkLocRec* rec, int toPe, const CkPersistentObj* po, bool atSafePoint) {
  if (g_messages)
    return " (+region_messages does not cover it: it holds attachments of direct targets, those of regions of "
           "owners that are not array elements)";
  if (unjoinedDeviceMove(rec, toPe, po, atSafePoint))
    return " Or run with +region_messages, under which an array element that holds no attachment of a direct "
           "target migrates at any time; but an element that owns a region of device memory and does not join "
           "the step that moves it is refused there too unless the move leaves from its own ReadyMigrate(true) "
           "[combo M122]";
  return " Or run with +region_messages, under which an array element that holds no attachment of a direct "
         "target migrates at any time";
}

}  // namespace

void CkPersistentDeparts(CkLocRec* rec, int toPe, bool atSafePoint) {
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next) {
    if (!msgOwner(po) || !unjoinedDeviceMove(rec, toPe, po, atSafePoint)) continue;
    char b[96];
    CkAbort("Migration of %s, which owns a region of device memory, at a load-balancing step it did not join (it "
            "did not call AtSync) under +region_messages [combo M122]: its device work on the region may still be "
            "running, and the runtime system's copy of the region does not wait for it. Have the element join the "
            "step with AtSync() or AtSync(0) before the balancer may move it; or close its window with "
            "ReadyMigrate(false) before its device work on the region and call ReadyMigrate(true) once that work "
            "is done, so that the move leaves from that point; or make the region host memory, or give it to a "
            "group or nodegroup owner\n",
            describe(po->self, b, sizeof(b)));
  }
}

// The first step of an array element's migration (CkLocMgr::emigrate). An
// element that owns live regions or counters, or holds attachments, migrates
// only at a load-balancing step it joined with a blocking AtSync; an owner
// with origins other than itself, only at a step that resumes every PE
// together (LBManager::syncResumeStep), whose resume waits for the access
// updates on every PE. Under +region_messages an owner whose targets all go by
// messages, and an origin that holds no attachment, migrates at any time
// (Message mode); an owner of a device region that the balancer moves at a
// step it did not join, only from its own safe point (CkPersistentDeparts,
// M122). At the step, or for such a migration, a migration hold of
// the element waits for its transfers, actions and rounds in progress (Step
// holds); emigrate defers the migration while the element has holds and calls
// this again when the last is released.
void CkPersistentBeforeMigrate(CkLocRec* rec, bool atSync, int toPe, const int* absent, int nAbsent,
                               bool atSafePoint) {
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next) {
    if (po->handles == 0 && (po->live == 0 || msgOwner(po))) continue;
    char b[96], o[96];
    // Kale's decision Q38: every element of the location record joins the
    // step; when the element itself did not, the message below says so
    int other = -1;
    bool self = false;
    for (int k = 0; k < nAbsent; k++) {
      if (absent[k] == po->self.mgr) self = true;
      else if (other < 0) other = absent[k];
    }
    if (!atSync && !self && other >= 0) {
      CkObjId partner = po->self;
      partner.mgr = other;
      CkAbort("Migration of %s, which owns %d regions or counters not yet destroyed and holds %d attachments, at a "
              "load-balancing step: %s, bound to it, did not join the step with a blocking AtSync() (it did not "
              "call AtSync, or called AtSync(0) or AtSyncStart(0)) [combo M40]. Every element bound to such an "
              "element joins the step with a blocking AtSync().%s\n",
              describe(po->self, b, sizeof(b)), po->live, po->handles, describe(partner, o, sizeof(o)),
              msgRemedy(rec, toPe, po, atSafePoint));
    }
    if (!atSync)
      CkAbort("Migration of %s, which owns %d regions or counters not yet destroyed and holds %d attachments: "
              "such an element migrates only at a load-balancing step it joined with AtSync() (not AtSync(0), "
              "AtSyncStart(0) or +LBAsync) [combo %s]. For migrateMe, ckMigrate or an asynchronous step, destroy "
              "them first (wait for the destroy callbacks of its regions and counters and of those whose targets "
              "it holds), and set them up again after the migration.%s\n",
              describe(po->self, b, sizeof(b)), po->live, po->handles, asyncCell(rec, toPe, nAbsent),
              msgRemedy(rec, toPe, po, atSafePoint));
#if CMK_LBDB_ON
    // This PE's request (CkPersistentStepNeedsSync) is read when the balancer
    // builds its statistics, after the elements' AtSync: a target made for
    // another object after that is not in it.
    if (po->live > 0 && !rec->getLBMgr()->syncResumeStep() && hasOtherOrigins(po))
      CkAbort("Migration of %s, which owns regions or counters whose targets other objects hold, at a "
              "load-balancing step that resumes each PE on its own [combo P4]: this PE's request to resume the step on "
              "every PE together did not reach the balancer. Either the element made a target for another "
              "object after its AtSync, when the balancer had read the request (an owner makes no new target "
              "for another object between its AtSync and its migration), or the balancer does not gather "
              "the request (a TreeLB step that balances only within subtrees, or HybridBaseLB). Run with "
              "+LBSyncResume, or make the target before AtSync, in ckJustMigrated or later\n",
              describe(po->self, b, sizeof(b)));
#endif
  }
  if (!atSync && !g_messages) return;
  // At the step, transfers, actions and rounds in progress, and an owner's
  // contributions in flight from its origins, delay the migration until they
  // complete (Step holds); a destroy in progress aborts it at the pack. Outside
  // a step (Message mode) an action pending or queued, a get waiting for its
  // reply and a destroy in progress delay it.
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next) {
    if (po->stepHeld) continue;
    if (!atSync && destroyInProgress(po)) {
      raiseStepHold(rec, po, StepHold::Destroying);
      po->heldAsync = true;
      continue;
    }
    if (destroyInProgress(po)) continue;
    if (atSync) requestCounts(po);
    char why[200];
    const StepHold k = stepHoldCause(po, why, sizeof(why));
    if (k != StepHold::None) {
      raiseStepHold(rec, po, k);
      po->heldAsync = !atSync;
    }
  }
}

// After ckAboutToMigrate, before the pack: an origin with a transfer in
// flight aborts; an owner's regions and counters leave their Converse objects
// (packOwner), aborting if it is not quiet; the element's handles are detached
// (Converse sends this process's notice once its last handle to the region or
// counter goes), and its entries travel with it unattached
// (CkPersistentPupElement). True when the arrival must wait for its origins'
// acknowledgements before the balancer counts it.
bool CkPersistentPack(CkLocRec* rec, bool atSync, int toPe, int nAbsent) {
  bool hold = false;
  const char* cell = atSync ? "M4" : asyncCell(rec, toPe, nAbsent);
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next) {
    char b[96];
    if (!atSync && (po->handles > 0 || (po->live > 0 && !msgOwner(po))))
      CkAbort("Migration of %s: a region or counter made in ckAboutToMigrate, or a target first used there, cannot "
              "migrate with the element outside a load-balancing step (AtSync) [combo %s]; make it in "
              "ckJustMigrated\n",
              describe(po->self, b, sizeof(b)), cell);
    if (po->live > 0) {
      const bool others = hasOtherOrigins(po);
#if CMK_LBDB_ON
      // CkPersistentBeforeMigrate checked this before ckAboutToMigrate; a
      // target made for another object there would make a held arrival at a
      // step whose resume does not wait for it.
      if (others && !rec->getLBMgr()->syncResumeStep())
        CkAbort("Migration of %s at a load-balancing step that resumes each PE on its own [combo P4]: it made a "
                "target for another object in ckAboutToMigrate, so that object could resume with the old access. "
                "An owner makes no new target for another object between its AtSync and its migration; make it "
                "before AtSync, in ckJustMigrated or later, or run with +LBSyncResume\n",
                describe(po->self, b, sizeof(b)));
#endif
      hold = hold || others;
    }
    // at a step, the hold waited for the transfers in flight there; checked
    // before packOwner, whose device copies poll and could complete them
    if (const int n = heldBy(po))
      CkAbort("Migration of %s: %d of its transfers are in flight when it is packed, which frees their sources "
              "and destinations [combo %s]. At a load-balancing step, or for a migration outside one under "
              "+region_messages, transfers in flight delay the migration until they complete, so these were issued "
              "in ckAboutToMigrate, after that check. The count may include transfers through targets whose owner "
              "is destroying them, counted when the destroy reached this element and not yet confirmed done\n",
              describe(po->self, b, sizeof(b)), n, cell);
    if (po->live > 0) {
      packOwner(po, cell);
      if (!atSync) pe().counts.packsAsync++;
    }
    std::vector<CmiAttachment> handles;
    for (auto& kv : po->used) takeHandle(po, kv.second, handles);
    if (!handles.empty()) CmiDetachTargets(handles.data(), (int)handles.size(), nullptr, nullptr);
  }
  return hold;
}

// Kale's decision Q63: between a blocking AtSync and its ResumeFromSync an
// element of a location record that owns live regions or counters with other
// origins does not close its migration window: the owner may have asked its
// origins for their counts, which made their targets not ready until its
// access update, and a migration left past the step aborts.
void CkPersistentReadyMigrateOff(CkMigratable* elt) {
  for (const CkPersistentObj* po = elt->getCkLocRec()->persistent; po != nullptr; po = po->next) {
    if (po->live == 0 || !hasOtherOrigins(po)) continue;
    char b[96];
    CkAbort("ReadyMigrate(false) called by an element of %s between its AtSync and its ResumeFromSync: an array "
            "element that owns regions or counters whose targets other objects hold keeps its migration window "
            "open from its blocking AtSync until its ResumeFromSync (a migration deferred past ResumeFromSync aborts). "
            "Close the window only from ResumeFromSync on, and open it again before the next AtSync. To keep the "
            "element on its PE, call setMigratable(false), which the balancer respects, or destroy its regions "
            "and counters before AtSync\n",
            describe(po->self, b, sizeof(b)));
  }
}

// The element's step migration is dropped without a pack (CMK_GPU: no device
// memory for its staging copy), after every count reply came (it had no
// hold): the asked origins' targets are ready again, with the access they
// have, and the next step asks again.
void CkPersistentMigrationDropped(CkLocRec* rec) {
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next) {
    if (!po->countsAsked) continue;
    po->countsAsked = false;
    sendToAsked(po, OpCountCancel, askedOrigins(po));
  }
}

// The record of an element whose destructor has run leaves its location record,
// which bound elements keep, and is freed once nothing holds it.
void CkPersistentElementDestroyed(CkMigratable* elt) {
  CkLocRec* rec = elt->getCkLocRec();
  if (rec == nullptr || g_exited.load(std::memory_order_relaxed)) return;
  CkObjId me;
  objIdOf(elt, me);
  for (CkPersistentObj** p = &rec->persistent; *p != nullptr; p = &(*p)->next) {
    CkPersistentObj* po = *p;
    if (po->self.mgr != me.mgr) continue;
    *p = po->next;
    // the location record stays for the bound elements: its hold goes
    if (po->stepHeld) {
      dropStepHold(po);
      rec->noteMigrationRelease();
    }
    po->rec = nullptr;
    po->next = nullptr;
    maybeFree(po);
    return;
  }
}

void CkPersistentRecGone(CkLocRec* rec) {
  CkPersistentObj* po = rec->persistent;
  rec->persistent = nullptr;
  while (po != nullptr) {
    CkPersistentObj* next = po->next;
    if (po->stepHeld) dropStepHold(po);  // ~CkLocRec ends the deferral
    po->rec = nullptr;
    po->next = nullptr;
    maybeFree(po);
    po = next;
  }
}

// The element is about to be deleted. Unless its array is being destroyed
// whole, a target it registered of another object's region or counter not
// destroyed yet is an error. Its entries end here with no message: their
// handles are detached (counted for quiescence until the owners have applied
// the detach), and those of its own regions and counters are applied to them
// and no longer waited for by their teardowns, which its destructor starts.
void CkPersistentElementDeleted(CkMigratable* elt) {
  CkLocRec* rec = elt->getCkLocRec();
  if (rec == nullptr || rec->persistent == nullptr) return;
  CkObjId me;
  objIdOf(elt, me);
  CkPersistentObj* po = recordOfArray(rec, me, false);
  if (po == nullptr) return;
  // alone or with its array: its device transfers by message must have
  // completed (.local or .done), rule M123
  if (po->originCopies > 0) {
    char b[96];
    CkAbort("Deleting %s while %d of its puts or gets by message through a device region (+region_messages) "
            "have not completed [combo M123]: their .local or .done had not fired, and the runtime system still "
            "works on them for the element (it waits for their streams, and copies their data). Delete an "
            "origin, or destroy its array, only after the .local or .done of its transfers\n",
            describe(po->self, b, sizeof(b)), po->originCopies);
  }
  for (auto& kv : po->used) kv.second.readyCbs.reset();  // whenReady callbacks to the deleted element are dropped
  if (!arrayGoneHere(me)) {  // not CkArray::ckDestroy
    char b[96];
    // Kale's decision Q41
    if (po->stepArrived)
      CkAbort("Deleting %s, which migrated at a load-balancing step with regions or counters not yet destroyed and "
              "has not reached its ResumeFromSync: an owner is not deleted between its arrival at the step and its "
              "ResumeFromSync (ckJustMigrated included), unless its whole array is destroyed. Delete it before "
              "AtSync, or from ResumeFromSync on. A deletion another object asks for meanwhile waits in the owner "
              "until its ResumeFromSync (for example, set a flag and call ckDestroy there)\n",
              describe(po->self, b, sizeof(b)));
    std::vector<const CkObjId*> owners;
    for (const auto& kv : po->used) {
      const CkTargetCache& e = kv.second;
      if (e.state == CkTargetCache::Destroyed || e.key.ownerInc == po->self.inc) continue;
      bool seen = false;
      for (const CkObjId* o : owners) seen = seen || o->inc == e.key.ownerInc;
      if (!seen) owners.push_back(&e.owner);
    }
    if (!owners.empty()) {
      char list[320];
      int len = 0;
      for (size_t k = 0; k < owners.size() && k < 3 && len < (int)sizeof(list); k++)
        len += snprintf(list + len, sizeof(list) - len, "%s%s", k ? "; " : "", describe(*owners[k], b, sizeof(b)));
      if (owners.size() > 3 && len < (int)sizeof(list))
        snprintf(list + len, sizeof(list) - len, "; and %zu more", owners.size() - 3);
      CkAbort("Deleting %s, which holds targets of live regions or counters of %s: delete an array element only "
              "after the destroy callbacks of the regions and counters whose targets went to it, or destroy its "
              "whole array\n",
              describe(po->self, b, sizeof(b)), list);
    }
  }
  po->stepArrived = false;  // its whole array: its destructor's destroys wait for the acknowledgements
  // its gets by message: their replies are dropped, so their .local counters
  // wait for them no more
  for (auto& kv : po->msgGets)
    if (kv.second.local != nullptr) kv.second.local->localIssued--;
  po->msgGets.clear();
  std::vector<CmiAttachment> handles;
  std::vector<CkTargetCount> mine;
  // other owners' entries (its whole array is destroyed), by owner: its PE,
  // the entries' epoch and their counts
  struct Owed {
    int pe;
    uint32_t epoch;
    uint64_t issued;
    std::vector<CkTargetCount> counts;
  };
  std::unordered_map<CmiUInt8, Owed> others;
  for (auto it = po->used.begin(); it != po->used.end();) {
    const CkTargetCache& e = it->second;
    if (e.state == CkTargetCache::Destroyed) {
      ++it;
      continue;
    }
    if (e.key.ownerInc == po->self.inc) {
      it = endEntry(po, it, handles, mine);
      continue;
    }
    Owed& o = others.emplace(e.key.ownerInc, Owed{e.ownerPe, e.epoch, 0, {}}).first->second;
    o.issued += e.issued + e.staged;
    it = endEntry(po, it, handles, o.counts);
  }
  applyCounts(po, po->self, mine.data(), (int)mine.size());
  // transfers not yet reported go to their owners, which apply them as a count
  // reply while their epoch is the entries' (a later destroy or step waits
  // for them); none is waited for
  for (const auto& kv : others)
    if (kv.second.issued > 0 && kv.second.pe >= 0)
      sendCounts(OpCountReply, kv.second.pe, kv.second.epoch, kv.first, po->self, kv.second.counts);
  for (auto it = po->origins.begin(); it != po->origins.end();) {
    if (sameObj(it->origin, po->self)) it = po->origins.erase(it);
    else ++it;
  }
  detachLocally(po, handles);
}

// The array's destruction has reached this PE: no reply or acknowledgement
// comes from its elements (CkPersistentElementDeleted detached their handles),
// so destroys and arrivals of owners here stop waiting for them, and owners
// forget the targets they made for them (and note the array, for its late
// messages: noteOriginsGone). An owner waiting for an element's count
// reply aborts.
void CkPersistentArrayGone(CkArrayID aid) {
  if (g_exited.load(std::memory_order_relaxed)) return;
  const int mgr = ((CkGroupID)aid).idx;
  auto inArray = [mgr](const CkObjId& o) { return o.kind == CkObjId::ArrayElement && o.mgr == mgr; };
  // by incarnation: acksDone can free records, and the held report runs the
  // balancer's code
  std::vector<CmiUInt8> incs;
  for (auto& kv : pe().byInc) incs.push_back(kv.first);
  for (CmiUInt8 inc : incs) {
    auto found = pe().byInc.find(inc);
    if (found == pe().byInc.end()) continue;
    CkPersistentObj* po = found->second;
    bool erased = false;
    for (auto it = po->origins.begin(); it != po->origins.end();) {
      if (inArray(it->origin)) {
        it = po->origins.erase(it);
        erased = true;
        pe().counts.originsErased++;
      } else {
        ++it;
      }
    }
    if (erased) noteOriginsGone(po);
    // M120: a get through a target of that array whose region's destroy has not
    // reached the origin (an entry not ended) may be lost. One whose destroy did
    // is not checked: a destroy the program waited for waited for the get
    for (const auto& kv : po->msgGets) {
      auto e = po->used.find(kv.second.key);
      if (e != po->used.end() && e->second.state != CkTargetCache::Destroyed && inArray(e->second.owner))
        getUnanswered(po->self, "whose array was destroyed before the get completed");
    }
    // Kale's decision Q67
    for (const CkObjId& w : po->countsWaiting)
      if (inArray(w)) {
        char b1[96], b2[96];
        CkAbort("Destroying the array of %s while %s, migrating between its AtSync and ResumeFromSync, waits for its count "
                "reply: an array whose elements hold targets of other objects is destroyed only when none of its "
                "elements will use them again and their transfers through them have completed (normally at the "
                "end of a phase, after the reduction that ends it); otherwise destroy those regions and counters "
                "first\n",
                describe(w, b1, sizeof(b1)), describe(po->self, b2, sizeof(b2)));
      }
    if (!po->acksWaiting.empty()) {
      auto& w = po->acksWaiting;
      for (auto it = w.begin(); it != w.end();) {
        if (inArray(*it)) it = w.erase(it);
        else ++it;
      }
      if (w.empty()) acksDone(po);
    }
  }
  std::vector<uint64_t> done;
  for (auto& kv : pe().teardowns) {
    OriginSet& w = kv.second.waiting;
    for (auto it = w.begin(); it != w.end();) {
      if (inArray(*it)) {
        it = w.erase(it);
        noteOriginsGone(kv.second.owner);
      } else {
        ++it;
      }
    }
    if (w.empty()) done.push_back(kv.first);
  }
  for (uint64_t token : done) finishTeardown(token);
}

namespace {

// CkArray_IfNotThere_abortdeleted found the origin element of a detach or
// access update deleted at its home: it had not registered the target (a
// registered one aborts at the deletion).
void ifDeleted(void* msg) {
  const CtlHdr* h = static_cast<const CtlHdr*>(static_cast<CkDataMsg*>(msg)->getData());
  const char* what = h->op == OpDetach ? "destroy" : h->op == OpUpdate ? "access update" : "count request";
  char b1[96], b2[96];
  CkAbort("ckpersistent: %s was deleted while it held a target of a live region or counter of %s, which it had not "
          "used; that owner's %s found it deleted at its home PE %d. Delete an array element only after the destroy "
          "callbacks of the regions and counters whose targets went to it, or destroy its whole array\n",
          describe(h->dest, b1, sizeof(b1)), describe(h->owner, b2, sizeof(b2)), what, CkMyPe());
}

}  // namespace

void CkPersistentRegister() {
  CkRegisterIfDeleted(CkIndex_ArrayElement::idx_ckPersistentControl_CkMessage(), ifDeleted);
  CkRegisterIfDeleted(CkIndex_ArrayElement::idx_ckPersistentData_CkMessage(), dataDeleted);
}

namespace {

// An owner's part of its record at its migration (packOwner moved its regions
// and counters, which the element's pup carries): its incarnation, which
// target keys hold, the epoch, the next ids, its origin
// records, and the ids of its regions and counters, which the element's pup
// must bring (CkPersistentArrived checks).
void pupOwnerSection(PUP::er& p, CkPersistentObj* po) {
  CmiUInt8 inc = po->self.inc;
  p | inc;
  p | po->epoch;
  p | po->nextRegionId;
  p | po->nextCounterId;
  uint32_t no = (uint32_t)po->origins.size();
  p | no;
  if (!p.isUnpacking()) {
    for (const CkOriginRec& o : po->origins) {
      CkOriginRec r = o;
      p((char*)&r, sizeof(r));
    }
    uint32_t nb = (uint32_t)po->msgBal.size();  // Message mode
    p | nb;
    for (const auto& kv : po->msgBal) {
      CkOriginRec r = kv.first;
      int64_t v = kv.second;
      p((char*)&r, sizeof(r));
      p | v;
    }
    p | po->originsGone;
    std::vector<uint32_t> rids, cids;
    for (const auto& kv : po->regions) rids.push_back(kv.first);
    for (const auto& kv : po->counters) cids.push_back(kv.first);
    p | rids;
    p | cids;
    return;
  }
  for (uint32_t i = 0; i < no; i++) {
    CkOriginRec r;
    p((char*)&r, sizeof(r));
    po->origins.insert(r);
  }
  uint32_t nb = 0;
  p | nb;
  for (uint32_t i = 0; i < nb; i++) {
    CkOriginRec r;
    int64_t v = 0;
    p((char*)&r, sizeof(r));
    p | v;
    po->msgBal[r] = v;
  }
  p | po->originsGone;
  p | po->arrivingRegions;
  p | po->arrivingCounters;
  auto it = pe().byInc.find(po->self.inc);  // the incarnation newRecord gave it
  if (it != pe().byInc.end() && it->second == po) pe().byInc.erase(it);
  po->self.inc = inc;
  pe().byInc[inc] = po;
  po->arrived = true;
}

}  // namespace

// At a migration, with the element's own data (before it): the entries of
// targets registered here, which do not travel otherwise when the element
// keeps no copy, so that its deletion at the new home still finds them, and
// with their counts, which a later report covers, and their readiness and
// whenReady callbacks; Destroyed ones a
// copy refers to, so that its use still aborts; and, for an owner, its part of
// the record (pupOwnerSection). An entry travels without its handle
// (CkPersistentPack detached it) and attaches again at its first use there.
// The first int is the number of entries times 2, plus 1 for an owner's part.
void CkPersistentPupElement(PUP::er& p, CkMigratable* elt) {
  CkObjId me;
  CkLocRec* rec = elt->getCkLocRec();
  CkPersistentObj* po = nullptr;
  std::vector<CkTargetCache*> out;
  if (!p.isUnpacking() && rec->persistent != nullptr) {
    objIdOf(elt, me);
    po = recordOfArray(rec, me, false);
  }
  if (po != nullptr)
    for (auto& kv : po->used)
      if (kv.second.state != CkTargetCache::Destroyed || kv.second.refs > 0) out.push_back(&kv.second);
  int head = ((int)out.size() << 1) | (po != nullptr && po->moved ? 1 : 0);
  p | head;
  if (head == 0) return;
  const int n = head >> 1;
  if (p.isUnpacking()) {
    objIdOf(elt, me);
    po = recordOfArray(rec, me, true);
  }
  for (int i = 0; i < n; i++) {
    CkTargetCache tmp;
    CkTargetCache* src = p.isUnpacking() ? &tmp : out[i];
    uint8_t state = src->state == CkTargetCache::Destroyed ? src->state : CkTargetCache::Unattached;
    p((char*)&src->key, sizeof(src->key));
    p((char*)&src->conv, sizeof(src->conv));
    p((char*)&src->owner, sizeof(src->owner));
    p | src->epoch;
    p | src->ownerPe;
    p | src->issued;
    p | src->staged;
    p | state;
    // not ready, with its whenReady callbacks
    p | src->awaitUpdate;
    p | src->waitEpoch;
    p | src->waitReq;
    uint32_t ncb = src->readyCbs ? (uint32_t)src->readyCbs->size() : 0;
    p | ncb;
    if (ncb > 0 && p.isUnpacking()) src->readyCbs.reset(new std::vector<CkCallback>(ncb));
    for (uint32_t k = 0; k < ncb; k++) p | (*src->readyCbs)[k];
    if (!p.isUnpacking()) continue;
    bool created;
    CkTargetCache* e = newEntry(po, tmp.key, created);
    if (created) {
      initEntry(e, tmp.owner);
      e->conv = tmp.conv;
      e->epoch = tmp.epoch;
      e->ownerPe = tmp.ownerPe;
      e->countIt = countItOf(tmp.conv, tmp.key.counterId);  // from this node
    }
    e->issued += tmp.issued;
    e->staged += tmp.staged;
    if (state != CkTargetCache::Unattached) e->state = (CkTargetCache::State)state;
    if (tmp.awaitUpdate && e->epoch <= tmp.waitEpoch) {
      e->awaitUpdate = true;
      e->waitEpoch = tmp.waitEpoch;
      e->waitReq = tmp.waitReq;
    }
    if (tmp.readyCbs) {
      if (!e->readyCbs) e->readyCbs.reset(new std::vector<CkCallback>());
      for (CkCallback& cb : *tmp.readyCbs) e->readyCbs->push_back(cb);
      sendReady(e);
    }
  }
  if (head & 1) pupOwnerSection(p, po);
}

namespace {

// A held arrival waits for every origin's acknowledgement, and its step does
// not end until they all come. An origin that never answers -- an array
// element never inserted, whose update waits at the element's home, which
// cannot tell it from one not inserted yet -- holds the step forever, so
// each such wait is reported, naming the owner and an origin it waits for:
// first after kHeldFirst seconds, then every kHeldEvery. Scheduled only
// while a held arrival on this PE waits.
const double kHeldFirst = 5.0, kHeldEvery = 10.0;

void heldWatch(void*, double) {
  PersistentPe& p = pe();
  const double now = CkWallTimer();
  bool waiting = false, printed = false;
  for (const auto& kv : p.byInc) {
    CkPersistentObj* po = kv.second;
    if (po->deferredDestroys.empty() && (po->acksWaiting.empty() || po->held == nullptr)) continue;
    waiting = true;
    if (now - po->heldSince < kHeldFirst || (po->heldWarned > 0 && now - po->heldWarned < kHeldEvery)) continue;
    po->heldWarned = now;
    printed = true;
    char b1[96], b2[96];
    if (!po->deferredDestroys.empty()) {
      const bool acks = !po->acksWaiting.empty();
      const auto& w = acks ? po->acksWaiting : po->countsWaiting;
      CkPrintf("[%d] Warning: %zu destroy(s) of regions or counters of %s, whose array was destroyed, have "
               "waited %.0f s for %zu origin object(s) to %s, among them %s; the destroys do not "
               "complete until they do. An array element that was never inserted never answers (a target made "
               "for an index that does not exist)\n",
               CkMyPe(), po->deferredDestroys.size(), describe(po->self, b1, sizeof(b1)), now - po->heldSince,
               w.size(), acks ? "acknowledge its new access" : "send their count replies",
               w.empty() ? "none" : describe(*w.begin(), b2, sizeof(b2)));
      continue;
    }
    CkPrintf("[%d] Warning: the migration of %s, which owns regions or counters, has waited %.0f s for %zu "
             "origin object(s) to acknowledge its new access, among them %s; its load-balancing step does not "
             "end until they do. An array element that was never inserted never answers (a target made for an "
             "index that does not exist)\n",
             CkMyPe(), describe(po->self, b1, sizeof(b1)), now - po->heldSince, po->acksWaiting.size(),
             describe(*po->acksWaiting.begin(), b2, sizeof(b2)));
  }
  if (printed) fflush(stdout);  // the warnings outlast an abort that may follow (glibc's abort does not flush)
  p.heldWatchOn = waiting;
  if (waiting) CcdCallFnAfter(heldWatch, nullptr, 1000.0);
}

void armHeldWatch() {
  if (pe().heldWatchOn) return;
  pe().heldWatchOn = true;
  CcdCallFnAfter(heldWatch, nullptr, 1000.0);
}

}  // namespace

// At an owner's new PE, after its pup (before ckJustMigrated): every region
// and counter it owned has arrived and every region of user memory has been
// reopened, or the migration aborts; then each origin object gets its access
// update, and attaches again at its next transfer. A held arrival goes to the
// balancer once every origin object has acknowledged its update.
void CkPersistentArrived(CkLocRec* rec) {
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next) {
    if (!po->arrived) continue;
    po->arrived = false;
    char b[96];
    for (uint32_t id : po->arrivingRegions)
      if (po->regions.count(id) == 0)
        CkAbort("Migration of %s: region %u did not arrive; pup every CkRegion of the element (p | r)\n",
                describe(po->self, b, sizeof(b)), id);
    for (uint32_t id : po->arrivingCounters)
      if (po->counters.count(id) == 0)
        CkAbort("Migration of %s: counter %u did not arrive; pup every CkCounter of the element (p | c)\n",
                describe(po->self, b, sizeof(b)), id);
    for (const auto& kv : po->regions)
      if (kv.second->awaitingReopen)
        CkAbort("Migration of %s: region %u was not reopened; call r.reopen(buf) in pup after unpacking the buffer "
                "(design 10.3 step 6)\n",
                describe(po->self, b, sizeof(b)), kv.first);
    po->arrivingRegions.clear();
    po->arrivingCounters.clear();
    po->arrivedAt = g_stats ? CkWallTimer() : 0.0;
    // until its ResumeFromSync (CkPersistentResumeFromSync); an owner in
    // message mode sends no access updates, and may arrive outside a step
    po->stepArrived = po->live > 0 && !msgOwner(po);
    sendUpdates(po, po->arrivedAt);
    if (!po->acksWaiting.empty() && rec->arrivalReportHeld) {
      pe().counts.heldArrivals++;
      armHeldWatch();
    }
  }
  // The held arrival leaves the location record: the records that wait report
  // it, also after the destruction of the element's array, which removes the
  // location record or leaves it to a bound element
  CkHeldArrival* h = rec->takeHeldArrival();
  if (h == nullptr) return;
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next)
    if (!po->acksWaiting.empty()) {
      CkAssert(po->held == nullptr);
      po->held = h;
      h->waiting++;
    }
  if (h->waiting == 0) {
    h->report();
    delete h;
  }
}

// Before the runtime calls the element's ResumeFromSync: an owner that
// migrated at the step may destroy again.
void CkPersistentResumeFromSync(CkMigratable* elt) {
  CkLocRec* rec = elt->getCkLocRec();
  if (rec == nullptr || rec->persistent == nullptr) return;
  CkObjId me;
  objIdOf(elt, me);
  if (CkPersistentObj* po = recordOfArray(rec, me, false)) po->stepArrived = false;
}

CkPersistentStats& CkPersistentStatsHere() { return pe().stats; }

namespace {

// " name n, min a mean b max c unit" with the values scaled.
void statText(std::string& out, const char* name, const CkPersistentStat& s, double scale, const char* unit) {
  char b[160];
  snprintf(b, sizeof(b), "%s%s %" PRIu64 ", min %.1f mean %.1f max %.1f%s%s", out.empty() ? "" : "; ", name, s.n,
           scale * s.min, scale * s.mean(), scale * s.max, unit[0] ? " " : "", unit);
  out += b;
}

}  // namespace

// CHARM_PERSISTENT_STATS: one line per PE that recorded anything.
void CkPersistentExit() {
  g_exited.store(true, std::memory_order_relaxed);
  if (!g_stats) return;
  const CkPersistentStats& s = CkPersistentStatsHere();
  const CkPersistentMigrationCounts& c = pe().counts;
  std::string out;
  if (s.origins.n) statText(out, "owner arrivals, origin objects updated", s.origins, 1, "");
  if (s.ackWait.n) statText(out, "acknowledgements, wait", s.ackWait, 1e6, "us");
  if (s.reattachLocal.n) {
    statText(out, "re-attaches, from the owner's arrival", s.reattach, 1e6, "us");
    statText(out, "from the access update", s.reattachLocal, 1e6, "us");
  }
  if (c.contentsSkipped || c.localHeld) {
    char b[160];
    snprintf(b, sizeof(b), "%sregions whose contents did not travel %" PRIu64
             "; counter destroys that waited for .local transfers %" PRIu64,
             out.empty() ? "" : "; ", c.contentsSkipped, c.localHeld);
    out += b;
  }
  if (!out.empty()) CmiPrintf("[PERSISTENT-STATS %d] %s\n", CkMyPe(), out.c_str());
}

CkPersistentMigrationCounts& CkPersistentMigrationCountsHere() { return pe().counts; }

bool CkPersistentMessageMode() { return g_messages; }

void CkPersistentUseDeviceOpsForTest(const CmiDeviceOps* ops) {
#if CMK_GPU
  (void)ops;
  CkAbort("CkPersistentUseDeviceOpsForTest: for builds without CUDA or HIP; this build uses the native device "
          "operations\n");
#else
  CmiRegionSetDeviceOps(ops);
  g_deviceOps.store(ops, std::memory_order_release);
#endif
}

void CkPersistentUseMockDeviceForTest() {
#if CMK_GPU
  CkAbort("CkPersistentUseMockDeviceForTest: for builds without CUDA or HIP; this build uses the native device "
          "operations\n");
#else
  CkPersistentUseDeviceOpsForTest(CmiDeviceOpsMock());
#endif
}

void CkPersistentGateCopiesForTest(unsigned kinds) {
  PersistentPe& p = pe();
  p.copyGate = kinds;
  std::vector<MsgCopy*> parked;
  parked.swap(p.copiesParked);
  for (MsgCopy* m : parked) {
    if (kinds & (1u << m->kind)) p.copiesParked.push_back(m);
    else copyDone(m);  // run from the scheduler
  }
}

void CkPersistentSetPeDeviceForTest(int (*fn)()) {
#if CMK_GPU
  (void)fn;
  CkAbort("CkPersistentSetPeDeviceForTest: for builds without CUDA or HIP; this build uses the device HAPI makes "
          "current on each PE\n");
#else
  g_peDeviceForTest = fn;
#endif
}

int CkTargetStateForTest(const CkTarget& t, uint32_t* epoch) {
  const CkTargetCache* e = t.cache;
  if (e == nullptr) {
    bool raw;
    Chare* obj = currentObject(raw);
    if (obj == nullptr || raw) return -1;
    CkObjId me;
    objIdOf(obj, me);
    CkPersistentObj* po = recordOf(obj, me, false);
    if (po == nullptr) return -1;
    auto it = po->used.find(keyOf(t.owner, t.regionId, t.piece, t.counterId));
    if (it == po->used.end()) return -1;
    e = &it->second;
  }
  if (epoch != nullptr) *epoch = e->epoch;
  return e->state;
}

CkPersistentScope::CkPersistentScope(Chare* el) {
  PersistentPe& p = pe();
  prevObj = p.scopeObj;
  prevActive = p.scopeActive;
  p.scopeObj = el;
  p.scopeActive = CkActiveObj();
}

CkPersistentScope::~CkPersistentScope() {
  PersistentPe& p = pe();
  p.scopeObj = prevObj;
  p.scopeActive = prevActive;
}

// The object a post API call is made for (ckrdma.C): the element the runtime
// is calling, or the running object unless it is one of the runtime's groups
// or not yet constructed; else null.
Chare* CkPostCurrentObject() {
  bool raw;
  Chare* a = currentObject(raw);
  if (a == nullptr || raw) return nullptr;
  if (a == pe().scopeObj) return a;
  // an array element is never one of the runtime's groups: no dynamic_cast
  const int type = a->ckGetChareType();
  if (type >= 0 && _chareTable[type]->chareType == TypeArray) return a;
  return runtimeGroup(a) != nullptr ? nullptr : a;
}

const char* CkDescribeObject(Chare* obj, char* buf, size_t n) {
  CkObjId id;
  objIdOf(obj, id);
  return describe(id, buf, n);
}

void CkPersistentControl(CkMigratable* elt, void* msg) {
  auto* m = static_cast<CkDataMsg*>(msg);
  CkObjId me;
  objIdOf(elt, me);
  dispatch(recordOf(elt, me, true), static_cast<const CtlHdr*>(m->getData()));
  delete m;
}

void CkPersistentData(CkMigratable* elt, void* msg) {
  auto* m = static_cast<CkDataMsg*>(msg);
  const auto* h = static_cast<const DataHdr*>(m->getData());
  CkObjId me;
  objIdOf(elt, me);
  handleOwnerData(recordOfArray(elt->getCkLocRec(), me, false), h);
  delete m;
}
