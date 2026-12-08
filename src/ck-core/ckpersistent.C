/* Regions, counters and targets: the Charm++ layer (ckpersistent.h).
 * doc/internals/persistent-family.md describes the protocol. */

#include "ckpersistent-impl.h"
#include "ck.h"
#include "qd.h"
#include "register.h"
#include "cksyncbarrier.h"
#if CMK_LBDB_ON
#include "BaseLB.h"
#include "LBManager.h"
#endif
#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <atomic>
#include <map>
#include <tuple>

namespace {

/****************************** object ids ******************************/

// The same object. An origin's id carries no element id or incarnation, so
// array elements compare by index.
bool sameObj(const CkObjId& a, const CkObjId& b) {
  if (a.kind != b.kind || a.mgr != b.mgr) return false;
  if (a.kind == CkObjId::ArrayElement) return a.idx == b.idx;
  return a.id == b.id;
}

struct ObjHash {
  size_t operator()(const CkObjId& o) const {
    uint64_t h = ((uint64_t)(uint32_t)o.kind << 32 | (uint32_t)o.mgr) * 0x9e3779b97f4a7c15ull;
    if (o.kind == CkObjId::ArrayElement) {
      for (int i = 0; i < o.idx.nInts; i++) h ^= (uint64_t)(uint32_t)o.idx.index[i] + (h << 6) + (h >> 2);
    } else {
      h ^= o.id + (h << 6) + (h >> 2);
    }
    return (size_t)h;
  }
};
struct ObjEq {
  bool operator()(const CkObjId& a, const CkObjId& b) const { return sameObj(a, b); }
};

}  // namespace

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
using OriginIssues = std::unordered_map<CkObjId, uint32_t, ObjHash, ObjEq>;

struct Teardown {
  CkRegionImpl* region;
  CkCounterImpl* counter;
  CkPersistentObj* owner;
  OriginIssues waiting;  // origin objects that have not replied, with the latest
                         // issue number of the targets detached there
};

// A pooled counter of N = 1 behind CkPutOpts::done.
struct DoneSlot {
  CmiCounter conv;
  CkCallback cb;
};

struct PersistentPe {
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
};

CkpvStaticDeclare(PersistentPe*, persistentPe);
std::atomic<bool> g_exited{false};  // CkPersistentExit
CkpvStaticDeclare(int, persistentCtlHandlerIdx);

inline PersistentPe& pe() { return *CkpvAccess(persistentPe); }

inline void qdCreate(int n) { CpvAccess(_qd)->create(n); }
inline void qdProcess(int n) { CpvAccess(_qd)->process(n); }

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

// A record that holds nothing more is freed: an array element's once its
// location record is gone, another object's once it is empty.
void maybeFree(CkPersistentObj* po) {
  if (po->live != 0 || po->handles != 0 || po->pendingDetaches != 0 || po->copies != 0 ||
      !po->teardowns.empty())
    return;
  if (po->inTable) {
    if (!po->used.empty() || !po->origins.empty()) return;
    pe().objs.erase(po->self);
  } else if (po->rec != nullptr) {
    return;
  }
  pe().byInc.erase(po->self.inc);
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
// - a detach, from an owner to an origin object: an expedited array message to
//   ArrayElement::ckPersistentControl, which the location manager routes, or an
//   urgent Converse message to the PE of a group branch or chare;
// - its reply, an urgent Converse message to the owner's PE, where the destroy
//   waits (an owner does not migrate while a destroy is pending);
// - an origin's notice that it was deleted, to each owner's PE, which owns
//   regions it made targets for and so cannot have migrated;
// - a release of a region or counter handle dropped on another PE, and a
//   nodegroup's destroy called on another PE of its node, to the owner's PE.
// A detach to an element deleted meanwhile stays buffered at the element's home
// PE (the location manager's default), counted as processed for quiescence. No
// detach goes to an element of an array destroyed, or being destroyed, on the
// sending PE, and one that reaches a PE where its array is destroyed is dropped
// there, as is any message for a group destroyed on its PE
// (_lookupGroupAndBufferIfNotThere, ck.C): the elements' deletion notices answer
// for them.
enum CtlOp : int32_t { OpDetach = 1, OpDetachReply = 2, OpOriginGone = 3, OpRelease = 4, OpDestroy = 5 };

struct CtlHdr {
  int32_t op;
  int32_t ownerPe;    // detach: where the reply goes
  uint64_t token;     // detach and reply: the owner's destroy; release: the record
  CmiUInt8 ownerInc;  // origin gone: the owner record
  CkObjId dest;       // detach: the receiving object; reply, origin gone: the sender
  int32_t n;          // detach: CkTargetKeys that follow; reply, origin gone: CkTargetCounts
  int32_t aux;        // release: 1 for a region, 2 for a counter
};

void sendConverse(int destPe, const void* payload, size_t bytes) {
  size_t size = CmiMsgHeaderSizeBytes + bytes;
  char* m = (char*)CmiAlloc(size);
  memcpy(m + CmiMsgHeaderSizeBytes, payload, bytes);
  CmiSetHandler(m, CkpvAccess(persistentCtlHandlerIdx));
  qdCreate(1);  // the handler processes it
  CmiSyncSendAndFreeUrgent(destPe, (int)size, m);
}

void sendToObject(const CkObjId& dest, const void* payload, size_t bytes) {
  switch (dest.kind) {
    case CkObjId::ArrayElement: {
      CkGroupID g;
      g.idx = dest.mgr;
      // the array goes on every PE; a detach that reaches a PE where it is
      // gone already is dropped there (ck.C)
      if (CkArrayGoneHere(CkArrayID(g))) break;
      CkDataMsg* m = CkDataMsg::buildNew((int)bytes, payload);
      CkSendMsgArray(CkIndex_ArrayElement::ckPersistentControl((CkMessage*)NULL), m, CkArrayID(g),
                     dest.idx.asChild(), CK_MSG_EXPEDITED);
      break;
    }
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
// selects, removes those records, and returns the objects.
template <class Match>
OriginIssues sendDetaches(CkPersistentObj* po, uint64_t token, int ownerPe, Match match) {
  std::unordered_map<CkObjId, std::vector<CkTargetKey>, ObjHash, ObjEq> byObj;
  OriginIssues sent;
  auto& o = po->origins;
  for (auto it = o.begin(); it != o.end();) {
    if (match(*it)) {
      byObj[it->origin].push_back(keyOf(po->self, it->regionId, it->piece, it->counterId));
      uint32_t& issue = sent[it->origin];
      issue = std::max(issue, it->issue);
      it = o.erase(it);
    } else {
      ++it;
    }
  }
  std::vector<char> buf;
  for (auto& kv : byObj) {
    CtlHdr h;
    memset(&h, 0, sizeof(h));
    h.op = OpDetach;
    h.ownerPe = ownerPe;
    h.token = token;
    h.dest = kv.first;
    h.n = (int32_t)kv.second.size();
    buf.resize(sizeof(h) + kv.second.size() * sizeof(CkTargetKey));
    memcpy(buf.data(), &h, sizeof(h));
    memcpy(buf.data() + sizeof(h), kv.second.data(), kv.second.size() * sizeof(CkTargetKey));
    sendToObject(h.dest, buf.data(), buf.size());
  }
  return sent;
}

// The counts origins report, by counter or, for puts without a counter, by
// region; the destroy waits on them from milestone 2.
void applyCounts(CkPersistentObj* po, const CkTargetCount* c, int n) {
  for (int i = 0; i < n; i++) {
    if (c[i].key.counterId != CkTarget::kNone) {
      auto it = po->counters.find(c[i].key.counterId);
      if (it == po->counters.end()) continue;
      it->second->expected += c[i].issued;
      it->second->stagedExpected += c[i].staged;
    } else {
      auto it = po->regions.find(c[i].key.regionId);
      if (it == po->regions.end()) continue;
      it->second->expectedUncounted += c[i].issued;
      it->second->stagedExpected += c[i].staged;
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
  if (r->own) {
    r->own->state = CkPersistentState::Destroyed;
    r->own->obj = nullptr;
    po->counters.erase(r->own->id);
    po->live--;
  }
  maybeFree(po);
  CkCallback cb = r->destroyCb;
  if (r->handleGone) deleteRegionImpl(r);
  cb.send();
  qdProcess(1);  // the destroy, counted when it started
}

// Every origin object has detached: Converse's destroy waits for the
// transfers their processes report.
void regionDetached(CkRegionImpl* r) {
  r->convPending = r->own ? 2 : 1;
  CmiRegionDestroy(r->conv, 0, regionConvDone, r);
  if (r->own) {
    r->own->state = CkPersistentState::Destroying;
    CmiCounterDestroy(r->own->conv, 0, regionConvDone, r);
  }
}

void counterConvDone(void* arg) {
  auto* c = static_cast<CkCounterImpl*>(arg);
  CkPersistentObj* po = c->obj;
  c->state = CkPersistentState::Destroyed;
  c->obj = nullptr;
  po->counters.erase(c->id);
  po->live--;
  maybeFree(po);
  CkCallback cb = c->destroyCb;
  if (c->handleGone) deleteCounterImpl(c);
  cb.send();
  qdProcess(1);
}

void counterDetached(CkCounterImpl* c) { CmiCounterDestroy(c->conv, 0, counterConvDone, c); }

#if CMK_ERROR_CHECKING
// A destroy still waiting after 10 s says for whom (a reply that cannot come,
// for example from an element deleted with a target on its way to it).
void teardownWatch(void* arg, double) {
  auto it = pe().teardowns.find((uint64_t)(uintptr_t)arg);
  if (it == pe().teardowns.end()) return;
  char b[96], o[96];
  CkPrintf("ckpersistent: PE %d: a destroy of %s still waits after 10 s for %zu origin objects:", CkMyPe(),
           describe(it->second.owner->self, o, sizeof(o)), it->second.waiting.size());
  for (auto& kv : it->second.waiting) CkPrintf(" %s;", describe(kv.first, b, sizeof(b)));
  CkPrintf("\n");
}
#endif

// Registers a destroy that waits for `waiting`, or finishes it at once.
void startTeardown(CkPersistentObj* po, CkRegionImpl* r, CkCounterImpl* c, uint64_t token,
                   OriginIssues&& waiting) {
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

// An origin object answered: true if the destroy was waiting for it. A
// deleted element's notice answers only for the targets it had (covered: the
// latest issue among them), not for a newer target that a re-inserted element
// at the same index got; a reply answers whatever the detach named.
bool answered(Teardown& td, const CkObjId& from, uint32_t covered) {
  auto it = td.waiting.find(from);
  if (it == td.waiting.end() || covered < it->second) return false;
  td.waiting.erase(it);
  return true;
}

void regionStartDestroy(CkRegionImpl* r, const CkCallback& cb) {
  r->state = CkPersistentState::Destroying;
  if (r->own) r->own->state = CkPersistentState::Destroying;
  r->destroyCb = cb;
  qdCreate(1);
  r->token = pe().nextToken++;
  const uint32_t id = r->id;
  startTeardown(r->obj, r, nullptr, r->token,
                sendDetaches(r->obj, r->token, r->ownerPe, [id](const CkOriginRec& o) { return o.regionId == id; }));
}

void counterStartDestroy(CkCounterImpl* c, const CkCallback& cb) {
  c->state = CkPersistentState::Destroying;
  c->destroyCb = cb;
  qdCreate(1);
  c->token = pe().nextToken++;
  const uint32_t id = c->id;
  startTeardown(c->obj, nullptr, c, c->token, sendDetaches(c->obj, c->token, c->ownerPe, [id](const CkOriginRec& o) {
                  return o.regionId == CkTarget::kNone && o.counterId == id;
                }));
}

// A reply that answers no waiting destroy (the deleted origin's notice came
// first, or a re-inserted element answered a detach buffered for its index) is
// dropped.
void handleReply(const CtlHdr* h, const CkTargetCount* counts) {
  auto it = pe().teardowns.find(h->token);
  if (it == pe().teardowns.end() || !answered(it->second, h->dest, UINT32_MAX)) return;
  applyCounts(it->second.owner, counts, h->n);
  if (it->second.waiting.empty()) finishTeardown(h->token);
}

// An origin object was deleted: the records of the targets it had go, unless
// a newer target was made for its index since (a re-inserted element), and
// the destroys waiting for it take this as its reply for those targets.
void handleOriginGone(const CtlHdr* h, const CkTargetCount* counts) {
  auto pit = pe().byInc.find(h->ownerInc);
  if (pit == pe().byInc.end()) return;
  CkPersistentObj* po = pit->second;
  for (int i = 0; i < h->n; i++) {
    const CkTargetKey& k = counts[i].key;
    auto it = po->origins.find(CkOriginRec{h->dest, k.regionId, k.piece, k.counterId, 0});
    if (it != po->origins.end() && it->issue <= counts[i].issue) po->origins.erase(it);
  }
  applyCounts(po, counts, h->n);
  std::vector<uint64_t> done;
  for (uint64_t token : po->teardowns) {
    Teardown& td = pe().teardowns[token];
    bool relevant = false;
    uint32_t covered = 0;
    for (int i = 0; i < h->n; i++) {
      const CkTargetKey& k = counts[i].key;
      if (td.region ? k.regionId == td.region->id : (k.regionId == CkTarget::kNone && k.counterId == td.counter->id)) {
        relevant = true;
        covered = std::max(covered, counts[i].issue);
      }
    }
    if (relevant && answered(td, h->dest, covered) && td.waiting.empty()) done.push_back(token);
  }
  for (uint64_t token : done) finishTeardown(token);
  maybeFree(po);
}

/****************************** origin: detach ******************************/

struct DetachCtx {
  CkPersistentObj* po;
  int ownerPe;
  uint64_t token;
  std::vector<CkTargetCount> counts;
};

void detachDone(void* arg) {
  auto* ctx = static_cast<DetachCtx*>(arg);
  sendCounts(OpDetachReply, ctx->ownerPe, ctx->token, 0, ctx->po->self, ctx->counts);
  ctx->po->pendingDetaches--;
  maybeFree(ctx->po);
  delete ctx;
  qdProcess(1);  // the pending callback, counted at the detach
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

// An entry ends: its handle (if any) goes to `handles`, its counts to `out`;
// it stays as long as copies of its target refer to it.
template <class It>
It endEntry(CkPersistentObj* po, It it, std::vector<CmiAttachment>& handles, std::vector<CkTargetCount>& out) {
  CkTargetCache& e = it->second;
  if (e.state == CkTargetCache::Attached) {
    handles.push_back(e.handle);
    e.handle = nullptr;
    po->handles--;
  }
  out.push_back(CkTargetCount{e.key, e.issued, e.staged, e.issue, 0});
  e.issued = e.staged = 0;
  e.state = CkTargetCache::Destroyed;
  if (e.refs == 0) return po->used.erase(it);
  return ++it;
}

// The owner destroyed the region or counter of these targets: they end here,
// and the reply goes once the owner has applied this process's detach.
void handleDetach(CkPersistentObj* po, const CtlHdr* h, const CkTargetKey* keys) {
  std::vector<CmiAttachment> handles;
  std::vector<CkTargetCount> counts;
  for (int i = 0; i < h->n; i++) {
    auto it = po->used.find(keys[i]);
    if (it == po->used.end())
      counts.push_back(CkTargetCount{keys[i], 0, 0, 0, 0});  // never registered here
    else
      endEntry(po, it, handles, counts);
  }
  if (handles.empty()) {
    sendCounts(OpDetachReply, h->ownerPe, h->token, 0, po->self, counts);
    return;
  }
  qdCreate(1);
  po->pendingDetaches++;
  auto* ctx = new DetachCtx{po, h->ownerPe, h->token, std::move(counts)};
  CmiDetachTargets(handles.data(), (int)handles.size(), detachDone, ctx);
}

// A deleted element's targets of one Converse registration (one owner's
// region, or counter for a counter-only target): its notice to that owner.
struct GoneCtx {
  CkPersistentObj* po;
  int ownerPe;
  CmiUInt8 ownerInc;
  std::vector<CkTargetCount> counts;
};

// Not counted for quiescence: a destroy waiting for this notice holds its own count.
void goneDone(void* arg) {
  auto* ctx = static_cast<GoneCtx*>(arg);
  sendCounts(OpOriginGone, ctx->ownerPe, 0, ctx->ownerInc, ctx->po->self, ctx->counts);
  ctx->po->pendingDetaches--;
  maybeFree(ctx->po);
  delete ctx;
}

void dispatch(CkPersistentObj* po, const CtlHdr* h) {
  switch (h->op) {
    case OpDetach:
      handleDetach(po, h, reinterpret_cast<const CkTargetKey*>(h + 1));
      break;
    default:
      CkAbort("ckpersistent: unknown control message %d for an object\n", h->op);
  }
  maybeFree(po);
}

void releaseRegion(CkRegionImpl* r);
void releaseCounter(CkCounterImpl* c);
void checkLiveRegion(const CkRegionImpl* r, bool restored, const char* call);
void checkLiveCounter(const CkCounterImpl* c, bool restored, const char* call);

// Converse handler: a reply, an origin's deletion or a release, for an owner's
// PE, or a detach for a group branch or chare.
void ctlHandler(void* msg) {
  qdProcess(1);
  auto* h = reinterpret_cast<const CtlHdr*>((char*)msg + CmiMsgHeaderSizeBytes);
  auto* counts = reinterpret_cast<const CkTargetCount*>(h + 1);
  switch (h->op) {
    case OpDetachReply: handleReply(h, counts); break;
    case OpOriginGone: handleOriginGone(h, counts); break;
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

// The action of a counter's round, from Converse's counter handler on the
// owner's PE: the callback's message carries the round as its reference
// number. Without a priority, an action for an object on this PE (an array
// element, a group branch, this node's nodegroup branch, a chare or the main
// chare) is delivered inline, so the round costs one scheduler entry.
void ckCounterFired(void* arg, CmiCounter) {
  auto* c = static_cast<CkCounterImpl*>(arg);
  if (c->state != CkPersistentState::Live) return;  // a destroy drops the round
  const uint32_t round = ++c->round;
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
  if (c->prio == nullptr && ep >= 0 && !_entryTable[ep]->isImmediate &&
      (cb.type == CkCallback::sendArray || cb.type == CkCallback::isendArray)) {
    // as CkCallback::send, inline
    if (cb.d.array.hasRefnum) CkSetRefNum(msg, cb.d.array.refnum);
    CkSetMsgArrayIfNotThere(msg, _entryTable[ep]->ifNotThere);
    CProxyElement_ArrayBase(cb.d.array.id, cb.d.array.idx.asChild())
        .ckSend((CkArrayMessage*)msg, ep, CK_MSG_INLINE);
  } else if (c->prio == nullptr && ep >= 0 && !_entryTable[ep]->isImmediate &&
             (cb.type == CkCallback::sendNodeGroup || cb.type == CkCallback::isendNodeGroup) &&
             cb.d.group.onPE == CkMyNode()) {
    // a nodegroup's action runs here, on the owner's PE, where owner calls may be made
    if (cb.d.group.hasRefnum) CkSetRefNum(msg, cb.d.group.refnum);
    CkSendMsgNodeBranchInline(ep, msg, CkMyNode(), cb.d.group.id, 0);
  } else if (c->prio == nullptr && ep >= 0 && !_entryTable[ep]->isImmediate &&
             (cb.type == CkCallback::sendGroup || cb.type == CkCallback::isendGroup) &&
             cb.d.group.onPE == CkMyPe()) {
    if (cb.d.group.hasRefnum) CkSetRefNum(msg, cb.d.group.refnum);
    CkSendMsgBranchInline(ep, msg, CkMyPe(), cb.d.group.id, 0);
  } else if (c->prio == nullptr && ep >= 0 && !_entryTable[ep]->isImmediate &&
             (cb.type == CkCallback::sendChare || cb.type == CkCallback::isendChare) &&
             cb.d.chare.id.onPE == CkMyPe()) {
    // CkSendMsgInline does not record the call in Projections; the round's
    // user event does
    if (cb.d.chare.hasRefnum) CkSetRefNum(msg, cb.d.chare.refnum);
    CkSendMsgInline(ep, msg, &cb.d.chare.id, 0);
  } else {
    cb.send(msg);
  }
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

// The local counter a transfer names: .local's (c), a pooled one for .done, or none.
CmiCounter localOf(const CkPutOpts& opts, CkCounterImpl* c, const char* call) {
  const bool done = hasAction(opts.done_);
  if (opts.local_ != nullptr) {
    if (done) CkAbort("%s: give .local or .done, not both\n", call);
    if (c == nullptr || c->state != CkPersistentState::Live)
      CkAbort("%s: .local names a counter that is not live\n", call);
    if (c->ownerPe != CkMyPe())
      CkAbort("%s: .local names a counter of PE %d; it must be the calling object's (PE %d)\n", call,
              c->ownerPe, CkMyPe());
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
  if (r->state != CkPersistentState::Live)
    CkAbort("%s: the region of %s is destroyed\n", call, describe(r->owner, b, sizeof(b)));
}

void checkLiveCounter(const CkCounterImpl* c, bool restored, const char* call) {
  char b[96];
  if (c == nullptr)
    CkAbort(restored ? "%s: a counter restored from a checkpoint cannot be used; set it up again\n"
                     : "%s: an empty counter (default-constructed, moved from, or unpacked)\n",
            call);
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

// Records a target made for origin and returns its issue number.
uint32_t addOrigin(CkPersistentObj* po, const CkObjId& origin, uint32_t regionId, int32_t piece,
                   uint32_t counterId) {
  const uint32_t issue = ++po->nextIssue;
  auto ins = po->origins.insert(CkOriginRec{origin, regionId, piece, counterId, issue});
  if (!ins.second) ins.first->issue = issue;
  return issue;
}

void attach(CkTargetCache* e) {
  e->handle = CmiAttachTarget(&e->conv);
  e->state = CkTargetCache::Attached;
  e->obj->handles++;
}

// A transfer through an entry that is not attached.
void prepare(CkTargetCache* e, const CkObjId& owner, const char* call) {
  char b[96];
  switch (e->state) {
    case CkTargetCache::Unattached:
      attach(e);
      break;
    case CkTargetCache::Destroyed:
      CkAbort("%s: through a target whose owner, %s, destroyed its region or counter\n", call,
              describe(owner, b, sizeof(b)));
      break;
    default:
      CkAbort("%s: through a target whose owner, %s, is migrating; regions migrate with milestone 2 of "
              "phase 4\n",
              call, describe(owner, b, sizeof(b)));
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
    e->conv = t.conv;
    e->epoch = t.epoch;
    e->countIt = countItOf(t.conv, t.counterId);
#if CMK_LBDB_ON
    e->lbmgr = lbmgrOf(t.owner.kind);
#endif
  }
  e->issue = std::max(e->issue, t.issue);
  t.cache = e;
  CkTargetAddRef(e);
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
// so that the object's deletion tells the owner even if the copy is never
// used. One comparison at unpacking, none per transfer.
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
    if (e->state != CkTargetCache::Attached) prepare(e, t.owner, call);
    recordEdge(e, t.owner, t.conv.ownerPe, bytes);
    return e;
  }
  static void put(const CkTarget& t, const void* src, size_t bytes, size_t offset, const CkPutOpts* opts) {
    CkTargetCache* e = enter(t, bytes, offset, "CkPut");
#if CMK_TRACE_ENABLED
    traceUserEvent(pe().evPut);
#endif
    CmiCounter local = opts ? localOf(*opts, opts->local_ ? opts->local_->impl : nullptr, "CkPut") : nullptr;
    int rc = CmiPut(e->handle, offset, src, bytes, NULL, local, NULL);
    if (rc != CMI_REGION_OK) CkAbort("CkPut: CmiPut failed (%d)\n", rc);
    e->issued += e->countIt;
  }
  static void get(void* dst, size_t bytes, const CkTarget& t, size_t offset, const CkPutOpts* opts) {
    CkTargetCache* e = enter(t, bytes, offset, "CkGet");
#if CMK_TRACE_ENABLED
    traceUserEvent(pe().evGet);
#endif
    CmiCounter local = opts ? localOf(*opts, opts->local_ ? opts->local_->impl : nullptr, "CkGet") : nullptr;
    int rc = CmiGet(dst, bytes, NULL, e->handle, offset, local, NULL);
    if (rc != CMI_REGION_OK) CkAbort("CkGet: CmiGet failed (%d)\n", rc);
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
  if (e->state != CkTargetCache::Attached) prepare(e, t.owner, "CkSignal");
  recordEdge(e, t.owner, t.conv.ownerPe, 0);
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
  if (c->ownerPe != CkMyPe()) {
    forwardRelease(c->ownerPe, c, 2);
    return;
  }
  if (c->state == CkPersistentState::Live && !c->destroySent)
    counterStartDestroy(c, CkCallback(CkCallback::ignore));
  if (c->state == CkPersistentState::Destroyed)
    deleteCounterImpl(c);
  else
    c->handleGone = true;
}

void releaseRegion(CkRegionImpl* r) {
  if (r == nullptr || g_exited.load(std::memory_order_relaxed)) return;
  if (r->ownerPe != CkMyPe()) {
    forwardRelease(r->ownerPe, r, 1);
    return;
  }
  if (r->state == CkPersistentState::Live && !r->destroySent)
    regionStartDestroy(r, CkCallback(CkCallback::ignore));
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
  CmiCounterRearm(impl->conv, n);
}

int CkCounter::value() const {
  checkLiveCounter(impl, restored, "CkCounter::value");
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
  t.issue = addOrigin(impl->obj, origin.id, CkTarget::kNone, CMI_PIECE_ALL, impl->id);
  return t;
}

void CkCounter::destroy(const CkCallback& cb) {
  checkLiveCounter(impl, restored, "CkCounter::destroy");
  char b[96];
  if (impl->destroySent)
    CkAbort("CkCounter::destroy: the counter of %s is destroyed\n", describe(impl->owner, b, sizeof(b)));
  if (forwardDestroy(impl->owner, impl->ownerPe, impl, impl->destroySent, 2, cb, "CkCounter::destroy"))
    return;
  checkOwnerCall(impl->obj, impl->ownerPe, "CkCounter::destroy");
  counterStartDestroy(impl, cb);
}

// A live counter is packed only for a checkpoint (milestone 1 aborts a
// migration first); it comes back empty, and marked so for a checkpoint.
void CkCounter::pup(PUP::er& p) {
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
CkRegionImpl* newRegion(void* buf, size_t bytes, CkMem kind, bool alloc, const CkCallback* simple,
                        const char* call) {
  if (kind != CkMem::Host)
    CkAbort("%s: device regions come with phase 6; use CkChannel for device memory\n", call);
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
  auto* r = new CkRegionImpl();
  r->obj = po;
  r->owner = po->self;
  r->ownerPe = CkMyPe();
  r->id = po->nextRegionId++;
  r->bytes = bytes;
  r->runtimeAllocated = alloc;
  if (alloc) {
    r->base = CmiRegionAlloc(bytes, CMI_MEM_HOST, 0, 0, &r->conv);
  } else {
    r->base = buf;
    r->conv = CmiRegionCreate(buf, bytes, CMI_MEM_HOST, 0, 0);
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
  (void)device;
  impl = newRegion(buf, bytes, kind, false, nullptr, "CkRegion");
}

CkRegion::CkRegion(void* buf, size_t bytes, const CkCallback& cb) : impl(nullptr), restored(false) {
  impl = newRegion(buf, bytes, CkMem::Host, false, &cb, "CkRegion");
}

CkRegion::CkRegion(void* buf, size_t bytes, CkMem kind, int device, const CkCallback& cb)
    : impl(nullptr), restored(false) {
  (void)device;
  impl = newRegion(buf, bytes, kind, false, &cb, "CkRegion");
}

CkRegion CkRegion::alloc(size_t bytes, CkMem kind, int device) {
  (void)device;
  CkRegion r;
  r.impl = newRegion(nullptr, bytes, kind, true, nullptr, "CkRegion::alloc");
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
  t.issue = addOrigin(impl->obj, origin.id, t.regionId, piece, t.counterId);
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

void CkRegion::reopen(void*) {
  CkAbort("CkRegion::reopen: regions migrate with milestone 2 of phase 4\n");
}

void CkRegion::destroy(const CkCallback& cb) {
  checkLiveRegion(impl, restored, "CkRegion::destroy");
  char b[96];
  if (impl->destroySent)
    CkAbort("CkRegion::destroy: the region of %s is destroyed\n", describe(impl->owner, b, sizeof(b)));
  if (forwardDestroy(impl->owner, impl->ownerPe, impl, impl->destroySent, 1, cb, "CkRegion::destroy"))
    return;
  checkOwnerCall(impl->obj, impl->ownerPe, "CkRegion::destroy");
  regionStartDestroy(impl, cb);
}

// As CkCounter::pup.
void CkRegion::pup(PUP::er& p) {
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
    : regionId(kNone), piece(CMI_PIECE_ALL), counterId(kNone), epoch(0), flags(0), issue(0), cache(nullptr) {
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
  issue = o.issue;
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

void CkTarget::pup(PUP::er& p) {
  p((char*)&conv, sizeof(conv));
  p((char*)&owner, sizeof(owner));
  p((char*)&origin, sizeof(origin));
  p | regionId;
  p | piece;
  p | counterId;
  p | epoch;
  p | flags;
  p | issue;
  if (p.isUnpacking()) {
    if (cache != nullptr) CkTargetRelease(cache);
    cache = nullptr;
    if (p.isCheckpoint()) flags |= RestoredFromCheckpoint;
    else if (valid()) CkTargetUnpacked(*this);
  }
}

/****************************** runtime hooks ******************************/

void CkPersistentInit(char** argv) {
  (void)argv;
  CkpvInitialize(PersistentPe*, persistentPe);
  CkpvAccess(persistentPe) = new PersistentPe();
  CkpvInitialize(int, persistentCtlHandlerIdx);
  CkpvAccess(persistentCtlHandlerIdx) = CmiRegisterHandler((CmiHandler)ctlHandler);
  // process-wide; before any contribution
  CmiRegionSetQdHook(qdHook);
#if CMK_TRACE_ENABLED
  // the same order on every PE, so the same ids
  pe().evPut = traceRegisterUserEvent("CkPut", -1);
  pe().evGet = traceRegisterUserEvent("CkGet", -1);
  pe().evSignal = traceRegisterUserEvent("CkSignal", -1);
  pe().evRound = traceRegisterUserEvent("counter round", -1);
#endif
}

void CkPersistentBeforeMigrate(CkLocRec* rec) {
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next) {
    if (po->live > 0 || po->handles > 0) {
      char b[96];
      CkAbort("Migration of %s, which owns %d regions or counters not yet destroyed (wait for destroy's "
              "callback before migrating) and holds %d attachments: regions migrate with milestone 2 of "
              "phase 4\n",
              describe(po->self, b, sizeof(b)), po->live, po->handles);
    }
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
    po->rec = nullptr;
    po->next = nullptr;
    maybeFree(po);
    po = next;
  }
}

// The element is about to be deleted: each owner of a target it registered
// is told, with the counts, so that its destroys do not wait for this
// element (Details 13); for the attached ones, once the owners have applied
// their detach.
void CkPersistentElementDeleted(CkMigratable* elt) {
  CkLocRec* rec = elt->getCkLocRec();
  if (rec == nullptr || rec->persistent == nullptr) return;
  CkObjId me;
  objIdOf(elt, me);
  CkPersistentObj* po = recordOfArray(rec, me, false);
  if (po == nullptr) return;
  // one notice per Converse registration (owner incarnation; region, or
  // counter for a counter-only target), sent once that registration's own
  // detach is applied, or at once if this element attached nothing there:
  // another region's notice, which waits for this process's other objects,
  // never holds it back
  struct Reg {
    int ownerPe;
    std::vector<CkTargetCount> counts;
    std::vector<CmiAttachment> handles;
  };
  std::map<std::tuple<CmiUInt8, uint32_t, uint32_t>, Reg> regs;
  for (auto it = po->used.begin(); it != po->used.end();) {
    if (it->second.state == CkTargetCache::Destroyed) {
      ++it;
      continue;
    }
    const CkTargetKey& k = it->second.key;
    Reg& r = regs[std::make_tuple(k.ownerInc, k.regionId, k.regionId == CkTarget::kNone ? k.counterId : 0u)];
    r.ownerPe = it->second.conv.ownerPe;
    it = endEntry(po, it, r.handles, r.counts);
  }
  for (auto& kv : regs) {
    Reg& r = kv.second;
    const CmiUInt8 inc = std::get<0>(kv.first);
    if (r.handles.empty()) {
      sendCounts(OpOriginGone, r.ownerPe, 0, inc, po->self, r.counts);
      continue;
    }
    po->pendingDetaches++;
    auto* ctx = new GoneCtx{po, r.ownerPe, inc, std::move(r.counts)};
    CmiDetachTargets(r.handles.data(), (int)r.handles.size(), goneDone, ctx);
  }
}

// At a migration, with the element's own data (before it): the entries of
// targets registered here, which do not travel otherwise when the element
// keeps no copy, so that its deletion at the new home still tells their
// owners; and Destroyed ones a copy refers to, so that its use still aborts.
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
      if (kv.second.state == CkTargetCache::Unattached ||
          (kv.second.state == CkTargetCache::Destroyed && kv.second.refs > 0))
        out.push_back(&kv.second);
  int n = (int)out.size();
  p | n;
  if (n == 0) return;
  if (p.isUnpacking()) {
    objIdOf(elt, me);
    po = recordOfArray(rec, me, true);
  }
  for (int i = 0; i < n; i++) {
    CkTargetCache tmp;
    CkTargetCache* src = p.isUnpacking() ? &tmp : out[i];
    uint8_t state = src->state;
    p((char*)&src->key, sizeof(src->key));
    p((char*)&src->conv, sizeof(src->conv));
    p | src->epoch;
    p | src->issue;
    p | state;
    if (!p.isUnpacking()) continue;
    bool created;
    CkTargetCache* e = newEntry(po, tmp.key, created);
    if (created) {
      e->conv = tmp.conv;
      e->epoch = tmp.epoch;
      e->countIt = countItOf(tmp.conv, tmp.key.counterId);  // from this node
#if CMK_LBDB_ON
      e->lbmgr = lbmgrOf(tmp.key.ownerKind);
#endif
    }
    e->issue = std::max(e->issue, tmp.issue);
    if (state == CkTargetCache::Destroyed) e->state = CkTargetCache::Destroyed;
  }
}

void CkPersistentExit() { g_exited.store(true, std::memory_order_relaxed); }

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

void CkPersistentControl(CkMigratable* elt, void* msg) {
  auto* m = static_cast<CkDataMsg*>(msg);
  CkObjId me;
  objIdOf(elt, me);
  dispatch(recordOf(elt, me, true), static_cast<const CtlHdr*>(m->getData()));
  delete m;
}
