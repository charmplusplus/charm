/* Regions, counters and targets: the Charm++ layer (ckpersistent.h).
 * doc/internals/persistent-family.md describes the protocol. */

#include "ckpersistent-impl.h"
#include "ck.h"
#include "qd.h"
#include "register.h"
#if CMK_LBDB_ON
#include "LBManager.h"
#endif
#include <algorithm>
#include <cinttypes>
#include <cstring>

namespace {

/****************************** per-PE state ******************************/

struct Teardown {
  CkRegionImpl* region;
  CkCounterImpl* counter;
};

// A pooled counter of N = 1 behind CkPutOpts::done.
struct DoneSlot {
  CmiCounter conv;
  CkCallback cb;
};

struct ObjKeyHash {
  size_t operator()(const CkObjId& o) const {
    uint64_t h = o.id * 0x9e3779b97f4a7c15ull;
    h ^= ((uint64_t)(uint32_t)o.mgr << 32 | (uint32_t)o.kind) + (h << 6) + (h >> 2);
    return (size_t)h;
  }
};
struct ObjKeyEq {
  bool operator()(const CkObjId& a, const CkObjId& b) const {
    return a.kind == b.kind && a.mgr == b.mgr && a.id == b.id;
  }
};

struct PersistentPe {
  // the records of objects that are not array elements
  std::unordered_map<CkObjId, CkPersistentObj*, ObjKeyHash, ObjKeyEq> objs;
  // destroys waiting for detach replies, by token
  std::unordered_map<uint64_t, Teardown> teardowns;
  uint64_t nextToken = 1;
  std::vector<DoneSlot*> freeDone;
};

CkpvStaticDeclare(PersistentPe*, persistentPe);
CkpvStaticDeclare(int, persistentCtlHandlerIdx);

inline PersistentPe& pe() { return *CkpvAccess(persistentPe); }

inline void qdCreate(int n) { CpvAccess(_qd)->create(n); }
inline void qdProcess(int n) { CpvAccess(_qd)->process(n); }

// Converse's quiescence counts (conv-region.h), on the PE thread where they happen.
void qdHook(int created, int processed) {
  if (created) CpvAccess(_qd)->create(created);
  if (processed) CpvAccess(_qd)->process(processed);
}

/****************************** object ids ******************************/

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

// The same object; an origin proxy does not carry an array element's id.
bool sameObj(const CkObjId& a, const CkObjId& b) {
  if (a.kind != b.kind || a.mgr != b.mgr) return false;
  if (a.kind == CkObjId::ArrayElement) return a.idx == b.idx;
  return a.id == b.id;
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

CkPersistentObj* recordOfArray(CkLocRec* rec, const CkObjId& id, bool create) {
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next)
    if (po->self.mgr == id.mgr) return po;
  if (!create) return nullptr;
  auto* po = new CkPersistentObj();
  po->rec = rec;
  po->self = id;
  po->next = rec->persistent;
  rec->persistent = po;
  return po;
}

CkPersistentObj* recordOfOther(const CkObjId& id, bool create) {
  auto& objs = pe().objs;
  auto it = objs.find(id);
  if (it != objs.end()) return it->second;
  if (!create) return nullptr;
  auto* po = new CkPersistentObj();
  po->self = id;
  po->inTable = true;
  objs[id] = po;
  return po;
}

CkPersistentObj* recordOf(Chare* obj, const CkObjId& id, bool create) {
  if (id.kind == CkObjId::ArrayElement) return recordOfArray(obj->getCkLocRec(), id, create);
  return recordOfOther(id, create);
}

// The record of the running object, which makes an owner call.
CkPersistentObj* runningRecord(const char* call) {
  Chare* obj = CkActiveObj();
  if (obj == nullptr)
    CkAbort("%s: called outside an entry method or constructor of the owner object\n", call);
  CkObjId id;
  objIdOf(obj, id);
  return recordOf(obj, id, true);
}

// An array element's record whose location record is gone, once nothing refers to it.
void maybeFree(CkPersistentObj* po) {
  if (po->rec == nullptr && !po->inTable && po->live == 0 && po->handles == 0 && po->pendingDetaches == 0)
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
  Chare* obj = CkActiveObj();
  CkObjId me;
  if (obj != nullptr) objIdOf(obj, me);
  if (obj == nullptr || !sameObj(me, po->self))
    CkAbort("%s: called outside the owner object, %s\n", call, describe(po->self, b, sizeof(b)));
#endif
}

CkTargetKey keyOf(const CkObjId& owner, uint32_t regionId, int32_t piece, uint32_t counterId) {
  CkTargetKey k;
  memset(&k, 0, sizeof(k));
  k.ownerKind = owner.kind;
  k.ownerMgr = owner.mgr;
  k.ownerId = owner.id;
  k.regionId = regionId;
  k.piece = piece;
  k.counterId = counterId;
  return k;
}

/****************************** control messages ******************************/

// The runtime's messages: a detach, from an owner to an origin object (an
// expedited array message to ArrayElement::ckPersistentControl, which the
// location manager routes, or an urgent Converse message to the PE of a group
// branch or chare), and its reply, an urgent Converse message to the owner's
// PE, where the destroy waits.
enum CtlOp : int32_t { OpDetach = 1, OpDetachReply = 2 };

struct CtlHdr {
  int32_t op;
  int32_t ownerPe;   // detach: where the reply goes
  uint64_t token;    // the owner's destroy; echoed in the reply
  CkObjId dest;      // the receiving object
  uint64_t issued;   // reply: direct transfers through the object's targets
  uint64_t staged;   // reply: staged transfers
  int32_t nkeys;     // detach: the keys that follow
  int32_t pad;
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
      CkDataMsg* m = CkDataMsg::buildNew((int)bytes, payload);
      CkGroupID g;
      g.idx = dest.mgr;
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

void sendReply(int ownerPe, uint64_t token, uint64_t issued, uint64_t staged) {
  CtlHdr h;
  memset(&h, 0, sizeof(h));
  h.op = OpDetachReply;
  h.token = token;
  h.issued = issued;
  h.staged = staged;
  sendConverse(ownerPe, &h, sizeof(h));
}

// Sends one detach to each origin object of the records `match` selects and
// removes those records. Returns the number of detaches sent.
template <class Match>
int sendDetaches(CkPersistentObj* po, uint64_t token, int ownerPe, Match match) {
  std::vector<CkOriginRec> mine;
  auto& o = po->origins;
  for (size_t i = 0; i < o.size();) {
    if (match(o[i])) {
      mine.push_back(o[i]);
      o[i] = o.back();
      o.pop_back();
    } else {
      i++;
    }
  }
  int sent = 0;
  std::vector<bool> done(mine.size(), false);
  std::vector<char> buf;
  for (size_t i = 0; i < mine.size(); i++) {
    if (done[i]) continue;
    std::vector<CkTargetKey> keys;
    for (size_t j = i; j < mine.size(); j++) {
      if (done[j] || !sameObj(mine[j].origin, mine[i].origin)) continue;
      done[j] = true;
      keys.push_back(keyOf(po->self, mine[j].regionId, mine[j].piece, mine[j].counterId));
    }
    CtlHdr h;
    memset(&h, 0, sizeof(h));
    h.op = OpDetach;
    h.ownerPe = ownerPe;
    h.token = token;
    h.dest = mine[i].origin;
    h.nkeys = (int32_t)keys.size();
    buf.resize(sizeof(h) + keys.size() * sizeof(CkTargetKey));
    memcpy(buf.data(), &h, sizeof(h));
    memcpy(buf.data() + sizeof(h), keys.data(), keys.size() * sizeof(CkTargetKey));
    sendToObject(h.dest, buf.data(), buf.size());
    sent++;
  }
  return sent;
}

uint64_t newTeardown(CkRegionImpl* r, CkCounterImpl* c) {
  uint64_t t = pe().nextToken++;
  pe().teardowns[t] = Teardown{r, c};
  return t;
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
  po->live--;
  if (r->own) {
    r->own->state = CkPersistentState::Destroyed;
    r->own->obj = nullptr;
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
  pe().teardowns.erase(r->token);
  r->convPending = r->own ? 2 : 1;
  CmiRegionDestroy(r->conv, 0, regionConvDone, r);
  if (r->own) {
    r->own->state = CkPersistentState::Destroying;
    CmiCounterDestroy(r->own->conv, 0, regionConvDone, r);
  }
}

void regionStartDestroy(CkRegionImpl* r, const CkCallback& cb) {
  r->state = CkPersistentState::Destroying;
  if (r->own) r->own->state = CkPersistentState::Destroying;
  r->destroyCb = cb;
  qdCreate(1);
  r->token = newTeardown(r, nullptr);
  const uint32_t id = r->id;
  r->repliesPending = sendDetaches(r->obj, r->token, r->ownerPe,
                                   [id](const CkOriginRec& o) { return o.regionId == id; });
  if (r->repliesPending == 0) regionDetached(r);
}

void counterConvDone(void* arg) {
  auto* c = static_cast<CkCounterImpl*>(arg);
  CkPersistentObj* po = c->obj;
  c->state = CkPersistentState::Destroyed;
  c->obj = nullptr;
  po->live--;
  maybeFree(po);
  CkCallback cb = c->destroyCb;
  if (c->handleGone) deleteCounterImpl(c);
  cb.send();
  qdProcess(1);
}

void counterDetached(CkCounterImpl* c) {
  pe().teardowns.erase(c->token);
  CmiCounterDestroy(c->conv, 0, counterConvDone, c);
}

void counterStartDestroy(CkCounterImpl* c, const CkCallback& cb) {
  c->state = CkPersistentState::Destroying;
  c->destroyCb = cb;
  qdCreate(1);
  c->token = newTeardown(nullptr, c);
  const uint32_t id = c->id;
  c->repliesPending = sendDetaches(c->obj, c->token, c->ownerPe, [id](const CkOriginRec& o) {
    return o.regionId == CkTarget::kNone && o.counterId == id;
  });
  if (c->repliesPending == 0) counterDetached(c);
}

void handleReply(const CtlHdr* h) {
  auto it = pe().teardowns.find(h->token);
  if (it == pe().teardowns.end())
    CkAbort("ckpersistent: a detach reply for no destroy on PE %d (token %" PRIu64 ")\n", CkMyPe(), h->token);
  Teardown t = it->second;
  if (t.region != nullptr) {
    CkRegionImpl* r = t.region;
    r->expectedUncounted += h->issued;
    r->stagedExpected += h->staged;
    if (--r->repliesPending == 0) regionDetached(r);
  } else {
    CkCounterImpl* c = t.counter;
    c->expected += h->issued;
    c->stagedExpected += h->staged;
    if (--c->repliesPending == 0) counterDetached(c);
  }
}

/****************************** origin: detach ******************************/

struct DetachCtx {
  CkPersistentObj* po;
  int ownerPe;
  uint64_t token, issued, staged;
};

void detachDone(void* arg) {
  auto* ctx = static_cast<DetachCtx*>(arg);
  sendReply(ctx->ownerPe, ctx->token, ctx->issued, ctx->staged);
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
  }
  return e;
}

// The owner destroyed the region or counter of these targets: they end here,
// and the reply goes once the owner has applied this process's detach.
void handleDetach(CkPersistentObj* po, const CtlHdr* h, const CkTargetKey* keys) {
  std::vector<CmiAttachment> handles;
  uint64_t issued = 0, staged = 0;
  for (int i = 0; i < h->nkeys; i++) {
    bool created;
    CkTargetCache* e = newEntry(po, keys[i], created);
    if (e->state == CkTargetCache::Attached) {
      handles.push_back(e->handle);
      e->handle = nullptr;
      po->handles--;
    }
    issued += e->issued;
    staged += e->staged;
    e->issued = e->staged = 0;
    e->state = CkTargetCache::Destroyed;
  }
  if (handles.empty()) {
    sendReply(h->ownerPe, h->token, issued, staged);
    return;
  }
  qdCreate(1);
  po->pendingDetaches++;
  auto* ctx = new DetachCtx{po, h->ownerPe, h->token, issued, staged};
  CmiDetachTargets(handles.data(), (int)handles.size(), detachDone, ctx);
}

void dispatch(CkPersistentObj* po, const CtlHdr* h) {
  switch (h->op) {
    case OpDetach:
      handleDetach(po, h, reinterpret_cast<const CkTargetKey*>(h + 1));
      break;
    default:
      CkAbort("ckpersistent: unknown control message %d for an object\n", h->op);
  }
}

// Converse handler: a reply to an owner's PE, or a control message for a
// group branch or chare.
void ctlHandler(void* msg) {
  qdProcess(1);
  auto* h = reinterpret_cast<const CtlHdr*>((char*)msg + CmiMsgHeaderSizeBytes);
  if (h->op == OpDetachReply)
    handleReply(h);
  else
    dispatch(recordOfOther(h->dest, true), h);
  CmiFree(msg);
}

/****************************** counters ******************************/

// The action of a counter's round, from Converse's counter handler on the
// owner's PE: the callback's message carries the round as its reference
// number. An action for an array element living on this PE is delivered
// inline, traced as the element's entry method, so the round costs one
// scheduler entry.
void ckCounterFired(void* arg, CmiCounter) {
  auto* c = static_cast<CkCounterImpl*>(arg);
  if (c->state != CkPersistentState::Live) return;  // a destroy drops the round
  const uint32_t round = ++c->round;
  const CkCallback& cb = c->action;
  const int ep = cb.epIndex();
  void* msg;
  if (ep >= 0 && _entryTable[ep]->msgIdx == CMessage_CkDataMsg::__idx)
    msg = CkDataMsg::buildNew((int)sizeof(round), &round);
  else
    msg = CkAllocSysMsg(c->prio);
  CkSetRefNum(msg, (CMK_REFNUM_TYPE)round);
  if (c->prio == nullptr && (cb.type == CkCallback::sendArray || cb.type == CkCallback::isendArray)) {
    if (cb.d.array.hasRefnum) CkSetRefNum(msg, cb.d.array.refnum);
    CkSetMsgArrayIfNotThere(msg, _entryTable[ep]->ifNotThere);
    CProxyElement_ArrayBase(cb.d.array.id, cb.d.array.idx.asChild())
        .ckSend((CkArrayMessage*)msg, ep, CK_MSG_INLINE);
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
  if (ep >= 0 && _entryTable[ep]->marshallUnpack != nullptr)
    CkAbort("%s: the action's entry method %s takes parameters; it must take none or a CkDataMsg*\n",
            call, _entryTable[ep]->name);
  if (opts != nullptr && ep >= 0 && _entryTable[ep]->msgIdx == CMessage_CkDataMsg::__idx)
    CkAbort("%s: a counter with a priority needs an action entry method without parameters\n", call);
  auto* c = new CkCounterImpl();
  c->obj = po;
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
  if (r == nullptr)
    CkAbort(restored ? "%s: a region restored from a checkpoint cannot be used; set it up again\n"
                     : "%s: an empty region (default-constructed or moved from)\n",
            call);
  if (r->state != CkPersistentState::Live) CkAbort("%s: the region is destroyed\n", call);
}

void checkLiveCounter(const CkCounterImpl* c, bool restored, const char* call) {
  if (c == nullptr)
    CkAbort(restored ? "%s: a counter restored from a checkpoint cannot be used; set it up again\n"
                     : "%s: an empty counter (default-constructed or moved from)\n",
            call);
  if (c->state != CkPersistentState::Live) CkAbort("%s: the counter is destroyed\n", call);
}

void checkOrigin(const CkOrigin& origin, const char* call) {
  if (origin.id.kind == CkObjId::NodeGroupBranch)
    CkAbort("%s: a nodegroup cannot be a target's origin in phase 4; a nodegroup may own regions "
            "and counters\n",
            call);
  if (origin.id.kind == CkObjId::None) CkAbort("%s: no origin object\n", call);
}

void addOrigin(CkPersistentObj* po, const CkObjId& origin, uint32_t regionId, int32_t piece,
               uint32_t counterId) {
  for (const CkOriginRec& o : po->origins)
    if (o.regionId == regionId && o.piece == piece && o.counterId == counterId && sameObj(o.origin, origin))
      return;
  po->origins.push_back(CkOriginRec{origin, regionId, piece, counterId});
}

void attach(CkTargetCache* e) {
  e->handle = CmiAttachTarget(&e->conv);
  e->state = CkTargetCache::Attached;
  e->obj->handles++;
}

// A transfer through an entry that is not attached.
void prepare(CkTargetCache* e, const char* call) {
  switch (e->state) {
    case CkTargetCache::Unattached:
      attach(e);
      break;
    case CkTargetCache::Destroyed:
      CkAbort("%s: through a target whose owner destroyed its region or counter\n", call);
      break;
    default:
      CkAbort("%s: through a target whose owner is migrating; regions migrate with milestone 2 of "
              "phase 4\n",
              call);
  }
}

// The transfer's bytes on the origin's edge to an array owner, for the load
// balancers' communication graph, keyed by the owner's location manager.
inline void recordEdge(const CkTargetCache* e, CmiUInt8 ownerId, int ownerPe, size_t bytes) {
#if CMK_LBDB_ON
  CkLocMgr* m = e->ownerLocMgr;
  if (m != nullptr && m->getLBMgr()->CollectingCommStats())
    m->getLBMgr()->Send(m->getOMHandle(), m->lbObjID(ownerId), (unsigned int)bytes, ownerPe, 1);
#else
  (void)e; (void)ownerId; (void)ownerPe; (void)bytes;
#endif
}

}  // namespace

/****************************** origin: first use ******************************/

// A copy of a target used for the first time: the running object must be its
// origin. The entry for the target's key is created if needed; copies in the
// object share it.
CkTargetCache* CkTargetFirstUse(const CkTarget& t, const char* call) {
  char b1[96], b2[96];
  if (!t.valid()) CkAbort("%s: an invalid (default-constructed) target\n", call);
  if (t.flags & CkTarget::RestoredFromCheckpoint)
    CkAbort("%s: a target restored from a checkpoint cannot be used; set it up again\n", call);
  Chare* obj = CkActiveObj();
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
  CkPersistentObj* po = recordOf(obj, me, true);
  bool created;
  CkTargetCache* e = newEntry(po, keyOf(t.owner, t.regionId, t.piece, t.counterId), created);
  if (created) {
    e->conv = t.conv;
    e->epoch = t.epoch;
    e->countIt = (t.counterId != CkTarget::kNone || t.conv.ownerNode != CmiMyNode()) ? 1 : 0;
    if (t.owner.kind == CkObjId::ArrayElement) {
      CkGroupID g;
      g.idx = t.owner.mgr;
      CkArray* a = (CkArray*)CkLocalBranch(g);
      e->ownerLocMgr = a ? a->getLocMgr() : nullptr;
    }
  }
  t.cache = e;
  return e;
}

/****************************** origin calls ******************************/

void CkPut(const CkTarget& t, const void* src, size_t bytes, const CkPutOpts& opts) {
  CkTargetCache* e = t.cache;
  if (e == nullptr) e = CkTargetFirstUse(t, "CkPut");
  if (t.regionId == CkTarget::kNone)
    CkAbort("CkPut: through a target with no region (CkCounter::target); use CkSignal\n");
  if (bytes > t.conv.pieceBytes || opts.offset_ > t.conv.pieceBytes - bytes)
    CkAbort("CkPut: %zu bytes at offset %zu do not fit in the target's piece of %" PRIu64 " bytes\n", bytes,
            opts.offset_, (uint64_t)t.conv.pieceBytes);
  recordEdge(e, t.owner.id, t.conv.ownerPe, bytes);
  if (e->state != CkTargetCache::Attached) prepare(e, "CkPut");
  CmiCounter local = localOf(opts, opts.local_ ? opts.local_->impl : nullptr, "CkPut");
  int rc = CmiPut(e->handle, opts.offset_, src, bytes, NULL, local, NULL);
  if (rc != CMI_REGION_OK) CkAbort("CkPut: CmiPut failed (%d)\n", rc);
  e->issued += e->countIt;
}

void CkGet(void* dst, size_t bytes, const CkTarget& t, const CkPutOpts& opts) {
  CkTargetCache* e = t.cache;
  if (e == nullptr) e = CkTargetFirstUse(t, "CkGet");
  if (t.regionId == CkTarget::kNone)
    CkAbort("CkGet: through a target with no region (CkCounter::target)\n");
  if (bytes > t.conv.pieceBytes || opts.offset_ > t.conv.pieceBytes - bytes)
    CkAbort("CkGet: %zu bytes at offset %zu do not fit in the target's piece of %" PRIu64 " bytes\n", bytes,
            opts.offset_, (uint64_t)t.conv.pieceBytes);
  recordEdge(e, t.owner.id, t.conv.ownerPe, bytes);
  if (e->state != CkTargetCache::Attached) prepare(e, "CkGet");
  CmiCounter local = localOf(opts, opts.local_ ? opts.local_->impl : nullptr, "CkGet");
  int rc = CmiGet(dst, bytes, NULL, e->handle, opts.offset_, local, NULL);
  if (rc != CMI_REGION_OK) CkAbort("CkGet: CmiGet failed (%d)\n", rc);
}

void CkSignal(const CkTarget& t) {
  CkTargetCache* e = t.cache;
  if (e == nullptr) e = CkTargetFirstUse(t, "CkSignal");
  if (t.counterId == CkTarget::kNone) CkAbort("CkSignal: through a target with no counter\n");
  recordEdge(e, t.owner.id, t.conv.ownerPe, 0);
  if (e->state != CkTargetCache::Attached) prepare(e, "CkSignal");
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
  memset(&id, 0, sizeof(id));
  id.kind = CkObjId::Chare;
  id.mgr = p.ckGetChareID().onPE;
  id.id = (CmiUInt8)(uintptr_t)p.ckGetChareID().objPtr;
}

/****************************** CkCounter ******************************/

CkCounter::CkCounter(int n, const CkCallback& action, int flags, const CkEntryOptions* opts)
    : impl(nullptr), restored(false) {
  impl = newCounter(runningRecord("CkCounter"), n, action, flags, opts, "CkCounter");
}

CkCounter::CkCounter(int n) : impl(nullptr), restored(false) {
  impl = newCounter(runningRecord("CkCounter"), n, CkCallback(CkCallback::ignore), 0, nullptr, "CkCounter");
}

namespace {
// A CkCounter or CkRegion handle goes: a live object starts its teardown with
// no callback, and the record is freed once destroyed.
void releaseCounter(CkCounterImpl* c) {
  if (c == nullptr) return;
  if (c->state == CkPersistentState::Live) counterStartDestroy(c, CkCallback(CkCallback::ignore));
  if (c->state == CkPersistentState::Destroyed)
    deleteCounterImpl(c);
  else
    c->handleGone = true;
}

void releaseRegion(CkRegionImpl* r) {
  if (r == nullptr) return;
  if (r->state == CkPersistentState::Live) regionStartDestroy(r, CkCallback(CkCallback::ignore));
  if (r->state == CkPersistentState::Destroyed)
    deleteRegionImpl(r);
  else
    r->handleGone = true;
}
}  // namespace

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
  CmiCounterRearm(impl->conv, n);
}

int CkCounter::value() const {
  if (impl == nullptr || impl->state == CkPersistentState::Destroyed)
    CkAbort("CkCounter::value: the counter is empty or destroyed\n");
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
  addOrigin(impl->obj, origin.id, CkTarget::kNone, CMI_PIECE_ALL, impl->id);
  return t;
}

void CkCounter::destroy(const CkCallback& cb) {
  checkLiveCounter(impl, restored, "CkCounter::destroy");
  checkOwnerCall(impl->obj, impl->ownerPe, "CkCounter::destroy");
  counterStartDestroy(impl, cb);
}

void CkCounter::pup(PUP::er& p) {
  int live = (impl != nullptr && impl->state != CkPersistentState::Destroyed) || restored;
  p | live;
  if (p.isUnpacking()) {
    impl = nullptr;
    restored = live != 0;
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
  CkPersistentObj* po = runningRecord(call);
  auto* r = new CkRegionImpl();
  r->obj = po;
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
  if (c != nullptr && c->obj != impl->obj)
    CkAbort("%s: a target's region and counter must belong to one object (design 10.3 step 3)\n", call);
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
  addOrigin(impl->obj, origin.id, t.regionId, piece, t.counterId);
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
  checkOwnerCall(impl->obj, impl->ownerPe, "CkRegion::destroy");
  regionStartDestroy(impl, cb);
}

void CkRegion::pup(PUP::er& p) {
  int live = (impl != nullptr && impl->state != CkPersistentState::Destroyed) || restored;
  p | live;
  if (p.isUnpacking()) {
    impl = nullptr;
    restored = live != 0;
  }
}

/****************************** CkTarget ******************************/

CkTarget::CkTarget()
    : regionId(kNone), piece(CMI_PIECE_ALL), counterId(kNone), epoch(0), flags(0), pad(0), cache(nullptr) {
  memset(&conv, 0, sizeof(conv));
  memset(&owner, 0, sizeof(owner));
  memset(&origin, 0, sizeof(origin));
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
  if (p.isUnpacking()) {
    cache = nullptr;
    if (p.isCheckpoint()) flags |= RestoredFromCheckpoint;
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
}

void CkPersistentBeforeMigrate(CkLocRec* rec) {
  for (CkPersistentObj* po = rec->persistent; po != nullptr; po = po->next) {
    if (po->live > 0 || po->handles > 0) {
      char b[96];
      CkAbort("Migration of %s, which owns %d live regions or counters and holds %d attachments: regions "
              "migrate with milestone 2 of phase 4\n",
              describe(po->self, b, sizeof(b)), po->live, po->handles);
    }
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

void CkPersistentControl(CkMigratable* elt, void* msg) {
  auto* m = static_cast<CkDataMsg*>(msg);
  CkObjId me;
  objIdOf(elt, me);
  dispatch(recordOf(elt, me, true), static_cast<const CtlHdr*>(m->getData()));
  delete m;
}
