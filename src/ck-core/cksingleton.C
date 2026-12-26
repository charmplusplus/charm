// Singleton chares by object id (cksingleton.h; doc/internals/object-ids.md,
// section 8).
#include "charm++.h"
#include "ck.h"
#include "ckcheckpoint.h"
#include "cksingleton.h"

using ck::ObjID;
using ck::singleton::Entry;
using ck::singleton::PeState;
using ck::singleton::Table;

CkpvDeclare(PeState, _singletons);

// Per process; written only by CkSingletonRekey.
static CmiUInt8 keyBase = 0;

static inline PeState& state() { return CkpvAccess(_singletons); }
static inline Table& table() { return CkpvAccess(_singletons).table; }

/****************************** Table ******************************/

void Table::resize(int newLog2)
{
  Entry* old = slots;
  const size_t oldSize = mask() + 1;
  log2 = newLog2;
  slots = new Entry[mask() + 1];
  for (size_t k = 0; k < oldSize; k++) {
    if (old[k].id == 0) continue;
    size_t i = start(old[k].id);
    while (slots[i].id != 0) i = (i + 1) & mask();
    slots[i] = old[k];
  }
  delete[] old;
}

void Table::erase(Entry* e)
{
  size_t gap = e - slots;
  for (size_t i = (gap + 1) & mask(); slots[i].id != 0; i = (i + 1) & mask()) {
    // slots[i] may fill the gap unless its probe starts after the gap
    if (((i - start(slots[i].id)) & mask()) >= ((i - gap) & mask())) {
      slots[gap] = slots[i];
      gap = i;
    }
  }
  slots[gap] = Entry();
  used--;
  if (log2 > MIN_LOG2 && 16 * used < mask() + 1) resize(log2 - 1);
}

/****************************** Ids ******************************/

CmiUInt8 CkSingletonKeysUsed() { return keyBase + CkNumPes(); }

void CkSingletonRekey(CmiUInt8 keysUsed)
{
  const CmiUInt8 P = CkNumPes();
  keyBase = (keysUsed + P - 1) / P * P;
  if (keyBase + P > ObjID::SINGLETON_KEY_LIMIT)
    CkAbort("Singleton chare ids: the %d-bit home keys are used up (%llu used, %d PEs): "
            "each restart or rescale takes a new key per PE.\n",
            (int)ObjID::SINGLETON_KEY_BITS, (unsigned long long)keysUsed, CkNumPes());
}

int CkSingletonHome(CmiUInt8 id)
{
  const CmiUInt8 key = ObjID(id).getSingletonKey();
  const CmiUInt8 P = CkNumPes();
  const CmiUInt8 pe = key - keyBase;  // this run's keys, without a division
  return (int)(pe < P ? pe : key % P);
}

static inline CmiUInt8 mint()
{
  const CmiUInt8 serial = state().nextSerial++;
  if (serial >= ObjID::SINGLETON_SERIAL_LIMIT)
    CkAbort("PE %d created 2^%d singleton chares: no ids are left for its key.\n",
            CkMyPe(), (int)ObjID::SINGLETON_SERIAL_BITS);
  return ObjID::singleton(keyBase + CkMyPe(), serial).getID();
}

static inline size_t cacheSlot(CmiUInt8 id)
{
  const ObjID o(id);
  return (o.getSingletonSerial() + 97 * o.getSingletonKey()) & (((size_t)1 << PeState::CACHE_LOG2) - 1);
}

/****************************** Messages ******************************/

// A notice of mtype about id, to pe; at: the PE a FillVidMsg names.
static void sendNotice(int mtype, int pe, CmiUInt8 id, int at)
{
  envelope* env = UsrToEnv(_allocMsg(mtype, 0));
  env->setVidPtr((void*)(uintptr_t)id);
  env->setNoticePe(at);
  env->setSrcPe(CkMyPe());
  CmiSetHandler(env, _charmHandlerIdx);
  CpvAccess(_qd)->create();
  CmiSyncSendAndFree(pe, env->getTotalsize(), (char*)env);
}

// This PE is the home: send env on to the chare at pe, and tell the PE that
// sent it, once per message, so that its next message goes there directly.
// Quiescence: env stays counted as created and not processed until delivery.
static void forwardFromHome(CmiUInt8 id, int pe, envelope* env)
{
  const int me = CkMyPe(), src = env->getSrcPe();
  if (pe != me) state().homeForwards++;
  if (!env->isHomeForwarded() && pe != me && src != me && src != pe) sendNotice(FillVidMsg, src, id, pe);
  env->setHomeForwarded(1);
  _CldEnqueue(pe, env, _infoIdx);
}

static void hold(Entry* e, envelope* env)
{
  if (e->held == nullptr) e->held = new std::vector<envelope*>;
  e->held->push_back(env);
}

// The home learns that the chare of e is at pe.
static void located(Entry* e, int pe)
{
  const CmiUInt8 id = e->id;
  e->pe = pe;
  std::vector<envelope*>* held = e->held;
  e->held = nullptr;
  if (held == nullptr) return;
  for (envelope* env : *held) forwardFromHome(id, pe, env);
  delete held;
}

void CkSingletonGone(int ep, CmiUInt8 id)
{
  const ObjID o(id);
  const CmiUInt8 key = o.getSingletonKey(), serial = o.getSingletonSerial();
  const char *entry = _entryTable[ep]->name;
  const char *chare = _chareTable[_entryTable[ep]->chareIdx]->name;
  if (_restarted && key < keyBase && _oldNumPes != CkNumPes())
    CkAbort("Message to entry %s of singleton chare %s, id %llu:%llu, home PE %d, which "
            "does not exist here: singleton chares are not restored by a restart on a "
            "different number of PEs.\n",
            entry, chare, (unsigned long long)key, (unsigned long long)serial, CkMyPe());
  CkAbort("Message to entry %s of singleton chare %s, id %llu:%llu, home PE %d, which "
          "no longer exists: it was deleted%s.\n",
          entry, chare, (unsigned long long)key, (unsigned long long)serial, CkMyPe(),
          key < keyBase ? ", or not constructed yet when the checkpoint was written" : "");
}

int CkSingletonDest(CmiUInt8 id, int hint, envelope* env)
{
  const int me = CkMyPe();
  if (Entry* e = table().find(id)) {
    if (e->obj != nullptr) return me;
    if (e->pe >= 0) return e->pe;
    if (e->pe == Entry::NOT_PLACED) {
      CpvAccess(_qd)->create();
      hold(e, env);
      return -1;
    }
    CkSingletonGone(env->getEpIdx(), id);
  }
  const int home = CkSingletonHome(id);
  if (home == me) CkSingletonGone(env->getEpIdx(), id);
  const std::vector<PeState::CacheSlot>& cache = state().cache;
  if (!cache.empty()) {
    const PeState::CacheSlot& c = cache[cacheSlot(id)];
    if (c.id == id) return c.pe;
  }
  return (hint >= 0 && hint < CkNumPes() && hint != me) ? hint : home;
}

void CkSingletonForward(CmiUInt8 id, envelope* env)
{
  const int home = CkSingletonHome(id);
  if (home != CkMyPe()) {
    // The handle or the cache was out of date, or the chare died here; in the
    // latter case env can come back until the home has the death notice.
    _CldEnqueue(home, env, _infoIdx);
    return;
  }
  Entry* e = table().find(id);
  if (e == nullptr || e->pe == Entry::DEAD) CkSingletonGone(env->getEpIdx(), id);
  if (e->pe == Entry::NOT_PLACED) hold(e, env);
  else forwardFromHome(id, e->pe, env);
}

void CkSingletonLocationNotice(envelope* env)
{
  const CmiUInt8 id = (CmiUInt8)(uintptr_t)env->getVidPtr();
  const int pe = env->getNoticePe();
  if (CkSingletonHome(id) != CkMyPe()) {  // from the home: a repair of this sender
    std::vector<PeState::CacheSlot>& cache = state().cache;
    if (cache.empty()) cache.resize((size_t)1 << PeState::CACHE_LOG2);
    PeState::CacheSlot& c = cache[cacheSlot(id)];
    c.id = id;
    c.pe = pe;
    return;
  }
  Entry* e = table().find(id);
  if (e == nullptr) CkAbort("Singleton chare placed on PE %d is unknown at its home PE %d\n", pe, CkMyPe());
  if (e->pe == Entry::DEAD) table().erase(e);  // the death notice came first
  else located(e, pe);
}

void CkSingletonDeathNotice(envelope* env)
{
  const CmiUInt8 id = (CmiUInt8)(uintptr_t)env->getVidPtr();
  Entry* e = table().find(id);
  if (e == nullptr) CkAbort("Singleton chare deleted on PE %d is unknown at its home PE %d\n",
                            (int)env->getSrcPe(), CkMyPe());
  if (e->pe >= 0) {
    table().erase(e);
    return;
  }
  // Ahead of the location notice, which will erase the entry.
  if (e->held != nullptr) CkSingletonGone((*e->held)[0]->getEpIdx(), id);
  e->pe = Entry::DEAD;
  state().deathsFirst++;
}

/****************************** Creation and death ******************************/

CmiUInt8 CkSingletonReserve()
{
  const CmiUInt8 id = mint();
  table().insert(id)->pe = Entry::NOT_PLACED;
  return id;
}

void CkSingletonPlaced(CmiUInt8 id, Chare* obj, int type)
{
  const int me = CkMyPe();
  Entry* e;
  if (id == 0) {
    id = mint();
    e = table().insert(id);
    e->pe = me;
  } else if (CkSingletonHome(id) == me) {
    e = table().find(id);
    CkAssert(e != nullptr && e->pe == Entry::NOT_PLACED);
    located(e, me);
  } else {
    e = table().insert(id);
    sendNotice(FillVidMsg, CkSingletonHome(id), id, me);
  }
  e->obj = obj;
  e->type = type;
  state().constructing = id;
}

void CkSingletonDestroyed(CmiUInt8 id, Chare* obj)
{
  Entry* e = table().find(id);
  if (e == nullptr || e->obj != obj) return;  // CkDeleteChares
  const bool atHome = e->pe != Entry::NOT_HOME;
  table().erase(e);
  if (!atHome) sendNotice(DeleteVidMsg, CkSingletonHome(id), id, CkMyPe());
}

void CkDeleteSingletons()
{
  std::vector<Chare*> chares;
  table().each([&](Entry& e) {
    if (e.obj != nullptr) chares.push_back(e.obj);
    e.obj = nullptr;  // CkSingletonDestroyed then sends nothing
  });
  for (Chare* c : chares) delete c;
}

size_t CkSingletonEntries() { return table().size(); }

/****************************** Checkpoint ******************************/

// This PE's singleton chares, and the locations it keeps as a home. A chare
// not constructed yet is not saved: its creation message is not either.
void CkPupChareData(PUP::er& p)
{
  // Up to 9.0 the data began with the size of a table, which is not negative.
  const int MARKER = -2;
  int marker = MARKER;
  p | marker;
  if (marker != MARKER)
    CkAbort("Restart: the singleton chares of this checkpoint were written by an older "
            "Charm++ build, without object ids, and cannot be restored.\n");

  CmiUInt8 base = keyBase, next = state().nextSerial;
  p | base;
  p | next;
  if (p.isUnpacking() && !_inrestart) {  // a new process in place of a failed one
    if (CkMyRank() == 0) keyBase = base;
    state().nextSerial = next;
  }

  std::vector<Entry> local, remote;
  if (!p.isUnpacking())
    table().each([&](const Entry& e) {
      if (e.obj != nullptr) local.push_back(e);
      else if (e.pe >= 0) remote.push_back(e);
    });
  int n = local.size();
  p | n;
  for (int i = 0; i < n; i++) {
    CmiUInt8 id = 0;
    int type = 0;
    Chare* obj = nullptr;
    if (!p.isUnpacking()) {
      id = local[i].id;
      type = local[i].type;
      obj = local[i].obj;
    }
    p | id;
    p | type;
    if (p.isUnpacking()) {
      const int migCtor = _chareTable[type]->migCtor;
      if (migCtor == -1)
        CkAbort("Chare %s needs a migration constructor and PUP'er routine for restart.\n",
                _chareTable[type]->name);
      if (table().find(id) != nullptr)
        CkAbort("Restart: singleton chare %s is already on PE %d\n", _chareTable[type]->name, CkMyPe());
      obj = CkAllocateChare(type);
      Entry* e = table().insert(id);
      e->obj = obj;
      e->type = type;
      if (CkSingletonHome(id) == CkMyPe()) e->pe = CkMyPe();
      state().constructing = id;
      void* m = CkAllocSysMsg();
      CkInvokeEP(obj, migCtor, m);
      CkFreeSysMsg(m);
      state().constructing = 0;
    }
    obj->virtual_pup(p);
  }
  n = remote.size();
  p | n;
  for (int i = 0; i < n; i++) {
    CmiUInt8 id = p.isUnpacking() ? 0 : remote[i].id;
    int pe = p.isUnpacking() ? 0 : remote[i].pe;
    p | id;
    p | pe;
    if (p.isUnpacking()) table().insert(id)->pe = pe;
  }
}
