// Singleton chares by object id (cksingleton.h; doc/internals/object-ids.md,
// section 8).
#include <algorithm>
#include "charm++.h"
#include "ck.h"
#include "ckcheckpoint.h"
#include "cklocrec.h"
#include "cksingleton.h"

using ck::ObjID;
using ck::singleton::Constructing;
using ck::singleton::Entry;
using ck::singleton::PeState;
using ck::singleton::Table;

CkpvDeclare(PeState, _singletons);

// Per process. PE p makes ids with the key keyBases.back() + p; the earlier
// bases are those of the ids made before a restart or a rescale (newKeys).
static std::vector<CmiUInt8> keyBases(1, 0);
// Set at a restart: its first new key, and whether it restored the chares.
static CmiUInt8 restartBase = 0;
static bool notRestored = false;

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

// From here on this process's PEs use the keys from first on.
static void newKeys(CmiUInt8 first)
{
  if (first + CkNumPes() > ObjID::SINGLETON_KEY_LIMIT)
    CkAbort("Singleton chare ids: the %d-bit home keys are used up (%llu used, %d PEs): "
            "each restart or rescale takes a new key per PE.\n",
            (int)ObjID::SINGLETON_KEY_BITS, (unsigned long long)first, CkNumPes());
  keyBases.push_back(first);
}

// At the end of the RO file of a checkpoint; absent in older checkpoints.
static const CmiUInt8 KEYS_MARK = 0x5359454b474e4953ull;  // "SINGKEYS"

void CkSingletonSaveKeys(PUP::er& p)
{
  std::vector<CmiUInt8> v;
  v.push_back(KEYS_MARK);
  v.push_back(keyBases.size() + 1);
  v.insert(v.end(), keyBases.begin(), keyBases.end());
  v.push_back(keyBases.back() + CkNumPes());
  PUParray(p, v.data(), v.size());
}

void CkSingletonRestoreKeys(FILE* f, int savedPes)
{
  CmiUInt8 head[2], first = 0;
  if (fread(head, sizeof(CmiUInt8), 2, f) == 2 && head[0] == KEYS_MARK) {
    keyBases.resize(head[1]);
    if (fread(keyBases.data(), sizeof(CmiUInt8), head[1], f) != head[1])
      CkAbort("Restart: the RO file of the checkpoint ends within the singleton chares' keys\n");
    first = keyBases.back();
    keyBases.pop_back();
  }
  newKeys(first);
  restartBase = first;
  notRestored = savedPes != CkNumPes();
}

// No chare has its home, or is, on a PE that left or was renumbered (P73).
void CkSingletonRescale(int oldPes)
{
  newKeys(keyBases.back() + oldPes);
  // Only dead chares can be cached with a PE that is not valid any more.
  std::vector<PeState::CacheSlot>().swap(state().cache);
  state().displaced = 0;
}

void CkSingletonPupKeys(PUP::er& p)
{
  if (p.isUnpacking() && state().nextSerial != 1)
    CkAbort("Rescale: singleton chares were created on a new PE before it joined the job. "
            "Create chares in an entry method.\n");
  p | keyBases;
}

// The PE that made the id. It does not change when PEs are added or removed;
// "% CkNumPes()" is for the ids of dead chares, whose home may have left, and of
// chares that a restart on fewer PEs did not restore.
int CkSingletonHome(CmiUInt8 id)
{
  const CmiUInt8 key = ObjID(id).getSingletonKey();
  CmiUInt8 base = keyBases.back();
  if (key < base) base = *(std::upper_bound(keyBases.begin(), keyBases.end(), key) - 1);
  return (int)((key - base) % CkNumPes());
}

static inline CmiUInt8 mint()
{
  const CmiUInt8 serial = state().nextSerial++;
  if (serial >= ObjID::SINGLETON_SERIAL_LIMIT)
    CkAbort("PE %d created 2^%d singleton chares: no ids are left for its key.\n",
            CkMyPe(), (int)ObjID::SINGLETON_SERIAL_BITS);
  return ObjID::singleton(keyBases.back() + CkMyPe(), serial).getID();
}

static inline size_t cacheHash(CmiUInt8 id)
{
  const ObjID o(id);
  return o.getSingletonSerial() + 97 * o.getSingletonKey();
}

static inline PeState::CacheSlot& cacheSlot(CmiUInt8 id)
{
  std::vector<PeState::CacheSlot>& cache = state().cache;
  return cache[cacheHash(id) & (cache.size() - 1)];
}

static void growCache()
{
  std::vector<PeState::CacheSlot> old;
  old.swap(state().cache);
  state().cache.resize(2 * old.size());
  state().displaced = 0;
  for (const PeState::CacheSlot& c : old)
    if (c.id != 0) cacheSlot(c.id) = c;  // two of old never share a slot
}

/****************************** Messages ******************************/

// What a home still has to learn counts as a migration in progress, which a
// disk checkpoint and a rescale point wait for (ckcheckpoint.C): the location of
// a chare, from CkSingletonReserve until located() or, for a chare that has died,
// its location notice; and a death, from the notice's send until it is handled.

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
// sent it where that is if env asks (CkSingletonDest).
// Quiescence: env stays counted as created and not processed until delivery.
static void forwardFromHome(CmiUInt8 id, int pe, envelope* env)
{
  if (pe != CkMyPe()) {
    state().homeForwards++;
    const int src = env->getSrcPe();
    if (env->wantsLocation() && src != pe) sendNotice(FillVidMsg, src, id, pe);
  }
  env->setWantsLocation(false);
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
  CkMigrationFinished();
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
  if (notRestored && key < restartBase)
    CkAbort("Message to entry %s of singleton chare %s, id %llu:%llu, home PE %d, which "
            "does not exist here: singleton chares are not restored by a restart on a "
            "different number of PEs.\n",
            entry, chare, (unsigned long long)key, (unsigned long long)serial, CkMyPe());
  CkAbort("Message to entry %s of singleton chare %s, id %llu:%llu, home PE %d, which "
          "no longer exists: it was deleted%s.\n",
          entry, chare, (unsigned long long)key, (unsigned long long)serial, CkMyPe(),
          key < restartBase ? ", or not constructed yet when the checkpoint was written" : "");
}

int CkSingletonDest(CmiUInt8 id, int hint, bool* ask)
{
  const int me = CkMyPe();
  // A chare stays where it was constructed, so a handle that names a PE is
  // right (if the chare is dead, that PE sends the message to the home, which
  // aborts). When chares can move, the table and the cache must come first.
  if (hint >= 0 && hint < CkNumPes() && hint != me) return hint;
  if (const Entry* e = table().find(id)) return e->obj == nullptr && e->pe >= 0 ? e->pe : me;
  const int home = CkSingletonHome(id);
  if (home == me) return me;  // dead, or not restored yet: CkSingletonForward
  std::vector<PeState::CacheSlot>& cache = state().cache;
  if (!cache.empty()) {
    const PeState::CacheSlot& c = cacheSlot(id);
    if (c.id == id) return c.pe >= 0 ? c.pe : home;
  }
  if (ask == nullptr) return home;
  // The first message through the home asks where the chare is.
  *ask = true;
  if (cache.empty()) cache.resize((size_t)1 << PeState::CACHE_MIN_LOG2);
  if (cacheSlot(id).id != 0 && ++state().displaced > cache.size() / 4 &&
      cache.size() < ((size_t)1 << PeState::CACHE_MAX_LOG2))
    growCache();
  PeState::CacheSlot& c = cacheSlot(id);
  c.id = id;
  c.pe = -1;
  return home;
}

void CkSingletonForward(CmiUInt8 id, envelope* env)
{
  const int home = CkSingletonHome(id);
  if (home != CkMyPe()) {
    // The chare died here. env can come back until the home has the death notice.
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
  if (CkSingletonHome(id) != CkMyPe()) {  // from the home, which this PE asked
    state().repairs++;
    PeState::CacheSlot& c = cacheSlot(id);
    if (c.id == id) c.pe = pe;  // else displaced since: the next message asks again
    return;
  }
  Entry* e = table().find(id);
  if (e == nullptr) CkAbort("Singleton chare placed on PE %d is unknown at its home PE %d\n", pe, CkMyPe());
  if (e->pe == Entry::DEAD) {  // the death notice came first
    table().erase(e);
    CkMigrationFinished();
  } else located(e, pe);
}

void CkSingletonDeathNotice(envelope* env)
{
  CkMigrationFinished();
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
  CkMigrationStarted();
  return id;
}

CmiUInt8 CkSingletonPlaced(CmiUInt8 id, Chare* obj, int type)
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
  return id;
}

CkSingletonConstruction::CkSingletonConstruction(CmiUInt8 id, Chare* obj, int type)
  : outer(state().constructing)
{
  Constructing& c = state().constructing;
  c.id = id;
  c.lo = (char*)obj;
  c.hi = c.lo + _chareTable[type]->size;
}

CkSingletonConstruction::~CkSingletonConstruction()
{
  // The outer chare may have been deleted meanwhile, and its memory reused.
  if (outer.id != 0 && CkSingletonLocal(outer.id) == nullptr) outer = Constructing();
  state().constructing = outer;
}

void CkSingletonDestroyed(CmiUInt8 id, Chare* base)
{
  Entry* e = table().find(id);
  // No chare: the second Chare base of one that inherits from two chares.
  if (e == nullptr || e->obj == nullptr) return;
  // Outside the chare's memory: a copy of it by value. Inside but not at the
  // start: a class with another base first.
  const char *at = (char*)base, *lo = (char*)e->obj;
  if (at < lo || at >= lo + _chareTable[e->type]->size) return;
  if (state().constructing.id == id) state().constructing = Constructing();
  const bool atHome = e->pe != Entry::NOT_HOME;
  table().erase(e);
  if (atHome) return;
  CkMigrationStarted();
  sendNotice(DeleteVidMsg, CkSingletonHome(id), id, CkMyPe());
}

long CkLocalSingletons() { return (long)table().size(); }

/****************************** Checkpoint ******************************/

// This PE's singleton chares, and the locations it keeps as a home. A chare
// not constructed yet is not saved: its creation message is not either. The
// checkpoint waits for those whose creator has a handle (CkSingletonReserve).
void CkPupChareData(PUP::er& p)
{
  // Up to 9.0 the data began with the size of a table, which is not negative.
  const int MARKER = -2;
  int marker = MARKER;
  p | marker;
  if (marker != MARKER)
    CkAbort("Restart: the singleton chares of this checkpoint were written by an older "
            "Charm++ build, without object ids, and cannot be restored.\n");

  // Neither the key nor the serial is saved: a restart takes new keys (CkRestartMain).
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
    CkPupScope scope(type);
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
      CkSingletonConstruction constructing(id, obj, type);
      void* m = CkAllocSysMsg();
      CkInvokeEP(obj, migCtor, m);
      CkFreeSysMsg(m);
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
