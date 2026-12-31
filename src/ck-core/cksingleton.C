// Singleton chares by object id (cksingleton.h; doc/internals/object-ids.md,
// section 8).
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

// Per process, the same in all: PE p makes ids with the key keyBase + p.
static CmiUInt8 keyBase = 0;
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
  keyBase = first;
}

void CkSingletonSaveKeys(PUP::er& p)
{
  CmiUInt8 next = keyBase + CkNumPes();
  p | next;
}

void CkSingletonRestoreKeys(FILE* f, int savedPes)
{
  CmiUInt8 first = 0;
  if (fread(&first, sizeof(first), 1, f) != 1) first = 0;  // written without ids
  newKeys(first);
  restartBase = first;
  notRestored = savedPes != CkNumPes();
}

// No chare has its home, or is, on a PE that left or was renumbered (P73).
void CkSingletonRescale(int oldPes)
{
  newKeys(keyBase + oldPes);
  // Only dead chares can be cached with a PE that is not valid any more.
  std::vector<PeState::CacheSlot>().swap(state().cache);
}

void CkSingletonPupKeys(PUP::er& p)
{
  if (p.isUnpacking() && state().nextSerial != 1)
    CkAbort("Rescale: singleton chares were created on a new PE before it joined the job, for "
            "example in an initproc routine [combo P83]. Create them in an entry method.\n");
  p | keyBase;
  p | restartBase;
  p | notRestored;
}

static inline CmiUInt8 mint()
{
  const CmiUInt8 serial = state().nextSerial++;
  if (serial >= ObjID::SINGLETON_SERIAL_LIMIT)
    CkAbort("PE %d created 2^%d singleton chares: no ids are left for its key.\n",
            CkMyPe(), (int)ObjID::SINGLETON_SERIAL_BITS);
  return ObjID::singleton(keyBase + CkMyPe(), serial).getID();
}

static inline PeState::CacheSlot& cacheSlot(CmiUInt8 id)
{
  const ObjID o(id);
  return state().cache[(o.getSingletonSerial() + 97 * o.getSingletonKey()) & (PeState::CACHE_SLOTS - 1)];
}

/****************************** Messages ******************************/

// What a home still has to learn counts as a migration in progress, which a
// disk checkpoint and a rescale point wait for (ckcheckpoint.C): the location of
// a chare, from CkSingletonReserve until its location notice (or located(), if it
// is at its home); and a death, from the notice's send until it is handled.

// A notice of mtype about id, to pe; at: envelope::getNoticePe.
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
    if (env->wantsLocation() && src != pe) sendNotice(FillVidMsg, src, id, -(pe + 1));
  }
  env->setWantsLocation(false);
  _CldEnqueue(pe, env, _infoIdx);
}

static void hold(Entry* e, envelope* env)
{
  if (e->held == nullptr) e->held = new std::vector<envelope*>;
  e->held->push_back(env);
  state().holds++;
}

bool CkSingletonHold(envelope* env)
{
  const CmiUInt8 id = CkSingletonId(env->getObjPtr());
  Entry* e = id != 0 ? table().find(id) : nullptr;
  if (e == nullptr || e->obj != nullptr || e->pe != Entry::NOT_PLACED) return false;
  hold(e, env);
  return true;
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
    CkAbort("Message to entry %s of singleton chare %s, id %llu:%llu, which "
            "does not exist (PE %d): singleton chares are not restored by a restart on a "
            "different number of PEs.\n",
            entry, chare, (unsigned long long)key, (unsigned long long)serial, CkMyPe());
  CkAbort("Message to entry %s of singleton chare %s, id %llu:%llu, which "
          "no longer exists: it was deleted%s (PE %d).\n",
          entry, chare, (unsigned long long)key, (unsigned long long)serial,
          key < restartBase ? ", or is not in the checkpoint that this run started from" : "",
          CkMyPe());
}

int CkSingletonRoute(CmiUInt8 id, int hint, bool* ask)
{
  // A PE that is not in this run: the chare does not exist, and this PE aborts.
  const int me = CkMyPe(), pe = hint >= 0 ? hint : -(hint + 1);
  if (pe >= CkNumPes()) return me;
  if (const Entry* e = table().find(id)) return e->obj == nullptr && e->pe >= 0 ? e->pe : me;
  if (pe == me) return me;  // dead, or not restored yet: CkSingletonForward
  std::vector<PeState::CacheSlot>& cache = state().cache;
  if (!cache.empty()) {
    const PeState::CacheSlot& c = cacheSlot(id);
    if (c.id == id) return c.pe >= 0 ? c.pe : pe;
  }
  if (ask == nullptr) return pe;
  // The first message through the home asks where the chare is.
  *ask = true;
  if (cache.empty()) cache.resize(PeState::CACHE_SLOTS);
  PeState::CacheSlot& c = cacheSlot(id);
  c.id = id;
  c.pe = -1;
  return pe;
}

void CkSingletonForward(CmiUInt8 id, envelope* env)
{
  // Chares do not move, so where one is expected and missing, it has died.
  Entry* e = table().find(id);
  if (e == nullptr) CkSingletonGone(env->getEpIdx(), id);
  if (e->pe == Entry::NOT_PLACED) hold(e, env);
  else forwardFromHome(id, e->pe, env);
}

void CkSingletonLocationNotice(envelope* env)
{
  const CmiUInt8 id = (CmiUInt8)(uintptr_t)env->getVidPtr();
  const int pe = env->getNoticePe();
  if (pe < 0) {  // from the home, which this PE asked
    state().repairs++;
    PeState::CacheSlot& c = cacheSlot(id);
    if (c.id == id) c.pe = -(pe + 1);  // else displaced since: the next message asks again
    return;
  }
  if (Entry* e = table().find(id)) {
    located(e, pe);
    return;
  }
  // The death notice came first.
  state().deathsFirst++;
  CkMigrationFinished();
}

void CkSingletonDeathNotice(envelope* env)
{
  CkMigrationFinished();
  const CmiUInt8 id = (CmiUInt8)(uintptr_t)env->getVidPtr();
  Entry* e = table().find(id);
  if (e == nullptr) CkAbort("Singleton chare deleted on PE %d is unknown at its home PE %d\n",
                            (int)env->getSrcPe(), CkMyPe());
  // Messages are held if this notice is ahead of the location notice.
  if (e->held != nullptr) CkSingletonGone((*e->held)[0]->getEpIdx(), id);
  table().erase(e);
}

/****************************** Creation and death ******************************/

CmiUInt8 CkSingletonReserve()
{
  const CmiUInt8 id = mint();
  table().insert(id)->pe = Entry::NOT_PLACED;
  CkMigrationStarted();
  return id;
}

CmiUInt8 CkSingletonPlaced(CmiUInt8 id, int home, Chare* obj, int type)
{
  const int me = CkMyPe();
  Entry* e;
  if (id == 0) {
    id = mint();
    home = me;
    e = table().insert(id);
  } else if (home == me) {
    e = table().find(id);
    CkAssert(e != nullptr && e->pe == Entry::NOT_PLACED);
    located(e, me);
  } else {
    e = table().insert(id);
    sendNotice(FillVidMsg, home, id, me);
  }
  e->obj = obj;
  e->pe = home;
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
  const int home = e->pe;
  table().erase(e);
  if (home == CkMyPe()) return;
  CkMigrationStarted();
  sendNotice(DeleteVidMsg, home, id, CkMyPe());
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
    int type = 0, home = 0;
    Chare* obj = nullptr;
    if (!p.isUnpacking()) {
      id = local[i].id;
      type = local[i].type;
      home = local[i].pe;
      obj = local[i].obj;
    }
    p | id;
    p | type;
    p | home;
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
      e->pe = home;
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
