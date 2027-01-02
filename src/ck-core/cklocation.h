/*
Location manager: keeps track of an indexed set of migratable
objects.  Used by the array manager to locate array elements,
interact with the load balancer, and perform migrations.

Does not handle reductions (see ckreduction.h), broadcasts,
array proxies, or the details of element creation (see ckarray.h).
*/
#ifndef __CKLOCATION_H
#define __CKLOCATION_H

#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include <deque>
#include <map>
#include <vector>
struct IndexHasher
{
public:
  size_t operator()(const CkArrayIndex& idx) const
  {
    return std::hash<unsigned int>()(idx.hash());
  }
};

struct ArrayIDHasher
{
public:
  size_t operator()(const CkArrayID& aid) const
  {
    return std::hash<int>()(((CkGroupID)aid).idx);
  }
};

/*********************** Array Messages ************************/
class CkArrayMessage : public CkMessage
{
public:
  // These routines are implementation utilities
  CmiUInt8 array_element_id(void);
  unsigned short& array_ep(void);
  unsigned short& array_ep_bcast(void);
  unsigned char& array_hops(void);
  unsigned int array_getSrcPe(void);
  unsigned int array_ifNotThere(void);
  void array_setIfNotThere(unsigned int);

  // This allows us to delete bare CkArrayMessages
  void operator delete(void* p) { CkFreeMsg(p); }
};

/* Utility */
//#if CMK_LBDB_ON
#include "LBManager.h"
#include "MetaBalancer.h"
//#endif

// Forward declarations
class CkArray;
class ArrayElement;

/// How to do a message delivery:
typedef enum : uint8_t
{
  CkDeliver_queue = 0,  // Deliver via the scheduler's queue
  CkDeliver_inline = 1  // Deliver via a regular call
} CkDeliver_t;
PUPbytes(CkDeliver_t)

    class CkArrayOptions;

// This is the entry in the location table, which stores the PE and epoch number of the
// latest location update.
// TODO: If we can template CkLocCache on this type, we could store more useful
// information for specific entities being managed. ie: for arrays it could store
// indices as well. Then one lookup would get you everything you need, rather than looking
// up in a bunch of tables.
// TODO: Is int the right type for pe and epoch?
struct CkLocEntry {
  CmiUInt8 id = 0;
  int pe = -1;
  int epoch = -1;
  // Which life of the element this describes: a tag minted at creation, unique in
  // the run, carried by the migration message, the home updates and the death
  // notice; 0 when unknown (an entry read back from the table). Compared for
  // equality only, at the home (doc/internals/process-location-cache.md 3.5).
  CmiUInt8 life = 0;

  const static CkLocEntry nullEntry;
};
PUPbytes(CkLocEntry);

bool _ckRescaleMoved();  // ckrescale.h
extern bool _restarted;  // ckcheckpoint.h
// The PE a map names. After a rescale that changed the PEs, or a restart, a map may
// still name one that is not there any more; every PE wraps it to the same one.
inline int _ckRescaleWrapPe(int pe)
{
  return pe >= CkNumPes() && (_ckRescaleMoved() || _restarted) ? pe % CkNumPes() : pe;
}
#include "cklocnode.h"
#include "CkLocation.decl.h"

/************************** Array Messages ****************************/
/**
 *  This is the message type used to actually send a migrating array element.
 */

class CkArrayElementMigrateMessage : public CMessage_CkArrayElementMigrateMessage
{
public:
  CkArrayElementMigrateMessage(CkArrayIndex idx_, CmiUInt8 id_, bool ignoreArrival_,
                               int length_, int epoch_, CmiUInt8 life_,
                               bool hasGPUMsg_ = false, int nGpuBufs_ = 0)
      : idx(idx_),
        id(id_),
        ignoreArrival(ignoreArrival_),
        length(length_),
        epoch(epoch_),
        life(life_),
        hasGPUMsg(hasGPUMsg_),
        nGpuBufs(nGpuBufs_)
  {
  }

  CkArrayIndex idx;    // Array index that is migrating
  CmiUInt8 id;         // ID of the elements with this index in this collection
  bool ignoreArrival;  // if to inform LB of arrival
  // The balancer ordered this move but does not hold its migration barrier for
  // the arrival (AtSync(0)); it counts such arrivals apart from the others.
  bool asyncArrival = false;
  // The source PE and balancer step of the move ledger this move is recorded
  // in (LBManager::ledgerRecord), or -1: the destination acks the source once
  // the element has registered.
  int lbLedgerSrcPe = -1;
  int lbLedgerStep = -1;
  // An owner of regions and counters whose origins get access updates at its
  // arrival: the destination reports the arrival to the balancer (and acks the
  // ledger) only once they have acknowledged them (CkLocRec::reportHeldArrival).
  bool persistentArrival = false;
  bool demandCreated = false;  // CkLocRec::demandCreated
  int length;          // Size in bytes of the packed data
  int epoch;
  CmiUInt8 life;       // the element's life tag (CkLocEntry::life)
  // Whether a device payload travels alongside this message, on its own
  // device-zerocopy send. The two arrive independently and in either order;
  // whichever gets there first is buffered until the other lands.
  bool hasGPUMsg;
  // Per-buffer sizes of the packed device payload, in pack order: the
  // manifest the unpack checks element-wise (PUP::fromMem::deviceManifestIn).
  int nGpuBufs;
  // Device state but no device payload: nothing had to be copied out of the
  // element, yet its unpack allocates its buffers again at the destination,
  // so under +gpupool it owes the admission check a reservation just as a
  // payload does. The source sends the request; the destination holds this
  // message until the check has reserved those blocks (CkLocMgr::immigrate).
  bool needsReservation = false;
  char* packData;
  size_t* gpuManifest;
};

/******************* Map object ******************/

extern CkGroupID _defaultArrayMapID;
extern CkGroupID _fastArrayMapID;
class CkLocMgr;
class CkArray;

/**
\addtogroup CkArray
*/
/*@{*/

#include "ckarrayoptions.h"

/** The "map" is used by the array manager to map an array index to
 * a home processor number.
 */
class CkArrayMap : public IrrGroup  // : public CkGroupReadyCallback
{
public:
  CkArrayMap(void);
  CkArrayMap(CkMigrateMessage* m) : IrrGroup(m) {}
  virtual ~CkArrayMap();
  virtual int registerArray(const CkArrayIndex& numElements, CkArrayID aid);
  virtual void unregisterArray(int idx);
  virtual void storeCkArrayOpts(CkArrayOptions options);
  virtual void populateInitial(int arrayHdl, CkArrayOptions& options, void* ctorMsg,
                               CkArray* mgr);
  virtual int procNum(int arrayHdl, const CkArrayIndex& element) = 0;
  // An index the map names no PE for (procNum -1, e.g. one outside the range the
  // map was configured for, inserted with an explicit PE) gets a hashed home.
  virtual int homePe(int arrayHdl, const CkArrayIndex& element)
  {
    const int pe = procNum(arrayHdl, element);
    return pe >= 0 ? pe : (int)(element.hash() % (CkHashCode)CkNumPes());
  }

  virtual void pup(PUP::er& p);

  // The number of PEs changed: recompute what depends on it, the same on every
  // PE. Called once for each map on every PE that stays, used by an array or not.
  // It recomputes the map's own data, and creates no group or array.
  // CkLocMgr wraps the answers of a map that does not.
  virtual void rescaleReset() {}

  CkArrayOptions storeOpts;
  std::unordered_map<int, bool> dynamicIns;
};

/*@}*/

/**
\addtogroup CkArrayImpl
\brief Migratable Chare Arrays: Implementation classes.
*/
/*@{*/
static inline CkGroupID CkCreatePropMap(void) { return CProxy_PropMap::ckNew(); }

extern void _propMapInit(void);
extern void _CkMigratable_initInfoInit(void);
// Takes every balancer move posted to this PE's queue under +LBAsync and not
// taken yet (CkLocRec::recvMigrate). LBManager::ResumeClients calls it.
void CkTakePostedLBMoves();
// Under +LBDebug, prints how many balancer moves were dropped at their element's
// safe point on this PE since its previous resume, and resets the count.
// LBManager::ResumeClients calls it with the step it resumes.
void CkReportDroppedLBMoves(int step);
// The elements on this PE whose balancer-ordered move has not left yet; prints
// one line for each of the first maxLines. *waited, if given, gets those the
// step waits for (not joined with AtSync(0)). LBManager's stall report calls it.
int CkReportHeldLBMoves(int maxLines, int* waited = nullptr);

#include "cklocrec.h"

/*********************** CkMigratable ******************************/
/** This is the superclass of all migratable parallel objects.
 *  Currently, that's just array elements.
 */
#if CMK_OUT_OF_CORE
#  include "conv-ooc.h"
extern CooPrefetchManager CkArrayElementPrefetcher;
// If this flag is set, this creation/deletion is just
//   a "fake" constructor/destructor call for prefetching.
CkpvExtern(int, CkSaveRestorePrefetch);
#endif

#include "ckmigratable.h"

#if CMK_GPU
/// Device migration payloads this process has staged and the transport has
/// not yet finished reading (CkLocMgr::emigrate, gpuMigrateStagedFree).
int ckStagedDeviceBlocks();
/// Landing blocks this process has posted for arriving payloads and not yet
/// freed: an arrival is counted before its element's device state is unpacked
/// out of its landing block (CkLocMgr::immigrateGPU, immigrateWithDevice).
int ckLandingDeviceBlocks();

/// A device migration payload staged on the source, waiting for the
/// destination to read it. The buffer is a copy of the element's device state,
/// not the state itself, so the element can be destroyed as soon as the pack
/// finishes; only this buffer has to outlive the transfer.
class GPUMigrateData
{
public:
  int toPe;
  size_t size;
  void* data;
  // The stream the pack's copies into `data` were issued on (a hapiStream_t);
  // the payload send is ordered behind it.
  void* stream;
  // What the element held on the device when it was packed, as (block size,
  // count) pairs: the destination's admission check reserves these on top of
  // the receive arena, since the unpack allocates them again there.
  std::vector<CmiUInt8> blocks;

  GPUMigrateData() : toPe(-1), size(0), data(nullptr), stream(nullptr) {}
  GPUMigrateData(int toPe_, size_t size_, void* data_, void* stream_,
                 std::vector<CmiUInt8> blocks_ = std::vector<CmiUInt8>())
      : toPe(toPe_), size(size_), data(data_), stream(stream_), blocks(std::move(blocks_)) {}
};
#endif

/********************** CkLocMgr ********************/
/// A tiny class for detecting heap corruption
class CkMagicNumber_impl
{
protected:
  int magic;
  void badMagicNumber(int expected, const char* file, int line, void* obj) const;
  CkMagicNumber_impl(int m);
};
template <class T>
class CkMagicNumber : public CkMagicNumber_impl
{
  enum
  {
    good = sizeof(T) ^ 0x7EDC0000
  };

public:
  CkMagicNumber(void) : CkMagicNumber_impl(good) {}
  inline void check(const char* file, int line, void* obj) const
  {
    if (magic != good)
      badMagicNumber(good, file, line, obj);
  }
#if CMK_ERROR_CHECKING
#  define CK_MAGICNUMBER_CHECK magic.check(__FILE__, __LINE__, this);
#else
#  define CK_MAGICNUMBER_CHECK /*empty, for speed*/
#endif
};

/**
 * The "data" class passed to a CkLocIterator, which refers to a bound
 * glob of array elements.
 * This is a transient class-- do not attempt to store it or send
 * it across processors.
 */

class CkLocation
{
  CkLocMgr* mgr;
  CkLocRec* rec;

public:
  CkLocation(CkLocMgr* mgr_, CkLocRec* rec_);

  /// Find our location manager
  inline CkLocMgr* getManager(void) const { return mgr; }

  /// Find the local record that refers to this element
  inline CkLocRec* getLocalRecord(void) const { return rec; }

  /// Look up and return the array index of this location.
  const CkArrayIndex& getIndex(void) const;
  CmiUInt8 getID() const;

  void destroyAll();

  /// Pup all the array elements at this location.
  void pup(PUP::er& p);
};

/**
 * This interface describes the destination for an iterator over
 * the locations in an array.
 */
class CkLocIterator
{
public:
  virtual ~CkLocIterator();

  /// This location is part of the calling location manager.
  virtual void addLocation(CkLocation& loc) = 0;
};

enum CkElementCreation_t : uint8_t
{
  CkElementCreation_migrate = 2,  // Create object for normal migration arrival
  CkElementCreation_resume = 3,   // Create object after checkpoint
  CkElementCreation_restore = 4   // Create object after checkpoint, skip listeners
};

// Returns rank 0 for a pe for drone mode
#if CMK_DRONE_MODE
#  define CMK_RANK_0(pe) (CkNodeOf(pe) * CkNodeSize(0))
#else
#  define CMK_RANK_0(pe) pe
#endif

class CkMigratable_initInfo
{
public:
  CkLocRec* locRec;
  int chareType;
  bool forPrefetch; /* If true, this creation is only a prefetch restore-from-disk.*/
};
CkpvExtern(CkMigratable_initInfo, mig_initInfo);

namespace ck {
namespace objid {
/**
 * Per-run layout of the element payload of an array whose index is not packed into
 * the id ("hashed kind"): the top keyBits are a hash key of the index, and the home
 * of the element is (key % CkNumNodes()) on any PE, from the id or from the index
 * alike; the low uniqueBits are a number unique within the array, handed out in
 * tranches. One copy per process, set at startup by rank 0 (initLayout) from the
 * process count and the +objid_expand factor; a checkpoint restores the launch-time
 * layout instead (CkPupROData), because keys live inside ids that survive the
 * restart.
 */
struct Layout
{
  int keyBits = 0;
  int uniqueBits = 0;
  int expandFactor = 8;
  int nodesAtLaunch = 0;
  int trancheLog2Cap = 0;  // +objid_tranche_log2: cap on tranche sizes (testing); 0 = none
  void pup(PUP::er& p)
  {
    p | keyBits;
    p | uniqueBits;
    p | expandFactor;
    p | nodesAtLaunch;
    p | trancheLog2Cap;
  }
};
/// Called once per process (rank 0) before any chare array exists.
void initLayout(int expandFactor, int trancheLog2Cap);
const Layout& getLayout();
/// Checkpoint the layout with the readonlies; on restore it replaces the
/// startup layout of this process (called by CkPupROData).
void pupLayout(PUP::er& p);
/// Hash key of an index, in [0, 2^keyBits): a pure function of the index bytes.
CmiUInt8 indexHashKey(const CkArrayIndex& idx);

/// Collection numbers (objid.h): the next one for a new array, standard or wide.
/// PE 0 only (CkCreateArray). Prints the wide-collection suggestion once when the
/// standard range is half used, aborts when either range is exhausted.
CmiUInt8 nextCollectionNumber(bool wide);
/// A restart restores arrays with their numbers: keep the counters above them.
void noteRestoredCollection(CmiUInt8 number, bool wide);

/// Size (log2) of the first tranche the allocator grants a process that has none
/// (after a restart), unless 1/64 of its cap (region / (8 * processes)) is smaller:
/// then that, so a restart on which every process inserts costs the pool at most
/// 1/512 of itself at any process count. Grants double from the first one up to the
/// cap (CkLocMgr::requestTranche).
constexpr int FIRST_GRANT_LOG2 = 16;

/// A process's current tranche of unique numbers for one array: [cursor, end),
/// plus the spare tranche the allocator granted for when it runs out. The fast path
/// (CkLocMgr::mintUnique) touches only the three atomics; everything else is read
/// and written under _nodeLock.
struct Tranche
{
  std::atomic<CmiUInt8> cursor{0};
  std::atomic<CmiUInt8> end{0};
  std::atomic<CmiUInt8> refillAt{~(CmiUInt8)0};  // cursor value at which to ask for the next
  CmiUInt8 len = 0;                            // length of the current tranche
  CmiUInt8 nextBase = 0, nextLen = 0;          // the spare, installed by grantTranche
  bool haveNext = false;
  bool requested = false;                      // a requestTranche is in flight
  std::vector<int> waitingPes;                 // PEs holding deferred insertions
};
}  // namespace objid
}  // namespace ck

class CkLocMgr;

class CkLocCache : public CBase_CkLocCache
{
private:
  // The location entries live in the process-level table (cklocnode.h), shared by
  // every PE and every array; this group carries the messages.
  // doc/internals/process-location-cache.md.

  // The location manager this cache serves (created one-to-one with it; bound arrays
  // share both). Needed to compute the home of an id, which is not stored in the id,
  // and the table key, which is the full id with the collection number.
  CkLocMgr* mgr = nullptr;

  CmiUInt8 key(CmiUInt8 id) const;  // defined after CkLocMgr
  // Wake the ranks whose bits a write took: each flushes its buffered messages.
  void wakeRanks(CmiUInt8 bits, CmiUInt8 id);

public:
  CkLocCache() = default;
  CkLocCache(CkMigrateMessage* m) : CBase_CkLocCache(m) {}
  ~CkLocCache() = default;
  void pup(PUP::er& p);

  void setManager(CkLocMgr* m) { mgr = m; }

  /// This PE holds messages for id and needs its location. Registers this rank as a
  /// waiter; the first rank of the process to do so sends the request. Returns the
  /// PE if the location became known meanwhile, so the caller sends instead of
  /// buffering; else -1.
  int requestLocation(CmiUInt8 id);

  // Entry methods for updating location tables across processes
  void requestLocation(CmiUInt8 id, int peToTell);
  /// By id, from a message (a reply to requestLocation(id, pe) or a sender repair):
  /// dropped in the home's process, which the home's by-index path and the
  /// process's own writes keep current (section 3.5); else applyLocation.
  void updateLocation(const CkLocEntry& e);
  /// W4 on this process's entry, then the listeners and wakes if written.
  void applyLocation(const CkLocEntry& e, bool byId = false);
  /// Another PE of this process wrote the location of id, or retired id: flush what
  /// this PE holds for it.
  void wake(CmiUInt8 id);
  /// id was retired by this PE: wake the ranks holding messages for it.
  void notifyRetired(CmiUInt8 id);

  // Update the location table when an element migrates away; returns the new epoch
  int recordEmigration(CmiUInt8 id, int pe);

  // Query the shared location table
  CkLocEntry getLocationEntry(CmiUInt8 id) const
  {
    CkLocEntry e;
    const ck::objid::LocTable::Value v = ck::objid::locTable().lookup(key(id));
    e.id = id;
    e.pe = v.pe();
    e.epoch = v.epoch();
    return e;
  }
  int getPe(const CmiUInt8 id) const { return ck::objid::locTable().pe(key(id)); }
  bool isHereOrLanding(const CmiUInt8 id) const
  {
    const ck::objid::LocTable::Value v = ck::objid::locTable().lookup(key(id));
    return v.pe() == CkMyPe() && !v.byMessage();
  }
  int getEpoch(const CmiUInt8 id) const { return ck::objid::locTable().epoch(key(id)); }
  int homePe(const CmiUInt8 id) const;  // via the manager; defined after CkLocMgr

  // Insertion and removal
  void insert(CmiUInt8 id, int epoch = 0);
  /// Forget the location; with ifPe >= 0 only while the entry still names ifPe (and
  /// ifEpoch, if given). True if cleared.
  bool erase(CmiUInt8 id, int ifPe = -1, int ifEpoch = -1, bool keepOwn = false)
  {
    return ck::objid::locTable().clear(key(id), ifPe, ifEpoch, keepOwn);
  }

  // New information about the location of id: the manager's arrays send what
  // they hold for it.
  void notifyListeners(CmiUInt8 id, int pe) const;  // defined after CkLocMgr
};

/**
 * A group which manages the location of an indexed set of
 * migratable objects.  Knows about insertions, deletions,
 * home processors, migration, and message forwarding.
 */
class CkLocMgr : public IrrGroup
{
private:
  CkMagicNumber<CkMigratable> magic;  // To detect heap corruption

  friend class CkLocation;  // so it can call pupElementsFor
  friend class ArrayElement;
  friend class MemElementPacker;

  using ArrayIdMap = std::unordered_map<CkArrayID, CkArray*, ArrayIDHasher>;
  using MsgBuffer = std::unordered_map<CmiUInt8, std::vector<CkArrayMessage*> >;
  using LocationRequestBuffer =
      std::unordered_map<CkArrayIndex, std::vector<int>, IndexHasher>;
  using LocRecHash = std::unordered_map<CmiUInt8, CkLocRec*>;

  // Map of an index to a location record, which only exists for local elements
  LocRecHash hash;

  // Mapping data for initial/default object placement
  CkGroupID mapID;
  int mapHandle;
  CkArrayMap* map;

  // Information for the underlying location cache mapping ID to PE
  CkGroupID cacheID;
  CkLocCache* cache;

  // Map array of CkArrayID to CkArray* for all arrays managed by this CkLocMgr
  ArrayIdMap managers;

  // Requests for locations of an index which did not have an ID at the time of the
  // request, so the request had to be buffered.
  LocationRequestBuffer bufferedLocationRequests;

  // At the home only (section 3.5): for each element homed here, its lives not
  // known dead with the latest location the home saw for each, keyed by id; and
  // the life tags whose death the home has processed.
  std::unordered_map<CmiUInt8, std::vector<CkLocEntry>> homeLives;
  std::unordered_set<CmiUInt8> deadLives;
  // The ids of elements homed here whose death the home has processed and of
  // which it has recorded no life since (homeKnowsDeleted); never pruned.
  std::unordered_set<CmiUInt8> homeDeadIds;
  // Record e at the home. False if the update is stale (its life is known dead, or
  // the home has seen a later location of that life): then an entry it wrote
  // earlier is cleared and it is not applied.
  bool homeNoteLocation(const CkArrayIndex& idx, const CkLocEntry& e);
  // The home learns that the life `died` ended where `died` says.
  // False if no update of the life that died had come.
  bool homeNoteDeath(const CkArrayIndex& idx, const CkLocEntry& died);
  // The entry is empty but another life of the element is known: install it.
  void homeReinstall(const CkArrayIndex& idx, CmiUInt8 id);

  // Immigration messages waiting for the managers of the arrays they name
  std::list<CkArrayElementMigrateMessage*> pendingImmigrate;

#if CMK_GPU
  // A migration with device state travels as two independent sends: the host
  // message through immigrate(), and the device payload through immigrateGPU()
  // on the device-zerocopy path. Neither ordering is guaranteed, so whichever
  // arrives first waits here for the other.
  //
  // Source side: staged device payloads awaiting the destination's ack.
  std::unordered_map<CmiUInt8, GPUMigrateData> sendGPUBuffers;
  // Destination side: a host message that arrived before its device payload,
  // and a device payload that arrived before its host message.
  std::unordered_map<CmiUInt8, CkArrayElementMigrateMessage*> bufferedHostMigrateMsgs;
  // Landing buffers handed to the transport, before and after it has written
  // them. Only an entry in the second means the device state is readable.
  std::unordered_map<CmiUInt8, void*> postedDeviceBuffers;
  std::unordered_map<CmiUInt8, void*> receivedDeviceMsgs;
  // Unpack a migration whose host message and device payload are both present.
  void immigrateWithDevice(CkArrayElementMigrateMessage* msg);

  // The admission check (+gpupool). A staged arrival is admitted at its
  // destination only when the device pool can take its receive arena and the
  // element's blocks above the floor of payloads this process still owes on
  // that device for departures the balancer ordered; until then the payload
  // waits in the sender's block. Admitting takes the memory: the receive arena
  // and an arrival set of the element's blocks, from the pool's free blocks
  // first and else by growing it (cklocation.C).
  struct HeldArrival
  {
    CmiUInt8 id;
    int size;                     // payload bytes; 0 when there is no payload
    int srcPe;
    std::vector<CmiUInt8> blocks; // (block size, count) pairs
    size_t footprint;             // their total
    size_t largest;               // the largest of them and the payload's block
    double since;
    bool reported = false;
    bool warned = false;
  };
  std::deque<HeldArrival> heldArrivals;  // in the order the requests came
  std::unordered_map<CmiUInt8, char*> grantedArrivals;  // admitted, arena taken
  std::unordered_map<CmiUInt8, std::multimap<size_t, void*>> arrivalSets;
  bool admittingArrivals = false;
  bool admitArrivalsAgain = false;
  bool arrivalRetryScheduled = false;
  double arrivalRetryMs = 2.0;  // doubles while the head stays held, up to 100 ms
  int arrivalHolds = 0;
  // Admits held arrivals in order while the pool can take them. Not
  // re-entrant: a nested call only asks the running one for another round.
  void admitArrivals();
  void admitArrivalsLoop();
  // What the arrived element's unpack and ckJustMigrated did not take from its
  // arrival set goes back to the pool.
  void releaseArrivalSet(CmiUInt8 id);
  // Sends a staged payload once its arrival has been granted (or at once
  // without the admission check).
  void dispatchGPUMsg(CmiUInt8 id);
#endif

  // The mapping of index to ID is either done via compression or an explicit map,
  // depending on if the bounds of this array are compressible into a 64bit ID.
  CkArrayIndex bounds;
  ck::ArrayIndexCompressor* compressor;
  // Id layout of this array (objid.h): wide-collection or standard, the collection
  // number of the array that created this manager (bound arrays have their own
  // numbers but share the layout), and the payload width that follows from the kind.
  bool wideCollection;
  CmiUInt8 collectionNumber;
  int payloadBits;
  // Hashed kind: the index -> id bindings and the retired ids are the process-level
  // tables (cklocnode.h: ck::objid::indexTable(), retiredIds()), keyed by this
  // manager's collection number. doc/internals/process-location-cache.md, 2.2.
  // Non-compressible case: this process's tranche of unique numbers for this array,
  // shared by all its PEs (see ck::objid::Tranche); resolved on first use.
  ck::objid::Tranche* tranche;
  ck::objid::Tranche* getTranche();
  // Unpacked from a checkpoint: this process's share of the initial region is spent
  // (the restored ids came from it), so the first tranche comes from the allocator.
  // An array created after a restart is not restored and takes its share as usual.
  bool restoredFromCheckpoint;
  // This PE's last failed mintUnique found no tranche at all (the first after a
  // restart), as opposed to a used one; read by deferInsertion's note.
  bool mintFailedWithoutTranche = false;

  /// This flag is set while we delete an old copy of a migrator
  bool duringMigration;
  /// This flag is set while we are deleting location manager
  bool duringDestruction;

  // Internal interface:
  void pupElementsFor(PUP::er& p, CkLocRec* rec, CkElementCreation_t type,
                      bool rebuild = false);

  bool checkInBounds(const CkArrayIndex& idx) const;

  // Get a new ID based on the ID generation scheme. False when the hashed kind has
  // no unique number to give right now (tranche exhausted, refill not yet here).
  bool tryNewObjectID(const CkArrayIndex& idx, CmiUInt8& id);
  // Take the next unique number from this process's tranche; false if exhausted,
  // in which case a refill has been requested and this PE is registered to be woken.
  bool mintUnique(CmiUInt8& u);
  void requestTrancheFromAllocator(int wantLog2);
  // Allocator state (PE 0's branch is the allocator; other branches carry a copy
  // that is never used): [allocNext, allocEnd) is the unhanded part of the pool.
  CmiUInt8 allocNext, allocEnd;
  struct DeferredInsertion
  {
    CkGroupID mgr;  // looked up at resume: the array may have been destroyed meanwhile
    CkArrayMessage* msg;
    CkArrayIndex idx;
    int listenerData[CK_ARRAYLISTENER_MAXLEN];
    bool homeApproved;
  };
  std::vector<DeferredInsertion> deferredInsertions;  // this PE's, waiting for a tranche

  // Bind idx -> id in the process's index table (stored as the full id, which is
  // never 0: an element id alone can be). True if the index was bound to an older
  // id, which is retired; *retired receives it.
  inline bool insertID(const CkArrayIndex& idx, const CmiUInt8 id, CmiUInt8* retired = nullptr)
  {
    if (compressor)
      return false;
    const CmiUInt8 full = makeID(id).getID();
    const CmiUInt8 prev = ck::objid::indexTable().bind(collectionNumber, idx, full);
    if (prev == 0 || prev == full) return false;
    const CmiUInt8 old = ck::ObjID(prev).getElementID();
    if (retired) *retired = old;
    retireId(old, idx);
    return true;
  }
  // The index was rebound away from oldId: record it and release the messages
  // any PE of this process holds under oldId (they are re-addressed).
  void retireId(CmiUInt8 oldId, const CkArrayIndex& idx);

  // Insert elements after migration
  // TODO: This probably needs some work and can be cleaned up to more closely match
  // the normal creation/insertion path
  bool addElementToRec(CkLocRec* rec, CkArray* m, CkMigratable* elt, int ctorIdx,
                       void* ctorMsg);
  // Add given location record to the table, replacing the existing record
  void insertRec(CkLocRec* rec, const CmiUInt8& id);
  // Remove this entry from the table (does not delete record)
  void removeFromTable(const CmiUInt8 id);
  // Look up location record in the table, return NULL if not there.
  CkLocRec* elementNrec(const CmiUInt8 id) const;

  // Call this member function on each element of this location:
  typedef void (CkMigratable::*CkMigratable_voidfn_t)(void);
  typedef void (CkMigratable::*CkMigratable_voidfn_arg_t)(void*);
  void callMethod(CkLocRec* rec, CkMigratable_voidfn_arg_t fn, void*);
  void callMethod(CkLocRec* rec, CkMigratable_voidfn_t fn);
  bool callMethodWhileHere(CkLocRec* rec, CkMigratable_voidfn_t fn);
  // An arrival: the array's listeners, ckJustMigrated, the missed broadcasts.
  // False if the element migrated away or was deleted meanwhile (rec is freed).
  bool callArrived(CkLocRec* rec);

#if CMK_LBDB_ON
  CkGroupID lbmgrID;
  CkGroupID metalbID;
  CkSyncBarrier* syncBarrier;
  LBManager* lbmgr;
  MetaBalancer* the_metalb;
  LDBarrierReceiver lbBarrierBeginReceiver;
  LDBarrierReceiver lbBarrierEndReceiver;
  static void staticDummyResumeFromSync(void* data);
  void dummyResumeFromSync(void);
  static void staticRecvAtSync(void* data);
  void recvAtSync(void);
  LDOMHandle myLBHandle;
  void initLB(CkGroupID lbmgrID, CkGroupID metalbID);
#endif

  CProxy_CkLocMgr thisProxy;
  CProxyElement_CkLocMgr thislocalproxy;

public:
  MsgBuffer bufferedActiveRgetMsgs;
  // Ids of bufferedActiveRgetMsgs whose arrival work has begun
  // (processAfterActiveRgetsCompleted; cell M124 zcPupWindow)
  std::unordered_set<CmiUInt8> zcPupArrivalsBegun;

  CkLocMgr(CkArrayOptions opts);
  CkLocMgr(CkMigrateMessage* m);
  ~CkLocMgr();

  // TODO: This is currently only needed for checkpointing, but should be removed
  bool isLocMgr(void) { return true; }

  // After a rescale point: forgets what this PE recorded as a home and tells every
  // local element's home, under the current PE count, where it is.
  void rescaleReset();
  // next null: appends the homes of some indices. Else compares them with homes[*next...].
  void rescaleHomes(std::vector<int>& homes, size_t* next);

  CkGroupID getLocationCache() const { return cacheID; }

  bool isWideCollection() const { return wideCollection; }
  CmiUInt8 getCollectionNumber() const { return collectionNumber; }
  int getPayloadBits() const { return payloadBits; }
  /// The id of an element of this manager's primary array, from its payload (used
  /// for load balancer object ids; CkArray::makeID gives the per-array id).
  ck::ObjID makeID(CmiUInt8 eid) const { return ck::ObjID(collectionNumber, eid, wideCollection); }
  /// The load balancer's id for an element (out of line: user code is compiled without CMK_GLOBAL_LOCATION_UPDATE).
  CmiUInt8 lbObjID(CmiUInt8 eid) const;

  CkLocRec* registerNewElement(const CkArrayIndex& idx);

  /// The record of local element id, or NULL if it is not on this PE: for runtime
  /// work that finds an element again after an asynchronous event (a device
  /// channel's completion, a migration deferred for it).
  CkLocRec* localRecord(CmiUInt8 id) const { return elementNrec(id); }
  // Number of local elements in a load balancing step or stopped waiting for
  // one (CkMigratable::lbStepHeld).
  int lbStepHolds() const;

  // Interface used by external users:
  /// Home mapping. One home per element, computable from the index or from the id
  /// alike, on any PE, under the current process count. Packed-index arrays use the
  /// array map, as before; hashed-kind arrays hash the index to a process.
  /// The key selects the process (key mod processes); the quotient, which is
  /// independent of the remainder, selects the rank within it, so a process's homes
  /// spread over its PEs instead of all sitting on rank 0 (in a single process they
  /// spread over every PE). Both are recomputed under the current topology, so a
  /// restart with any process or PE count rebuilds the directories at the new homes;
  /// nothing about the home is stored in a checkpoint. More +objid_expand means more
  /// keys per process and therefore a more even spread over its ranks.
  static int hashedHomePe(CmiUInt8 key)
  {
    const CmiUInt8 nodes = (CmiUInt8)CkNumNodes();
    const int node = (int)(key % nodes);
    const int rank = (int)((key / nodes) % (CmiUInt8)CkNodeSize(node));
    return CMK_RANK_0(CkNodeFirst(node) + rank);
  }
  int homePe(const CkArrayIndex& idx) const
  {
    if (compressor)
    {
      return CMK_RANK_0(_ckRescaleWrapPe(map->homePe(mapHandle, idx)));
    }
    return hashedHomePe(ck::objid::indexHashKey(idx));
  }
  int homePe(const CmiUInt8 id) const
  {
    if (compressor)
      return homePe(compressor->decompress(id));
    return hashedHomePe(id >> ck::objid::getLayout().uniqueBits);
  }
  int procNum(const CkArrayIndex& idx) const
  {
    return CMK_RANK_0(_ckRescaleWrapPe(map->procNum(mapHandle, idx)));
  }
  bool isHome(const CkArrayIndex& idx) const { return homePe(idx) == CkMyPe(); }
  int whichPe(const CmiUInt8 id) const { return cache->getPe(id); }
  /// This process's own write (not a received update) names this PE: the element is
  /// here or its migration message is on the way here.
  bool isHereOrLanding(const CmiUInt8 id) const { return cache->isHereOrLanding(id); }
  int whichPe(const CkArrayIndex& idx) const
  {
    CmiUInt8 id;
    if (!lookupID(idx, id))
    {
      if (ck::objid::_objidDiag) ck::objid::locTable().counters().missNoId++;
      return -1;
    }
    const int pe = cache->getPe(id);
    if (ck::objid::_objidDiag && pe == -1) ck::objid::locTable().counters().missNoLocation++;
    return pe;
  }
  /// whichPe(idx); on a miss for an index with an id, also ask the home (once per
  /// process) so that a later lookup has the answer. A send to an element that lives
  /// at its home is delivered there directly and never brings this PE its location.
  /// An index without an id is asked for by the send itself (bufferForLocation).
  int whichPeOrRequest(const CkArrayIndex& idx)
  {
    const int pe = whichPe(idx);
    CmiUInt8 id;
    if (pe == -1 && lookupID(idx, id)) return requestLocation(id);
    return pe;
  }

  CmiUInt8 lookupID(const CkArrayIndex& idx) const
  {
    CkAssert(checkInBounds(idx));
    if (compressor)
    {
      return compressor->compress(idx);
    }
    else
    {
      CmiUInt8 full = 0;
      const bool bound = ck::objid::indexTable().lookup(collectionNumber, idx, full);
      CkAssert(bound);
      (void)bound;
      return ck::ObjID(full).getElementID();
    }
  }

  // TODO: This should be better
  bool lookupID(const CkArrayIndex& idx, CmiUInt8& id) const
  {
    CkAssert(checkInBounds(idx));
    if (compressor)
    {
      id = compressor->compress(idx);
      return true;
    }
    else
    {
      CmiUInt8 full;
      if (!ck::objid::indexTable().lookup(collectionNumber, idx, full)) return false;
      id = ck::ObjID(full).getElementID();
      return true;
    }
  }

  /// id -> index. Only for a packed-index array (decode) or an element that lives
  /// here (its record). No delivery path may call this for an element this PE has
  /// never seen: delivery by id routes through homePe(id) and never needs the index.
  CkArrayIndex lookupIdx(const CmiUInt8& id) const
  {
    CkLocRec* rec = nullptr;
    if (compressor)
    {
      return compressor->decompress(id);
    }
    else if ((rec = elementNrec(id)))
    {
      return rec->getIndex();
    }
    CkAbort("CkLocMgr::lookupIdx: the index of element id %" PRIx64
            " (location manager %d) is not known on PE %d\n",
            id, thisgroup.idx, CkMyPe());
    return CkArrayIndex();
  }

  /// id -> index where it can be had without a message: the compressor, or a local
  /// record, or an id that died or was rebound here (retiredIds; at the home that
  /// covers every element of its that ever died). Returns false when none applies.
  bool recoverIndex(CmiUInt8 id, CkArrayIndex& idx) const;

  /// At the element's home: id names an element that was deleted, and the home
  /// knows of no later element of its index, here or anywhere
  /// (CkArray_IfNotThere_abortdeleted).
  bool homeKnowsDeleted(CmiUInt8 id) const;
  /// At the home: a life of id has reported here and its death notice has not come.
  bool homeRecordsLife(CmiUInt8 id) const { return homeLives.count(id) != 0; }

  /// The migration of rec to toPe is ordered by a load-balancing step that
  /// every element of rec joined with a blocking AtSync (ckpersistent.C);
  /// absent gets the arrays whose element did not.
  bool migratesAtSyncStep(CkLocRec* rec, int toPe, std::vector<int>& absent);
  /// The balancer orders rec's migration (CkLocRec::recvMigrate): records in each
  /// element of rec whether it had joined the step (CkMigratable::lbOrderJoined).
  void noteLBOrder(CkLocRec* rec);

  int getMapHandle() const { return mapHandle; }
  CkGroupID getMap() const { return mapID; }

  // New information about an index's id or location, or (notifyArrays) about
  // an id's location: every array of this manager sends what it holds for it.
  void notifyListeners(const CkArrayIndex& idx, CmiUInt8 id, int pe) const;
  void notifyArrays(CmiUInt8 id, int pe) const;

  /// Return true if this array element lives on another processor
  bool isRemote(const CkArrayIndex& idx, int* onPe) const;
  /// More than one array shares this manager (bound arrays).
  bool servesBoundArrays() const { return managers.size() > 1; }
  bool isRemote(const CmiUInt8 id) const {
    return elementNrec(id) == nullptr;
  }

  void setDuringDestruction(bool _duringDestruction);

  /// Pass each of our locations (each separate array index) to this destination.
  void iterate(CkLocIterator& dest);

  /// Insert and unpack this array element from this checkpoint (e.g., from
  /// CkLocation::pup), skip listeners
  void restore(const CkArrayIndex& idx, CmiUInt8 id, PUP::er& p);
  /// Insert and unpack this array element from this checkpoint (e.g., from
  /// CkLocation::pup)
  /// epoch and life: the element's, from an in-memory checkpoint (0: epoch 0
  /// and a new life)
  void resume(const CkArrayIndex& idx, CmiUInt8 id, PUP::er& p, bool notify = true,
              bool = false, int epoch = 0, CmiUInt8 life = 0);

  // Interface used by array manager and proxies
  /// Add a new local array manager to our list.
  void addManager(CkArrayID aid, CkArray* mgr);
  bool hasManagersFor(CkArrayElementMigrateMessage* msg) const;
  void deleteManager(CkArrayID aid, CkArray* mgr);

  // Deliver buffered msgs that were buffered because of active rdma gets
  void deliverAnyBufferedRdmaMsgs(CmiUInt8);

  // Take all those actions that were waiting for the rgets launched from pup_buffer to
  // complete These actions include: calling ckJustMigrated, calling ResumeFromSync and
  // delivering any buffered messages that were sent for the element (which was still
  // carrying out rgets)
  void processAfterActiveRgetsCompleted(CmiUInt8 id);

  // Create a new local record at this array index.
  CkLocRec* createLocal(const CkArrayIndex& idx, bool forMigration, bool ignoreArrival,
                        bool notifyHome, int epoch = 0, CmiUInt8 life = 0);

  /// Done inserting elements for now
  void doneInserting(void);
  void startInserting(void);

  // How many elements of each associated array are local to this PE?
  // If this returns n, and there are k associated arrays, that
  // means k*n elements are living here
  unsigned int numLocalElements();

  // Advisories:
  /// Tell the home that idx lives where e says (unless the home is this PE or e.pe).
  /// The caller passes the entry it wrote; the table is not re-read, because another
  /// PE of this process may have changed it since.
  void informHome(const CkArrayIndex& idx, const CkLocEntry& e);

  /// This message took several hops to reach us-- fix it
  void multiHop(CkArrayMessage* m);

  // Interface used by CkLocRec
  // Migrate us to another processor
  void emigrate(CkLocRec* rec, int toPe);
  void informLBPeriod(CkLocRec* rec, int lb_ideal_period);
  void metaLBCallLB(CkLocRec* rec);
  // LDCallbacks::stepLoad: a location's load in the PE's statistics.
  static double staticStepLoad(void* rec, double measured);
  // The element's step back, if its PE has resumed it (CkMigratable::lbCheckWaitRelease).
  void lbCheckWaitRelease(CkLocRec* rec);

#if CMK_LBDB_ON
  LBManager* getLBMgr(void) const { return lbmgr; }
  MetaBalancer* getMetaBalancer(void) const { return the_metalb; }
  const LDOMHandle& getOMHandle(void) const { return myLBHandle; }
#endif

  // This index will no longer be used-- delete the associated elements
  void reclaim(CkLocRec* rec);

  // Communication:
  void immigrate(CkArrayElementMigrateMessage* msg);
#if CMK_GPU
  // Send a staged device payload to its destination. Runs as its own entry
  // method rather than inline in emigrate so the send is attributed to the
  // runtime and not to whichever element last ran on this PE.
  void sendGPUMsg(CmiUInt8 id);
  // Device-zerocopy receive: the post variant supplies the landing buffer,
  // the second runs once the transfer has landed.
  void immigrateGPU(CmiUInt8& id, int& size, char*& data,
                    CkDeviceBufferPost* post);
  void immigrateGPU(CmiUInt8 id, int size, char* data);
  // The admission check's protocol: the source asks the destination to admit
  // an arrival (size 0 for an element with device state but no payload), and
  // the destination grants it once the pool can take it.
  void requestArrival(CmiUInt8 id, int size, int srcPe, int n, CmiUInt8* blocks);
  void arrivalGranted(CmiUInt8 id);
  // The source's staged payload has been read by the transport and freed.
  void stagedPayloadSent();
  // The arrivals the admission check holds on this PE now. For tests, which
  // have no other way to see that a request has reached its destination.
  size_t numHeldArrivals() const { return heldArrivals.size(); }
#endif
  /// Ask for the location of id (see CkLocCache::requestLocation); the PE if it is
  /// known now and the caller should send rather than buffer, else -1.
  int requestLocation(CmiUInt8 id);
  /// Messages this PE holds under an id this process has retired are re-addressed
  /// to the index's current id: sent if that has a location, else held under the
  /// new id with this rank registered as its waiter. False if oldId is not retired.
  bool releaseRetired(CmiUInt8 oldId);
  /// Does any array of this manager hold messages under id?
  bool hasBufferedMsgs(CmiUInt8 id) const;
  /// Ask the home for the location of an index this process has no id for.
  void requestLocation(const CkArrayIndex& idx);
  bool requestLocation(const CkArrayIndex& idx, int peToTell);
  void updateLocation(const CkArrayIndex& idx, const CkLocEntry& e);
  // rescaleReset's notices to a home, and the home's answer.
  void rescaleInformHome(int from, int n, const CkArrayIndex* idx, const CkLocEntry* e);
  void rescaleHomeInformed();
#if CMK_LBDB_ON && CMK_GLOBAL_LOCATION_UPDATE
  /// A migration the load balancer decided (UpdateLocation): record, by id, that the
  /// element is about to live on pe, before the move is acted on.
  void updateLocationFromLB(CmiUInt8 id, int pe);
#endif
  // The element (idx, id) died on deletedOnPe at that epoch, in life `life`.
  void reclaimRemote(const CkArrayIndex& idx, CmiUInt8 id, int deletedOnPe, int epoch,
                     CmiUInt8 life, bool demandCreated);
  void noteDead(const CkArrayIndex& idx, CmiUInt8 id);

  // Tranche allocator (design section 3.1). The allocator is this group's branch on
  // PE 0; it hands out tranches of the upper half of the unique space, bottom up.
  void requestTranche(int node, int wantLog2);           // on PE 0
  void grantTranche(CmiUInt8 base, CmiUInt8 len);        // on rank 0 of the requesting process
  void resumeDeferredInsertions();                       // on a PE that deferred insertions
  // Hold an insertion until this process has a tranche again (see mintUnique).
  void deferInsertion(CkArray* mgr, CkArrayMessage* msg, const CkArrayIndex& idx,
                      const int listenerData[CK_ARRAYLISTENER_MAXLEN], bool homeApproved);
  void dummyAtSync(void);

  /// return a list of migratables in this local record
  void migratableList(CkLocRec* rec, std::vector<CkMigratable*>& list);

  void flushAllRecs(void);
  void flushLocalRecs(void);
  void pup(PUP::er& p);
};

/// check the command line arguments to determine if we can use ConfigurableRRMap
bool haveConfigurableRRMap();

/*@}*/

inline int CkLocCache::homePe(const CmiUInt8 id) const
{
  CkAssert(mgr != nullptr);
  return mgr->homePe(id);
}

inline CmiUInt8 CkLocCache::key(const CmiUInt8 id) const
{
  CkAssert(mgr != nullptr);
  return mgr->makeID(id).getID();
}

/// After a rescale point, on every PE: the process's location table keeps only the
/// elements that are here, and every location manager resets (rescaleReset). See
/// doc/internals/rescale.md, "Location managers".
void CkLocationRescaleReset();
/// Homes of some indices of each array: collected on PE 0, and compared on a PE that
/// joins with the homes that its own array maps give.
void CkLocationRescaleGetHomes(std::vector<int>& homes);
void CkLocationRescaleCheckHomes(std::vector<int>& homes);

#endif /*def(thisHeader)*/
