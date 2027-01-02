/** \file cklocation.C
 *  \addtogroup CkArrayImpl
 *
 *  The location manager keeps track of an indexed set of migratable objects.
 *  It is used by the array manager to locate array elements, interact with the
 *  load balancer, and perform migrations.
 *
 *  Orion Sky Lawlor, olawlor@acm.org 9/29/2001
 */

#include "TopoManager.h"
#include "charm++.h"
#include "ck.h"
#include "ckcheckpoint.h"
#if CMK_GPU
// For the staged device migration payload: hapiMalloc/hapiFree hold it, and
// CkDeviceBuffer hands it to the device zerocopy layer.
#include "hapi.h"
#include "ckrdmadevice.h"
#include <atomic>
// Staged payloads and landing blocks not yet freed, process-wide: CentralLB's
// batch boundary waits for both (the next batch is planned on the memory they
// hold).
static std::atomic<int> ckStagedDeviceBlocksHeld{0};
int ckStagedDeviceBlocks() { return ckStagedDeviceBlocksHeld.load(std::memory_order_relaxed); }
static std::atomic<int> ckLandingDeviceBlocksHeld{0};
int ckLandingDeviceBlocks() { return ckLandingDeviceBlocksHeld.load(std::memory_order_relaxed); }
#endif
#include "cksyncbarrier.h"
#include "hilbert.h"
#include "partitioning_strategies.h"
#include "pup_stl.h"
#include "register.h"
#include "trace.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdarg.h>
#include <vector>

#if CMK_LBDB_ON
#  include "LBManager.h"
#  include "MetaBalancer.h"
#  if CMK_GLOBAL_LOCATION_UPDATE
#    include "BaseLB.h"
#    include "init.h"
#  endif
CkpvExtern(int, _lb_obj_index);  // for lbdb user data for obj index
#endif                           // CMK_LBDB_ON

CpvExtern(std::vector<NcpyOperationInfo*>, newZCPupGets);  // used for ZC Pup

#if CMK_GPU
#include <deque>

// The admission check (+gpupool): a staged arrival is admitted at its
// destination only if the device pool can take its receive arena and the
// element's blocks while keeping free what the destination's process still
// owes, on that device, for departures the balancer ordered and that pack
// without waiting on the application -- the floor. The pool counts what it has
// free and the free device memory it can grow into. Packs are never held. A
// move buffered for its element's next safe point is not in the floor, since
// the safe point may itself wait on an arrival held here; at the safe point it
// takes its staging block before anything else, or is dropped and the element
// stays (CkLocRec::dropOrderedMove). So a held arrival waits on its process's
// own packs, a payload the transport has finished reading, or a free. Moves in
// both directions between two nearly full devices can still wait on each
// other, each device's memory held by payloads staged for the other; only the
// timeout in admitArrivalsLoop ends that. A held arrival costs the destination
// nothing; its payload stays in the sender's block.
//
// The arrival's full cost is its payload block plus the element's blocks at
// the source, sent as the blocks that make it up (GPUMigrateData::blocks). The
// check reserves by allocating: it takes the receive arena and every one of
// those blocks from the pool, or holds the arrival. Byte sums are not enough
// under a buddy allocator -- 8 MB receive arenas can split the 16 MB blocks an
// arrival's state needs. The blocks taken are the arrival set, which the
// element's unpack and its ckJustMigrated are served from (hapiPreallocBegin),
// so they allocate nothing new; what they leave -- everything, for an element
// that rebinds its buffers into the arena -- is freed after ckJustMigrated
// (after the unpack, for an element that waits for zerocopy gets).
//
// Payloads, receive arenas and chare state are all blocks of one pool per
// device. Without the floor an arrival could take the bytes a departure from
// the same device needs to pack. The floor is kept per device, the unit the
// admission compares it in.
static const int kCkPoolDevices = 64;
static std::atomic<size_t> ck_pending_pack_bytes[kCkPoolDevices];

static inline bool ckAdmissionOn() { return CkDevicePoolOn(); }

// What an element allocates on the device while the runtime calls it outside
// an entry method -- ckJustMigrated, ckJustRestored, ResumeFromSync -- is the
// element's, though no entry method of it is running to say so
// (CkActiveLocRec): charged to it, so the admission check reserves it when the
// element moves again.
struct CkDeviceChargeScope
{
  explicit CkDeviceChargeScope(CkLocRec* rec) { hapiFootprintBegin(rec); }
  ~CkDeviceChargeScope() { hapiFootprintEnd(); }
};

// The device this PE's pool blocks come from, as an index into the floors.
static int ckPoolDevice()
{
  const int d = hapiDevPoolDevice();
  if (d < 0 || d >= kCkPoolDevices)
    CkAbort("PE %d: device %d is past the %d devices the migration admission check "
            "keeps a floor for", CkMyPe(), d, kCkPoolDevices);
  return d;
}

// What the staging copy of a move of rec can need from the device: for the
// device size it declared or was sized at, its pool block, or the pool growth
// that block needs when no free block fits it, or, for a block the vendor's
// allocator takes, the whole growth units it spans (hapiDevPoolReserveBytes).
static size_t ckStagedBytes(CkLocRec* rec) { return hapiDevPoolReserveBytes(rec->lbGpuPupSize); }

static void ckClearPendingPack(CkLocRec* rec)
{
  if (rec->pendingPackBytes == 0) return;
  ck_pending_pack_bytes[rec->pendingPackDevice] -= rec->pendingPackBytes;
  rec->pendingPackBytes = 0;
}

// A move the balancer ordered owes its payload from now until emigrate packs
// it, or the element goes without packing.
static void ckNotePendingPack(CkLocRec* rec)
{
  if (!ckAdmissionOn()) return;
  ckClearPendingPack(rec);
  const size_t bytes = ckStagedBytes(rec);
  if (bytes == 0) return;
  rec->pendingPackDevice = ckPoolDevice();
  rec->pendingPackBytes = bytes;
  ck_pending_pack_bytes[rec->pendingPackDevice] += bytes;
}

// Whether `need` bytes of blocks, the largest `largest`, could be taken on
// this PE's device now, by bytes: from the pool's free bytes and the device
// memory it can grow into (hapiDevPoolReachBytes), less the floor. Earlier
// grants are already allocated, so they are already out of both. The cheap
// check; the grant allocates.
static bool ckArrivalAdmissible(size_t need, size_t largest, size_t* reachOut,
                                size_t* floorOut)
{
  const size_t floor = ck_pending_pack_bytes[ckPoolDevice()].load();
  const size_t reach = hapiDevPoolReachBytes(largest);
  *reachOut = reach;
  *floorOut = floor;
  return reach >= need + floor;
}

// Takes the receive arena and the element's blocks from the pool: each from
// the segments the pool has, else by growing it. On any miss, gives
// everything back and fails. Largest blocks first, the order a buddy
// allocator fits best.
static bool ckTakeArrivalSet(int size, const std::vector<CmiUInt8>& blocks,
                             char** arenaOut, std::multimap<size_t, void*>& set)
{
  std::vector<std::pair<size_t, int>> want;
  for (size_t k = 0; k + 1 < blocks.size(); k += 2)
    want.emplace_back((size_t)blocks[k], (int)blocks[k + 1]);
  std::sort(want.begin(), want.end(),
            [](const std::pair<size_t, int>& a, const std::pair<size_t, int>& b) {
              return a.first > b.first;
            });
  hapiFootprintBegin(nullptr);   // nobody's until the unpack takes them
  bool ok = true;
  for (const auto& w : want) {
    for (int c = 0; ok && c < w.second; c++) {
      void* p = hapiDevPoolMalloc(w.first);
      if (p == nullptr) ok = false;
      else set.emplace(w.first, p);
    }
    if (!ok) break;
  }
  char* arena = nullptr;
  if (ok && size > 0) {
    arena = (char*)hapiDevPoolMalloc((size_t)size);
    if (arena == nullptr) ok = false;
  }
  hapiFootprintEnd();
  if (!ok) {
    for (auto& e : set) hapiDevPoolFree(e.second);
    set.clear();
    if (arena) hapiDevPoolFree(arena);
    return false;
  }
  *arenaOut = arena;
  return true;
}
#endif

bool _ckInCkExit();

// The runtime's call of an element's ResumeFromSync, which the sync barrier may
// call while the element is the running object: regions set up there belong to
// the element, and device memory allocated there is charged to it.
void ckResumeFromSync(CkMigratable* el)
{
  CkPersistentScope scope(el);
#if CMK_GPU
  CkDeviceChargeScope charge(el->getCkLocRec());
#endif
  if (el->getCkLocRec() != nullptr && el->getCkLocRec()->persistent != nullptr) CkPersistentResumeFromSync(el);
  el->resumeFromSyncDepth++;
  el->ResumeFromSync();
  el->resumeFromSyncDepth--;
}

#if CMK_GRID_QUEUE_AVAILABLE
CpvExtern(void*, CkGridObject);
#endif

#define ARRAY_DEBUG_OUTPUT 0

#if ARRAY_DEBUG_OUTPUT
#  define DEB(x) CkPrintf x   // General debug messages
#  define DEBI(x) CkPrintf x  // Index debug messages
#  define DEBC(x) CkPrintf x  // Construction debug messages
#  define DEBS(x) CkPrintf x  // Send/recv/broadcast debug messages
#  define DEBM(x) CkPrintf x  // Migration debug messages
#  define DEBL(x) CkPrintf x  // Load balancing debug messages
#  define DEBN(x) CkPrintf x  // Location debug messages
#  define DEBB(x) CkPrintf x  // Broadcast debug messages
#  define AA "LocMgr on %d: "
#  define AB , CkMyPe()
#  define DEBUG(x) CkPrintf x
#  define DEBAD(x) CkPrintf x
#else
#  define DEB(X)   /*CkPrintf x*/
#  define DEBI(X)  /*CkPrintf x*/
#  define DEBC(X)  /*CkPrintf x*/
#  define DEBS(x)  /*CkPrintf x*/
#  define DEBM(X)  /*CkPrintf x*/
#  define DEBL(X)  /*CkPrintf x*/
#  define DEBN(x)  /*CkPrintf x*/
#  define DEBB(x)  /*CkPrintf x*/
#  define str(x)   /**/
#  define DEBUG(x) /**/
#  define DEBAD(x) /*CkPrintf x*/
#endif

// whether to use block mapping in the SMP node level
bool useNodeBlkMapping;

/// Message size above which the runtime will buffer messages directed at
/// unlocated array elements
int _messageBufferingThreshold;

#if CMK_LBDB_ON

#  if CMK_GLOBAL_LOCATION_UPDATE
// Called by the load balancer on every PE but the source, for each migration it
// decided, before the move is acted on (CentralLB::ReceiveMigration): from here on
// this PE addresses the element at its destination, so no message takes an extra
// hop (which CkLocMgr::multiHop asserts against in this mode). Keyed by id: the
// index is not recoverable on a PE that has never seen a hashed-kind element, and
// is not needed.
void UpdateLocation(MigrateInfo& migData)
{
  // The record's object manager is the element's CkLocMgr (initLB registers thisgroup).
  CkLocMgr* mgr = static_cast<CkLocMgr*>(CkLocalBranch(migData.obj.omID().id));
  if (mgr == nullptr)
    return;
  const ck::ObjID oid(migData.obj.id);
  mgr->updateLocationFromLB(oid.getElementID(), migData.to_pe);
}
#  endif

#endif

/*********************** Array Messages ************************/
CmiUInt8 CkArrayMessage::array_element_id(void)
{
  return ck::ObjID(UsrToEnv((void*)this)->getRecipientID()).getElementID();
}
unsigned short& CkArrayMessage::array_ep(void)
{
  return UsrToEnv((void*)this)->getsetArrayEp();
}
unsigned short& CkArrayMessage::array_ep_bcast(void)
{
  return UsrToEnv((void*)this)->getsetArrayBcastEp();
}
unsigned char& CkArrayMessage::array_hops(void)
{
  return UsrToEnv((void*)this)->getsetArrayHops();
}
unsigned int CkArrayMessage::array_getSrcPe(void)
{
  return UsrToEnv((void*)this)->getsetArraySrcPe();
}
unsigned int CkArrayMessage::array_ifNotThere(void)
{
  return UsrToEnv((void*)this)->getArrayIfNotThere();
}
void CkArrayMessage::array_setIfNotThere(unsigned int i)
{
  UsrToEnv((void*)this)->setArrayIfNotThere(i);
}

/*********************** Array Map ******************
Given an array element index, an array map tells us
the index's "home" Pe.  This is the Pe the element will
be created on, and also where messages to this element will
be forwarded by default.
*/

CkArrayMap::CkArrayMap(void) {}
CkArrayMap::~CkArrayMap() {}
int CkArrayMap::registerArray(const CkArrayIndex& numElements, CkArrayID aid)
{
  return 0;
}
void CkArrayMap::unregisterArray(int idx) {}

#define CKARRAYMAP_POPULATE_INITIAL(POPULATE_CONDITION)                                  \
  int i;                                                                                 \
  int index[6];                                                                          \
  int start_data[6], end_data[6], step_data[6];                                          \
  for (int d = 0; d < 6; d++)                                                            \
  {                                                                                      \
    start_data[d] = 0;                                                                   \
    end_data[d] = step_data[d] = 1;                                                      \
    if (end.dimension >= 4 && d < end.dimension)                                         \
    {                                                                                    \
      start_data[d] = ((short int*)start.data())[d];                                     \
      end_data[d] = ((short int*)end.data())[d];                                         \
      step_data[d] = ((short int*)step.data())[d];                                       \
    }                                                                                    \
    else if (d < end.dimension)                                                          \
    {                                                                                    \
      start_data[d] = start.data()[d];                                                   \
      end_data[d] = end.data()[d];                                                       \
      step_data[d] = step.data()[d];                                                     \
    }                                                                                    \
  }                                                                                      \
                                                                                         \
  for (index[0] = start_data[0]; index[0] < end_data[0]; index[0] += step_data[0])       \
  {                                                                                      \
    for (index[1] = start_data[1]; index[1] < end_data[1]; index[1] += step_data[1])     \
    {                                                                                    \
      for (index[2] = start_data[2]; index[2] < end_data[2]; index[2] += step_data[2])   \
      {                                                                                  \
        for (index[3] = start_data[3]; index[3] < end_data[3]; index[3] += step_data[3]) \
        {                                                                                \
          for (index[4] = start_data[4]; index[4] < end_data[4];                         \
               index[4] += step_data[4])                                                 \
          {                                                                              \
            for (index[5] = start_data[5]; index[5] < end_data[5];                       \
                 index[5] += step_data[5])                                               \
            {                                                                            \
              if (end.dimension == 1)                                                    \
              {                                                                          \
                i = index[0];                                                            \
                CkArrayIndex1D idx(index[0]);                                            \
                if (POPULATE_CONDITION)                                                  \
                {                                                                        \
                  mgr->insertInitial(idx, CkCopyMsg(&ctorMsg));                          \
                }                                                                        \
              }                                                                          \
              else if (end.dimension == 2)                                               \
              {                                                                          \
                i = index[0] * end_data[1] + index[1];                                   \
                CkArrayIndex2D idx(index[0], index[1]);                                  \
                if (POPULATE_CONDITION)                                                  \
                {                                                                        \
                  mgr->insertInitial(idx, CkCopyMsg(&ctorMsg));                          \
                }                                                                        \
              }                                                                          \
              else if (end.dimension == 3)                                               \
              {                                                                          \
                i = (index[0] * end_data[1] + index[1]) * end_data[2] + index[2];        \
                CkArrayIndex3D idx(index[0], index[1], index[2]);                        \
                if (POPULATE_CONDITION)                                                  \
                {                                                                        \
                  mgr->insertInitial(idx, CkCopyMsg(&ctorMsg));                          \
                }                                                                        \
              }                                                                          \
              else if (end.dimension == 4)                                               \
              {                                                                          \
                i = ((index[0] * end_data[1] + index[1]) * end_data[2] + index[2]) *     \
                        end_data[3] +                                                    \
                    index[3];                                                            \
                CkArrayIndex4D idx(index[0], index[1], index[2], index[3]);              \
                if (POPULATE_CONDITION)                                                  \
                {                                                                        \
                  mgr->insertInitial(idx, CkCopyMsg(&ctorMsg));                          \
                }                                                                        \
              }                                                                          \
              else if (end.dimension == 5)                                               \
              {                                                                          \
                i = (((index[0] * end_data[1] + index[1]) * end_data[2] + index[2]) *    \
                         end_data[3] +                                                   \
                     index[3]) *                                                         \
                        end_data[4] +                                                    \
                    index[4];                                                            \
                CkArrayIndex5D idx(index[0], index[1], index[2], index[3], index[4]);    \
                if (POPULATE_CONDITION)                                                  \
                {                                                                        \
                  mgr->insertInitial(idx, CkCopyMsg(&ctorMsg));                          \
                }                                                                        \
              }                                                                          \
              else if (end.dimension == 6)                                               \
              {                                                                          \
                i = ((((index[0] * end_data[1] + index[1]) * end_data[2] + index[2]) *   \
                          end_data[3] +                                                  \
                      index[3]) *                                                        \
                         end_data[4] +                                                   \
                     index[4]) *                                                         \
                        end_data[5] +                                                    \
                    index[5];                                                            \
                CkArrayIndex6D idx(index[0], index[1], index[2], index[3], index[4],     \
                                   index[5]);                                            \
                if (POPULATE_CONDITION)                                                  \
                {                                                                        \
                  mgr->insertInitial(idx, CkCopyMsg(&ctorMsg));                          \
                }                                                                        \
              }                                                                          \
            }                                                                            \
          }                                                                              \
        }                                                                                \
      }                                                                                  \
    }                                                                                    \
  }

void CkArrayMap::populateInitial(int arrayHdl, CkArrayOptions& options, void* ctorMsg,
                                 CkArray* mgr)
{
  CkArrayIndex start = options.getStart();
  CkArrayIndex end = options.getEnd();
  CkArrayIndex step = options.getStep();
  if (end.nInts == 0)
  {
    CkFreeMsg(ctorMsg);
    return;
  }
  int thisPe = CkMyPe();
  /* The CkArrayIndex is supposed to have at most 3 dimensions, which
     means that all the fields are ints, and numElements.nInts represents
     how many of them are used */
  CKARRAYMAP_POPULATE_INITIAL(CMK_RANK_0(_ckRescaleWrapPe(procNum(arrayHdl, idx))) ==
                              thisPe);

  CkFreeMsg(ctorMsg);
}

void CkArrayMap::storeCkArrayOpts(CkArrayOptions options)
{
  // options will not be used on demand_creation arrays
  storeOpts = options;
}

void CkArrayMap::pup(PUP::er& p)
{
  p | storeOpts;
  p | dynamicIns;
}

CkGroupID _defaultArrayMapID;
CkGroupID _fastArrayMapID;

class RRMap : public CkArrayMap
{
private:
  CkArrayIndex maxIndex;
  uint64_t products[2 * CK_ARRAYINDEX_MAXLEN];
  bool productsInit;

public:
  RRMap(void)
  {
    DEBC((AA "Creating RRMap\n" AB));
    productsInit = false;
  }
  RRMap(CkMigrateMessage* m) : CkArrayMap(m) {}

  void indexInit()
  {
    productsInit = true;
    maxIndex = storeOpts.getEnd();
    products[maxIndex.dimension - 1] = 1;
    if (maxIndex.dimension <= CK_ARRAYINDEX_MAXLEN)
    {
      for (int dim = maxIndex.dimension - 2; dim >= 0; dim--)
      {
        products[dim] = products[dim + 1] * maxIndex.index[dim + 1];
      }
    }
    else
    {
      for (int dim = maxIndex.dimension - 2; dim >= 0; dim--)
      {
        products[dim] = products[dim + 1] * maxIndex.indexShorts[dim + 1];
      }
    }
  }  // End of indexInit

  // The arrays without an end share handle 1, whose homes are hashed.
  int registerArray(const CkArrayIndex& numElements, CkArrayID aid)
  {
    if (numElements.dimension != 0) return 0;
    dynamicIns[1] = true;
    return 1;
  }

  int procNum(int arrayHdl, const CkArrayIndex& i)
  {
    if (i.dimension == 1)
    {
      // Map 1D integer indices in simple round-robin fashion
      int ans = (i.data()[0]) % CkNumPes();
      return ans;
    }
    else
    {
      if (dynamicIns.find(arrayHdl) != dynamicIns.end())
      {
        // Finding indicates that current array uses dynamic insertion
        // Map other indices based on their hash code, mod a big prime.
        unsigned int hash = (i.hash() + 739) % 1280107;
        int ans = (hash % CkNumPes());
        return ans;
      }
      else
      {
        if (!productsInit)
        {
          indexInit();
        }

        int indexOffset = 0;
        if (i.dimension <= CK_ARRAYINDEX_MAXLEN)
        {
          for (int dim = i.dimension - 1; dim >= 0; dim--)
          {
            indexOffset += (i.index[dim] * products[dim]);
          }
        }
        else
        {
          for (int dim = maxIndex.dimension - 1; dim >= 0; dim--)
          {
            indexOffset += (i.indexShorts[dim] * products[dim]);
          }
        }
        return indexOffset % CkNumPes();
      }
    }
  }

  void pup(PUP::er& p)
  {
    CkArrayMap::pup(p);
    p | maxIndex;
    p | productsInit;
    PUParray(p, products, 2 * CK_ARRAYINDEX_MAXLEN);
  }
};

/**
 * Class used to store the dimensions of the array and precalculate numChares,
 * binSize and other values for the DefaultArrayMap -- ASB
 */
class arrayMapInfo
{
public:
  CkArrayIndex _nelems;
  int _binSizeFloor; /* floor of numChares/numPes */
  int _binSizeCeil;  /* ceiling of numChares/numPes */
  int _numChares;    /* initial total number of chares */
  int _remChares;    /* numChares % numPes -- equals the number of
                        processors in the first set */
  int _numFirstSet;  /* _remChares X (_binSize + 1) -- number of
                        chares in the first set */

  int _nBinSizeFloor; /* floor of numChares/numNodes */
  int _nRemChares;    /* numChares % numNodes -- equals the number of
                         nodes in the first set */
  int _nNumFirstSet;  /* _remChares X (_binSize + 1) -- number of
                         chares in the first set of nodes */

  /** All processors are divided into two sets. Processors in the first set
   *  have one chare more than the processors in the second set. */

  arrayMapInfo(void) {}

  arrayMapInfo(const CkArrayIndex& n) : _nelems(n), _numChares(0) { compute_binsize(); }

  ~arrayMapInfo() {}

  void compute_binsize()
  {
    int numPes = CkNumPes();
    // Now assuming homogenous nodes where each node has the same number of PEs
    int numNodes = CkNumNodes();

    if (_nelems.dimension == 1)
    {
      _numChares = _nelems.data()[0];
    }
    else if (_nelems.dimension == 2)
    {
      _numChares = _nelems.data()[0] * _nelems.data()[1];
    }
    else if (_nelems.dimension == 3)
    {
      _numChares = _nelems.data()[0] * _nelems.data()[1] * _nelems.data()[2];
    }
    else if (_nelems.dimension == 4)
    {
      _numChares =
          (int)(((short int*)_nelems.data())[0] * ((short int*)_nelems.data())[1] *
                ((short int*)_nelems.data())[2] * ((short int*)_nelems.data())[3]);
    }
    else if (_nelems.dimension == 5)
    {
      _numChares =
          (int)(((short int*)_nelems.data())[0] * ((short int*)_nelems.data())[1] *
                ((short int*)_nelems.data())[2] * ((short int*)_nelems.data())[3] *
                ((short int*)_nelems.data())[4]);
    }
    else if (_nelems.dimension == 6)
    {
      _numChares =
          (int)(((short int*)_nelems.data())[0] * ((short int*)_nelems.data())[1] *
                ((short int*)_nelems.data())[2] * ((short int*)_nelems.data())[3] *
                ((short int*)_nelems.data())[4] * ((short int*)_nelems.data())[5]);
    }

    _remChares = _numChares % numPes;
    _binSizeFloor = (int)floor((double)_numChares / (double)numPes);
    _binSizeCeil = (int)ceil((double)_numChares / (double)numPes);
    _numFirstSet = _remChares * (_binSizeFloor + 1);

    _nRemChares = _numChares % numNodes;
    _nBinSizeFloor = _numChares / numNodes;
    _nNumFirstSet = _nRemChares * (_nBinSizeFloor + 1);
  }

  void pup(PUP::er& p)
  {
    p | _nelems;
    p | _binSizeFloor;
    p | _binSizeCeil;
    p | _numChares;
    p | _remChares;
    p | _numFirstSet;
    p | _nBinSizeFloor;
    p | _nRemChares;
    p | _nNumFirstSet;
  }
};

// True when every component of i lies within the extents n an array was created
// with. Maps that have no PE for other indices return -1 from procNum, so
// ckInsert without a PE aborts (CProxy_ArrayBase::ckInsertIdx).
static bool indexWithinExtents(const CkArrayIndex& n, const CkArrayIndex& i)
{
  if (i.dimension != n.dimension) return false;
  for (int d = 0; d < i.dimension; d++)
  {
    const int x = i.dimension > 3 ? i.shortData()[d] : i.data()[d];
    const int extent = n.dimension > 3 ? n.shortData()[d] : n.data()[d];
    if (x < 0 || x >= extent) return false;
  }
  return true;
}

/**
 * The default map object -- This does blocked mapping in the general case and
 * calls the round-robin procNum for the dynamic insertion case -- ASB
 */
class DefaultArrayMap : public RRMap
{
public:
  /** This array stores information about different chare arrays in a Charm
   *  program (dimensions, binsize, numChares etc ... ) */
  CkPupPtrVec<arrayMapInfo> amaps;

public:
  DefaultArrayMap(void) { DEBC((AA "Creating DefaultArrayMap\n" AB)); }

  DefaultArrayMap(CkMigrateMessage* m) : RRMap(m) {}

  int registerArray(const CkArrayIndex& numElements, CkArrayID aid)
  {
    int idx = amaps.size();
    amaps.resize(idx + 1);
    amaps[idx] = new arrayMapInfo(numElements);
    if (numElements.dimension == 0) dynamicIns[idx] = true;  // for RRMap::procNum
    return idx;
  }

  void unregisterArray(int idx)
  {
    delete amaps[idx];
    amaps[idx] = NULL;
  }

  int procNum(int arrayHdl, const CkArrayIndex& i)
  {
    int flati;
    auto& info = amaps[arrayHdl];
    if (info->_nelems.dimension == 0)
    {
      return RRMap::procNum(arrayHdl, i);
    }

    if (i.dimension == 1)
    {
      flati = i.data()[0];
    }
    else if (i.dimension == 2)
    {
      flati = i.data()[0] * info->_nelems.data()[1] + i.data()[1];
    }
    else if (i.dimension == 3)
    {
      flati = (i.data()[0] * info->_nelems.data()[1] + i.data()[1]) *
                  info->_nelems.data()[2] +
              i.data()[2];
    }
    else if (i.dimension == 4)
    {
      flati = (int)(((((short int*)i.data())[0] *
                          ((short int*)info->_nelems.data())[1] +
                      ((short int*)i.data())[1]) *
                         ((short int*)info->_nelems.data())[2] +
                     ((short int*)i.data())[2]) *
                        ((short int*)info->_nelems.data())[3] +
                    ((short int*)i.data())[3]);
    }
    else if (i.dimension == 5)
    {
      flati = (int)((((((short int*)i.data())[0] *
                           ((short int*)info->_nelems.data())[1] +
                       ((short int*)i.data())[1]) *
                          ((short int*)info->_nelems.data())[2] +
                      ((short int*)i.data())[2]) *
                         ((short int*)info->_nelems.data())[3] +
                     ((short int*)i.data())[3]) *
                        ((short int*)info->_nelems.data())[4] +
                    ((short int*)i.data())[4]);
    }
    else if (i.dimension == 6)
    {
      flati = (int)(((((((short int*)i.data())[0] *
                            ((short int*)info->_nelems.data())[1] +
                        ((short int*)i.data())[1]) *
                           ((short int*)info->_nelems.data())[2] +
                       ((short int*)i.data())[2]) *
                          ((short int*)info->_nelems.data())[3] +
                      ((short int*)i.data())[3]) *
                         ((short int*)info->_nelems.data())[4] +
                     ((short int*)i.data())[4]) *
                        ((short int*)info->_nelems.data())[5] +
                    ((short int*)i.data())[5]);
    }
#if CMK_ERROR_CHECKING
    else
    {
      CkAbort("CkArrayIndex has more than 6 dimensions!");
    }
#endif

    if (useNodeBlkMapping)
    {
      if (flati < info->_numChares)
      {
        int numCharesOnNode = info->_nBinSizeFloor;
        int startNodeID, offsetInNode;
        if (flati < info->_nNumFirstSet)
        {
          numCharesOnNode++;
          startNodeID = flati / numCharesOnNode;
          offsetInNode = flati % numCharesOnNode;
        }
        else
        {
          startNodeID = info->_nRemChares +
                        (flati - info->_nNumFirstSet) / numCharesOnNode;
          offsetInNode = (flati - info->_nNumFirstSet) % numCharesOnNode;
        }
        int nodeSize = CkMyNodeSize();  // assuming every node has same number of PEs
        int elemsPerPE = numCharesOnNode / nodeSize;
        int remElems = numCharesOnNode % nodeSize;
        int firstSetPEs = remElems * (elemsPerPE + 1);
        if (offsetInNode < firstSetPEs)
        {
          return CkNodeFirst(startNodeID) + offsetInNode / (elemsPerPE + 1);
        }
        else
        {
          return CkNodeFirst(startNodeID) + remElems +
                 (offsetInNode - firstSetPEs) / elemsPerPE;
        }
      }
      else
        return (flati % CkNumPes());
    }
    // regular PE-based block mapping
    if (flati < info->_numFirstSet)
      return (flati / (info->_binSizeFloor + 1));
    else if (flati < info->_numChares)
      return (info->_remChares +
              (flati - info->_numFirstSet) / (info->_binSizeFloor));
    else
      return (flati % CkNumPes());
  }

  void rescaleReset() override
  {
    for (int i = 0; i < amaps.size(); i++)
      if (amaps[i])
        amaps[i]->compute_binsize();
  }

  void pup(PUP::er& p)
  {
    RRMap::pup(p);
    int npes = CkNumPes();
    p | npes;
    p | amaps;
    if (p.isUnpacking() && npes != CkNumPes()) DefaultArrayMap::rescaleReset();
  }
};

/**
 *  A fast map for chare arrays which do static insertions and promise NOT
 *  to do late insertions -- ASB
 */
class FastArrayMap : public DefaultArrayMap
{
public:
  FastArrayMap(void) { DEBC((AA "Creating FastArrayMap\n" AB)); }

  FastArrayMap(CkMigrateMessage* m) : DefaultArrayMap(m) {}

  int registerArray(const CkArrayIndex& numElements, CkArrayID aid)
  {
    int idx;
    idx = DefaultArrayMap::registerArray(numElements, aid);

    return idx;
  }

  int procNum(int arrayHdl, const CkArrayIndex& i)
  {
    int flati = 0;
    if (amaps[arrayHdl]->_nelems.dimension == 0)
    {
      return RRMap::procNum(arrayHdl, i);
    }
    if (!indexWithinExtents(amaps[arrayHdl]->_nelems, i)) return -1;

    if (i.dimension == 1)
    {
      flati = i.data()[0];
    }
    else if (i.dimension == 2)
    {
      flati = i.data()[0] * amaps[arrayHdl]->_nelems.data()[1] + i.data()[1];
    }
    else if (i.dimension == 3)
    {
      flati = (i.data()[0] * amaps[arrayHdl]->_nelems.data()[1] + i.data()[1]) *
                  amaps[arrayHdl]->_nelems.data()[2] +
              i.data()[2];
    }
    else if (i.dimension == 4)
    {
      flati = (int)(((((short int*)i.data())[0] *
                          ((short int*)amaps[arrayHdl]->_nelems.data())[1] +
                      ((short int*)i.data())[1]) *
                         ((short int*)amaps[arrayHdl]->_nelems.data())[2] +
                     ((short int*)i.data())[2]) *
                        ((short int*)amaps[arrayHdl]->_nelems.data())[3] +
                    ((short int*)i.data())[3]);
    }
    else if (i.dimension == 5)
    {
      flati = (int)((((((short int*)i.data())[0] *
                           ((short int*)amaps[arrayHdl]->_nelems.data())[1] +
                       ((short int*)i.data())[1]) *
                          ((short int*)amaps[arrayHdl]->_nelems.data())[2] +
                      ((short int*)i.data())[2]) *
                         ((short int*)amaps[arrayHdl]->_nelems.data())[3] +
                     ((short int*)i.data())[3]) *
                        ((short int*)amaps[arrayHdl]->_nelems.data())[4] +
                    ((short int*)i.data())[4]);
    }
    else if (i.dimension == 6)
    {
      flati = (int)(((((((short int*)i.data())[0] *
                            ((short int*)amaps[arrayHdl]->_nelems.data())[1] +
                        ((short int*)i.data())[1]) *
                           ((short int*)amaps[arrayHdl]->_nelems.data())[2] +
                       ((short int*)i.data())[2]) *
                          ((short int*)amaps[arrayHdl]->_nelems.data())[3] +
                      ((short int*)i.data())[3]) *
                         ((short int*)amaps[arrayHdl]->_nelems.data())[4] +
                     ((short int*)i.data())[4]) *
                        ((short int*)amaps[arrayHdl]->_nelems.data())[5] +
                    ((short int*)i.data())[5]);
    }
#if CMK_ERROR_CHECKING
    else
    {
      CkAbort("CkArrayIndex has more than 6 dimensions!");
    }
#endif

    /** binSize used in DefaultArrayMap is the floor of numChares/numPes
     *  but for this FastArrayMap, we need the ceiling */
    return (flati / amaps[arrayHdl]->_binSizeCeil);
  }

  void pup(PUP::er& p) { DefaultArrayMap::pup(p); }
};

/* *
 * Hilbert map object -- This does hilbert mapping.
 * Elements of a 2D..6D array are ordered by their position on a Hilbert curve
 * through the array's extents; consecutive runs of _binSizeCeil elements in that
 * order go to consecutive PEs of procList. 1D arrays are blocked by index.
 */
class HilbertArrayMap : public DefaultArrayMap
{
  // Per registered array: bounds[k] is the curve position of the first element
  // of block k + 1 (at most CkNumPes() - 1 entries; empty for 1D arrays).
  std::vector<std::vector<int>> bounds;
  // The PEs in curve order: getHilbertList orders the processes, and each
  // process contributes its PEs in rank order.
  std::vector<int> procList;

  void buildProcList()
  {
    std::vector<int> nodeList(CkNumNodes());
    getHilbertList(nodeList.data());
    procList.clear();
    for (int node : nodeList)
      for (int pe = CkNodeFirst(node); pe < CkNodeFirst(node) + CkNodeSize(node); pe++)
        procList.push_back(pe);
  }

  // The coordinates of index i; indices of more than three dimensions are shorts.
  static void indexCoords(const CkArrayIndex& i, std::vector<int>& coords)
  {
    coords.resize(i.dimension);
    for (int d = 0; d < i.dimension; d++)
      coords[d] = i.dimension > 3 ? i.shortData()[d] : i.data()[d];
  }

  // Sorts the curve positions of every element of array idx and keeps the
  // position that starts each block after the first.
  void buildBounds(int idx)
  {
    if (idx >= (int)bounds.size()) bounds.resize(idx + 1);
    std::vector<int>& b = bounds[idx];
    b.clear();
    if (!amaps[idx]) return;
    const CkArrayIndex& n = amaps[idx]->_nelems;
    const int dims = n.dimension;
    if (dims < 2) return;
    std::vector<int> extent;
    indexCoords(n, extent);
    size_t count = 1;
    for (int e : extent) count *= (size_t)e;
    if (count == 0) return;

    std::vector<int> positions;
    positions.reserve(count);
    std::vector<int> coords(dims, 0);
    for (size_t e = 0; e < count; e++)
    {
      positions.push_back(Hilbert_to_int(coords, dims));
      for (int d = dims - 1; d >= 0 && ++coords[d] == extent[d]; d--) coords[d] = 0;
    }
    std::sort(positions.begin(), positions.end());

    const size_t binSize = amaps[idx]->_binSizeCeil;
    for (size_t first = binSize; first < count; first += binSize)
      b.push_back(positions[first]);
  }

public:
  HilbertArrayMap(void)
  {
    buildProcList();
    DEBC((AA "Creating HilbertArrayMap\n" AB));
  }

  HilbertArrayMap(CkMigrateMessage* m) : DefaultArrayMap(m) {}

  ~HilbertArrayMap() {}

  int registerArray(const CkArrayIndex& i, CkArrayID aid)
  {
    int idx = DefaultArrayMap::registerArray(i, aid);
    buildBounds(idx);
    return idx;
  }

  void unregisterArray(int idx)
  {
    DefaultArrayMap::unregisterArray(idx);
    bounds[idx].clear();
  }

  int procNum(int arrayHdl, const CkArrayIndex& i)
  {
    auto& info = amaps[arrayHdl];
    if (info->_nelems.dimension == 0)
    {
      return RRMap::procNum(arrayHdl, i);
    }
    if (!indexWithinExtents(info->_nelems, i)) return -1;
#if CMK_ERROR_CHECKING
    if (i.dimension > 6) CkAbort("CkArrayIndex has more than 6 dimensions!");
#endif

    int block;
    if (i.dimension == 1)
    {
      // _binSizeCeil, not DefaultArrayMap's floor, so there are at most
      // CkNumPes() blocks.
      block = i.data()[0] / info->_binSizeCeil;
    }
    else
    {
      std::vector<int> coords;
      indexCoords(i, coords);
      const int pos = Hilbert_to_int(coords, i.dimension);
      const std::vector<int>& b = bounds[arrayHdl];
      block = std::upper_bound(b.begin(), b.end(), pos) - b.begin();
    }
    return procList[block];
  }

  void pup(PUP::er& p)
  {
    DefaultArrayMap::pup(p);
    p | bounds;
    p | procList;
    // On a restart with a different PE count, DefaultArrayMap::pup has already
    // recomputed _binSizeCeil.
    if (p.isUnpacking() && (int)procList.size() != CkNumPes()) rebuild();
  }

  void rescaleReset() override
  {
    DefaultArrayMap::rescaleReset();
    rebuild();
  }

  // The PE order and the blocks, from _binSizeCeil.
  void rebuild()
  {
    buildProcList();
    for (int idx = 0; idx < (int)amaps.size(); idx++) buildBounds(idx);
  }
};

/**
 * This map can be used for topology aware mapping when the mapping is provided
 * through a file -- ASB
 */
class ReadFileMap : public DefaultArrayMap
{
private:
  std::vector<int> mapping;

public:
  ReadFileMap(void) { DEBC((AA "Creating ReadFileMap\n" AB)); }

  ReadFileMap(CkMigrateMessage* m) : DefaultArrayMap(m) {}

  int registerArray(const CkArrayIndex& numElements, CkArrayID aid)
  {
    int idx;
    idx = DefaultArrayMap::registerArray(numElements, aid);

    if (mapping.size() == 0)
    {
      int numChares;

      if (amaps[idx]->_nelems.dimension == 1)
      {
        numChares = amaps[idx]->_nelems.data()[0];
      }
      else if (amaps[idx]->_nelems.dimension == 2)
      {
        numChares = amaps[idx]->_nelems.data()[0] * amaps[idx]->_nelems.data()[1];
      }
      else if (amaps[idx]->_nelems.dimension == 3)
      {
        numChares = amaps[idx]->_nelems.data()[0] * amaps[idx]->_nelems.data()[1] *
                    amaps[idx]->_nelems.data()[2];
      }
      else if (amaps[idx]->_nelems.dimension == 4)
      {
        numChares = (int)(((short int*)amaps[idx]->_nelems.data())[0] *
                          ((short int*)amaps[idx]->_nelems.data())[1] *
                          ((short int*)amaps[idx]->_nelems.data())[2] *
                          ((short int*)amaps[idx]->_nelems.data())[3]);
      }
      else if (amaps[idx]->_nelems.dimension == 5)
      {
        numChares = (int)(((short int*)amaps[idx]->_nelems.data())[0] *
                          ((short int*)amaps[idx]->_nelems.data())[1] *
                          ((short int*)amaps[idx]->_nelems.data())[2] *
                          ((short int*)amaps[idx]->_nelems.data())[3] *
                          ((short int*)amaps[idx]->_nelems.data())[4]);
      }
      else if (amaps[idx]->_nelems.dimension == 6)
      {
        numChares = (int)(((short int*)amaps[idx]->_nelems.data())[0] *
                          ((short int*)amaps[idx]->_nelems.data())[1] *
                          ((short int*)amaps[idx]->_nelems.data())[2] *
                          ((short int*)amaps[idx]->_nelems.data())[3] *
                          ((short int*)amaps[idx]->_nelems.data())[4] *
                          ((short int*)amaps[idx]->_nelems.data())[5]);
      }
      else
      {
        CkAbort("CkArrayIndex has more than 6 dimension!");
      }

      mapping.resize(numChares);
      FILE* mapf = fopen("mapfile", "r");
      TopoManager tmgr;
      int x, y, z, t;

      for (int i = 0; i < numChares; i++)
      {
        if (fscanf(mapf, "%d %d %d %d", &x, &y, &z, &t) != 4)
        {
          CkAbort("ReadFileMap> reading from mapfile failed!");
        }
        mapping[i] = tmgr.coordinatesToRank(x, y, z, t);
      }
      fclose(mapf);
    }

    return idx;
  }

  int procNum(int arrayHdl, const CkArrayIndex& i)
  {
    int flati;

    if (i.dimension == 1)
    {
      flati = i.data()[0];
    }
    else if (i.dimension == 2)
    {
      flati = i.data()[0] * amaps[arrayHdl]->_nelems.data()[1] + i.data()[1];
    }
    else if (i.dimension == 3)
    {
      flati = (i.data()[0] * amaps[arrayHdl]->_nelems.data()[1] + i.data()[1]) *
                  amaps[arrayHdl]->_nelems.data()[2] +
              i.data()[2];
    }
    else if (i.dimension == 4)
    {
      flati = (int)(((((short int*)i.data())[0] *
                          ((short int*)amaps[arrayHdl]->_nelems.data())[1] +
                      ((short int*)i.data())[1]) *
                         ((short int*)amaps[arrayHdl]->_nelems.data())[2] +
                     ((short int*)i.data())[2]) *
                        ((short int*)amaps[arrayHdl]->_nelems.data())[3] +
                    ((short int*)i.data())[3]);
    }
    else if (i.dimension == 5)
    {
      flati = (int)((((((short int*)i.data())[0] *
                           ((short int*)amaps[arrayHdl]->_nelems.data())[1] +
                       ((short int*)i.data())[1]) *
                          ((short int*)amaps[arrayHdl]->_nelems.data())[2] +
                      ((short int*)i.data())[2]) *
                         ((short int*)amaps[arrayHdl]->_nelems.data())[3] +
                     ((short int*)i.data())[3]) *
                        ((short int*)amaps[arrayHdl]->_nelems.data())[4] +
                    ((short int*)i.data())[4]);
    }
    else if (i.dimension == 6)
    {
      flati = (int)(((((((short int*)i.data())[0] *
                            ((short int*)amaps[arrayHdl]->_nelems.data())[1] +
                        ((short int*)i.data())[1]) *
                           ((short int*)amaps[arrayHdl]->_nelems.data())[2] +
                       ((short int*)i.data())[2]) *
                          ((short int*)amaps[arrayHdl]->_nelems.data())[3] +
                      ((short int*)i.data())[3]) *
                         ((short int*)amaps[arrayHdl]->_nelems.data())[4] +
                     ((short int*)i.data())[4]) *
                        ((short int*)amaps[arrayHdl]->_nelems.data())[5] +
                    ((short int*)i.data())[5]);
    }
    else
    {
      CkAbort("CkArrayIndex has more than 6 dimensions!");
    }

    return (flati >= 0 && flati < (int)mapping.size()) ? mapping[flati] : -1;
  }

  void pup(PUP::er& p)
  {
    DefaultArrayMap::pup(p);
    p | mapping;
  }
};

/**
 * This map can be used for a simple (non-topology-aware) mapping of a 1D array when the
 * mapping is provided through a file
 */
class Simple1DFileMap : public DefaultArrayMap
{
private:
  std::vector<int> mapping;

public:
  Simple1DFileMap(void) {
    DEBC((AA "Creating Simple1DFileMap\n" AB));
  }

  Simple1DFileMap(CkMigrateMessage *m) : DefaultArrayMap(m){}

  int registerArray(const CkArrayIndex& numElements, CkArrayID aid)
  {
    int idx = DefaultArrayMap::registerArray(numElements, aid);

    if(mapping.size() == 0) {
      int numChares;

      if (amaps[idx]->_nelems.dimension == 1) {
        numChares = amaps[idx]->_nelems.data()[0];
      } else {
        CkAbort("CkArrayIndex has more than 1 dimension for a Simple1DFileMap!");
      }

      mapping.resize(numChares);
      FILE *mapf = fopen("mapfile", "r");
      if (mapf == NULL) {
        CkAbort("Simple1DFileMap failed to open file named 'mapfile'!");
      }
      int pe;

      for(int i=0; i<numChares; i++) {
        if (fscanf(mapf, "%d\n", &pe) != 1) {
          CkAbort("Simple1DFileMap> reading from mapfile failed! Expected one int per line, one line per chare array element...");
        }
        mapping[i] = pe;
      }
      fclose(mapf);
    }

    return idx;
  }

  int procNum(int arrayHdl, const CkArrayIndex &i) {
    int flati;

    if (i.dimension == 1) {
      flati = i.data()[0];
    } else {
      CkAbort("CkArrayIndex has more than 1 dimension for a 1D map!");
    }

    return (flati >= 0 && flati < (int)mapping.size()) ? mapping[flati] : -1;
  }

  void pup(PUP::er& p){
    DefaultArrayMap::pup(p);
    p|mapping;
  }
};

// This is currently  here for backwards compatibility
class BlockMap : public DefaultArrayMap
{
public:
  BlockMap() {}
  BlockMap(CkMigrateMessage* m) : DefaultArrayMap(m) {}
};

/**
 * map object-- use seed load balancer.
 */
class CldMap : public CkArrayMap
{
public:
  CldMap(void) { DEBC((AA "Creating CldMap\n" AB)); }
  CldMap(CkMigrateMessage* m) : CkArrayMap(m) {}
  int homePe(int /*arrayHdl*/, const CkArrayIndex& i)
  {
    if (i.dimension == 1)
    {
      // Map 1D integer indices in simple round-robin fashion
      return (i.data()[0]) % CkNumPes();
    }
    else
    {
      // Map other indices based on their hash code, mod a big prime.
      unsigned int hash = (i.hash() + 739) % 1280107;
      return (hash % CkNumPes());
    }
  }
  int procNum(int arrayHdl, const CkArrayIndex& i)
  {
    return CLD_ANYWHERE;  // -1
  }
  void populateInitial(int arrayHdl, CkArrayOptions& options, void* ctorMsg, CkArray* mgr)
  {
    CkArrayIndex start = options.getStart();
    CkArrayIndex end = options.getEnd();
    CkArrayIndex step = options.getStep();
    if (end.dimension == 0)
    {
      CkFreeMsg(ctorMsg);
      return;
    }
    int thisPe = CkMyPe();
    int numPes = CkNumPes();

    CKARRAYMAP_POPULATE_INITIAL(i % numPes == thisPe);
    CkFreeMsg(ctorMsg);
  }
};

/// A class responsible for parsing the command line arguments for the PE
/// to extract the format string passed in with +ConfigurableRRMap
class ConfigurableRRMapLoader
{
public:
  std::vector<int> locations;
  int objs_per_block;
  int PE_per_block;

  /// labels for states used when parsing the ConfigurableRRMap from ARGV
  enum ConfigurableRRMapLoadStatus : uint8_t
  {
    not_loaded,
    loaded_found,
    loaded_not_found
  };

  enum ConfigurableRRMapLoadStatus state;

  ConfigurableRRMapLoader()
  {
    state = not_loaded;
    objs_per_block = 0;
    PE_per_block = 0;
  }

  /// load configuration if possible, and return whether a valid configuration exists
  bool haveConfiguration()
  {
    if (state == not_loaded)
    {
      DEBUG(("[%d] loading ConfigurableRRMap configuration\n", CkMyPe()));
      // Read without removing: the flag is read after the main chare got argv
      // (CkArgMsg shares the array), so removing it would shift the program's argv.
      char** argv = CkGetArgv();
      char* configuration = NULL;
      for (int a = 0; argv[a] != NULL && argv[a + 1] != NULL; a++)
        if (strcmp(argv[a], "+ConfigurableRRMap") == 0) configuration = argv[a + 1];
      if (configuration == NULL)
      {
        DEBUG(("Couldn't find +ConfigurableRRMap command line argument\n"));
        state = loaded_not_found;
        return false;
      }
      else
      {
        DEBUG(("Found +ConfigurableRRMap command line argument in %p=\"%s\"\n",
               configuration, configuration));

        std::istringstream instream(configuration);
        CkAssert(instream.good());

        // Example line:
        // 10 8 0 1 2 3 4 5 6 7 7 7 7
        // Map 10 objects to 8 PEs, with each object's index among the 8 PEs.

        // extract first integer
        instream >> objs_per_block >> PE_per_block;
        CkAssert(instream.good());
        CkAssert(objs_per_block > 0);
        CkAssert(PE_per_block > 0);
        locations.resize(objs_per_block);
        for (int i = 0; i < objs_per_block; i++)
        {
          locations[i] = 0;
          CkAssert(instream.good());
          instream >> locations[i];
          CkAssert(locations[i] < PE_per_block);
        }
        state = loaded_found;
        return true;
      }
    }
    else
    {
      DEBUG(("[%d] ConfigurableRRMap has already been loaded\n", CkMyPe()));
      return state == loaded_found;
    }
  }
};

CkpvDeclare(ConfigurableRRMapLoader, myConfigRRMapState);

void _initConfigurableRRMap()
{
  CkpvInitialize(ConfigurableRRMapLoader, myConfigRRMapState);
}

/// Try to load the command line arguments for ConfigurableRRMap
bool haveConfigurableRRMap()
{
  DEBUG(("haveConfigurableRRMap()\n"));
  ConfigurableRRMapLoader& loader = CkpvAccess(myConfigRRMapState);
  return loader.haveConfiguration();
}

class ConfigurableRRMap : public RRMap
{
public:
  ConfigurableRRMap(void) { DEBC((AA "Creating ConfigurableRRMap\n" AB)); }
  ConfigurableRRMap(CkMigrateMessage* m) : RRMap(m) {}

  void populateInitial(int arrayHdl, CkArrayOptions& options, void* ctorMsg, CkArray* mgr)
  {
    CkArrayIndex end = options.getEnd();
    if (end.dimension == 0)
    {
      CkFreeMsg(ctorMsg);
      return;
    }
    if (!haveConfigurableRRMap())
      CkAbort("ConfigurableRRMap needs the option +ConfigurableRRMap \"<objects per "
              "block> <PEs per block> <PE of each object within its block>\"\n");
    ConfigurableRRMapLoader& loader = CkpvAccess(myConfigRRMapState);
    int thisPe = CkMyPe();
    int maxIndex = end.data()[0];
    DEBUG(("[%d] ConfigurableRRMap: index=%d,%d,%d\n", CkMyPe(), (int)end.data()[0],
           (int)end.data()[1], (int)end.data()[2]));

    if (end.dimension != 1)
    {
      CkAbort("ConfigurableRRMap only supports dimension 1!");
    }

    for (int index = 0; index < maxIndex; index++)
    {
      CkArrayIndex1D idx(index);

      int cyclic_block = index / loader.objs_per_block;
      int cyclic_local = index % loader.objs_per_block;
      int l = loader.locations[cyclic_local];
      int PE = (cyclic_block * loader.PE_per_block + l) % CkNumPes();

      DEBUG(("[%d] ConfigurableRRMap: index=%d is located on PE %d l=%d\n", CkMyPe(),
             (int)index, (int)PE, l));

      if (PE == thisPe)
        mgr->insertInitial(idx, CkCopyMsg(&ctorMsg));
    }
    //        CKARRAYMAP_POPULATE_INITIAL(PE == thisPe);

    CkFreeMsg(ctorMsg);
  }
};

CkpvStaticDeclare(double*, rem);

class arrInfo
{
private:
  CkArrayIndex _nelems;
  std::vector<int> _map;

public:
  arrInfo() {}
  arrInfo(const CkArrayIndex& n, int* _speeds)
      : _nelems(n), _map(_nelems.getCombinedCount())
  {
    distrib(_speeds);
  }
  ~arrInfo() {}
  int getMap(const CkArrayIndex& i);
  void distrib(int* speeds);
  void pup(PUP::er& p)
  {
    p | _nelems;
    p | _map;
  }
};

static int cmp(const void* first, const void* second)
{
  int fi = *((const int*)first);
  int si = *((const int*)second);
  return ((CkpvAccess(rem)[fi] == CkpvAccess(rem)[si])
              ? 0
              : ((CkpvAccess(rem)[fi] < CkpvAccess(rem)[si]) ? 1 : (-1)));
}

void arrInfo::distrib(int* speeds)
{
  int _nelemsCount = _nelems.getCombinedCount();
  double total = 0.0;
  int npes = CkNumPes();
  int i, j, k;
  for (i = 0; i < npes; i++) total += (double)speeds[i];
  std::vector<double> nspeeds(npes);
  for (i = 0; i < npes; i++) nspeeds[i] = (double)speeds[i] / total;
  std::vector<int> cp(npes);
  for (i = 0; i < npes; i++) cp[i] = (int)(nspeeds[i] * _nelemsCount);
  int nr = 0;
  for (i = 0; i < npes; i++) nr += cp[i];
  nr = _nelemsCount - nr;
  if (nr != 0)
  {
    CkpvAccess(rem) = new double[npes];
    for (i = 0; i < npes; i++)
      CkpvAccess(rem)[i] = (double)_nelemsCount * nspeeds[i] - cp[i];
    std::vector<int> pes(npes);
    for (i = 0; i < npes; i++) pes[i] = i;
    qsort(pes.data(), npes, sizeof(int), cmp);
    for (i = 0; i < nr; i++) cp[pes[i]]++;
    delete[] CkpvAccess(rem);
  }
  k = 0;
  for (i = 0; i < npes; i++)
  {
    for (j = 0; j < cp[i]; j++) _map[k++] = i;
  }
}

// -1 (no PE) for a 1D index past the initial size and for any index of an array
// created empty.
int arrInfo::getMap(const CkArrayIndex& i)
{
  const int n = (int)_map.size();
  if (i.dimension == 1)
    return (i.data()[0] >= 0 && i.data()[0] < n) ? _map[i.data()[0]] : -1;
  if (n == 0) return -1;
  return _map[((i.hash() + 739) % 1280107) % n];
}

// Speeds maps processor number to "speed" (some sort of iterations per second counter)
// It is initialized by processor 0.
static std::vector<int> globalSpeeds;

// A PE added by a rescale has speed 1.
static int* speedsNow()
{
  if ((int)globalSpeeds.size() < CkNumPes()) globalSpeeds.resize(CkNumPes(), 1);
  return globalSpeeds.data();
}

#if CMK_USE_PROP_MAP
typedef struct _speedmsg
{
  char hdr[CmiMsgHeaderSizeBytes];
  int node;
  int speed;
} speedMsg;

static void _speedHdlr(void* m)
{
  speedMsg* msg = (speedMsg*)m;
  if (CmiMyRank() == 0)
    for (int pe = 0; pe < CmiNodeSize(msg->node); pe++)
      globalSpeeds[CmiNodeFirst(msg->node) + pe] = msg->speed;
  CmiFree(m);
}

// initnode call
void _propMapInit(void)
{
  globalSpeeds.assign(CkNumPes(), 1);
  int hdlr = CkRegisterHandler(_speedHdlr);
  CmiPrintf("[%d]Measuring processor speed for prop. mapping...\n", CkMyPe());
  int s = LBManager::ProcessorSpeed();
  speedMsg msg;
  CmiSetHandler(&msg, hdlr);
  msg.node = CkMyNode();
  msg.speed = s;
  CmiSyncBroadcastAllAndFree(sizeof(msg), &msg);
  for (int i = 0; i < CkNumNodes(); i++) CmiDeliverSpecificMsg(hdlr);
}
#else
void _propMapInit(void)
{
  globalSpeeds.assign(CkNumPes(), 1);
}
#endif
/**
 * A proportional map object-- tries to map more objects to
 * faster processors and fewer to slower processors.  Also
 * attempts to ensure good locality by mapping nearby elements
 * together.
 */
class PropMap : public CkArrayMap
{
private:
  CkPupPtrVec<arrInfo> arrs;

public:
  PropMap(void)
  {
    CkpvInitialize(double*, rem);
    DEBC((AA "Creating PropMap\n" AB));
  }
  PropMap(CkMigrateMessage* m) { CkpvInitialize(double*, rem); }
  int registerArray(const CkArrayIndex& numElements, CkArrayID aid)
  {
    int idx = arrs.size();
    arrs.resize(idx + 1);
    arrs[idx] = new arrInfo(numElements, speedsNow());
    return idx;
  }
  void unregisterArray(int idx) { arrs[idx].destroy(); }
  int procNum(int arrayHdl, const CkArrayIndex& i) { return arrs[arrayHdl]->getMap(i); }
  void pup(PUP::er& p)
  {
    int oldNumPes = -1;
    if (p.isPacking())
    {
      oldNumPes = CkNumPes();
    }
    p | oldNumPes;
    p | arrs;
    if (p.isUnpacking() && oldNumPes != CkNumPes())
    {
      for (int idx = 0; idx < arrs.length(); ++idx)
      {
        arrs[idx]->distrib(speedsNow());
      }
    }
  }
};

class CkMapsInit : public Chare
{
public:
  CkMapsInit(CkArgMsg* msg)
  {
    //_defaultArrayMapID = CProxy_HilbertArrayMap::ckNew();
    _defaultArrayMapID = CProxy_DefaultArrayMap::ckNew();
    _fastArrayMapID = CProxy_FastArrayMap::ckNew();
    delete msg;
  }

  CkMapsInit(CkMigrateMessage* m) {}
};

// given an envelope of a Charm msg, find the recipient object pointer
CkMigratable* CkArrayMessageObjectPtr(envelope* env)
{
  if (env->getMsgtype() != ForArrayEltMsg)
    return NULL;  // not an array msg

  ///@todo: Delegate this to the array manager which can then deal with ForArrayEltMsg
  CkArray* mgr = CProxy_CkArray(env->getArrayMgr()).ckLocalBranch();
  return mgr ? mgr->lookup(ck::ObjID(env->getRecipientID()).getElementID()) : NULL;
}

/****************************** Out-of-Core support ********************/

#if CMK_OUT_OF_CORE
CooPrefetchManager CkArrayElementPrefetcher;
CkpvDeclare(int, CkSaveRestorePrefetch);

/**
 * Return the out-of-core objid (from CooRegisterObject)
 * that this Converse message will access.  If the message
 * will not access an object, return -1.
 */
int CkArrayPrefetch_msg2ObjId(void* msg)
{
  envelope* env = (envelope*)msg;
  CkMigratable* elt = CkArrayMessageObjectPtr(env);
  return elt ? elt->prefetchObjID : -1;
}

/**
 * Write this object (registered with RegisterObject)
 * to this writable file.
 */
void CkArrayPrefetch_writeToSwap(FILE* swapfile, void* objptr)
{
  CkMigratable* elt = (CkMigratable*)objptr;

  // Save the element's data to disk:
  PUP::toDisk p(swapfile);
  elt->virtual_pup(p);

  // Call the element's destructor in-place (so pointer doesn't change)
  CkpvAccess(CkSaveRestorePrefetch) = 1;
  elt->~CkMigratable();  //< because destructor is virtual, destroys user class too.
  CkpvAccess(CkSaveRestorePrefetch) = 0;
}

/**
 * Read this object (registered with RegisterObject)
 * from this readable file.
 */
void CkArrayPrefetch_readFromSwap(FILE* swapfile, void* objptr)
{
  CkMigratable* elt = (CkMigratable*)objptr;
  // Call the element's migration constructor in-place
  CkpvAccess(CkSaveRestorePrefetch) = 1;
  int ctorIdx = _chareTable[elt->thisChareType]->migCtor;
  elt->myRec->invokeEntry(elt, (CkMigrateMessage*)0, ctorIdx, true);
  CkpvAccess(CkSaveRestorePrefetch) = 0;

  // Restore the element's data from disk:
  PUP::fromDisk p(swapfile);
  elt->virtual_pup(p);
}

static void _CkMigratable_prefetchInit(void)
{
  CkpvExtern(int, CkSaveRestorePrefetch);
  CkpvAccess(CkSaveRestorePrefetch) = 0;
  CkArrayElementPrefetcher.msg2ObjId = CkArrayPrefetch_msg2ObjId;
  CkArrayElementPrefetcher.writeToSwap = CkArrayPrefetch_writeToSwap;
  CkArrayElementPrefetcher.readFromSwap = CkArrayPrefetch_readFromSwap;
  CooRegisterManager(&CkArrayElementPrefetcher, _charmHandlerIdx);
}
#endif

/****************************** CkMigratable ***************************/
/**
 * This tiny class is used to convey information to the
 * newly created CkMigratable object when its constructor is called.
 */

CkpvDeclare(CkMigratable_initInfo, mig_initInfo);

#if CMK_LBDB_ON
// Moves CkLocRec::recvMigrate posted to this PE's queue under +LBAsync and not
// taken yet, by the sequence number their message carries. See recvMigrate.
struct LBPostedMove
{
  CkGroupID mgrGid;
  CmiUInt8 id;
  int toPe;
};
typedef std::map<CmiUInt8, LBPostedMove> LBPostedMoves;
CkpvStaticDeclare(LBPostedMoves, lbPostedMoves);
CkpvStaticDeclare(CmiUInt8, lbPostedMoveSeq);
#endif

void _CkMigratable_initInfoInit(void)
{
  CkpvInitialize(CkMigratable_initInfo, mig_initInfo);
#if CMK_LBDB_ON
  CkpvInitialize(LBPostedMoves, lbPostedMoves);
  CkpvInitialize(CmiUInt8, lbPostedMoveSeq);
  CkpvAccess(lbPostedMoveSeq) = 0;
#endif
#if CMK_OUT_OF_CORE
  _CkMigratable_prefetchInit();
#endif
}

void CkMigratable::commonInit(void)
{
  CkMigratable_initInfo& i = CkpvAccess(mig_initInfo);
#if CMK_OUT_OF_CORE
  isInCore = true;
  if (CkpvAccess(CkSaveRestorePrefetch))
    return;            /* Just restoring from disk--don't touch object */
  prefetchObjID = -1;  // Unregistered
#endif
  myRec = i.locRec;
  thisIndexMax = myRec->getIndex();
  thisChareType = i.chareType;
  usesAtSync = false;
  usesAutoMeasure = true;
  barrierRegistered = false;

  local_state = OFF;
  prev_load = 0.0;
  can_reset = false;
  lbStepPending = false;
  lbJoinWaited = false;
  waitParked = false;
  lbWaitEpoch = 0;
  lbResumedEpoch = -1;
  lbMeasurementClosed = false;
  lbStepSeen = 0;
  lbIterNo = 0;
  lbStepBlocked = false;
  lbStepBlockedWait = 1;
  resumeParked = false;
  atsync_iteration = -1;
  metaLBArrivalEpoch = -1;
  metaLBAhead = false;
  metaLBAheadStopped = false;

#if CMK_LBDB_ON
  // Join whatever step this PE has already been asked for rather than trying
  // to start it: an element created (or arriving) mid-step would otherwise
  // reach the barrier for an epoch whose local barrier has already fired.
  lbStepSeen = CkpvAccess(_lbStepRequested);
#endif
}

CkMigratable::CkMigratable(void)
{
  DEBC((AA "In CkMigratable constructor\n" AB));
  commonInit();
#if CMK_LBDB_ON
  // A new element counts as resumed at every step its PE has resumed: a
  // resume in progress here (an insertion from another element's
  // ResumeFromSync) skips it, as does a PE still in that step if the element
  // moves there (ResumeFromSyncHelper).
  lbResumedEpoch = myRec->getLBMgr()->resumeEpoch();
  // A new element starts at its PE's sample index on the wall-time path, a
  // count of this resume epoch, which a move carries with lbResumedEpoch
  // (metaLBJoinOnUnpack). Under the GPU trigger it joins its PE's sample
  // stream at its first sample (sampleMetaLBLoad): joining records the index
  // it will first contribute to, which is true only of the instant it is done.
  if (_lb_args.metaLbOn() && !_lb_args.metaLbGpuTrigger())
  {
    atsync_iteration = myRec->getMetaBalancer()->get_iteration();
    myRec->getMetaBalancer()->AdjustCountForNewContributor(atsync_iteration);
    myRec->getMetaBalancer()->NoteObjectArrived();
  }
#endif
}
// An arrival or a restored element: its MetaBalancer count is placed once it
// is unpacked (metaLBJoinOnUnpack), when usesAtSync is known.
CkMigratable::CkMigratable(CkMigrateMessage* m) : Chare(m) { commonInit(); }

int CkMigratable::ckGetChareType(void) const { return thisChareType; }

void CkMigratable::pup(PUP::er& p)
{
  DEBM((AA "In CkMigratable::pup %s\n" AB, idx2str(thisIndexMax)));
  Chare::pup(p);
  p | thisIndexMax;
  p | usesAtSync;
  p | can_reset;
  p | usesAutoMeasure;

#if CMK_LBDB_ON
  bool readyMigrate = false;
  if (p.isPacking())
    readyMigrate = myRec->isReadyMigrate();
  p | readyMigrate;
  if (p.isUnpacking())
    myRec->ReadyMigrate(readyMigrate);
#endif

  int epoch = -1;
  // Only pup epoch when migrating. Will result in problems if pup'd when
  // checkpointing since it will not match the value of the freshly inited barrier
  // upon restart
  if (usesAtSync && p.isMigration())
  {
    if (p.isPacking())
    {
      epoch = (*ldBarrierHandle)->epoch;
    }
    p | epoch;
    // +LBAsync wait state. An element can be stopped in AtSyncWait() at the
    // moment the step it is waiting on moves it, and the destination has to be
    // able to finish that wait -- see lbCheckWaitRelease. Not checkpointed, for
    // the same reason the barrier epoch is not: it describes a step in flight.
    p | lbStepPending;
    p | lbJoinWaited;
    p | waitParked;
    p | lbWaitEpoch;
    p | lbResumedEpoch;
    p | atsync_iteration;
    p | metaLBAheadStopped;
    p | lbMeasurementClosed;
    p | lbStepSeen;
    p | lbIterNo;
    p | lbStepBlocked;
    p | lbStepBlockedWait;
    if (p.isUnpacking()) lbSetMeasurementClosed(lbMeasurementClosed);
  }

  if (p.isUnpacking())
  {
#if CMK_LBDB_ON
    metaLBJoinOnUnpack(p.isMigration());
#endif
    ckFinishConstruction(epoch);
  }
}

#if CMK_LBDB_ON
// Places an unpacked element in this PE's MetaBalancer sample count
// (doc/internals/async-lb.md, "MetaBalancer: where an element starts"). An
// AtSync element that migrated keeps the count it carried if it comes from
// this PE's resume epoch; any other element starts at this PE's index.
void CkMigratable::metaLBJoinOnUnpack(bool migrated)
{
#if CMK_OUT_OF_CORE
  if (CkpvAccess(CkSaveRestorePrefetch)) return;
#endif
  if (!_lb_args.metaLbOn()) return;
  MetaBalancer* mlb = myRec->getMetaBalancer();
  if (_lb_args.metaLbGpuTrigger())
  {
    // Joins this PE's sample stream at its first sample, as a new element does.
    atsync_iteration = -1;
    return;
  }
  if (!usesAtSync || !migrated)
  {
    atsync_iteration = mlb->get_iteration();
    mlb->AdjustCountForNewContributor(atsync_iteration);
    mlb->NoteObjectArrived();
    return;
  }
  const int carried = std::max(lbResumedEpoch, 0);
  const int here = myRec->getLBMgr()->resumeEpoch();
  metaLBArrivalEpoch = here;
  if (carried == here)
  {
    mlb->AdjustCountForNewContributor(atsync_iteration);
  }
  else if (carried < here)
  {
    // Counted in a step this PE has finished: it starts this epoch's count, in
    // this epoch, which is the epoch its next move carries.
    atsync_iteration = -1;
    lbResumedEpoch = here;
  }
  else
  {
    // This PE has not resumed the step the element has: credited at that
    // resume (ResumeFromSyncHelper).
    metaLBAhead = true;
  }
  mlb->NoteObjectArrived();
}
#endif

void CkMigratable::lbSetMeasurementClosed(bool closed)
{
  lbMeasurementClosed = closed;
#if CMK_LBDB_ON
  myRec->getLBMgr()->SetObjJoinedStep(myRec->getLdHandle(), closed);
#if CMK_CUDA
  // PE-local: an arrival must overwrite both a missing exclusion on its new PE
  // and a stale one on a PE it is returning to.
  if (closed)
    hapiCuptiObjectJoinedStep(myRec->getLdHandle());
  else
    hapiCuptiObjectResumed(myRec->getLdHandle());
#endif
#endif
}

void CkMigratable::ckDestroy(void) {}
void CkMigratable::ckAboutToMigrate(void) {}
void CkMigratable::ckJustMigrated(void) {}
void CkMigratable::ckJustRestored(void) {}

CkMigratable::~CkMigratable()
{
  // The barrier's resume loop (CkSyncBarrier::resumeClients) may be walking this
  // element's client; CkExit's scheduler never returns to that loop.
  if (resumeFromSyncDepth > 0 && !_ckInCkExit())
    ::CkAbort("An element of %s was migrated or destroyed synchronously while its own "
              "ResumeFromSync was running [combo M129]: by ckMigrate, ckEmigrate or ckDestroy, by a "
              "language binding's migrate or delete in its resume hook, or by a waiting move that an "
              "inline entry method or a scheduler call made there let go. Delete it there with a "
              "message, thisProxy[thisIndex].ckDestroy() or ckDestroyLater(), and move it from a later "
              "entry method (manual, \"Load Balancing Chare Arrays\").",
              _chareTable[thisChareType]->name);
  myRec->noteElementDeleted(this);
  DEBC((AA "In CkMigratable::~CkMigratable %s\n" AB, idx2str(thisIndexMax)));
#if CMK_OUT_OF_CORE
  isInCore = false;
  if (CkpvAccess(CkSaveRestorePrefetch))
    return; /* Just saving to disk--don't deregister anything. */
  /* We're really leaving or dying-- unregister from the ooc system*/
  if (prefetchObjID != -1)
  {
    CooDeregisterObject(prefetchObjID);
    prefetchObjID = -1;
  }
#endif
#if CMK_LBDB_ON
  if (barrierRegistered)
  {
    DEBL((AA "Removing barrier for element %s\n" AB, idx2str(thisIndexMax)));
    if (usesAtSync)
      myRec->getSyncBarrier()->removeClient(ldBarrierHandle);
  }

  // Under the GPU trigger atsync_iteration == -1 means this element never
  // joined its PE's sample stream, so no sample is waiting on it. An element
  // still ahead of this PE was never credited here. An in-memory rollback
  // removes every element and then restarts the wall-time stream
  // (MetaBalancer::flushStates): closing indices here would contribute across
  // that flush.
  if (_lb_args.metaLbOn() && !metaLBAhead &&
      (!_lb_args.metaLbGpuTrigger() || atsync_iteration != -1) &&
      (_lb_args.metaLbGpuTrigger() || !CkInRestarting()))
  {
    myRec->getMetaBalancer()->AdjustCountForDeadContributor(atsync_iteration);
  }
  if (_lb_args.metaLbOn()) myRec->getMetaBalancer()->NoteDeparture();
#endif
  myRec->destroy(); /* Attempt to delete myRec if it's no longer in use */
  // To detect use-after-delete
  thisIndexMax.nInts = 0;
  thisIndexMax.dimension = 0;
}

void CkMigratable::CkAbort(const char* format, ...) const
{
  char newmsg[256];
  va_list args;
  va_start(args, format);
  vsnprintf(newmsg, sizeof(newmsg), format, args);
  va_end(args);

  ::CkAbort("CkMigratable '%s' aborting: %s", _chareTable[thisChareType]->name, newmsg);
}

void CkMigratable::ResumeFromSync(void) {}

void CkMigratable::UserSetLBLoad()
{
  CkAbort("::UserSetLBLoad() not defined for this array element!\n");
}

double CkMigratable::predictLBLoad(double measuredLoad) { return measuredLoad; }

#if CMK_LBDB_ON  // For load balancing:
// user can call this helper function to set obj load (for model-based lb)
// An element with usesAutoMeasure false keeps the load it sets; lbStepLoad
// puts it into the PE's statistics.
void CkMigratable::setObjTime(double cputime)
{
  if (usesAutoMeasure)
    myRec->setObjTime(cputime);
  else
    modelLoad = cputime;
}
double CkMigratable::getObjTime() { return usesAutoMeasure ? myRec->getObjTime() : modelLoad; }
void CkMigratable::setObjGPUTime(double gputime) { myRec->setObjGPUTime(gputime); }
double CkMigratable::getObjGPUTime() { return myRec->getObjGPUTime(); }

#  if CMK_LB_USER_DATA
/**
 * Use this method to set user specified data to the lbdatabase.
 *
 * Eg usage:
 * In the application code,
 *   void *data = getObjUserData(CkpvAccess(_lb_obj_index));
 *   *(int *) data = val;
 *
 * In the loadbalancer or wherever this data is used do
 *   for (int i = 0; i < stats->n_objs; i++ ) {
 *     LDObjData &odata = stats->objData[i];
 *     int* udata = (int *) odata.getUserData(CkpvAccess(_lb_obj_index));
 *   }
 *
 * For a complete example look at tests/charm++/load_balancing/lb_userdata_test/
 */
void* CkMigratable::getObjUserData(int idx) { return myRec->getObjUserData(idx); }
#  endif

void CkMigratable::clearMetaLBData()
{
  //  if (can_reset) {
  local_state = OFF;
  // The GPU trigger's sample stream runs free across balancing steps: every
  // PE completes every sample index in order. Resetting the counter here would
  // make this element contribute again to indices its PE has already closed.
  if (!_lb_args.metaLbGpuTrigger()) atsync_iteration = -1;
  metaLBAhead = false;
  metaLBAheadStopped = false;
  prev_load = 0.0;
  can_reset = false;
  //  }
}

void CkMigratable::recvLBPeriod(void* data)
{
  if (_lb_args.metaLbGpuTrigger())
  {
    // The GPU trigger schedules on lbIterNo, not on a predicted period, so
    // none of the state machine below applies. This is the agreed count
    // arriving: an element stopped at the tentative floor either joins now,
    // or is let go to keep iterating up to the count.
    if (!lbStepBlocked) return;
    lbStepBlocked = false;
    const int agreed = *((int*)data);
    if (lbIterNo >= agreed)
    {
      // Joined as the AtSyncStart that returned Blocked would have joined it,
      // with the waitForMigration the application passed there.
      if (_lb_args.lbAsync())
      {
        // Joining never stops an element under +LBAsync, and its AtSyncStart
        // already returned, so it is handed back to the application here; it
        // owes AtSyncWait to the step (AtSyncStepInFlight).
        lbJoinStep(lbStepBlockedWait);
        ckResumeFromSync(this);
      }
      else
      {
        // Stopped, as in AtSyncWait, so the step's resume hands it back --
        // set before the join, which can finish the step inside the call.
        waitParked = true;
        lbJoinStep(lbStepBlockedWait);
      }
    }
    else
    {
      ckResumeFromSync(this);
    }
    return;
  }
  if (atsync_iteration < 0)
  {
    return;
  }
  int lb_period = *((int*)data);
  DEBAD(("\t[obj %s] Received the LB Period %d current iter %d state %d on PE %d\n",
         idx2str(thisIndexMax), lb_period, atsync_iteration, local_state, CkMyPe()));

  bool is_tentative;
  if (local_state == LOAD_BALANCE)
  {
    CkAssert(lb_period == myRec->getMetaBalancer()->getPredictedLBPeriod(is_tentative));
    return;
  }

  if (local_state == PAUSE)
  {
    if (atsync_iteration < lb_period)
    {
      local_state = DECIDED;
      ckResumeFromSync(this);
      return;
    }
    local_state = LOAD_BALANCE;

    can_reset = true;
    return;
  }
  local_state = DECIDED;
}

// MetaBalancer joins the step for every element of the PE. For an element its
// AtSyncStart stopped (Blocked: PAUSE or LOAD_BALANCE) the join is recorded as
// lbJoinStep records it, so that a move of this element that lands on a PE
// which has already resumed the step hands it back there (lbCheckWaitRelease):
// without it such an AtSync(0) arrival waits for good, and a TCharm thread
// keeps the resume it owes. An element still running -- it arrived after this
// PE closed the period's last index -- is only counted at the barrier; its next
// AtSyncStart returns Blocked as before.
void CkMigratable::metaLBCallLB()
{
  if (!usesAtSync) return;
  if (local_state == PAUSE || local_state == LOAD_BALANCE)
  {
    // Stopped since AtSyncStart, so the step's resume hands it back -- set
    // before the join, which can finish the step inside the call.
    waitParked = true;
    lbStepPending = true;
    // The max never changes the value here: MetaLBCallLBOnChares joins only on
    // a PE with no step in flight that is not past PE 0's resume epoch, and an
    // element whose lbResumedEpoch is above its PE's is ahead (metaLBAhead),
    // not in PAUSE or LOAD_BALANCE. It keeps lbJoinStep's rule.
    lbWaitEpoch = std::max(myRec->getLBMgr()->resumeEpoch(), lbResumedEpoch);
    if (_lb_args.lbAsync()) lbSetMeasurementClosed(true);
  }
  myRec->getLBMgr()->AtLocalBarrier(ldBarrierHandle);
}

void CkMigratable::ckFinishConstruction(int epoch)
{
  //	if ((!usesAtSync) || barrierRegistered) return;
  if (usesAtSync && _lb_args.lbperiod() != -1.0)
    CkAbort("You must use AtSync or Periodic LB separately!\n");

  if (barrierRegistered)
    return;
  DEBL((AA "Registering barrier client for %s\n" AB, idx2str(thisIndexMax)));
  if (usesAtSync)
  {
    ldBarrierHandle = myRec->getSyncBarrier()->addClient(
        this, [=]() { this->ResumeFromSyncHelper(); }, epoch);
  }
  barrierRegistered = true;
}

// The unsplit call: the two halves, back to back, so there is one way to join
// a balancing step. Code that wants to overlap its own work with the step calls
// the halves itself and puts that work between them; written that way it is
// correct with or without +LBAsync, and the flag only decides whether the work
// in between actually overlaps the step.
void CkMigratable::AtSync(int waitForMigration)
{
  // Blocked means the element is stopped and must not run -- so it must not
  // wait either. It is handed back through ResumeFromSync, which is exactly
  // what an unsplit caller is already waiting for.
  if (lbStart(waitForMigration, false) == AtSyncStatus::Blocked) return;
  AtSyncWait();
}

CkMigratable::AtSyncStatus CkMigratable::AtSyncStart(int waitForMigration)
{
  return lbStart(waitForMigration, true);
}

// What the load balancer needs to know about this element besides its load:
// the user-provided load of a model-based element and its serialized size.
void CkMigratable::recordLBSizes()
{
  // model-based load balancing, ask user to provide cpu load
  if (usesAutoMeasure == false)
    UserSetLBLoad();

  if (_lb_psizer_on || _lb_args.metaLbOn())
  {
    PUP::sizer ps(PUP::er::IS_MIGRATION);
    CkPupScope scope(ckGetChareType());
    this->virtual_pup(ps);
    if (_lb_psizer_on)
      setPupSize(ps.size());
#if CMK_GPU
    // Device bytes are reported separately and exactly: a balancer weighing a
    // migration against free device memory needs the real figure, and pupSize
    // is an encoded approximation tuned for host state.
    setGPUPupSize(ps.gpu_size());
#endif
    if (_lb_args.metaLbOn())
      myRec->getMetaBalancer()->SetCharePupSize(ps.size());
  }
}

// Fold this element's load since its last sample into the local MetaBalancer.
// Once every element on this PE has done so for a sample index, the PE
// contributes it. Nothing here is collective and nothing blocks.
void CkMigratable::sampleMetaLBLoad()
{
  if (atsync_iteration == -1)
  {
    can_reset = false;
    local_state = OFF;
    prev_load = 0.0;
    if (_lb_args.metaLbGpuTrigger())
    {
      // Join the stream where this PE is now. AdjustCountForNewContributor
      // credits the samples still open here, which are exactly the ones this
      // element skips -- so they can complete without it -- and the one it
      // is about to open is the first it owes.
      atsync_iteration = myRec->getMetaBalancer()->get_iteration();
      myRec->getMetaBalancer()->AdjustCountForNewContributor(atsync_iteration);
    }
  }

  atsync_iteration++;
  // CkPrintf("[pe %s] atsync_iter %d && predicted period %d state: %d\n",
  //    idx2str(thisIndexMax), atsync_iteration,
  //    myRec->getMetaBalancer()->getPredictedLBPeriod(), local_state);
  double tmp = prev_load;
  prev_load = myRec->getObjTime();
  double current_load = prev_load - tmp;

  // If the load for the chares are based on certain model, then set the
  // current_load to be whatever is the obj load.
  if (!usesAutoMeasure)
  {
    current_load = modelLoad;
  }

  // A step's ClearLoads can fall inside a sample window, restarting the object
  // timer below the reading this element last took.
  if (current_load < 0.0) current_load = 0.0;

  // Counted in a step this PE has not resumed yet: nothing to add here.
  if (metaLBAhead) return;

  if (atsync_iteration <= myRec->getMetaBalancer()->get_finished_iteration())
  {
    // An element that migrated here in this epoch: this PE closed the index
    // without it, and its source let it go (~CkMigratable).
    if (metaLBArrivalEpoch == myRec->getLBMgr()->resumeEpoch()) return;
    CkPrintf("[%d:%s] Error!! Contributing to iter %d < current iter %d\n", CkMyPe(),
             idx2str(thisIndexMax), atsync_iteration,
             myRec->getMetaBalancer()->get_finished_iteration());
    CkAbort("Not contributing to the right iteration\n");
  }

  if (atsync_iteration != 0)
  {
    myRec->getMetaBalancer()->AddLoad(atsync_iteration, current_load);
  }
}

// Contribute this element's load to MetaBalancer without joining anything.
// Called every few iterations: on CUDA it is the expensive half (the PE's
// sample builds the process's GPU loads once per sample index).
void CkMigratable::AtSyncSample()
{
  if (!usesAtSync)
    CkAbort(
        "You must set usesAtSync=true in your array element constructor to use "
        "AtSyncSample!\n");
  // No balancer is listening, or MetaBalancer is off and nothing consumes the
  // sample: a no-op, so applications can call it unconditionally.
  if (!_lb_args.metaLbOn() || !myRec->getSyncBarrier()->hasReceivers()) return;

  ckFinishConstruction();
  recordLBSizes();
  sampleMetaLBLoad();
}

bool CkMigratable::AtSyncPending() const
{
  if (!usesAtSync || !myRec->getSyncBarrier()->hasReceivers()) return false;
  // Without MetaBalancer every AtSyncStart joins a step, so one is always due.
  if (!_lb_args.metaLbOn()) return true;
  if (_lb_args.metaLbGpuTrigger())
  {
    // A step is agreed, and this element's next AtSyncStart is the one it was
    // agreed for: a step can be requested many iterations before its count.
    if (CkpvAccess(_lbStepRequested) <= lbStepSeen) return false;
    const int agreed = CkpvAccess(_lbStepPeriod);
    // While the count is being agreed, the next AtSyncStart stops at the
    // tentative floor (Blocked), and from there the element can be joined to
    // the step without returning to the application: it has to be ready then.
    if (agreed == 0) return lbIterNo + 1 >= CkpvAccess(_lbStepTentative);
    return lbIterNo + 1 >= agreed;
  }
  // Ahead of this PE, an element stops only at the ring's last index (lbStart).
  if (metaLBAhead) return atsync_iteration + 1 >= MetaBalancer::SampleRingSize() - 1;
  bool is_tentative;
  return atsync_iteration + 1 >=
         myRec->getMetaBalancer()->getPredictedLBPeriod(is_tentative);
}

// Join a load balancing step if one is due: AtSyncStart (split) and the first
// half of AtSync. See the header for the contract.
//
// Nothing resumes the element from this half, in either mode: AtSyncWait() is
// the single point a joined step is handed back, and it resumes inline when
// there was no step to wait for. That is what lets one code path serve both.
CkMigratable::AtSyncStatus CkMigratable::lbStart(int waitForMigration, bool split)
{
  if (!usesAtSync)
    CkAbort(
        "You must set usesAtSync=true in your array element constructor to use "
        "AtSync!\n");
  // No balancer is listening; AtSyncWait() resumes the element inline.
  if (!myRec->getSyncBarrier()->hasReceivers()) return AtSyncStatus::Continue;

  // One step at a time, per element, under the split barrier. Joining again
  // would pass the barrier twice for one element and could fire the next
  // step's barrier before this step's migrations had even been released.
  //
  // The unsplit AtSync keeps its old meaning: an element still receives
  // messages while it waits, and one that calls AtSync again before the step's
  // resume joins the next step, the barrier counting each call. The step that
  // is in flight resumes it through its stop in AtSyncWait, and the next one
  // through ResumeFromSyncHelper's resume of an element that did not stop --
  // once per step, as before.
  if (lbStepPending && split)
    CkAbort(
        "AtSyncStart() called while the load balancing step this element started "
        "is still in flight. Every AtSyncStart() must be followed by an "
        "AtSyncWait() before the next one.\n");

  if (_lb_args.metaLbOn() && _lb_args.metaLbGpuTrigger())
  {
    // The application calls this on a fixed cadence, so this counter is the
    // clock every element agrees on. It advances on every call, including the
    // calls with no step to join, or the counts drift apart.
    ++lbIterNo;
    myRec->getMetaBalancer()->reportStartNo(lbIterNo);

    if (CkpvAccess(_lbStepRequested) <= lbStepSeen) return AtSyncStatus::Continue;

    const int agreed = CkpvAccess(_lbStepPeriod);
    if (agreed == 0)
    {
      // A step has been called for but its count is still being agreed. Run
      // up to the tentative floor and stop there. Stopping is the mechanism:
      // it bounds how far any element can get before the count is settled, so
      // the agreed count is one no element has passed.
      if (lbIterNo < CkpvAccess(_lbStepTentative)) return AtSyncStatus::Continue;
      lbStepBlocked = true;
      lbStepBlockedWait = waitForMigration;
      return AtSyncStatus::Blocked;
    }
    if (lbIterNo < agreed) return AtSyncStatus::Continue;
    lbJoinStep(waitForMigration);
    return AtSyncStatus::Started;
  }

  if (_lb_args.metaLbOn())
  {
    // MetaBalancer picks a step from a predicted period, and the element joins
    // the barrier separately, through metaLBCallLB(), once the decision
    // reaches it. So this half only records where the element is, never joins,
    // and the element is stopped until that decision arrives.
    myRec->AsyncMigrate(!waitForMigration);
    lbJoinWaited = waitForMigration != 0;  // for the join in metaLBCallLB
    if (waitForMigration) ReadyMigrate(true);
    ckFinishConstruction();
    recordLBSizes();
    sampleMetaLBLoad();
    // This PE has not resumed the step the element has: its period is the
    // finished step's. The count is credited at that resume over the PE's
    // ring of sample slots, so the element stops at the ring's last index and
    // that resume hands it back (ResumeFromSyncHelper).
    if (metaLBAhead)
    {
      if (atsync_iteration < MetaBalancer::SampleRingSize() - 1) return AtSyncStatus::Continue;
      local_state = OFF;
      metaLBAheadStopped = true;
      return AtSyncStatus::Blocked;
    }

    bool is_tentative;
    if (atsync_iteration <
        myRec->getMetaBalancer()->getPredictedLBPeriod(is_tentative))
      return AtSyncStatus::Continue;

    if (!is_tentative && local_state == DECIDED)
    {
      DEBAD(("[%d:%s] Went to load balance iter %d\n", CkMyPe(), idx2str(thisIndexMax),
             atsync_iteration));
      local_state = LOAD_BALANCE;
      can_reset = true;
    }
    else
    {
      DEBAD(("[%d:%s] Went to pause state iter %d\n", CkMyPe(), idx2str(thisIndexMax),
             atsync_iteration));
      local_state = PAUSE;
    }
    return AtSyncStatus::Blocked;
  }

  // With MetaBalancer off there is nothing to decide for us, so every call
  // joins a step and the application's own cadence is the trigger.
  lbJoinStep(waitForMigration);
  return AtSyncStatus::Started;
}

// The tail of a step join.
void CkMigratable::lbJoinStep(int waitForMigration)
{
  if (_lb_args.metaLbOn()) lbStepSeen = CkpvAccess(_lbStepRequested);
  myRec->AsyncMigrate(!waitForMigration);
  lbJoinWaited = waitForMigration != 0;
  // Migratable straight away, in both modes. An element that keeps running
  // under +LBAsync can still be moved at any entry-method boundary, because
  // making its own state safe to pack is its pup's job: only the application
  // knows which of its streams to settle. Holding the move until AtSyncWait
  // instead would mean an element never overlaps its own migration with its
  // own iterations, which is most of the point of the split. An application
  // whose pup is valid only at certain points narrows the window with
  // ReadyMigrate(false); AtSyncWait() opens it again.
  if (waitForMigration)
    ReadyMigrate(true);
  ckFinishConstruction();
  DEBL((AA "Element %s joining LB step\n" AB, idx2str(thisIndexMax)));
  recordLBSizes();

  // Under +LBAsync this element's measurement window closes here, at its own
  // join -- not at the barrier, and not PE-wide. It keeps running until the
  // step is handed back to it, and that work belongs to the next round:
  // billing it here would inflate the measured load of whichever elements
  // joined earliest, so the strategy would see a different imbalance than a
  // synchronous run of the same work. Reopened when the step is handed back.
  // Under the barrier a joined element waits, and its measurement is left as
  // it always was.
  if (_lb_args.lbAsync()) lbSetMeasurementClosed(true);

  local_state = LOAD_BALANCE;
  can_reset = true;
  lbStepPending = true;
  // An element handed a step back on a PE that has resumed it, and moved to
  // one that has not, waits past the step it has already had: this PE's
  // resume of that step is not the resume of the step it joins now.
  lbWaitEpoch = std::max(myRec->getLBMgr()->resumeEpoch(), lbResumedEpoch);
  // Last: if this completes the PE's barrier and no balancer has anything to
  // do, the step can finish inside this call (ResumeFromSyncHelper).
  myRec->getLBMgr()->AtLocalBarrier(ldBarrierHandle);
}

// The blocking half of the split. See the header for the contract.
void CkMigratable::AtSyncWait()
{
  if (!usesAtSync)
    CkAbort(
        "You must set usesAtSync=true in your array element constructor to use "
        "AtSyncWait!\n");
  if (!lbStepPending)
  {
    // No step joined, or the step is already over: hand the element back now,
    // and the element's measurement window opens again here.
    lbSetMeasurementClosed(false);
    ckResumeFromSync(this);
    return;
  }
  waitParked = true;
  // For a step joined with waitForMigration, the stop is by definition a point
  // the application has declared safe, so readiness is asserted again here. An
  // application that narrows its safe window with ReadyMigrate(false) -- which
  // it must if its pup is valid only at certain points -- would otherwise leave
  // a move buffered in nextPe with nothing left to run it: invokeEntry calls
  // checkBufferedMigration when this element's entry method returns, which is
  // where such a move departs. A step joined with AtSyncStart(0) leaves
  // readiness to the application, as AtSync(0) always has (TCharm moves its
  // thread only where it calls allow_migrate).
  if (!myRec->isAsyncMigrate()) ReadyMigrate(true);
}

// An element that joined a step and was then moved by it can arrive at its
// destination after that PE resumed its clients, so nothing there would ever
// call it back. Nothing holds a destination's resume for an asynchronous
// arrival (AtSync(0), AtSyncStart(0)), with or without +LBAsync, and under
// +LBAsync nothing holds it for any arrival on a PE whose own share of the step
// is done. Every PE resumes each step once, in every mode -- at a step resumed
// together (the default, or a rescale step) from one global reduction, otherwise
// (under +LBNoSyncResume) each PE when its share is done -- so LBManager::resumeEpoch() counts the same
// steps on every PE, and comparing the destination's against the one the
// element joined at settles it.
void CkMigratable::lbCheckWaitRelease()
{
  // Stopped at the ring limit while ahead of its PE (lbStart), then moved to a
  // PE it is not ahead of: handed back here, as that PE's resume would have.
  if (metaLBAheadStopped && !metaLBAhead)
  {
    metaLBAheadStopped = false;
    ckResumeFromSync(this);
    return;
  }
  if (!lbStepPending) return;
  if (myRec->getLBMgr()->resumeEpoch() <= lbWaitEpoch) return;

  lbStepPending = false;
  lbResumedEpoch = myRec->getLBMgr()->resumeEpoch();
  // MetaBalancer's state needs no reset here: an element that arrived from the
  // step this PE has resumed starts this PE's epoch at -1 (metaLBJoinOnUnpack),
  // and one whose move was dropped or put back was reset by the resume that
  // skipped it (ResumeFromSyncHelper).
  if (!waitParked) return;  // AtSyncWait() will find the step over
  waitParked = false;
  DEBL((AA "Element %s released after migrating into a resumed PE\n" AB,
        idx2str(thisIndexMax)));
  lbSetMeasurementClosed(false);
  ckResumeFromSync(this);
}

void CkMigratable::ReadyMigrate(bool ready)
{
  // an owner's migration window stays open from AtSync to ResumeFromSync (Kale's decision Q63)
  if (!ready && lbStepPending && lbJoinWaited && myRec->persistent != nullptr) CkPersistentReadyMigrateOff(this);
  myRec->ReadyMigrate(ready);
}

void CkMigratable::ResumeFromSyncHelper()
{
  DEBL((AA "Element %s resuming from sync\n" AB, idx2str(thisIndexMax)));

  // This PE resumes the step the element had already resumed on the PE it
  // came from: its count belongs to this epoch, and it was handed back there.
  if (metaLBAhead && lbResumedEpoch >= myRec->getLBMgr()->resumeEpoch())
  {
    metaLBAhead = false;
    myRec->getMetaBalancer()->AdjustCountForNewContributor(atsync_iteration);
    if (metaLBAheadStopped)
    {
      metaLBAheadStopped = false;
      ckResumeFromSync(this);
    }
    return;
  }
  // This resume is for a step this element has not joined: it joined a later
  // one, on a PE that had already resumed this step, and was then moved here
  // (by a move the application made, or one an earlier step ordered that ran
  // late); or it had this step handed back on the PE it left and joined the
  // next one here before this resume (lbWaitEpoch is at least lbResumedEpoch).
  // It keeps waiting for the resume of the step it joined.
  if (lbStepPending && lbWaitEpoch >= myRec->getLBMgr()->resumeEpoch()) return;
  // This step was handed back to this element already, on the PE it then left
  // (a TCharm thread's own move at allow_migrate, or one the application
  // made), and it arrived here while this PE was still in the same step; or it
  // was created during this resume (an insertion from another element's
  // ResumeFromSync), or on a PE that had resumed this step. Under wall-time
  // MetaLB such an arrival is ahead (above), and a new element's count is
  // already of this epoch and is kept.
  if (!lbStepPending && !waitParked &&
      lbResumedEpoch >= myRec->getLBMgr()->resumeEpoch())
    return;
  // The element's MetaBalancer state is reset with its PE's, also for the
  // return below: one skipped for its waiting move is not reset by the
  // hand-back if the move is dropped or put back (lbCheckWaitRelease), and a
  // move made later carries the reset count (metaLBJoinOnUnpack); the source's
  // destructor then finds no stale index to retire
  // (AdjustCountForDeadContributor).
  if (_lb_args.metaLbOn()) clearMetaLBData();
  // A move this step ordered is still waiting for the element's migration
  // holds. Handed back here, the element would run on, and could join the next
  // step, before a move made for a stopped element left. It stays joined and is
  // handed back where it lands: by that PE's resume, or on arrival if that PE
  // has resumed (lbCheckWaitRelease). An AtSync(0) move is the element's own
  // to make after the resume, and is not held.
  if (lbStepPending && myRec->orderedMoveWaiting()) return;
  lbResumedEpoch = myRec->getLBMgr()->resumeEpoch();

  // The step this element joined is over, in either mode -- AtSyncStart()
  // refuses to begin another while this is set.
  const bool joined = lbStepPending;
  lbStepPending = false;
  if (waitParked)
  {
    waitParked = false;
  }
  else if (joined)
  {
    // Joined, but not stopped in AtSyncWait() yet: under +LBAsync the element
    // kept running, and under either mode the step can finish inside the
    // AtSyncStart() call that completed this PE's barrier. AtSyncWait() finds
    // the step over and hands the element back itself, so resuming it here
    // too would resume it twice.
    return;
  }
  // Stopped: in AtSyncWait(), or by an AtSyncStart() that returned Blocked
  // and was then joined (recvLBPeriod, metaLBCallLB). Neither joined nor
  // stopped: the later of two steps an unsplit AtSync() joined before the
  // first resumed (see lbStart), resumed once for it as before.

  // Handed back: this element's measurement window opens again.
  lbSetMeasurementClosed(false);

  // Its zero-copy pup data still arriving: the arrival hands it back
  // (processAfterActiveRgetsCompleted), once for any number of such resumes
  if (myRec->getLocMgr()->bufferedActiveRgetMsgs.count(ckGetID()) != 0)
    resumeParked = true;
  else
    ckResumeFromSync(this);
}

void CkMigratable::resumeIfParked()
{
  if (!resumeParked) return;
  resumeParked = false;
  ckResumeFromSync(this);
}

void CkMigratable::setMigratable(int migratable) { myRec->setMigratable(migratable); }

void CkMigratable::setPupSize(size_t obj_pup_size) { myRec->setPupSize(obj_pup_size); }

void CkMigratable::setGPUPupSize(size_t obj_gpu_pup_size)
{
#if CMK_GPU
  myRec->setGPUPupSize(obj_gpu_pup_size);
#endif
}

#else
void CkMigratable::setObjTime(double cputime) {}
double CkMigratable::getObjTime() { return 0.0; }
void CkMigratable::setObjGPUTime(double gputime) {}
double CkMigratable::getObjGPUTime() { return 0.0; }

#  if CMK_LB_USER_DATA
void* CkMigratable::getObjUserData(int idx) { return NULL; }
#  endif
#endif

// With or without load balancing: the listener Chare::CkAddThreadListeners adds
// puts the element back on the running-object stack when its thread resumes, so
// calls that name the current object (CkPostBuffer) work after a suspend.
void CkMigratable::CkAddThreadListeners(CthThread tid, void* msg)
{
  Chare::CkAddThreadListeners(tid, msg);
  CthSetThreadID(tid, thisIndexMax.data()[0], thisIndexMax.data()[1],
                 thisIndexMax.data()[2]);
}

/************************** Location Records: *********************************/

/*----------------- Local:
Matches up the array index with the local index, an
interfaces with the load balancer on behalf of the
represented array elements.
*/
CkLocRec::CkLocRec(CkLocMgr* mgr, bool fromMigration, bool ignoreArrival,
                   const CkArrayIndex& idx_, CmiUInt8 id_)
    : myLocMgr(mgr), idx(idx_), id(id_), life(0), running(false)
{
#if CMK_LBDB_ON
  DEBL((AA "Registering element %s with load balancer\n" AB, idx2str(idx)));
  nextPe = -1;
  asyncMigrate = false;
  lbOrderedMigrate = false;
  readyMigrate = true;
  syncBarrier = CkSyncBarrier::object();
  lbmgr = mgr->getLBMgr();
  if (_lb_args.metaLbOn())
    the_metalb = mgr->getMetaBalancer();
  ldHandle = lbmgr->RegisterObj(mgr->getOMHandle(), mgr->lbObjID(id_), (void*)this, 1);
  if (fromMigration)
  {
    DEBL((AA "Element %s migrated in\n" AB, idx2str(idx)));
    if (!ignoreArrival)
    {
      lbmgr->Migrated(ldHandle, true);
      // load balancer should ignore this objects movement
      //  AsyncMigrate(true);
    }
  }
#endif
}
static void holdRecordReleased();
static void holdWaitBegins(CkLocRec* rec);
static void holdWaitEnds(CkLocRec* rec);

CkLocRec::~CkLocRec()
{
  for (InvokeFrame* f = frames; f != nullptr; f = f->next) f->recDeleted = true;
  if (persistent != nullptr) CkPersistentRecGone(this);
  CkPostRecGone(this);
  if (migrationHolds > 0) holdRecordReleased();
  // a deferred migration that will now never be made (no resume message was
  // posted for it) is no longer in progress for a disk checkpoint
  if (pendingMigrateTo != -1)
  {
    CkMigrationFinished();
    holdWaitEnds(this);
  }
#if CMK_LBDB_ON
  // an arrival still held for acknowledgements: the balancer counts it
  if (arrivalReportHeld) reportHeldArrival();
  // A move a balancer ordered that will now never be made (emigrate consumes
  // the order): retired in its step's ledger, or its destination is told to
  // stop waiting for it, as for an element that died before the decision
  // reached it (LBDatabase::Migrate returning 0). Else the step never resumes.
  dropOrderedMove("element destroyed");
  stopTiming();
  DEBL((AA "Unregistering element %s from load balancer\n" AB, idx2str(idx)));
  lbmgr->UnregisterObj(ldHandle);
#endif
}
// An arrival held for the persistent family (CkArrayElementMigrateMessage::
// persistentArrival) goes to the balancer, and its move ledger's ack to the
// source, as immigrate does for any other.
void CkLocRec::reportHeldArrival()
{
  if (CkHeldArrival* h = takeHeldArrival())
  {
    h->report();
    delete h;
  }
}
CkHeldArrival* CkLocRec::takeHeldArrival()
{
  if (!arrivalReportHeld) return nullptr;
  arrivalReportHeld = false;
  auto* h = new CkHeldArrival;
#if CMK_LBDB_ON
  h->lbmgr = lbmgr;
#endif
  h->locMgr = myLocMgr->ckGetGroupID().idx;
  h->id = id;
  h->ledgerSrcPe = heldLedgerSrcPe;
  h->ledgerStep = heldLedgerStep;
  heldLedgerSrcPe = -1;
  return h;
}
// LBManager::Migrated does not read the object's handle, which may be gone.
void CkHeldArrival::report()
{
#if CMK_LBDB_ON
  lbmgr->Migrated(LDObjHandle(), true);
  if (ledgerSrcPe >= 0) CProxy_LBManager(_lbmgr)[ledgerSrcPe].ledgerRetire(locMgr, id, ledgerStep);
#endif
}

#if CMK_LBDB_ON
void CkLocRec::dropOrderedMove(const char* why)
{
#if CMK_GPU
  ckClearPendingPack(this);
#endif
  if (lbLedgerStep >= 0)
    lbmgr->ledgerRetireLocal(myLocMgr->ckGetGroupID().idx, getID(), why);
  else if (lbOrderedTo >= 0)
    lbmgr->OrderedMoveDropped(lbOrderedTo, !lbOrderedAsync, lbOrderedBy);
  lbLedgerStep = -1;
  lbOrderedTo = -1;
  // A later migrateMe of this element is not an arrival the balancer counts.
  lbOrderedMigrate = false;
}
#endif

// Per PE: the records with migration holds (the rescale point's vote), and
// the records whose migration waits for holds, with the time the wait began,
// for the warning after +migration_hold_warn_seconds.
struct MigrationHoldPe
{
  long heldRecords = 0;
  struct Wait
  {
    double since;
    double warned;  // when the last line was printed, or -1
  };
  std::unordered_map<CkLocRec*, Wait> waiting;
  bool pollOn = false;
  long warnings = 0;
};
CkpvStaticDeclare(MigrationHoldPe*, _migrationHoldPe);
static double _migrationHoldWarnSeconds = 5;

void CkMigrationHoldInit(char** argv)
{
  CkpvInitialize(MigrationHoldPe*, _migrationHoldPe);
  CkpvAccess(_migrationHoldPe) = new MigrationHoldPe;
  double s;
  if (CmiGetArgDoubleDesc(argv, "+migration_hold_warn_seconds", &s,
                          "Seconds before a warning about an array element whose migration waits for its "
                          "migration holds (default 5)") &&
      s > 0)
    _migrationHoldWarnSeconds = s;
}

long CkMigrationHeldRecords() { return CkpvAccess(_migrationHoldPe)->heldRecords; }
long CkMigrationHoldWarnings() { return CkpvAccess(_migrationHoldPe)->warnings; }

static void holdRecordReleased() { CkpvAccess(_migrationHoldPe)->heldRecords--; }

// "Cell(3)": the type of the record's first element, and its index.
static const char* describeHeldRecord(CkLocRec* rec, char* buf, size_t n)
{
  std::vector<CkMigratable*> elts;
  rec->getLocMgr()->migratableList(rec, elts);
  const char* type = elts.empty() ? "array element" : _chareTable[elts[0]->ckGetChareType()]->name;
  const CkArrayIndex& idx = rec->getIndex();
  int len = snprintf(buf, n, "%s(", type);
  for (int i = 0; i < idx.nInts && len < (int)n; i++)
    len += snprintf(buf + len, n - len, i ? ",%d" : "%d", idx.data()[i]);
  if (len < (int)n) snprintf(buf + len, n - len, ")");
  return buf;
}

namespace {
struct LocalElementNamer : public CkLocIterator
{
  long count = 0, buffered = 0;
  char* b;
  size_t n;
  LocalElementNamer(char* b_, size_t n_) : b(b_), n(n_) {}
  void addLocation(CkLocation& loc) override
  {
    CkLocRec* rec = loc.getLocalRecord();
#if CMK_LBDB_ON
    if (rec->orderedMoveBuffered())
    {
      buffered++;
      return;
    }
#endif
    if (count++ > 0) return;
    char who[96];
    describeHeldRecord(rec, who, sizeof(who));
    std::vector<CkMigratable*> elts;
    rec->getLocMgr()->migratableList(rec, elts);
    const int array =
        elts.empty() ? -1 : ((CkGroupID)((ArrayElement*)elts[0])->ckGetArrayID()).idx;
    bool migratable = true;
#if CMK_LBDB_ON
    migratable = rec->getLBMgr()->ObjMigratable(rec->getLdHandle());
#endif
    snprintf(b, n, "%s of array %d on PE %d, which %s", who, array, CkMyPe(),
             migratable ? "the load balancer did not move" : "is not migratable");
  }
};
}  // namespace

long CkLocalElements(char* b, size_t n, long* buffered)
{
  if (n > 0) b[0] = '\0';
  LocalElementNamer namer(b, n);
  const int numGroups = CkpvAccess(_groupIDTable)->size();
  for (int i = 0; i < numGroups; i++)
  {
    IrrGroup* obj = CkpvAccess(_groupTable)->find((*CkpvAccess(_groupIDTable))[i]).getObj();
    if (obj && obj->isLocMgr()) ((CkLocMgr*)obj)->iterate(namer);
  }
  *buffered = namer.buffered;
  return namer.count;
}

static void holdPoll(void*, double);

static void holdPollAfter()
{
  CkpvAccess(_migrationHoldPe)->pollOn = true;
  CcdCallFnAfter(holdPoll, nullptr, std::min(1000.0, 500.0 * _migrationHoldWarnSeconds));
}

// One record's line: the element, its destination, the time waited, its holds
// and the kinds raised since its count last rose from 0 (holdKinds).
static void printHeldRecord(CkLocRec* rec, double waited)
{
  char who[160], kinds[400], entries[200];
  int len = 0;
  kinds[0] = '\0';
  const struct
  {
    CkMigrationHoldKind kind;
    const char* name;
  } names[] = {{CkMigrationHoldKind::DeviceChannel, "device channel operations"},
               {CkMigrationHoldKind::RegionWork, "region or counter work"},
               {CkMigrationHoldKind::PostTransfer, "zero-copy post transfers"}};
  for (const auto& k : names)
  {
    if (!(rec->holdKinds & (unsigned char)k.kind) || len >= (int)sizeof(kinds)) continue;
    len += snprintf(kinds + len, sizeof(kinds) - len, "%s%s", len ? ", " : "", k.name);
    if (k.kind == CkMigrationHoldKind::PostTransfer && len < (int)sizeof(kinds) &&
        CkPostHoldEntries(rec, entries, sizeof(entries)) > 0)
      len += snprintf(kinds + len, sizeof(kinds) - len, " to entry %s", entries);
  }
  bool post = rec->holdKinds & (unsigned char)CkMigrationHoldKind::PostTransfer;
  bool chanSync = false, quiet = false;
#if CMK_LBDB_ON
  // At a quiet step the hold is something still outstanding at CkStartQuietStep
  // (cell M147: a lookup a receiver keeps until its reopen), and the AtSync
  // remedies below do not apply.
  const LBManager* lbm = LBManager::Object();
  quiet = lbm != nullptr && lbm->quietStepInFlight();
  // A balancer's move the step waits for, under synchronized resume: no receiver
  // runs ResumeFromSync before it lands. The step waits for a move in a
  // DistBaseLB move ledger, and for any move but one of an element that joined
  // with AtSync(0) under CentralLB (TreeLB refuses those).
  chanSync = !quiet && (rec->holdKinds & (unsigned char)CkMigrationHoldKind::DeviceChannel) &&
             rec->lbOrderedTo >= 0 && (rec->lbLedgerStep >= 0 || !rec->lbOrderedAsync) &&
             _lb_args.syncResume();
  if (quiet) post = false;
#endif
  CkPrintf("[%d] Warning: the migration of %s to PE %d has waited %.0f s for %d migration hold%s (%s); it "
           "proceeds when they are released%s%s%s\n",
           CkMyPe(), describeHeldRecord(rec, who, sizeof(who)), rec->pendingMigrateTo, waited,
           rec->migrationHolds, rec->migrationHolds == 1 ? "" : "s", kinds[0] ? kinds : "unknown",
           post ? ". Pause zero-copy messages to an element before its AtSync() or migrateMe()" : "",
           chanSync ? ". No PE resumes this step until the move lands, so a receiver that releases "
                      "the channel only in ResumeFromSync() never does; release before AtSync(), or "
                      "run with +LBNoSyncResume"
                    : "",
           quiet ? ". No PE resumes this quiet step until the migration lands: call CkStartQuietStep only "
                   "once nothing is outstanding (every put landed and released, every attach answered, "
                   "every region write landed); at a quiet step a receiver that other elements may attach "
                   "or put to reopens in its pup. +LBNoSyncResume is refused with quiet steps (M140 "
                   "quietNoSyncResume)"
                 : "");
}

// The waits due a line: first after the warning's time, then every
// kHoldWarnEvery seconds. Per poll, a line for each of the kHoldWarnLines
// oldest, and one line for the rest. The poll only prints; it runs while a
// migration waits.
static const double kHoldWarnEvery = 10.0;
static const size_t kHoldWarnLines = 3;
static void holdPoll(void*, double)
{
  MigrationHoldPe& H = *CkpvAccess(_migrationHoldPe);
  H.pollOn = false;
  const double now = CkWallTimer();
  std::vector<std::pair<double, CkLocRec*>> due;  // since, record
  for (auto& w : H.waiting)
  {
    // region and counter work, at a step or (+region_messages) outside one, has
    // its own warning (ckpersistent.C stepHoldPoll)
    if (w.first->holdKinds == (unsigned char)CkMigrationHoldKind::RegionWork) continue;
    if (w.second.warned < 0 ? now - w.second.since < _migrationHoldWarnSeconds
                            : now - w.second.warned < kHoldWarnEvery)
      continue;
    w.second.warned = now;
    due.emplace_back(w.second.since, w.first);
  }
  if (!due.empty())
  {
    H.warnings += due.size();
    const size_t shown = std::min(due.size(), kHoldWarnLines);
    std::partial_sort(due.begin(), due.begin() + shown, due.end());
    for (size_t i = 0; i < shown; i++) printHeldRecord(due[i].second, now - due[i].first);
    if (due.size() > shown)
    {
      double oldest = now;
      for (size_t i = shown; i < due.size(); i++) oldest = std::min(oldest, due[i].first);
      CkPrintf("[%d] Warning: and %zu more migrations wait for migration holds, the longest %.0f s\n", CkMyPe(),
               due.size() - shown, now - oldest);
    }
    fflush(stdout);
  }
  if (!H.waiting.empty()) holdPollAfter();
}

static void holdWaitBegins(CkLocRec* rec)
{
  MigrationHoldPe& H = *CkpvAccess(_migrationHoldPe);
  H.waiting[rec] = MigrationHoldPe::Wait{CkWallTimer(), -1};
  if (!H.pollOn) holdPollAfter();
}

static void holdWaitEnds(CkLocRec* rec) { CkpvAccess(_migrationHoldPe)->waiting.erase(rec); }

#if CMK_LBDB_ON
namespace {
// Counts, and prints the first `lines` of, the records with a balancer-ordered
// move that has not left (lbOrderedTo set).
struct HeldMoveLister : public CkLocIterator
{
  int lines;
  int count = 0;
  int waited = 0;  // not joined with AtSync(0)
  explicit HeldMoveLister(int l) : lines(l) {}
  void addLocation(CkLocation& loc) override
  {
    CkLocRec* rec = loc.getLocalRecord();
    if (rec == nullptr || rec->lbOrderedTo < 0) return;
    if (!rec->lbOrderedAsync) waited++;
    if (count++ >= lines) return;
    char who[160];
    const char* why;
    if (!rec->isReadyMigrate())
      why = "its migration window is closed; it leaves when the element calls ReadyMigrate(true)";
    else if (rec->pendingMigrateTo != -1 || rec->resumePosted)
      why = "it waits for its migration holds";
    else if (rec->bufferedMoveTo() >= 0)
      why = "its window was opened outside an entry method; it leaves after the element's next "
            "entry method";
    else
      why = "its move is queued on this PE";
    CkPrintf("[%d]   %s -> PE %d: %s%s\n", CkMyPe(), describeHeldRecord(rec, who, sizeof(who)),
             rec->lbOrderedTo, why, rec->lbOrderedAsync ? " (joined with AtSync(0))" : "");
  }
};
}  // namespace
#endif

int CkReportHeldLBMoves(int maxLines, int* waited)
{
#if CMK_LBDB_ON
  HeldMoveLister lister(maxLines);
  const int numGroups = CkpvAccess(_groupIDTable)->size();
  for (int i = 0; i < numGroups; i++)
  {
    IrrGroup* obj = CkpvAccess(_groupTable)->find((*CkpvAccess(_groupIDTable))[i]).getObj();
    if (obj && obj->isLocMgr()) ((CkLocMgr*)obj)->iterate(lister);
  }
  if (maxLines > 0 && lister.count > maxLines)
    CkPrintf("[%d]   ... and %d more\n", CkMyPe(), lister.count - maxLines);
  if (waited) *waited = lister.waited;
  return lister.count;
#else
  if (waited) *waited = 0;
  return 0;
#endif
}

void CkLocRec::migrateMe(int toPe)  // Leaving this processor
{
  // This will pack us up, send us off, and delete us
  //	printf("[%d] migrating migrateMe to %d \n",CkMyPe(),toPe);
  myLocMgr->emigrate(this, toPe);
}

// A migration deferred by migration holds, driven again once the last hold is
// released (CkLocRec::noteMigrationRelease).
struct MigrateResumeMsg
{
  char header[CmiMsgHeaderSizeBytes];
  CkGroupID mgrGid;
  CmiUInt8 id;
  CmiUInt8 life;  // the record's life at the post: a record of another life is not its
};
int _migrateResumeHandlerIdx;

extern "C" void _migrateResumeHandler(void* arg)
{
  MigrateResumeMsg* m = (MigrateResumeMsg*)arg;
  CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(m->mgrGid);
  CkLocRec* rec = mgr ? mgr->localRecord(m->id) : NULL;
  // the deferral is over (deferMigration counted it), whatever comes of it
  CkMigrationFinished();
  // An element that migrated or died since the message was posted makes it
  // moot, as does a record of a later life with the same id (a destroy and
  // re-insertion while the message was queued).
  if (rec != NULL && rec->getLife() != m->life) rec = NULL;
  // The message carries no destination: the first one to run after a post
  // takes the record's current request (resumeTo). A later one, or one whose
  // request a later deferred request replaced (deferMigration), finds
  // resumePosted cleared and does nothing more; zero-copy post messages stay
  // kept back then, as a request is still pending.
  if (rec != NULL && !rec->resumePosted) rec = NULL;
  if (rec != NULL)
  {
    // Cleared first: the call deletes the record if the element migrates, and
    // sets pendingMigrateTo again if the migration waits again.
    rec->resumePosted = false;
    const int toPe = rec->resumeTo;
    rec->resumeTo = -1;
    rec->resumeDeferredMigration(toPe);
    // the element stayed and its migration no longer waits: zero-copy post
    // messages kept back meanwhile are delivered
    rec = mgr->localRecord(m->id);
    if (rec != NULL && rec->getLife() == m->life && rec->pendingMigrateTo == -1 && !rec->resumePosted)
      CkPostMigrationResumed(rec);
  }
  CmiFree(m);
  QdProcess(1);  // counted when posted
}

// A migration deferred by migration holds is counted as a migration in progress
// for a disk checkpoint (CkStartCheckpoint waits until none is), from its first
// deferral until the resume message runs (_migrateResumeHandler) or the record
// dies; migrateMe's own count has finished by then (ckEmigrateCounted).
void CkLocRec::deferMigration(int toPe)
{
  if (pendingMigrateTo == -1)
  {
    CkMigrationStarted();
    holdWaitBegins(this);
  }
  pendingMigrateTo = toPe;
  // A later request replaces a pending one: a queued resume message is stale
  // (_migrateResumeHandler), and a move left for the safe point is not made.
  resumePosted = false;
#if CMK_LBDB_ON
  nextPe = -1;
#endif
}

void CkLocRec::replacePendingMigration(int toPe)
{
  if (pendingMigrateTo != -1) pendingMigrateTo = toPe;
  if (resumePosted) resumeTo = toPe;
}

void CkLocRec::requestStay()
{
#if CMK_LBDB_ON
  // A balancer's move still to be made is dropped if the stay replaces a
  // request: that move or one that replaced it (under +LBAsync, also one made
  // before the posted move runs). The step goes back to the element in either
  // order: if its PE resumed the step first, when the stay resumes
  // (resumeDeferredMigration); if the PE resumes it later (a step resumed
  // together, or a PE still waiting for other arrivals), from that resume,
  // while the stay may still wait for its holds, and the drop hooks run after
  // ResumeFromSync (ckchannel.md, "The receiving element"). A move left in
  // nextPe kept no step from it (orderedMoveWaiting).
  if (lbOrderedTo >= 0 && (pendingMigrateTo != -1 || resumePosted || nextPe != -1))
    dropOrderedMove("a later request to stay replaced it");
  nextPe = -1;
#endif
  replacePendingMigration(CkMyPe());
}

void CkLocRec::noteMigrationHold(CkMigrationHoldKind kind)
{
  if (migrationHolds++ == 0)
  {
    holdKinds = 0;
    CkpvAccess(_migrationHoldPe)->heldRecords++;
  }
  holdKinds |= (unsigned char)kind;
}

void CkLocRec::noteMigrationRelease()
{
  if (migrationHolds > 0 && --migrationHolds == 0) holdRecordReleased();
  if (migrationHolds == 0 && pendingMigrateTo != -1)
  {
    const int toPe = pendingMigrateTo;
    pendingMigrateTo = -1;
    holdWaitEnds(this);
    // Posted to this PE's queue, never taken inline: the completion that
    // brought the count to zero can run inside the handler that has just
    // queued this element's notification, and migrating here would pack the
    // element before that message is delivered. Counted for quiescence
    // detection, so that quiescence is not detected between the release and
    // the migration it resumes.
    MigrateResumeMsg* m = (MigrateResumeMsg*)CmiAlloc(sizeof(MigrateResumeMsg));
    m->mgrGid = myLocMgr->ckGetGroupID();
    m->id = getID();
    m->life = getLife();
    CmiSetHandler(m, _migrateResumeHandlerIdx);
    QdCreate(1);
    resumeTo = toPe;
    resumePosted = true;  // the ordered move still waits (orderedMoveWaiting)
    CmiPushPE(CmiMyRank(), m);
  }
}

void CkLocRec::resumeDeferredMigration(int toPe)
{
  // A request to stay replaced the deferred one (requestStay): the element
  // stays, as for a balancer's move dropped at its safe point.
  if (toPe == CkMyPe())
  {
    // a hold raised since the post is waited for first, as in the branch below
    if (migrationHolds > 0)
    {
      deferMigration(toPe);
      return;
    }
    if (persistent != nullptr) CkPersistentMigrationDropped(this);
#if CMK_GPU
    CkDeviceChannelsMigrationDropped(this);
#endif
#if CMK_LBDB_ON
    myLocMgr->lbCheckWaitRelease(this);
#endif
    return;
  }
#if CMK_LBDB_ON
  // The application's window for migration still governs: outside it the move
  // waits for its next safe point, as one ordered by the load balancer does.
  if (!readyMigrate)
  {
    // A hold raised since the resume message was posted (a sender that
    // resolved meanwhile was closed again from CkChannel::event) is waited for
    // first, as emigrate waits, so no closing is out when the mark goes below;
    // the last release posts the resume message again and the window is
    // checked again.
    if (migrationHolds > 0)
    {
      deferMigration(toPe);
      return;
    }
    nextPe = toPe;
#if CMK_GPU
    ckClearPendingPack(this);  // a safe-point move is not in the floor
#endif
    // Not made now, as for a drop at the safe point: the element's channels
    // are no longer closing for it (the next emigrate marks them again), and
    // the element, which its PE's resume skipped while the move waited
    // (orderedMoveWaiting), gets the step back if that resume has run.
#if CMK_GPU
    CkDeviceChannelsMigrationDropped(this);
#endif
    myLocMgr->lbCheckWaitRelease(this);
    return;
  }
#endif
  myLocMgr->emigrate(this, toPe);  // defers again if a new hold was raised meanwhile
}

#if CMK_LBDB_ON
void CkLocRec::startTiming(int ignore_running)
{
  if (!ignore_running)
    running = true;
  DEBL((AA "Start timing for %s at %.3fs {\n" AB, idx2str(idx), CkWallTimer()));
  lbmgr->ObjectStart(ldHandle);
}
void CkLocRec::stopTiming(int ignore_running)
{
  DEBL((AA "} Stop timing for %s at %.3fs\n" AB, idx2str(idx), CkWallTimer()));
  if (ignore_running || running)
    lbmgr->ObjectStop(ldHandle);
  if (!ignore_running)
    running = false;
}
void CkLocRec::setObjTime(double cputime) { lbmgr->EstObjLoad(ldHandle, cputime); }
double CkLocRec::getObjTime()
{
  LBRealType walltime, cputime;
  lbmgr->GetObjLoad(ldHandle, walltime, cputime);
  return walltime;
}
void CkLocRec::setObjGPUTime(double gputime)
{
#if CMK_GPU
  lbmgr->EstObjGPULoad(ldHandle, gputime);
#endif
}
double CkLocRec::getObjGPUTime()
{
#if CMK_GPU
  LBRealType gputime;
  lbmgr->GetObjGPULoad(ldHandle, gputime);
  return gputime;
#else
  return 0.0;
#endif
}
#  if CMK_LB_USER_DATA
void* CkLocRec::getObjUserData(int idx) { return lbmgr->GetDBObjUserData(ldHandle, idx); }
#  endif
#endif

// Attempt to destroy this record. If the location manager is done with the
// record (because all array elements were destroyed) then it will be deleted.
void CkLocRec::destroy(void) { myLocMgr->reclaim(this); }

/****************************************************************************/

#if CMK_ERROR_CHECKING && CMK_LBDB_ON
// A delivery to migratable element elt during its PE's quiet step: true for the
// runtime's own messages of the step's migrations (cells M143 quietRegions,
// M147 quietCkChannel). A region write or channel put still in flight at the
// call aborts with its own text.
static bool quietStepTraffic(void* msg, int epIdx, const char* elt)
{
  if (CkPersistentQuietEntry(epIdx, elt)) return true;
#  if CMK_GPU
  if (CkDeviceChannelQuietEntry(epIdx, msg, elt)) return true;
#  endif
  return false;
}
#endif

bool CkLocRec::invokeEntry(CkMigratable* obj, void* msg, int epIdx, bool doFree)
{
  DEBS((AA "   Invoking entry %d on element %s\n" AB, epIdx, idx2str(idx)));
#if CMK_ERROR_CHECKING && CMK_LBDB_ON
  // The program promised that no migratable element runs an entry method from
  // its CkStartQuietStep until the step's done callback. The migration
  // constructor of an element arriving at the step is not one.
  if (lbmgr->quietStepInFlight() && epIdx != _chareTable[_entryTable[epIdx]->chareIdx]->migCtor &&
      lbmgr->getLBDB()->LbObj(ldHandle)->ObjData().migratable && !quietStepTraffic(msg, epIdx, idx2str(idx)))
    CkAbort("Entry method %s delivered to migratable array element %s on PE %d during a quiet "
            "step: from CkStartQuietStep until its done callback, the program must not send to "
            "migratable array elements, or have anything for one still in flight at the call (a "
            "message, a counter's action, a done callback)\n",
            _entryTable[epIdx]->name, idx2str(idx), CkMyPe());
#endif
  // Records a deletion during the call: of the record (~CkLocRec), or of the
  // element alone (~CkMigratable), whose record lives on when an element of
  // another bound array remains. obj may be unconstructed (a constructor call).
  InvokeFrame frame;
  frame.obj = obj;
  frame.next = frames;
  frames = &frame;

#if CMK_TRACE_ENABLED
  if (msg)
  { /* Tracing: */
    envelope* env = UsrToEnv(msg);
    //	CkPrintf("ckLocation.C beginExecuteDetailed %d %d
    //\n",env->getEvent(),env->getsetArraySrcPe());
    if (_entryTable[epIdx]->traceEnabled)
    {
      CmiObjId projID = idx.getProjectionID();
      _TRACE_SET_OBJECT(myLocMgr->ckGetGroupID().idx, id);
      _TRACE_BEGIN_EXECUTE_DETAILED(env->getEvent(), ForChareMsg, epIdx, env->getSrcPe(),
                                    env->getTotalsize(), &projID, obj);
      if (_entryTable[epIdx]->appWork)
        _TRACE_BEGIN_APPWORK();
    }
  }
#endif

  if (doFree)
    CkDeliverMessageFree(epIdx, msg, obj);
  else /* !doFree */
    CkDeliverMessageReadonly(epIdx, msg, obj);

#if CMK_TRACE_ENABLED
  if (msg)
  { /* Tracing: */
    if (_entryTable[epIdx]->traceEnabled)
    {
      if (_entryTable[epIdx]->appWork)
        _TRACE_END_APPWORK();
      _TRACE_END_EXECUTE();
      _TRACE_CLEAR_OBJECT();
    }
  }
#endif
#if CMK_LBDB_ON
  if (!frame.recDeleted)
    checkBufferedMigration();  // check if should migrate
#endif
  if (frame.recDeleted) return false;
  // Unlink from wherever it is: calls made from threads need not end in the
  // order they began.
  InvokeFrame** f = &frames;
  while (*f != &frame) f = &(*f)->next;
  *f = frame.next;
  return !frame.objDeleted;
}

void CkLocRec::noteElementDeleted(CkMigratable* el)
{
  for (InvokeFrame* f = frames; f != nullptr; f = f->next)
    if (f->obj == el) f->objDeleted = true;
}

#if CMK_LBDB_ON

void CkLocRec::staticMetaLBResumeWaitingChares(LDObjHandle h, int lb_ideal_period)
{
  CkLocRec* el = (CkLocRec*)(LBManager::Object()->GetObjUserData(h));
  DEBL((AA "MetaBalancer wants to resume waiting chare %s\n" AB, idx2str(el->idx)));
  el->myLocMgr->informLBPeriod(el, lb_ideal_period);
}

void CkLocRec::staticMetaLBCallLBOnChares(LDObjHandle h)
{
  CkLocRec* el = (CkLocRec*)(LBManager::Object()->GetObjUserData(h));
  DEBL((AA "MetaBalancer wants to call LoadBalance on chare %s\n" AB, idx2str(el->idx)));
  el->myLocMgr->metaLBCallLB(el);
}

void CkLocRec::staticMigrate(LDObjHandle h, int dest)
{
  CkLocRec* el = (CkLocRec*)(LBManager::Object()->GetObjUserData(h));
  DEBL((AA "Load balancer wants to migrate %s to %d\n" AB, idx2str(el->idx), dest));
  el->recvMigrate(dest);
}

extern int _lbDeferredMoveHandlerIdx;

// Under +LBAsync a balancer's moves are not executed inline.
//
// A strategy's decision loop hands every move of the step to recvMigrate in one
// go, and each one used to pack, send and destroy its element right there: all
// of a PE's moves back to back on the scheduler thread, with the application's
// messages waiting behind them. With the application stopped at the barrier
// that costs nothing extra; under the split barrier it is the one part of the
// step that does not overlap the application. So each move is posted to this
// PE's own scheduler queue instead and runs after the work already queued.
// The handler takes the element by identity, not by record pointer: the record
// can die between the post and the handler.
struct LBDeferredMoveMsg
{
  char header[CmiMsgHeaderSizeBytes];
  CmiUInt8 seq;  // key in lbPostedMoves
};

void CkLocRec::recvMigrate(int toPe)
{
  lbOrderedMigrate = true;  // only these arrivals count towards the balancer's step
  lbOrderedTo = toPe;
  lbOrderedAsync = asyncMigrate;
  lbOrderedBy = lbmgr->currentLB();
  // The one point every move a balancer orders passes through, before any
  // deferral (the readyMigrate buffer, the +LBAsync post, migration
  // holds). If a step is recording its moves, enter this one in its ledger and
  // tag the record so emigrate can tell the destination whom to ack.
  const int step = lbmgr->ledgerRecord(myLocMgr->ckGetGroupID().idx, getID(), toPe);
  if (step >= 0) lbLedgerStep = step;
#if CMK_GPU
  // Its payload is owed from here until it is packed: the admission check
  // keeps it free on this device. Not a move left for the element's next safe
  // point, which the application decides (checkBufferedMigration).
  if (readyMigrate) ckNotePendingPack(this);
#endif
  // we are in the mode of delaying actual migration
  // till readyMigrate()
  if (readyMigrate)
  {
    if (_lb_args.lbAsync())
    {
      // Entered in this PE's table of posted moves, which LBManager::
      // ResumeClients empties (CkTakePostedLBMoves) before it resumes the
      // step: a move this step ordered leaves before the step is handed back
      // on its source, however the scheduler orders the posted message against
      // the resume. Counted as a migration in progress until its message has
      // run, for a disk checkpoint (CkMigrationStarted) and for quiescence
      // detection (QdCreate), neither of which would otherwise see it.
      const CmiUInt8 seq = ++CkpvAccess(lbPostedMoveSeq);
      CkpvAccess(lbPostedMoves)[seq] = LBPostedMove{myLocMgr->ckGetGroupID(), getID(), toPe};
      LBDeferredMoveMsg* m = (LBDeferredMoveMsg*)CmiAlloc(sizeof(LBDeferredMoveMsg));
      m->seq = seq;
      CmiSetHandler(m, _lbDeferredMoveHandlerIdx);
      CkMigrationStarted();
      QdCreate(1);
      CmiPushPE(CmiMyRank(), m);
      return;
    }
    migrateMe(toPe);
  }
  else
  {
    nextPe = toPe;
    replacePendingMigration(toPe);
  }
}

// The posted move, from the scheduler. The application's window still
// governs: an element that closed it since the post (ReadyMigrate(false))
// keeps the move buffered for its next safe point, as recvMigrate does.
void CkLocRec::takeDeferredMove(int toPe)
{
  if (!readyMigrate)
  {
    nextPe = toPe;
    replacePendingMigration(toPe);
#if CMK_GPU
    ckClearPendingPack(this);  // a safe-point move is not in the floor
#endif
    return;
  }
  migrateMe(toPe);
}

void CkLocRec::AsyncMigrate(bool use)
{
  asyncMigrate = use;
  lbmgr->UseAsyncMigrate(ldHandle, use);
}

bool CkLocRec::checkBufferedMigration()
{
  // we don't migrate in user's code when calling ReadyMigrate(true)
  // we postphone the action to here until we exit from the user code.
  if (readyMigrate && nextPe != -1)
  {
    int toPe = nextPe;
    nextPe = -1;
#if CMK_GPU
    lbMoveAtSafePoint = true;  // emigrate drops it if the device has no room
#endif
    // don't migrate inside the object call
    migrateMe(toPe);
    // don't do anything
    return true;
  }
  return false;
}

int CkLocRec::MigrateToPe()
{
  int pe = nextPe;
  nextPe = -1;
  return pe;
}

void CkLocRec::setMigratable(int migratable)
{
  if (migratable)
    lbmgr->Migratable(ldHandle);
  else
    lbmgr->NonMigratable(ldHandle);
}

void CkLocRec::setPupSize(size_t obj_pup_size)
{
  lbmgr->setPupSize(ldHandle, obj_pup_size);
}

void CkLocRec::setGPUPupSize(size_t obj_gpu_pup_size)
{
#if CMK_GPU
  lbmgr->setGPUPupSize(ldHandle, obj_gpu_pup_size);
  lbGpuPupSize = obj_gpu_pup_size;
#endif
}

#endif

#if CMK_LBDB_ON
// Take one posted move. An element that moved or died since the post makes it
// moot: a move left to make for an element that died is reported by its
// record's destructor (LBManager::OrderedMoveDropped).
static void lbTakePostedMove(const LBPostedMove& mv)
{
  CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(mv.mgrGid);
  CkLocRec* rec = mgr ? mgr->localRecord(mv.id) : NULL;
  if (rec != NULL) rec->takeDeferredMove(mv.toPe);
}
#endif

#if CMK_GPU && CMK_LBDB_ON
// Balancer moves dropped at their element's safe point on this PE since its
// previous resume (CkLocMgr::emigrate), for +LBDebug.
static thread_local int ckSafePointDrops = 0;
#endif

void CkReportDroppedLBMoves(int step)
{
#if CMK_GPU && CMK_LBDB_ON
  if (ckSafePointDrops > 0 && _lb_args.debug())
    CkPrintf("[%d] memory contract: %d balancer move(s) dropped at their element's "
             "safe point on this PE since its previous resume (resuming step %d)\n",
             CkMyPe(), ckSafePointDrops, step);
  ckSafePointDrops = 0;
#endif
}

// Every move posted on this PE and not taken yet, taken now, in the order they
// were posted. Called by LBManager::ResumeClients before it hands the step back.
void CkTakePostedLBMoves()
{
#if CMK_LBDB_ON
  LBPostedMoves& posted = CkpvAccess(lbPostedMoves);
  while (!posted.empty())
  {
    const LBPostedMove mv = posted.begin()->second;
    posted.erase(posted.begin());
    lbTakePostedMove(mv);
  }
#endif
}

// Registered in init.C whatever the build; only +LBAsync posts to it.
int _lbDeferredMoveHandlerIdx;
extern "C" void _lbDeferredMoveHandler(void* arg)
{
#if CMK_LBDB_ON
  LBDeferredMoveMsg* m = (LBDeferredMoveMsg*)arg;
  LBPostedMoves& posted = CkpvAccess(lbPostedMoves);
  // Gone from the table: the step's resume took it already.
  auto it = posted.find(m->seq);
  if (it != posted.end())
  {
    const LBPostedMove mv = it->second;
    posted.erase(it);
    lbTakePostedMove(mv);
  }
  CkMigrationFinished();
  QdProcess(1);
#endif
  CmiFree(arg);
}

// Call ckDestroy for each record, which deletes the record, and ~CkLocRec()
// removes it from the hash table, which would invalidate an iterator.
void CkLocMgr::flushLocalRecs(void)
{
  CkPostRemovalScope removal;  // a post transfer in flight aborts, naming the in-memory checkpoint rollback
  while (hash.size())
  {
    CkLocRec* rec = hash.begin()->second;
    callMethod(rec, &CkMigratable::ckDestroy);
  }
}

// All records are local records after the 64bit ID update
void CkLocMgr::flushAllRecs(void) { flushLocalRecs(); }

/*************************** Object id layout and tranches **************************/
// One copy per process; written by rank 0 at startup and by the checkpoint restore,
// read by every PE after the node barriers that follow both.
CksvDeclare(ck::objid::Layout, _objidLayout);

namespace ck {
namespace objid {

static int ceilLog2(CmiUInt8 n)
{
  int b = 0;
  while (((CmiUInt8)1 << b) < n) ++b;
  return b;
}

const Layout& getLayout() { return CksvAccess(_objidLayout); }

// The build identity that precedes the readonlies (CkPupROData) makes a
// checkpoint of another build or with other field widths fail before this.
void pupLayout(PUP::er& p)
{
  if (p.isUnpacking())
  {
    Layout restored;
    restored.pup(p);
    CmiLock(CksvAccess(_nodeLock));
    CksvAccess(_objidLayout) = restored;
    CmiUnlock(CksvAccess(_nodeLock));
  }
  else
  {
    Layout current = getLayout();
    current.pup(p);
  }
}

void initLayout(int expandFactor, int trancheLog2Cap)
{
  CksvInitialize(Layout, _objidLayout);
  Layout& l = CksvAccess(_objidLayout);
  if (expandFactor < 1) expandFactor = 1;
  l.expandFactor = expandFactor;
  l.trancheLog2Cap = trancheLog2Cap > 0 ? trancheLog2Cap : 0;
  l.nodesAtLaunch = CkNumNodes();
  int keyBits = ceilLog2((CmiUInt8)CkNumNodes() * (CmiUInt8)expandFactor);
  if (keyBits < 1) keyBits = 1;
  if (keyBits > 24) keyBits = 24;
  l.keyBits = keyBits;
  l.uniqueBits = ObjID::bits::PAYLOAD_BITS - keyBits;
  // A layout too narrow for hashed ids is rejected when the first hashed-kind array
  // asks for a tranche (CkLocMgr::getTranche), not here: a run with only packed
  // arrays never needs the unique bits.
}

static inline CmiUInt8 mix64(CmiUInt8 z)
{
  // splitmix64 finalizer
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

CmiUInt8 indexHashKey(const CkArrayIndex& idx)
{
  CmiUInt8 h = 0x243f6a8885a308d3ULL ^ ((CmiUInt8)idx.nInts << 8) ^ (CmiUInt8)idx.dimension;
  for (int i = 0; i < idx.nInts; ++i)
    h = mix64(h ^ (CmiUInt8)(unsigned int)idx.index[i]);
  h = mix64(h);
  const int keyBits = CksvAccess(_objidLayout).keyBits;
  return h >> (64 - keyBits);
}

// Collection numbers are handed out on PE 0 only (CkCreateArray runs there), so
// plain statics suffice; a restart bumps them past every restored number.
static CmiUInt8 _nextStandardCollection = 1;
static CmiUInt8 _nextWideCollection = ObjID::limits::WIDE_FIRST;
static bool _wideSuggestionPrinted = false;

CmiUInt8 nextCollectionNumber(bool wide)
{
  CkAssert(CkMyPe() == 0);
  if (wide)
  {
    if (_nextWideCollection >= ObjID::limits::WIDE_LIMIT)
      CkAbort("Charm++ ran out of wide-collection numbers: %" PRIu64 " chare arrays with"
              " setWideCollection() have been created (the limit with %d collection"
              " bits; numbers are not reused when an array is destroyed).\n",
              (CmiUInt8)ObjID::limits::WIDE_LIMIT - ObjID::limits::WIDE_FIRST,
              (int)ObjID::bits::WIDE_COLLECTION_BITS);
    return _nextWideCollection++;
  }
  // The wide layout is the way out only where it has the larger range (not in a
  // -DCMK_OBJID_COLLECTION_BITS=29 build).
  const bool wideHasMore = (CmiUInt8)ObjID::limits::WIDE_LIMIT - ObjID::limits::WIDE_FIRST >
                           (CmiUInt8)ObjID::limits::STANDARD_LIMIT - 1;
  if (_nextStandardCollection >= ObjID::limits::STANDARD_LIMIT)
    CkAbort("Charm++ ran out of collection numbers: %" PRIu64 " chare arrays have been"
            " created (the limit with %d collection bits; numbers are not reused when an"
            " array is destroyed). %sRebuild with -DCMK_OBJID_COLLECTION_BITS=N.\n",
            (CmiUInt8)ObjID::limits::STANDARD_LIMIT - 1, (int)ObjID::bits::COLLECTION_BITS,
            wideHasMore ? "Create small bounded arrays with CkArrayOptions::setWideCollection(), or " : "");
  if (wideHasMore && !_wideSuggestionPrinted &&
      _nextStandardCollection >= ObjID::limits::STANDARD_LIMIT / 2)
  {
    _wideSuggestionPrinted = true;
    CkPrintf("Charm++> %" PRIu64 " chare arrays created, half of the %" PRIu64 " that element"
             " ids can name with %d collection bits. A program that creates many small"
             " bounded arrays can create them with CkArrayOptions::setWideCollection()"
             " (%" PRIu64 " collections) instead of rebuilding with"
             " -DCMK_OBJID_COLLECTION_BITS.\n",
             _nextStandardCollection, (CmiUInt8)ObjID::limits::STANDARD_LIMIT - 1,
             (int)ObjID::bits::COLLECTION_BITS,
             (CmiUInt8)ObjID::limits::WIDE_LIMIT - ObjID::limits::WIDE_FIRST);
  }
  return _nextStandardCollection++;
}

void noteRestoredCollection(CmiUInt8 number, bool wide)
{
  if (CkMyPe() != 0) return;
  CmiUInt8& next = wide ? _nextWideCollection : _nextStandardCollection;
  if (number >= next) next = number + 1;
}

}  // namespace objid
}  // namespace ck

// One tranche per process per location manager, shared by the process's PEs.
using TrancheTable = std::unordered_map<int, ck::objid::Tranche*>;
CksvDeclare(TrancheTable*, _objidTranches);

static int floorLog2(CmiUInt8 n)
{
  int b = -1;
  while (n) { ++b; n >>= 1; }
  return b < 0 ? 0 : b;
}

// Size of a process's initial tranche: the lower half of the unique space split
// evenly among the processes present at launch. The upper half is the allocator's
// pool for refills, for every process after a restart and for processes that joined
// in a rescale. +objid_tranche_log2 caps it (and every
// grant) for tests that need to see refills.
static CmiUInt8 initialTrancheSize(const ck::objid::Layout& l)
{
  int shareBits = l.uniqueBits - 1 - ck::objid::ceilLog2((CmiUInt8)_ckRescaleStartCount());
  if (l.trancheLog2Cap > 0 && shareBits > l.trancheLog2Cap) shareBits = l.trancheLog2Cap;
  return shareBits > 0 ? ((CmiUInt8)1 << shareBits) : 1;
}

ck::objid::Tranche* CkLocMgr::getTranche()
{
  if (tranche) return tranche;
  CmiLock(CksvAccess(_nodeLock));
  TrancheTable*& table = CksvAccess(_objidTranches);
  if (table == nullptr) table = new TrancheTable();
  auto itr = table->find(thisgroup.idx);
  if (itr == table->end())
  {
    const ck::objid::Layout& l = ck::objid::getLayout();
    if (l.uniqueBits < 16)
      CkAbort("Object id layout: %d processes x expand factor %d need %d home key bits,"
              " leaving %d unique bits of the %d-bit payload (minimum 16) for chare"
              " array %d, whose index is not packed into ids. Lower +objid_expand,"
              " give the array bounds, or rebuild with fewer"
              " -DCMK_OBJID_COLLECTION_BITS.\n",
              l.nodesAtLaunch, l.expandFactor, l.keyBits, l.uniqueBits,
              (int)ck::ObjID::bits::PAYLOAD_BITS, thisgroup.idx);
    ck::objid::Tranche* t = new ck::objid::Tranche();
    // A process that joined later has no share.
    if (!restoredFromCheckpoint && _ckRescaleStartNode() < _ckRescaleStartCount())
    {
      // A new array: this process's share of the initial region, no message needed.
      const CmiUInt8 size = initialTrancheSize(l);
      const CmiUInt8 begin = (CmiUInt8)_ckRescaleStartNode() * size;
      t->len = size;
      t->cursor.store(begin, std::memory_order_relaxed);
      t->end.store(begin + size, std::memory_order_release);
      t->refillAt.store(begin + size / 2, std::memory_order_relaxed);
    }
    // Restored from a checkpoint: the initial region is spent (the restored ids came
    // from it). Start empty; the first insertion on this process asks the allocator
    // (mintUnique) and is deferred until the grant arrives. Asking here, for every
    // process at every restart, would spend a grant per process per restart whether
    // or not anything is ever inserted.
    itr = table->emplace(thisgroup.idx, t).first;
  }
  tranche = itr->second;
  CmiUnlock(CksvAccess(_nodeLock));
  return tranche;
}

void CkLocMgr::requestTrancheFromAllocator(int wantLog2)
{
  thisProxy[0].requestTranche(CkMyNode(), wantLog2);
}

bool CkLocMgr::mintUnique(CmiUInt8& u)
{
  ck::objid::Tranche* t = getTranche();
  CmiNodeLock lock = CksvAccess(_nodeLock);
  for (;;)
  {
    // Read end before bumping the cursor: a tranche is installed by storing the
    // cursor first and the end (release) second, so a number taken after an end we
    // saw is in that tranche, and a number from an older cursor fails the test and
    // is merely wasted, never reused.
    const CmiUInt8 e = t->end.load(std::memory_order_acquire);
    u = t->cursor.fetch_add(1, std::memory_order_relaxed);
    if (u < e)
    {
      if (u >= t->refillAt.load(std::memory_order_relaxed))
      {
        // Half of the tranche is used: ask for the next one, once.
        bool send = false;
        int want = 0;
        CmiLock(lock);
        if (!t->haveNext && !t->requested)
        {
          t->requested = true;
          send = true;
          want = floorLog2(t->len) + 1;
        }
        t->refillAt.store(~(CmiUInt8)0, std::memory_order_relaxed);
        CmiUnlock(lock);
        if (send) requestTrancheFromAllocator(want);
      }
      return true;
    }
    // Exhausted. Under the lock: swap in the spare if it is here, else make sure a
    // request is in flight and register this PE to be woken by the grant.
    CmiLock(lock);
    if (t->cursor.load(std::memory_order_relaxed) < t->end.load(std::memory_order_relaxed))
    {
      CmiUnlock(lock);  // another PE installed the spare meanwhile
      continue;
    }
    if (t->haveNext)
    {
      t->len = t->nextLen;
      t->haveNext = false;
      t->cursor.store(t->nextBase, std::memory_order_relaxed);
      t->end.store(t->nextBase + t->nextLen, std::memory_order_release);
      t->refillAt.store(t->nextBase + t->nextLen / 2, std::memory_order_relaxed);
      CmiUnlock(lock);
      continue;
    }
    bool send = false;
    int want = 0;
    if (!t->requested)
    {
      t->requested = true;
      send = true;
      // Twice the current tranche; a process with none yet (after a restart) asks
      // for 0, which the allocator reads as "the first grant", whose size it sets
      // from the pool and the process count (requestTranche), and doubles from there.
      want = t->len ? floorLog2(t->len) + 1 : 0;
    }
    if (std::find(t->waitingPes.begin(), t->waitingPes.end(), CkMyPe()) == t->waitingPes.end())
      t->waitingPes.push_back(CkMyPe());
    mintFailedWithoutTranche = (t->len == 0);
    CmiUnlock(lock);
    if (send) requestTrancheFromAllocator(want);
    return false;
  }
}

// PE 0: hand out the next tranche. Sizes are powers of two: what the requester asks
// for (twice its current tranche), at least a floor and at most a cap that leaves
// every process several more grants. The floor is the first grant after a restart
// (the requester asks for 0): 2^FIRST_GRANT_LOG2, or 1/64 of the cap when that is
// smaller, so that a restart on which every process inserts costs the pool at most
// 1/512 of itself (processes x cap/64 = region / 512) however many processes there
// are. The floor must stay well below the cap, or the doubling never takes effect
// and every grant is a fixed fraction of the pool: with the launch share as the
// floor a restart cost 1/8 of the pool and the ninth restart in a chain aborted;
// with a flat 2^16 the same happened from 8192 processes up, where the cap is 2^16
// (Aditya's reviews of #4021). +objid_tranche_log2 caps both for tests.
void CkLocMgr::requestTranche(int node, int wantLog2)
{
  CkAssert(CkMyPe() == 0);
  const ck::objid::Layout& l = ck::objid::getLayout();
  const CmiUInt8 region = (CmiUInt8)1 << (l.uniqueBits - 1);
  int capLog2 = floorLog2(region / (8 * (CmiUInt8)CkNumNodes()));
  if (capLog2 < 0) capLog2 = 0;
  int minLog2 = ck::objid::FIRST_GRANT_LOG2;
  if (minLog2 > capLog2 - 6) minLog2 = capLog2 - 6;
  if (minLog2 < 0) minLog2 = 0;
  if (l.trancheLog2Cap > 0 && capLog2 > l.trancheLog2Cap) capLog2 = l.trancheLog2Cap;
  if (minLog2 > capLog2) minLog2 = capLog2;
  int log2 = wantLog2;
  if (log2 < minLog2) log2 = minLog2;
  if (log2 > capLog2) log2 = capLog2;
  CmiUInt8 len = (CmiUInt8)1 << log2;
  if (allocNext + len > allocEnd) len = allocEnd - allocNext;
  const CmiUInt8 base = allocNext;
  allocNext += len;
  thisProxy[CkNodeFirst(node)].grantTranche(base, len);
}

// Rank 0 of the requesting process: install the spare and wake the PEs that
// deferred insertions while waiting for it.
void CkLocMgr::grantTranche(CmiUInt8 base, CmiUInt8 len)
{
  ck::objid::Tranche* t = getTranche();
  CmiNodeLock lock = CksvAccess(_nodeLock);
  CmiLock(lock);
  if (len == 0)
  {
    CmiUnlock(lock);
    const ck::objid::Layout& l = ck::objid::getLayout();
    CkAbort("Chare array (location manager %d) has used all 2^%d unique element ids"
            " available to it in this run (its index is not packed into ids). Give the"
            " array bounds (CkArrayOptions::setBounds), lower +objid_expand, or rebuild"
            " with fewer -DCMK_OBJID_COLLECTION_BITS.\n",
            thisgroup.idx, l.uniqueBits);
  }
  CkAssert(!t->haveNext);
  CkAssert(base >= t->end.load(std::memory_order_relaxed));
  t->nextBase = base;
  t->nextLen = len;
  t->haveNext = true;
  t->requested = false;
  std::vector<int> wake;
  wake.swap(t->waitingPes);
  CmiUnlock(lock);
  for (int pe : wake) thisProxy[pe].resumeDeferredInsertions();
}

void CkLocMgr::deferInsertion(CkArray* mgr, CkArrayMessage* msg, const CkArrayIndex& idx,
                              const int listenerData[CK_ARRAYLISTENER_MAXLEN],
                              bool homeApproved)
{
  // Once per process (a static shared by its PEs); informational.
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true))
  {
    // From the failed mint, not the tranche now: another PE may have installed the
    // grant since.
    const ck::objid::Layout& l = ck::objid::getLayout();
    if (mintFailedWithoutTranche)
      CkPrintf("Charm++> Note: PE %d deferred an insertion into chare array (location"
               " manager %d): this process's first tranche of element ids after the"
               " restart has not arrived yet. The element is created when it does;"
               " until then ckLocal() is null even for a local insert.\n",
               CkMyPe(), thisgroup.idx);
    else
      CkPrintf("Charm++> Note: PE %d deferred an insertion into chare array (location"
               " manager %d): this process used its tranche of element ids before the"
               " next one arrived. The element is created when it does; until then"
               " ckLocal() is null even for a local insert. Lower +objid_expand (%d) for"
               " larger tranches (initial tranche: %" PRIu64 " ids).\n",
               CkMyPe(), thisgroup.idx, l.expandFactor, initialTrancheSize(l));
  }
  DeferredInsertion d;
  d.mgr = mgr->ckGetGroupID();
  d.msg = msg;
  d.idx = idx;
  for (int i = 0; i < CK_ARRAYLISTENER_MAXLEN; ++i) d.listenerData[i] = listenerData[i];
  d.homeApproved = homeApproved;
  deferredInsertions.push_back(d);
}

void CkLocMgr::resumeDeferredInsertions()
{
  std::vector<DeferredInsertion> work;
  work.swap(deferredInsertions);
  for (DeferredInsertion& d : work)
  {
    CkArray* mgr = static_cast<CkArray*>(CkLocalBranch(d.mgr));
    if (mgr == nullptr)
    {
      // The array was destroyed while the insertion waited for a tranche.
      CkFreeMsg(d.msg);
      continue;
    }
    mgr->insertElement(d.msg, d.idx, d.listenerData, d.homeApproved);
  }
}

/*************************** LocCache **************************/
const CkLocEntry CkLocEntry::nullEntry = CkLocEntry();
void CkLocCache::pup(PUP::er& p)
{
  // Nothing to checkpoint: every location entry is rebuilt after a restart by the
  // restored elements registering with their homes (CkLocMgr::restore/resume), and
  // the manager back-pointer is re-set by CkLocMgr::pup. (The former __FAULT__
  // branch shipped the home's remote entries, encoded against the old PE count.)
}

int CkLocCache::requestLocation(CmiUInt8 id)
{
  ck::objid::LocTable& t = ck::objid::locTable();
  const CmiUInt8 k = key(id);
  // Register before re-reading: a write that lands between this PE's miss and its
  // registration is seen by the re-read; one that lands after takes the bit and
  // wakes this PE. Either way the message is not stranded (section 3.3). A bit left
  // here by a rank that found the location costs it one wake with nothing to do.
  t.registerWaiter(k, CkMyRank());
  const int pe = t.pe(k);
  if (pe != -1) return pe;
  // Whether a request is out is a flag of its own, set by the rank whose re-read
  // found nothing and cleared by the fill. The waiter word cannot tell: a fill
  // between a miss and the registration takes no bits, and the rank that registered
  // first may then find the location and send, leaving the others with their bits
  // set and no request out (section 3.3, found in review).
  if (!t.claimRequest(k))
  {
    if (ck::objid::_objidDiag) t.counters().requestsSkipped++;
    return -1;  // a request of this process is out; its reply wakes every waiter
  }
  const int home = homePe(id);
  // The home's table is this table when the home is in this process: it has no
  // location either, and the write that gives it one wakes the waiters here.
  if (CkNodeOf(home) != CkMyNode())
  {
    if (ck::objid::_objidDiag) t.counters().requestsSent++;
    thisProxy[home].requestLocation(id, CkMyPe());
  }
  return -1;
}

void CkLocCache::requestLocation(CmiUInt8 id, const int peToTell)
{
  if (CkNodeOf(peToTell) == CkMyNode()) return;  // it reads the same table

  const CkLocEntry e = getLocationEntry(id);
  if (e.pe != -1)
  {
    thisProxy[peToTell].updateLocation(e);
    return;
  }
  // No location: the element died or was re-created under a newer id. Answer by
  // index where the index is recoverable (always at the home); else drop, as before.
  CkArrayIndex idx;
  if (mgr && mgr->recoverIndex(id, idx))
    mgr->requestLocation(idx, peToTell);
}

void CkLocCache::updateLocation(const CkLocEntry& newEntry)
{
  if (CkNodeOf(homePe(newEntry.id)) == CkMyNode()) return;
  applyLocation(newEntry, true);
}

void CkLocCache::applyLocation(const CkLocEntry& newEntry, bool byId)
{
  CkAssert(newEntry.pe != -1);
  bool written = false;
  // A received update (W4, received = true) never replaces what a PE of this process
  // wrote about itself. One by id that disagrees with the entry and loses the epoch
  // compare clears it, so the next send asks the home (section 3.5).
  const CmiUInt8 waiters = ck::objid::locTable().update(
      key(newEntry.id), newEntry.pe, newEntry.epoch, false, &written, true, byId);
  if (written)
  {
    notifyListeners(newEntry.id, newEntry.pe);
    wakeRanks(waiters, newEntry.id);
  }
}

void CkLocCache::wake(CmiUInt8 id)
{
  const int pe = getPe(id);
  if (pe != -1)
  {
    notifyListeners(id, pe);
    return;
  }
  if (mgr == nullptr) return;
  if (mgr->releaseRetired(id)) return;  // a retired id: re-addressed
  // The location was cleared again (the element died) before this wake ran, and the
  // fill took this rank's bit and cleared the request flag. Register again while
  // messages are held, and send the request if no rank has since: a re-creation in
  // another process is learned only through the home.
  if (mgr->hasBufferedMsgs(id))
  {
    const int now = requestLocation(id);
    if (now != -1) notifyListeners(id, now);
  }
}

void CkLocCache::notifyRetired(CmiUInt8 id)
{
  wakeRanks(ck::objid::locTable().takeWaiters(key(id)), id);
}

void CkLocCache::wakeRanks(CmiUInt8 bits, CmiUInt8 id)
{
  if (bits == 0) return;
  const int first = CkNodeFirst(CkMyNode());
  const int size = CkMyNodeSize();
  for (int r = 0; r < 64 && r < size; ++r)
  {
    if (!(bits & (1ull << r))) continue;
    // Bit r stands for ranks r, r+64, ...; a wake to a rank with nothing buffered is
    // a no-op. The writer's own rank was notified directly.
    for (int rank = r; rank < size; rank += 64)
    {
      const int pe = first + rank;
      if (pe == CkMyPe()) continue;
      if (ck::objid::_objidDiag) ck::objid::locTable().counters().wakesSent++;
      thisProxy[pe].wake(id);
    }
  }
}

int CkLocCache::recordEmigration(CmiUInt8 id, int pe)
{
  return ck::objid::locTable().recordEmigration(key(id), CkMyPe(), pe);
}

void CkLocCache::insert(CmiUInt8 id, int epoch)
{
  // The writer holds the element: the store is unconditional (W1, W3). The epoch
  // may be lower than the entry's: a re-created element starts at 0 while the table
  // may still hold the epoch of its earlier life (section 3.5).
  ck::objid::LocTable& t = ck::objid::locTable();
  const CmiUInt8 k = key(id);
  const CmiUInt8 waiters = t.store(k, CkMyPe(), epoch);
  notifyListeners(id, CkMyPe());
  wakeRanks(waiters, id);
}

/*************************** LocMgr: CREATION *****************************/
CkLocMgr::CkLocMgr(CkArrayOptions opts)
    : bounds(opts.getBounds()),
      wideCollection(opts.isWideCollection()),
      collectionNumber(opts.getCollectionNumber()),
      payloadBits(opts.isWideCollection() ? (int)ck::ObjID::bits::WIDE_PAYLOAD_BITS
                                          : (int)ck::ObjID::bits::PAYLOAD_BITS),
      tranche(nullptr),
      restoredFromCheckpoint(false),
      allocNext(0),
      allocEnd(0),
      thisProxy(thisgroup),
      thislocalproxy(thisgroup, CkMyPe())
{
  DEBC((AA "Creating new location manager %d\n" AB, thisgroup.idx));

  duringMigration = false;
  duringDestruction = false;

  // Register with the map object
  mapID = opts.getMap();
  map = static_cast<CkArrayMap*>(CkLocalBranch(mapID));
  if (map == nullptr)
    CkAbort("ERROR! Local branch of array map is NULL!");
  // TODO: Should this be registered here, CkArray, CkLocMgr, or none?
  mapHandle = map->registerArray(opts.getEnd(), thisgroup);

  cacheID = opts.getLocationCache();
  cache = static_cast<CkLocCache*>(CkLocalBranch(cacheID));
  if (cache == nullptr)
    CkAbort("ERROR! Local branch of location cache is NULL!\n");
  cache->setManager(this);

  // Figure out the mapping from indices to object IDs if one is possible
  compressor = ck::FixedArrayIndexCompressor::make(bounds, payloadBits);
  if (wideCollection && compressor == nullptr)
  {
    // The wide layout's 37-bit payload is too narrow for hashed ids at scale
    // (design 12.2), so a wide array must pack its index.
    const unsigned int need = ck::FixedArrayIndexCompressor::bitsNeeded(bounds);
    if (need == 0)
      CkAbort("Chare array (location manager %d) has setWideCollection() but no bounds."
              " A wide-collection array packs its index into element ids, so it needs"
              " CkArrayOptions::setBounds(...) with its full index space.\n",
              thisgroup.idx);
    // The standard layout is the alternative only where its payload is wider
    // (not in a -DCMK_OBJID_COLLECTION_BITS=29 build).
    CkAbort("Chare array (location manager %d) has setWideCollection() and bounds that"
            " need %u bits to pack its index, but a wide-collection id holds %d. Use"
            " smaller bounds%s.\n",
            thisgroup.idx, need, payloadBits,
            (int)ck::ObjID::bits::PAYLOAD_BITS > payloadBits
                ? ", or the standard layout (wider payload) without setWideCollection()"
                : "");
  }
  if (compressor == nullptr)
  {
    // The allocator's pool: the upper half of the unique space. Only PE 0's branch
    // hands it out, but every branch starts with the same value so a shrink/expand
    // restart, which restores PE 0's copy everywhere, changes nothing.
    const int U = ck::objid::getLayout().uniqueBits;
    allocNext = (CmiUInt8)1 << (U - 1);
    allocEnd = (CmiUInt8)1 << U;
  }
  if (compressor == nullptr && CkMyPe() == 0)
  {
    // Say so once: without a compressor the array pays for an index<->id map and
    // hashed ids handed out in tranches. The sized CkArrayOptions constructors set
    // bounds, but setNumInitial/setEnd do not, so this is easy to get by accident.
    const unsigned int need = ck::FixedArrayIndexCompressor::bitsNeeded(bounds);
    if (need > 0)
      CkPrintf("Charm++> Note: chare array (location manager %d) has bounds that need %u"
               " bits to pack its index, but element ids hold %d; elements use hashed"
               " ids and an index map.\n",
               thisgroup.idx, need, payloadBits);
    else if (opts.getNumInitial().dimension > 0 || opts.getEnd().dimension > 0)
      CkPrintf("Charm++> Note: chare array (location manager %d) was given an initial"
               " size but no bounds, so its index is not packed into element ids;"
               " elements use hashed ids and an index map. Call"
               " CkArrayOptions::setBounds(...) if the index space is fixed.\n",
               thisgroup.idx);
  }

  // Find and register with the load balancer
#if CMK_LBDB_ON
  lbmgrID = _lbmgr;
  metalbID = _metalb;
  initLB(lbmgrID, metalbID);
#endif
}

CkLocMgr::CkLocMgr(CkMigrateMessage* m)
    : IrrGroup(m), thisProxy(thisgroup), thislocalproxy(thisgroup, CkMyPe())
{
  duringMigration = false;
  duringDestruction = false;
  wideCollection = false;  // set by pup
  collectionNumber = 0;
}

CkLocMgr::~CkLocMgr()
{
#if CMK_GPU
  // Each held arrival was counted for quiescence detection (requestArrival),
  // and only its grant would have processed the count. The entry holds no
  // memory: its blocks are taken only when it is granted.
  if (!heldArrivals.empty()) QdProcess((int)heldArrivals.size());
#endif
#if CMK_LBDB_ON
  syncBarrier->removeBeginReceiver(lbBarrierBeginReceiver);
  syncBarrier->removeEndReceiver(lbBarrierEndReceiver);
  lbmgr->UnregisterOM(myLBHandle);
#endif
  map->unregisterArray(mapHandle);
  for (DeferredInsertion& d : deferredInsertions) CkFreeMsg(d.msg);
  delete compressor;
  delete cache;  // the CkLocCache branch CkCreateArray made for this manager
}

void CkLocMgr::pup(PUP::er& p)
{
  if (p.isPacking() && pendingImmigrate.size() > 0)
  {
    CkAbort(
        "Attempting to pup location manager with buffered migration messages."
        " Likely cause is checkpointing before array creation has fully completed\n");
  }
  IrrGroup::pup(p);
  p | mapID;
  p | mapHandle;
  p | cacheID;
  p | bounds;
  p | wideCollection;
  p | collectionNumber;
  p | payloadBits;
  // The allocator's state (meaningful on PE 0, whose copy every PE restores after a
  // shrink/expand). Per-process tranches are not checkpointed: after any restart a
  // process starts empty and takes its first tranche from the allocator, so ids
  // minted after the checkpoint can never collide with ids minted after the restart.
  p | allocNext;
  p | allocEnd;
  if (p.isPacking() && !deferredInsertions.empty())
    CkAbort("Checkpointing chare array (location manager %d) on PE %d while %d insertions"
            " are waiting for a tranche of element ids; they would be lost. Checkpoint"
            " after the insertions complete (quiescence), or lower +objid_expand.\n",
            thisgroup.idx, CkMyPe(), (int)deferredInsertions.size());
  if (p.isUnpacking())
  {
    thisProxy = thisgroup;
    CProxyElement_CkLocMgr newlocalproxy(thisgroup, CkMyPe());
    thislocalproxy = newlocalproxy;

    // Register with the map object
    map = static_cast<CkArrayMap*>(CkLocalBranch(mapID));
    if (map == nullptr)
      CkAbort("ERROR! Local branch of array map is NULL!");

    // Register with the cache object
    cache = static_cast<CkLocCache*>(CkLocalBranch(cacheID));
    if (cache == nullptr)
      CkAbort("ERROR! Local branch of location cache is NULL!");
    cache->setManager(this);

    compressor = ck::FixedArrayIndexCompressor::make(bounds, payloadBits);
    ck::objid::noteRestoredCollection(collectionNumber, wideCollection);
    tranche = nullptr;
    // A location manager is only ever unpacked at a restart. The process's first
    // tranche is requested by the first insertion that needs one (getTranche).
    restoredFromCheckpoint = true;
  }

#if CMK_LBDB_ON
  p | lbmgrID;
  p | metalbID;
  if (p.isUnpacking())
  {
    initLB(lbmgrID, metalbID);
  }
#endif

  // Delay doneInserting when it is unpacking during an in-memory restart to prevent
  // load balancing from kicking in. A restart from disk (_inrestart) calls it here: a PE
  // that reads no array file, on a restart with more PEs, has no other call to it, and
  // its sync barrier would stay off.
  if (p.isUnpacking() && (!CkInRestarting() || _inrestart))
  {
    doneInserting();
  }
}

/// Whether every array named in a migrating element's data has a manager here
/// (the list pupElementsFor writes first).
bool CkLocMgr::hasManagersFor(CkArrayElementMigrateMessage* msg) const
{
  PUP::fromMem p(msg->packData, PUP::er::IS_MIGRATION);
  int n = 0;
  p | n;
  for (int i = 0; i < n; i++)
  {
    CkArrayID aid;
    int elCType;
    p | aid;
    p | elCType;
    if (managers.find(aid) == managers.end()) return false;
  }
  return true;
}

/// Add a new local array manager to our list. The array must have created its
/// broadcaster and reducer (CkArrayListeners): this delivers the elements that
/// migrated here before it existed.
void CkLocMgr::addManager(CkArrayID id, CkArray* mgr)
{
  CK_MAGICNUMBER_CHECK
  DEBC((AA "Adding new array manager\n" AB));
  if (mgr->getBroadcaster() == nullptr)
    CkAbort("CkLocMgr::addManager: an array must create its broadcaster and reducer before it registers; "
            "registration delivers the elements that migrated here before the array existed");
  managers[id] = mgr;
  auto i = pendingImmigrate.begin();
  while (i != pendingImmigrate.end())
  {
    auto msg = *i;
    if (hasManagersFor(msg))
    {
      i = pendingImmigrate.erase(i);
      immigrate(msg);
    }
    else
    {
      i++;
    }
  }
}

void CkLocMgr::notifyListeners(const CkArrayIndex& idx, CmiUInt8 id, int pe) const
{
  for (auto& m : managers) m.second->sendBufferedMsgs(idx, id, pe);
}

void CkLocMgr::notifyArrays(CmiUInt8 id, int pe) const
{
  for (auto& m : managers) m.second->sendBufferedMsgs(id, pe);
}

void CkLocCache::notifyListeners(CmiUInt8 id, int pe) const
{
  if (mgr != nullptr) mgr->notifyArrays(id, pe);
}

void CkLocMgr::deleteManager(CkArrayID id, CkArray* mgr)
{
  CkAssert(managers[id] == mgr);
  managers.erase(id);
  if (managers.empty())
    delete this;
}

void CkLocMgr::informHome(const CkArrayIndex& idx, const CkLocEntry& e)
{
  const int home = homePe(idx);
  if (home == CkMyPe())
    homeNoteLocation(idx, e);  // a move away from the home: recorded here, no message
  else if (home != e.pe)
    thisProxy[home].updateLocation(idx, e);
}

void CkLocMgr::rescaleReset()
{
  homeLives.clear();
  std::map<int, std::pair<std::vector<CkArrayIndex>, std::vector<CkLocEntry>>> notices;
  for (const auto& entry : hash)
  {
    CkLocRec* rec = entry.second;
    CkLocEntry e;
    e.id = entry.first;
    e.pe = CkMyPe();
    e.epoch = cache->getEpoch(e.id);
    e.life = rec->getLife();
    insertID(rec->getIndex(), e.id);
    const int home = homePe(rec->getIndex());
    if (home == CkMyPe())
    {
      homeNoteLocation(rec->getIndex(), e);
      continue;
    }
    notices[home].first.push_back(rec->getIndex());
    notices[home].second.push_back(e);
  }
  for (const auto& n : notices)
  {
    _ckRescaleHomeNotice(1);
    thisProxy[n.first].rescaleInformHome(CkMyPe(), (int)n.second.first.size(),
                                         n.second.first.data(), n.second.second.data());
  }
}

void CkLocMgr::rescaleInformHome(int from, int n, const CkArrayIndex* idx, const CkLocEntry* e)
{
  for (int i = 0; i < n; i++) updateLocation(idx[i], e[i]);
  thisProxy[from].rescaleHomeInformed();
}

void CkLocMgr::rescaleHomeInformed() { _ckRescaleHomeNotice(-1); }

void CkLocationRescaleReset()
{
  // Before any manager records a location again.
  if (CkMyRank() == 0)
  {
    ck::objid::locTable().rescaleReset(_ckRescaleOldNode());
    // A PE that kept an index bound to a dead id would send with that id, which the
    // index's new home cannot trace to the index.
    ck::objid::indexTable().forgetAll();
  }
  // By number: a map's rescaleReset() that creates a group is found below.
  const size_t numGroups = CkpvAccess(_groupIDTable)->size();
  for (size_t g = 0; g < numGroups; g++)
  {
    const CkGroupID id = (*CkpvAccess(_groupIDTable))[g];
    if (auto* map = dynamic_cast<CkArrayMap*>(CkpvAccess(_groupTable)->find(id).getObj()))
      map->rescaleReset();
    if (CkpvAccess(_groupIDTable)->size() != numGroups)
      CkAbort("Rescale: rescaleReset() of the array map %s created a group or an array. It may "
              "only recompute the map's own data (manual, \"Array Map\") [combo P26]\n",
              _chareTable[CkpvAccess(_groupTable)->find(id).getcIdx()]->name);
  }
  CKLOCMGR_LOOP(mgr->rescaleReset(););
}

// Up to 64 indices spread over the extent, the last one included: a block map's
// answers for the elements on PE 0 can be right when others are wrong. Their
// distances vary: a cyclic map's answers for the multiples of one stride can agree.
void CkLocMgr::rescaleHomes(std::vector<int>& homes, size_t* next)
{
  if (!compressor) return;  // hashed homes do not depend on the map
  const bool shorts = bounds.dimension > 3;
  auto extent = [&](int d) { return (CmiUInt8)(shorts ? bounds.indexShorts[d] : bounds.index[d]); };
  CmiUInt8 size = 1;
  for (int d = 0; d < bounds.dimension; d++) size *= extent(d);
  const CmiUInt8 n = std::min(size, (CmiUInt8)64);
  for (CmiUInt8 i = 0; i < n; i++)
  {
    CmiUInt8 at = n > 1 ? i * (size - 1) / (n - 1) : 0;
    if (i + 1 < n) at += i * i % ((i + 1) * (size - 1) / (n - 1) - at);
    CkArrayIndex idx = bounds;
    for (int d = bounds.dimension - 1; d >= 0; d--)
    {
      if (shorts)
        idx.indexShorts[d] = (short)(at % extent(d));
      else
        idx.index[d] = (int)(at % extent(d));
      at /= extent(d);
    }
    const int mine = homePe(idx);
    if (next == nullptr)
    {
      homes.push_back(mine);
      continue;
    }
    if (*next >= homes.size())
      CkAbort("Rescale: PE %d has joined, and has more arrays than PE 0 told it of\n", CkMyPe());
    const int home = homes[(*next)++];
    if (home != mine)
      CkAbort("Rescale: PE %d has joined, and its array map %s gives index %s the home PE %d, "
              "but PE 0's gives PE %d. A map that keeps the number of PEs, or something computed "
              "from it, must compute it again in rescaleReset(), and its pup must restore the "
              "rest of its state on the new PE (manual, \"Array Map\") [combo P26]\n",
              CkMyPe(), _chareTable[CkpvAccess(_groupTable)->find(mapID).getcIdx()]->name,
              idx2str(idx), mine, home);
  }
}

void CkLocationRescaleGetHomes(std::vector<int>& homes)
{
  CKLOCMGR_LOOP(mgr->rescaleHomes(homes, nullptr););
}

void CkLocationRescaleCheckHomes(std::vector<int>& homes)
{
  size_t next = 0;
  CKLOCMGR_LOOP(mgr->rescaleHomes(homes, &next););
}

// Life tags (section 3.5): unique per creation in the run, so the home can tell a
// re-created element's messages from a dead life's. Process number above a
// process-wide count; the process number is below 2^24.
static std::atomic<CmiUInt8> lifeCounter{0};
static CmiUInt8 newLife() { return ((CmiUInt8)_ckRescaleStartNode() << 40) | ++lifeCounter; }

CkLocRec* CkLocMgr::createLocal(const CkArrayIndex& idx, bool forMigration,
                                bool ignoreArrival, bool notifyHome, int epoch,
                                CmiUInt8 life)
{
  DEBC((AA "Adding new record for element %s\n" AB, idx2str(idx)));
  CmiUInt8 id = lookupID(idx);
  if (life == 0) life = newLife();  // a creation; a landing brings the element's tag
#if CMK_MEM_CHECKPOINT
  if (!forMigration && !CkInRestarting())
    CkMemCheckPTNoteInsertion();  // a rollback is refused after an insertion
#endif

  CkLocRec* rec = new CkLocRec(this, forMigration, ignoreArrival, idx, id);
  rec->setLife(life);
  insertRec(rec, id);
  cache->insert(id, epoch);
  CkLocEntry e;
  e.id = id;
  e.pe = CkMyPe();
  e.epoch = epoch;
  e.life = life;
  updateLocation(idx, e);

  if (notifyHome) informHome(idx, e);
  return rec;
}

// An arrival's persistent-family records (CkPersistentArrived), which report a
// held arrival once acknowledged.
static void persistentArrived(CkLocRec* rec)
{
  // a held arrival (CkPersistentPack's answer) always brings an owner's record
  CkAssert(rec->persistent != nullptr || !rec->arrivalReportHeld);
  if (rec->persistent != nullptr) CkPersistentArrived(rec);
}

// Used to handle messages that were buffered because of active rgets in progress
void CkLocMgr::processAfterActiveRgetsCompleted(CmiUInt8 id)
{
  // the data has landed: a deletion or a migration from ckJustMigrated on is
  // allowed (cell M124 zcPupWindow)
  zcPupArrivalsBegun.insert(id);
  // The migration finishes now that the element's zero-copy buffers are filled
  CkMigrationFinished();
  CkLocRec* myLocRec = elementNrec(id);
  // an owner's regions are complete: its origins get their access updates
  persistentArrived(myLocRec);
  // The listeners, ckJustMigrated, the missed broadcasts (callArrived)
  const bool here = callArrived(myLocRec);
  if (here) callMethod(myLocRec, &CkMigratable::lbCheckWaitRelease);

#if CMK_LBDB_ON
  // Each element still here whose resume came while the data was arriving
  // (ResumeFromSyncHelper); the walk skips one deleted and stops if the
  // record leaves
  if (CkLocRec* rec = elementNrec(id)) callMethod(rec, &CkMigratable::resumeIfParked);
#endif

  // Deliver buffered messages to the elements that were waiting on rgets
  zcPupArrivalsBegun.erase(id);
  auto iter = bufferedActiveRgetMsgs.find(id);
  if (iter != bufferedActiveRgetMsgs.end())
  {
    std::vector<CkArrayMessage*> bufferedMsgs = iter->second;
    bufferedActiveRgetMsgs.erase(iter);
    for (auto msg : bufferedMsgs)
    {
      CmiHandleMessage(UsrToEnv(msg));
    }
  }
}

bool CkLocMgr::tryNewObjectID(const CkArrayIndex& idx, CmiUInt8& id)
{
  if (!lookupID(idx, id))
  {
    // Hashed kind: the top bits are the index's hash key (so the home is
    // computable from the id), the low bits a number unique within the array,
    // taken from this process's tranche.
    CmiUInt8 u;
    if (!mintUnique(u)) return false;
    const ck::objid::Layout& l = ck::objid::getLayout();
    id = (ck::objid::indexHashKey(idx) << l.uniqueBits) | u;
    insertID(idx, id);
  }
  return true;
}

CkLocRec* CkLocMgr::registerNewElement(const CkArrayIndex& idx)
{
  CmiUInt8 id;
  if (!tryNewObjectID(idx, id)) return nullptr;
  CkLocRec* rec = elementNrec(id);
  if (rec == nullptr)
  {
    // TODO: This is going to end up needlessly calling getNewObjectID(...) again
    rec = createLocal(idx, false, false, true);
  }
#if CMK_MEM_CHECKPOINT
  else if (!CkInRestarting())
  {
    // An element of an array bound to another (bindTo) joins the record its
    // siblings already have, so createLocal does not count it. Count it here: a
    // rollback restores each record from the checkpoint, which lacks this element.
    CkMemCheckPTNoteInsertion();
  }
#endif

  return rec;
}

bool CkLocMgr::addElementToRec(CkLocRec* rec, CkArray* mgr, CkMigratable* elt,
                               int ctorIdx, void* ctorMsg)
{
  // Insert the new element into its manager's local list
  CmiUInt8 id = lookupID(rec->getIndex());
  if (mgr->getEltFromArrMgr(id))
  {
    CkAbort("Cannot insert array element twice!");
  }
  mgr->putEltInArrMgr(id, elt);  // Local element table

  // Call the element's constructor
  DEBC((AA "Constructing element %s of array\n" AB, idx2str(rec->getIndex())));
  CkMigratable_initInfo& i = CkpvAccess(mig_initInfo);
  i.locRec = rec;
  i.chareType = _entryTable[ctorIdx]->chareIdx;

  const bool alive = rec->invokeEntry(elt, ctorMsg, ctorIdx, true);
  if (!alive) return false;

#if CMK_OUT_OF_CORE
  /* Register new element with out-of-core */
  PUP::sizer p_getSize;
  elt->virtual_pup(p_getSize);
  elt->prefetchObjID =
      CooRegisterObject(&CkArrayElementPrefetcher, p_getSize.size(), elt);
#endif

  return true;
}

int CkLocMgr::requestLocation(CmiUInt8 id)
{
  return cache->requestLocation(id);
}

void CkLocMgr::requestLocation(const CkArrayIndex& idx)
{
  // The caller found no id for idx in this process and holds the message by index;
  // the home's reply (updateLocation by index) releases it. An index with an id is
  // held under the id instead (CkArray::bufferForLocation), where the waiter bits
  // apply.
  const int home = homePe(idx);
  if (home != CkMyPe()) thisProxy[home].requestLocation(idx, CkMyPe());
}

bool CkLocMgr::requestLocation(const CkArrayIndex& idx, const int peToTell)
{
  CkAssert(peToTell != CkMyPe());

  CmiUInt8 id;
  if (lookupID(idx, id))
  {
    const CkLocEntry e = cache->getLocationEntry(id);  // read once: it can change
    if (e.pe != -1)
    {
      // We know the id and where it lives: answer now.
      thisProxy[peToTell].updateLocation(idx, e);
      return true;
    }
  }
  // Either the index has no id yet (hashed kind: the element was never created), or
  // the id is known but its location is not (packed kind, whose ids exist before
  // the element does; or an element deleted since, whose idx -> id binding is
  // kept). Answering with the null entry would teach peToTell a location of -1 and
  // an id of 0, so hold the request: updateLocation answers it once the element
  // registers here.
  DEBN(("%d Buffering ID/location req for %s\n", CkMyPe(), idx2str(idx)));
  bufferedLocationRequests[idx].push_back(peToTell);
  return false;
}

CmiUInt8 CkLocMgr::lbObjID(CmiUInt8 eid) const
{
#if CMK_GLOBAL_LOCATION_UPDATE
  return makeID(eid).getID();
#else
  return eid;
#endif
}

bool CkLocMgr::recoverIndex(CmiUInt8 id, CkArrayIndex& idx) const
{
  if (compressor)
  {
    idx = compressor->decompress(id);
    return true;
  }
  if (CkLocRec* rec = elementNrec(id))
  {
    idx = rec->getIndex();
    return true;
  }
  // Hashed kind: an id that died or was rebound in this process (retiredIds).
  return ck::objid::retiredIds().find(makeID(id).getID(), idx);
}

bool CkLocMgr::homeKnowsDeleted(CmiUInt8 id) const
{
  // An element that lives, or migrates, has a location the home knows; one
  // inserted elsewhere whose location has not reached the home is not known
  // dead unless an earlier element of the index died.
  if (elementNrec(id) != nullptr || cache->getPe(id) != -1) return false;
  if (homeDeadIds.count(id) != 0) return true;
  // Hashed kind: an id rebound to a newer element of its index, whose old
  // element's death notice has not arrived yet (retireId).
  CkArrayIndex idx;
  return !compressor && ck::objid::retiredIds().find(makeID(id).getID(), idx);
}

#if CMK_LBDB_ON && CMK_GLOBAL_LOCATION_UPDATE
void CkLocMgr::updateLocationFromLB(CmiUInt8 id, int pe)
{
  // The table is the process's: one rank writes it, and the write wakes the other
  // ranks' waiters. In the source's process the emigrating PE records the move
  // itself (recordEmigration), and an earlier write here would make its entry name
  // the destination already.
  if (CkMyRank() != 0) return;
  const int cur = cache->getPe(id);
  if (cur != -1 && CkNodeOf(cur) == CkMyNode()) return;
  CkLocEntry e;
  e.id = id;
  e.pe = pe;
  // The balancer's decision does not carry the element's epoch. Count this
  // migration from what this PE last heard (a bystander that never heard of the
  // element starts at 0): that is at most the element's true epoch after the move
  // (design section 4.2a), so the destination's insert and the emigrating PE's
  // broadcast, which carry the true epoch, still apply over this entry.
  e.epoch = cache->getEpoch(id) + 1;
  CkArrayIndex idx;
  if (recoverIndex(id, idx))
    updateLocation(idx, e);  // also binds idx -> id and fires the index listeners
  else
    cache->applyLocation(e);
}
#endif

void CkLocMgr::updateLocation(const CkArrayIndex& idx, const CkLocEntry& e)
{
  CkAssert(e.pe != -1);
  // At the home the life tag tells the lives of a re-created element apart
  // (section 3.5): an update of a life known dead is dropped here.
  if (e.life != 0 && homePe(idx) == CkMyPe() && !homeNoteLocation(idx, e)) return;
  const int home = homePe(idx);
  const bool homesProcess = home != CkMyPe() && CkNodeOf(home) == CkMyNode();
  // Set the mapping from idx to id, noting an older id this process had bound to it.
  // In the home's process the home has bound it, perhaps to a newer id since.
  CmiUInt8 retired = 0, id = e.id;
  const bool hasRetired =
      !(homesProcess && lookupID(idx, id)) && insertID(idx, e.id, &retired);

  // Update the location information. A PE of the home's process other than the home
  // does not write it: the table is the home's, which judges updates by life, and
  // this one (the home's answer to a request by index) may be older than a death.
  // What waits here goes where the table says now, or to the home.
  int pe = e.pe;
  if (homesProcess)
  {
    pe = cache->getPe(id);
    if (pe == -1) pe = home;
  }
  else
    cache->applyLocation(e);

  // Messages held under the retired id: re-address to e.id here, where both are known.
  if (hasRetired)
    for (auto& m : managers) m.second->releaseRetiredMsgs(retired, e.id, pe);

  // Any location requests that we had to buffer because we didn't know how the index
  // mapped to the id can now be replied to.
  auto itr = bufferedLocationRequests.find(idx);
  if (itr != bufferedLocationRequests.end())
  {
    for (int asker : itr->second)
    {
      DEBN(("%d Replying to buffered ID/location req to pe %d\n", CkMyPe(), asker));
      if (asker != CkMyPe())
        thisProxy[asker].updateLocation(idx, e);
    }
    bufferedLocationRequests.erase(itr);
  }

  notifyListeners(idx, id, pe);
}

/*************************** LocMgr: DELETION *****************************/
// This index may no longer be used -- check if any of our managers are still
// using it, and if not delete it and clean up all traces of it on other PEs.
void CkLocMgr::reclaim(CkLocRec* rec)
{
  CK_MAGICNUMBER_CHECK
  // Return early if the record is still in use by any of our arrays
  for (auto itr = managers.begin(); itr != managers.end(); ++itr)
  {
    if (itr->second->lookup(rec->getID()))
      return;
  }
  const int epoch = cache->getEpoch(rec->getID());  // before removeFromTable clears it
  removeFromTable(rec->getID());

  DEBC((AA "Destroying record for element %s\n" AB, idx2str(rec->getIndex())));
  if (!duringMigration)
  {  // This is a local element dying a natural death
#if CMK_MEM_CHECKPOINT
    // A rollback destroys every element and restores it on the same PE under the
    // same epoch and life (CkMemCheckPT::recoverAll), so the home's records and
    // other processes' tables stay as they are: no notice to a remote home, and
    // none to a local one, where homeNoteDeath would mark the life dead and the
    // restored element's location would then be dropped as stale.
    if (CkInRestarting())
    {
      delete rec;
      return;
    }
    CkMemCheckPTNoteDeletion();  // a rollback is refused after a deletion
#endif
    int home = homePe(rec->getIndex());
    if (home == CkMyPe())
    {
      noteDead(rec->getIndex(), rec->getID());
      CkLocEntry died;
      died.id = rec->getID();
      died.pe = CkMyPe();
      died.epoch = epoch;
      died.life = rec->getLife();
      homeNoteDeath(rec->getIndex(), died);
      for (auto& m : managers) m.second->demandCreationDied(rec->getIndex(), false);
    }
    else if (!duringDestruction)
      thisProxy[home].reclaimRemote(rec->getIndex(), rec->getID(), CkMyPe(), epoch,
                                    rec->getLife(), rec->demandCreated);
    // Held here for an element of a bound array that was not created while this
    // record stood: nothing here would release it any more.
    if (!duringDestruction && hasBufferedMsgs(rec->getID()))
      notifyArrays(rec->getID(), home);
  }
  delete rec;
}

// Home, hashed kind: an element of ours died (here, or on deletedOnPe). Record
// id -> idx so recoverIndex needs no scan; the idx -> id binding itself is kept.
void CkLocMgr::noteDead(const CkArrayIndex& idx, CmiUInt8 id)
{
  if (!compressor) ck::objid::retiredIds().note(makeID(id).getID(), idx);
}

// The home and the lives of a re-created element (section 3.5). The table entry
// carries no life, so the home keeps, per id, the latest location it saw for each
// life not known dead, and the set of dead lives. A late death notice clears only
// what that life wrote; a stale update of a dead life is dropped and clears what
// it wrote; when the entry is empty and another life is known, it is installed.

bool CkLocMgr::homeNoteLocation(const CkArrayIndex& idx, const CkLocEntry& e)
{
  bool stale = deadLives.count(e.life) != 0;
  if (!stale)
  {
    homeDeadIds.erase(e.id);
    std::vector<CkLocEntry>& lives = homeLives[e.id];
    size_t i = 0;
    for (; i < lives.size() && lives[i].life != e.life; ++i) {}
    if (i == lives.size()) lives.push_back(e);
    else if (e.epoch > lives[i].epoch) lives[i] = e;
    else stale = e.epoch < lives[i].epoch;  // older than what the home saw of this life
  }
  if (!stale) return true;
  // A dead life's update, or one from before the location the home recorded for the
  // life: not applied, since it would revive a cleared entry. What such an update
  // wrote earlier (the home missed it when the notice came) is cleared now.
  cache->erase(e.id, e.pe, e.epoch, true);
  homeReinstall(idx, e.id);
  return false;
}

bool CkLocMgr::homeNoteDeath(const CkArrayIndex& idx, const CkLocEntry& died)
{
  bool reported = false;  // this life's creation update (or a later one) has come
  if (died.life != 0) deadLives.insert(died.life);
  // Clear the entry while it names where the life died, or any location the home
  // recorded for it, unless a PE of this process wrote it about itself (its W5 and
  // stores are the truth): a later life's entry (same id, epoch 0 again) stays.
  cache->erase(died.id, died.pe, died.epoch, true);
  auto it = homeLives.find(died.id);
  if (it != homeLives.end())
  {
    std::vector<CkLocEntry>& lives = it->second;
    for (size_t i = 0; i < lives.size(); ++i)
      if (lives[i].life == died.life)
      {
        reported = true;
        cache->erase(died.id, lives[i].pe, lives[i].epoch, true);
        lives.erase(lives.begin() + i);
        break;
      }
    if (lives.empty()) homeLives.erase(it);
  }
  if (homeLives.count(died.id) == 0 && homeDeadIds.insert(died.id).second &&  // no other life known
      homeKnowsDeleted(died.id))
  {
    // a message held here for the id before the death was known aborts now,
    // as one arriving after it does (handleUnknownByID)
    for (auto& m : managers) m.second->abortDeletedHeld(died.id, idx);
  }
  homeReinstall(idx, died.id);
  return reported;
}

void CkLocMgr::homeReinstall(const CkArrayIndex& idx, CmiUInt8 id)
{
  auto it = homeLives.find(id);
  if (it == homeLives.end() || cache->getPe(id) != -1) return;
  // The element lives on in a life whose update was rejected while a dead life's
  // entry stood (an epoch of 0 against a higher one). Install it: the update's
  // whole path, so held messages and requests move. With several candidates, all
  // but one are dead and their notices are on the way; each clears its own.
  updateLocation(idx, it->second.front());
}

void CkLocMgr::retireId(CmiUInt8 oldId, const CkArrayIndex& idx)
{
  ck::objid::retiredIds().note(makeID(oldId).getID(), idx);
  // Ranks waiting on the old id will never see a location for it; wake them so they
  // re-address what they hold (releaseRetired). This PE's own queues are handled
  // by the caller (updateLocation) or hold nothing it addressed under the old id.
  cache->notifyRetired(oldId);
  releaseRetired(oldId);
}

bool CkLocMgr::releaseRetired(CmiUInt8 oldId)
{
  CkArrayIndex idx;
  CmiUInt8 cur;
  if (!recoverIndex(oldId, idx) || !lookupID(idx, cur) || cur == oldId) return false;
  int pe = cache->getPe(cur);
  if (pe != -1)
  {
    for (auto& m : managers) m.second->releaseRetiredMsgs(oldId, cur, pe);
    return true;
  }
  // The new id has no location yet (its writer rebinds before it writes, section
  // 3.5). Hold the messages under the new id and wait on it; the fill wakes this
  // rank (or finds the location now).
  for (auto& m : managers) m.second->releaseRetiredMsgs(oldId, cur, -1);
  if (!hasBufferedMsgs(cur)) return true;
  pe = cache->requestLocation(cur);
  if (pe != -1) cache->notifyListeners(cur, pe);
  return true;
}

bool CkLocMgr::hasBufferedMsgs(CmiUInt8 id) const
{
  for (const auto& m : managers)
    if (m.second->hasBufferedMsgs(id)) return true;
  return false;
}

// TODO: Rename to something more basic. This is just clearing entries from the
// cache. Will be called by reclaim remote, but maybe other things as well.
void CkLocMgr::reclaimRemote(const CkArrayIndex& idx, CmiUInt8 id, int deletedOnPe,
                             int epoch, CmiUInt8 life, bool demandCreated)
{
  DEBC((AA "Our element %s died on PE %d\n" AB, idx2str(idx), deletedOnPe));

  // Forget the location of the life that died. The notice names the id that died:
  // the index may have been re-created since, under the same id (packed kind, or
  // hashed with the id reused in this process) or a new one, and the entry is the
  // process's. The idx -> id binding stays so messages can recover their index.
  noteDead(idx, id);
  CkLocEntry died;
  died.id = id;
  died.pe = deletedOnPe;
  died.epoch = epoch;
  died.life = life;
  // The updates of a life not reported yet will be dropped when they come
  // (homeNoteLocation), so the approval of its creation ends here.
  const bool approvalEnds = !homeNoteDeath(idx, died) && demandCreated;
  for (auto& m : managers) m.second->demandCreationDied(idx, approvalEnds);
  // Messages that came before this notice and could not be handled without the index
  // (CkArray::handleUnknownByID) are handled again.
  if (cache->getPe(id) == -1 && hasBufferedMsgs(id)) notifyArrays(id, CkMyPe());
}

void CkLocMgr::removeFromTable(const CmiUInt8 id)
{
#if CMK_ERROR_CHECKING
  // Make sure it's actually in the table before we delete it
  if (NULL == elementNrec(id))
    CkAbort("CkLocMgr::removeFromTable called on invalid index!");
#endif
  hash.erase(id);
  // Don't erase this during migration because the entry will be updated to reflect
  // the new location by calling recordEmigration
  if (!duringMigration) cache->erase(id, CkMyPe());
#if CMK_ERROR_CHECKING
  // Make sure it's really gone
  if (NULL != elementNrec(id))
    CkAbort("CkLocMgr::removeFromTable called, but element still there!");
#endif
}

// This message took several hops to reach us-- fix it
void CkLocMgr::multiHop(CkArrayMessage* msg)
{
  CK_MAGICNUMBER_CHECK
  int srcPe = msg->array_getSrcPe();
  if (srcPe == CkMyPe())
    DEB((AA "Odd routing: local element %" PRIu64 " is %d hops away!\n" AB,
         msg->array_element_id(), msg->array_hops()));
  else
  {  // Send a routing message letting original sender know new element location
    DEBS((AA "Sending update back to %d for element %" PRIu64 "\n" AB, srcPe,
          msg->array_element_id()));
    // Under CMK_GLOBAL_LOCATION_UPDATE a forward is routine, not a chain to assert
    // on: a cold send through the home (for an element that does not live at its
    // home), a demand creation, a send that raced an announced move, or a stale entry
    // after a move. Only balancers derived from CentralLB announce a move to every
    // PE before acting on it (UpdateLocation); the TreeLB-based ones (GreedyLB,
    // RefineLB, RotateLB, ...) are announced by the emigrate broadcast, which can
    // land after the program has resumed. All of these are repaired the same way.
    // A sender in this process reads the table this PE's landing wrote: no repair.
    if (CkNodeOf(srcPe) == CkMyNode())
    {
      if (ck::objid::_objidDiag) ck::objid::locTable().counters().repairsSkipped++;
      return;
    }
    cache->requestLocation(msg->array_element_id(), srcPe);
  }
}

bool CkLocMgr::checkInBounds(const CkArrayIndex& idx) const
{
  if (bounds.nInts > 0)
  {
    CkAssert(idx.dimension == bounds.dimension);
    bool shorts = idx.dimension > 3;

    for (int i = 0; i < idx.dimension; ++i)
    {
      unsigned int thisDim = shorts ? idx.indexShorts[i] : idx.index[i];
      unsigned int thatDim = shorts ? bounds.indexShorts[i] : bounds.index[i];
      if (thisDim >= thatDim) return false;
    }
  }
  return true;
}

/************************** LocMgr: ITERATOR *************************/
CkLocation::CkLocation(CkLocMgr* mgr_, CkLocRec* rec_) : mgr(mgr_), rec(rec_) {}

const CkArrayIndex& CkLocation::getIndex(void) const { return rec->getIndex(); }

CmiUInt8 CkLocation::getID() const { return rec->getID(); }

void CkLocation::destroyAll() { mgr->callMethod(rec, &CkMigratable::ckDestroy); }

void CkLocation::pup(PUP::er& p)
{
  mgr->pupElementsFor(p, rec, CkElementCreation_migrate);
}

CkLocIterator::~CkLocIterator() {}

/// Iterate over our local elements:
void CkLocMgr::iterate(CkLocIterator& dest)
{
  // Poke through the hash table for local ArrayRecs.
  for (LocRecHash::iterator it = hash.begin(); it != hash.end(); it++)
  {
    CkLocation loc(this, it->second);
    dest.addLocation(loc);
  }
}

/************************** LocMgr: MIGRATION *************************/
void CkLocMgr::pupElementsFor(PUP::er& p, CkLocRec* rec, CkElementCreation_t type,
                              bool rebuild)
{
  p.comment("-------- Array Location --------");

  // The elements, in the order their data follows, each named by its array's
  // id: the order of managers differs between PEs when bound arrays are
  // created from several PEs at once. A checkpoint starts with a marker.
  if (!p.isMigration())
  {
    const int idLayout = -2;  // not a chare type
    int marker = idLayout;
    p | marker;
    if (p.isUnpacking() && marker != idLayout)
      CkAbort("Checkpoint element data has no id layout marker: it was written by"
              " a build before Charm++ 9.0.0-beta1, which the restart should have"
              " refused at the object id layout record, or it is corrupt.\n");
  }
  std::vector<std::pair<CkArrayID, CkArray*>> present;
  int n = 0;
  if (!p.isUnpacking())
  {
    for (auto& m : managers)
      if (m.second->getEltFromArrMgr(rec->getID()))
        present.emplace_back(m.first, m.second);
    n = (int)present.size();
  }
  p | n;

  // First pup the element types
  // (A separate loop so ckLocal works even in element pup routines)
  if (p.isUnpacking()) present.resize(n);
  for (int i = 0; i < n; i++)
  {
    int elCType = -1;
    if (!p.isUnpacking())
      elCType = present[i].second->getEltFromArrMgr(rec->getID())->ckGetChareType();
    p | present[i].first;
    if (p.isUnpacking())
    {
      auto m = managers.find(present[i].first);
      if (m == managers.end())
        CkAbort("Array element names array %d, which has no manager on PE %d\n",
                ((CkGroupID)present[i].first).idx, CkMyPe());
      present[i].second = m->second;
    }
    p | elCType;
    if (p.isUnpacking())
    {
      CkArray* arr = present[i].second;
      // Create the element
      CkMigratable* elt = arr->allocateMigrated(elCType, type);
      int migCtorIdx = _chareTable[elCType]->getMigCtor();
      CkPupScope scope(elCType);
      // Insert into our tables and call migration constructor
      if (!addElementToRec(rec, arr, elt, migCtorIdx, NULL))
        return;
      if (type == CkElementCreation_resume)
      {  // HACK: Re-stamp elements on checkpoint resume--
        //  this restores, e.g., reduction manager's gcount
        arr->stampListenerData(elt);
      }
    }
  }
  // Next pup the element data
  for (auto& m : present)
  {
    CkMigratable* elt = m.second->getEltFromArrMgr(rec->getID());
    if (elt != NULL)
    {
      CkPersistentScope scope(elt);  // targets unpacked here are the element's
      if (p.isMigration()) {
        // the element's target entries (ckpersistent.C): an int 0 when it has none
        if (p.isUnpacking() || rec->persistent != nullptr) {
          CkPersistentPupElement(p, elt);
        } else {
          int none = 0;
          p | none;
        }
        CkPostPupElement(p, elt);  // its post messages whose matches wait for a buffer
      }
      CkPupScope pupScope(elt->ckGetChareType());
      elt->virtual_pup(p);
#if CMK_ERROR_CHECKING
      if (p.isUnpacking())
        elt->sanitycheck();
#endif
    }
  }
#if CMK_MEM_CHECKPOINT
  if (rebuild)
  {
    ArrayElement* elt;
    std::vector<CkMigratable*> list;
    migratableList(rec, list);
    CmiAssert(!list.empty());
    for (int l = 0; l < list.size(); l++)
    {
      //    reset, may not needed now
      // for now.
      for (int i = 0; i < CK_ARRAYLISTENER_MAXLEN; i++)
      {
        ArrayElement* elt = (ArrayElement*)list[l];
        contributorInfo* c = (contributorInfo*)&elt->listenerData[i];
        if (c)
          c->redNo = 0;
      }
      ((ArrayElement*)list[l])->thisArray->restampBroadcast((ArrayElement*)list[l]);
    }
  }
#endif
}

/// Call this member function on each element of this location:
void CkLocMgr::callMethod(CkLocRec* rec, CkMigratable_voidfn_t fn)
{
#if CMK_GPU
  CkDeviceChargeScope charge(rec);
#endif
  const CmiUInt8 id = rec->getID();  // rec is freed when its last element deletes itself
  for (auto itr = managers.begin(); itr != managers.end(); ++itr)
  {
    CkMigratable* el = itr->second->getEltFromArrMgr(id);
    if (el)
    {
      CkPersistentScope scope(el);  // regions made here belong to el
      (el->*fn)();
      if (elementNrec(id) != rec) return;
    }
  }
}

// callMethod that stops once an element migrated away or deleted itself
// (rec is then freed): an arriving element can do either from a broadcast it
// missed, delivered by its listeners, or from ckJustMigrated.
bool CkLocMgr::callMethodWhileHere(CkLocRec* rec, CkMigratable_voidfn_t fn)
{
  const CmiUInt8 id = rec->getID();
  for (auto itr = managers.begin(); itr != managers.end(); ++itr)
  {
    CkMigratable* el = itr->second->getEltFromArrMgr(id);
    if (el)
    {
#if CMK_GPU
      CkDeviceChargeScope charge(rec);
#endif
      CkPersistentScope scope(el);
      (el->*fn)();
    }
    if (elementNrec(id) != rec) return false;
  }
  return true;
}

// An arrival: the array's listeners of every bound element, then the hooks,
// then the broadcasts the elements missed, so a hook's setup comes first
bool CkLocMgr::callArrived(CkLocRec* rec)
{
  return callMethodWhileHere(rec, &CkMigratable::ckListenersArrived) &&
         callMethodWhileHere(rec, &CkMigratable::ckJustMigrated) &&
         callMethodWhileHere(rec, &CkMigratable::ckMissedBroadcasts);
}

/// Call this member function on each element of this location:
void CkLocMgr::callMethod(CkLocRec* rec, CkMigratable_voidfn_arg_t fn, void* data)
{
#if CMK_GPU
  CkDeviceChargeScope charge(rec);
#endif
  const CmiUInt8 id = rec->getID();  // rec is freed when its last element deletes itself
  for (auto itr = managers.begin(); itr != managers.end(); ++itr)
  {
    CkMigratable* el = itr->second->getEltFromArrMgr(id);
    if (el)
    {
      CkPersistentScope scope(el);
      (el->*fn)(data);
      if (elementNrec(id) != rec) return;
    }
  }
}

int CkLocMgr::lbStepHolds() const
{
  int n = 0;
  for (const auto& rec : hash)
    for (const auto& mgr : managers)
    {
      CkMigratable* el = mgr.second->getEltFromArrMgr(rec.first);
      if (el && el->lbStepHeld()) n++;
    }
  return n;
}

/// return a list of migratables in this local record
void CkLocMgr::migratableList(CkLocRec* rec, std::vector<CkMigratable*>& list)
{
  for (auto itr = managers.begin(); itr != managers.end(); ++itr)
  {
    CkMigratable* elt = itr->second->getEltFromArrMgr(rec->getID());
    if (elt)
      list.push_back(elt);
  }
}

#if CMK_GPU
// The streams of a staged device migration, one of each per PE, created on
// first use. The pack copies go on the migration stream and the payload send
// is ordered behind it; the unpack's copies go on the unpack stream. Both are
// blocking streams, so like the legacy stream the copies used to go on, they
// follow legacy-stream work. The arrival stream carries the transfer into a
// receive arena and is non-blocking: arrivals do not queue behind each other
// or behind unrelated legacy-stream work.
static hapiStream_t ckMigrationStream()
{
  static thread_local hapiStream_t s = nullptr;
  if (s == nullptr) hapiCheck(hapiStreamCreate(&s));
  return s;
}
static hapiStream_t ckUnpackStream()
{
  static thread_local hapiStream_t s = nullptr;
  if (s == nullptr) hapiCheck(hapiStreamCreate(&s));
  return s;
}
static hapiStream_t ckArrivalStream()
{
  static thread_local hapiStream_t s = nullptr;
  if (s == nullptr) hapiCheck(hapiStreamCreateWithFlags(&s, hapiStreamNonBlocking));
  return s;
}

// Arena mode: the buffer the payload is received into becomes the arriving
// element's storage, its pup_buffer_device pointers rebound into it
// (PUP::fromMem::deviceRebind). On under +gpupool, where that buffer is a
// pool block.
static inline bool ckMigrateArenaMode() { return CkDevicePoolOn(); }

// PUP::toMem::deviceSourceHook for the pack: a source in the device pool is
// noted as read on the copy stream, so its free (the element's destructor
// runs right after the pack) parks the block until the copy has read it. Any
// other source clears *ctx, and emigrate waits for the copies on the host
// before the element is destroyed.
static void ckNotePackSource(void* ctx, const void* src, size_t bytes, void* stream)
{
  (void)bytes;
  if (hapiDevPoolContains(src)) hapiDevPoolNoteRead(src, (hapiStream_t)stream);
  else *(bool*)ctx = false;
}
#endif

// The migration to toPe is the one a load-balancing step ordered for an
// element whose every bound element joined that step with a blocking AtSync
// (waitForMigration), or that a quiet step ordered, outside +LBAsync: the only
// migration of an element with regions, counters or attachments of the
// persistent family, except those that +region_messages lets migrate at any
// time (CkPersistentBeforeMigrate). absent: the arrays whose element of rec did
// not join the step with a blocking AtSync, when that is why the migration is
// refused.
bool CkLocMgr::migratesAtSyncStep(CkLocRec* rec, int toPe, std::vector<int>& absent)
{
#if CMK_LBDB_ON
  if (_lb_args.lbAsync() || !rec->isLBOrderedMigrate() || rec->lbOrderedTo != toPe) return false;
  // At a quiet step the program has stopped every element (cell M143 quietRegions)
  const bool quiet = lbmgr->quietStepInFlight();
  for (auto itr = managers.begin(); itr != managers.end() && !quiet; ++itr)
  {
    CkMigratable* el = itr->second->getEltFromArrMgr(rec->getID());
    // AtSync(0) joins the step too, and the element keeps running
    if (el != nullptr && (!el->AtSyncStepInFlight() || !el->AtSyncStepJoinWaited()))
      absent.push_back(((CkGroupID)itr->first).idx);
  }
  // lbOrderedAsync: the record's flag, from the element that joined last
  return absent.empty() && !rec->lbOrderedAsync;
#else
  (void)rec;
  (void)toPe;
  (void)absent;
  return false;
#endif
}

/// Migrate this local element away to another processor.
void CkLocMgr::emigrate(CkLocRec* rec, int toPe)
{
  CK_MAGICNUMBER_CHECK
  if (toPe == CkMyPe())
  {
    rec->requestStay();  // checked before the holds: a request to stay replaces a pending one
    return;
  }
  // Its migration's zero-copy pup data still arriving here, or a step's resume
  // waiting for that arrival's work (cell M124 zcPupWindow): the pack would
  // send buffers the gets have not filled, or the resume would be lost. A
  // resume waits (resumeParked) only while the id is in bufferedActiveRgetMsgs.
  if (!bufferedActiveRgetMsgs.empty() && bufferedActiveRgetMsgs.count(rec->getID()) != 0)
  {
    const CmiUInt8 zid = rec->getID();
    bool parked = false;
#if CMK_LBDB_ON  // only a load balancing step parks a resume
    for (const auto& m : managers)
      if (CkMigratable* el = m.second->getEltFromArrMgr(zid)) parked = parked || el->resumeParked;
#endif
    if (parked || zcPupArrivalsBegun.count(zid) == 0)
    {
      char d[128] = "an array element";
      for (const auto& m : managers)
        if (CkMigratable* el = m.second->getEltFromArrMgr(zid))
        {
          CkDescribeObject(el, d, sizeof(d));
          break;
        }
      CkAbort("Migration of %s from PE %d to PE %d while %s [combo M124]. An element whose pup uses pup_buffer "
              "migrates again only after its previous migration has completed (its ckJustMigrated has run) and, "
              "after a load balancing step, after its ResumeFromSync: balance with blocking AtSync() steps (or pup "
              "the data by value, PUParray, under periodic load balancing or steps joined with AtSync(0)), and "
              "migrate it by a message (migrateMe, under the manual's rules for mixing it with load balancing: a "
              "reduction after ResumeFromSync first), not by a direct call (ckMigrate) before then. This protects an element that uses AtSync, or is bound to one that does; pup the data "
              "of any other element that load balancing migrates by value\n",
              d, CkMyPe(), toPe,
              parked ? "the ResumeFromSync of the load balancing step it migrated here in (its own or a bound "
                       "element's) waits for its arrival with zero-copy pup data"
                     : "its zero-copy pup (pup_buffer) data is still arriving here: the pack would send buffers "
                       "the gets have not filled");
    }
  }

  // regions, counters and attachments migrate only at a blocking AtSync step,
  // or under +region_messages at any time (CkPersistentBeforeMigrate decides)
  std::vector<int> absent;
  const bool atSyncStep = rec->persistent != nullptr && migratesAtSyncStep(rec, toPe, absent);
  if (rec->persistent != nullptr) CkPersistentBeforeMigrate(rec, atSyncStep, absent.data(), (int)absent.size());

#if CMK_GPU
  // Device channels this element receives on: their senders are told the
  // channel is closing, and each awaited acknowledgement is a migration hold
  // of the element, as are a put of the element's and a read into its
  // buffers in flight, so nothing lands in or reads from a buffer the pack
  // is about to free.
  CkDeviceChannelsBeforeMigrate(rec);
#endif
  // While the element has migration holds the migration waits; the last
  // release drives it again (CkLocRec::noteMigrationRelease).
  if (rec->migrationHolds > 0)
  {
    rec->deferMigration(toPe);
    return;
  }

  CkArrayIndex idx = rec->getIndex();
  CmiUInt8 id = rec->getID();
  const CmiUInt8 life = rec->getLife();  // rec is gone by the time the home is told

#if CMK_GPU
  // What the element holds on the device now, before the pack frees it, as
  // blocks: the destination's admission check takes exactly these on top of
  // the receive arena, since the unpack allocates them again there.
  std::vector<CmiUInt8> emigBlocks;
  if (ckAdmissionOn())
  {
    std::vector<std::pair<size_t, int>> blocks;
    hapiObjectBlocks(rec, blocks);
    for (const auto& b : blocks)
    {
      emigBlocks.push_back((CmiUInt8)b.first);
      emigBlocks.push_back((CmiUInt8)b.second);
    }
  }
#endif

#if CMK_OUT_OF_CORE
  /* Load in any elements that are out-of-core */
  for (auto itr = managers.begin(); itr != managers.end(); ++itr)
  {
    CkMigratable* el = itr->second->getEltFromArrMgr(rec->getID());
    if (el)
      if (!el->isInCore)
        CooBringIn(el->prefetchObjID);
  }
#endif

#if CMK_GPU && CMK_LBDB_ON
  // A balancer's move made at its element's safe point is not in the floor,
  // so arrivals may have taken the memory its staging copy needs: it takes
  // the block now, before anything of the move is done, or is dropped.
  void* gpuMsgEarly = nullptr;
  size_t gpuMsgEarlyBytes = 0;
  if (rec->lbMoveAtSafePoint)
  {
    rec->lbMoveAtSafePoint = false;
    if (ckAdmissionOn() && rec->isLBOrderedMigrate() && rec->lbOrderedTo == toPe)
    {
      {
        PUP::sizer p(PUP::er::IS_MIGRATION);
        pupElementsFor(p, rec, CkElementCreation_migrate);
        gpuMsgEarlyBytes = p.gpu_size();
      }
      if (gpuMsgEarlyBytes > 0)
      {
        hapiFootprintBegin(nullptr);
        const hapiError_t err = hapiMalloc(&gpuMsgEarly, gpuMsgEarlyBytes);
        hapiFootprintEnd();
        if (err != hapiSuccess)
        {
          static thread_local bool reported = false;
          if (!reported)
            CkPrintf("[%d] memory contract: a balancer's move is dropped: at its "
                     "element's safe point the device has no room for its %zu-byte "
                     "staging copy (pool free and growable %zu); the element stays\n",
                     CkMyPe(), gpuMsgEarlyBytes,
                     hapiDevPoolReachBytes(hapiDevPoolBlockFor(gpuMsgEarlyBytes)));
          reported = true;
          ckSafePointDrops++;
          rec->dropOrderedMove("no device memory for its staging copy");
          if (rec->persistent != nullptr) CkPersistentMigrationDropped(rec);
          CkDeviceChannelsMigrationDropped(rec);  // its channels closed for this move
          // A move that waited for channel work was skipped by this PE's
          // resume (orderedMoveWaiting); if that resume has run, nothing else
          // hands the step back to the element now that it stays.
          callMethod(rec, &CkMigratable::lbCheckWaitRelease);
          return;
        }
      }
    }
  }
#endif

  // Tell the array's listeners, then let all the elements know we're leaving
  callMethod(rec, &CkMigratable::ckListenersLeaving);
  callMethod(rec, &CkMigratable::ckAboutToMigrate);
  // the post API: unmatched posts are dropped, waiting matches go with the element
  for (auto& m : managers)
    if (CkMigratable* el = m.second->getEltFromArrMgr(id)) CkPostPackElement(el);
  // an owner's regions and counters leave their Converse objects, the
  // element's attachments are detached; the records go in the pack
  const bool persistentArrival = rec->persistent != nullptr && CkPersistentPack(rec, atSyncStep);
#if CMK_MEM_CHECKPOINT
  CkMemCheckPTNoteMigration();  // a rollback is refused after a migration
#endif

#if CMK_GPU
  // The channels' exports and registrations go with the buffers the pack is
  // about to free; the element reopens them on its new buffers in its pup.
  CkDeviceChannelsPack(rec);
#endif

  // Record the move in the process's table before the migration message exists: a
  // destination in this process can land the element, and write its own entry,
  // before this PE gets back from the send (W2 before W3, section 3.1).
  const int newEpoch = cache->recordEmigration(id, toPe);

  // First pass: find size of migration message
  size_t bufSize;
  size_t gpuBufSize = 0;
  size_t nGpuBufs = 0;
  {
    PUP::sizer p(PUP::er::IS_MIGRATION);
    pupElementsFor(p, rec, CkElementCreation_migrate);
    bufSize = p.size();
#if CMK_GPU
    gpuBufSize = p.gpu_size();
    nGpuBufs = p.gpu_buf_count();
#endif
  }
#if CMK_GPU
  if (gpuBufSize == 0)
  {
    // Nothing to pack after all: nothing owed.
    ckClearPendingPack(rec);
  }
#if CMK_LBDB_ON
  // A payload that outgrew the block taken at the safe point, or has none.
  if (gpuMsgEarly != nullptr && (gpuBufSize == 0 || gpuBufSize > gpuMsgEarlyBytes))
  {
    hapiCheck(hapiFree(gpuMsgEarly));
    gpuMsgEarly = nullptr;
  }
#endif
#endif
#if CMK_ERROR_CHECKING
  if (bufSize > std::numeric_limits<int>::max())
  {
    CkAbort("Cannot migrate an object with size greater than %d bytes!\n",
            std::numeric_limits<int>::max());
  }
#endif

  void* gpuMsg = nullptr;
#if CMK_GPU
  hapiStream_t migStream = nullptr;
  if (gpuBufSize > 0)
  {
    if (gpuBufSize > (size_t)std::numeric_limits<int>::max())
      CkAbort("Cannot migrate an object with more than %d bytes of device "
              "state!\n", std::numeric_limits<int>::max());
    // A staging copy, deliberately: with the element's device state copied
    // out, the element can be destroyed as soon as the pack below finishes,
    // and only this buffer has to survive until the destination has read it.
    // Handing the destination the element's own buffers instead would mean
    // keeping the element alive across the transfer. Under +gpupool hapiMalloc
    // is the device pool. The block is the runtime's, not the departing
    // element's.
#if CMK_LBDB_ON
    std::swap(gpuMsg, gpuMsgEarly);  // the block taken at the safe point, if any
#endif
    if (gpuMsg == nullptr)
    {
      hapiFootprintBegin(nullptr);
      const hapiError_t err = hapiMalloc(&gpuMsg, gpuBufSize);
      hapiFootprintEnd();
      if (err != hapiSuccess)
        CkAbort("PE %d: no device memory for the %zu-byte staging copy of an element "
                "moving to PE %d. A move copies the element's device state into a new "
                "device block%s before sending it; leave more device memory free, or "
                "move fewer elements at once.\n",
                CkMyPe(), gpuBufSize, toPe,
                hapiDevPoolOn() ? " from the pool (+gpupool)" : "");
    }
    ckStagedDeviceBlocksHeld.fetch_add(1, std::memory_order_relaxed);
    // Packed: the floor no longer has to keep these bytes free.
    ckClearPendingPack(rec);
    // The pack copies run on the migration stream, after everything already
    // queued on the legacy stream -- the ordering the copies had when they
    // were issued there.
    migStream = ckMigrationStream();
    static thread_local hapiEvent_t legacyDone = nullptr;
    if (legacyDone == nullptr)
      hapiCheck(hapiEventCreateWithFlags(&legacyDone, hapiEventDisableTiming));
    hapiCheck(hapiEventRecord(legacyDone, (hapiStream_t)0));
    hapiCheck(hapiStreamWaitEvent(migStream, legacyDone, 0));
  }
  bool packSourcesAllPool = true;
#endif

#if CMK_LBDB_ON
  // A move made somewhere other than where a balancer ordered it (a migrateMe
  // between the decision and the move, outside the AtSync contract): the
  // ordered move will never be made, so its destination is told to stop
  // waiting for it, as for an element destroyed first, and this arrival is not
  // one the balancer counts. A move ledger that recorded the move retires it
  // when the element registers wherever it lands.
  bool countedArrival = rec->isLBOrderedMigrate();
  if (countedArrival && rec->lbOrderedTo >= 0 && rec->lbOrderedTo != toPe)
  {
    if (rec->lbLedgerStep < 0)
      lbmgr->OrderedMoveDropped(rec->lbOrderedTo, !rec->lbOrderedAsync, rec->lbOrderedBy);
    rec->lbOrderedTo = -1;
    countedArrival = false;
  }
#endif

  // Allocate and pack into message
  CkArrayElementMigrateMessage* msg =
      new (bufSize, nGpuBufs, 0) CkArrayElementMigrateMessage(idx, id,
#if CMK_LBDB_ON
                                                    // The balancer counts the arrivals it ordered;
                                                    // a migrateMe is not one of them.
                                                    !countedArrival,
#else
                                                    false,
#endif
                                                    bufSize,
                                                    newEpoch, life, gpuBufSize > 0,
                                                    (int)nGpuBufs);
  msg->demandCreated = rec->demandCreated;
#if CMK_LBDB_ON
  // The kind of arrival the balancer counts this as, from the step that ordered
  // it (see CkLocRec::lbOrderedTo). The order is taken here, so the record's
  // destructor, which runs below, does not report it as dropped.
  msg->asyncArrival = countedArrival ? rec->lbOrderedAsync : rec->isAsyncMigrate();
  rec->lbOrderedTo = -1;
  // A move recorded in a step's move ledger: the destination acks this PE once
  // the element has registered there. The tag is consumed here, so the record's
  // destructor, which runs below, does not retire the move a second time.
  msg->lbLedgerSrcPe = (rec->lbLedgerStep >= 0) ? CkMyPe() : -1;
  msg->lbLedgerStep = rec->lbLedgerStep;
  // an owner whose origins must have its new access before the step resumes
  // (CkPersistentPack holds it only at a blocking step the balancer ordered)
  CkAssert(!persistentArrival || (countedArrival && !msg->asyncArrival));
  msg->persistentArrival = persistentArrival;
  rec->lbLedgerStep = -1;
#endif
#if CMK_GPU
  // An element with device state but nothing to copy out still allocates its
  // blocks again at the destination, so it asks to be admitted like a payload
  // does, without one.
  const bool needsReservation = ckAdmissionOn() && gpuBufSize == 0 && !emigBlocks.empty();
  msg->needsReservation = needsReservation;
#endif

  {
    PUP::toMem p(msg->packData, gpuMsg, PUP::er::IS_MIGRATION);
#if CMK_GPU
    p.gpuStream = (void*)migStream;
    p.deviceManifestOut = msg->gpuManifest;
    p.deviceManifestCap = nGpuBufs;
    p.deviceSourceHook = ckNotePackSource;
    p.deviceSourceCtx = &packSourcesAllPool;
#endif
    p.becomeDeleting();
    pupElementsFor(p, rec, CkElementCreation_migrate);
    if (p.size() != bufSize)
    {
      CkError(
          "ERROR! Array element claimed it was %zu bytes to a "
          "sizing PUP::er, but copied %zu bytes into the packing PUP::er!\n",
          bufSize, p.size());
      CkAbort("Array element's pup routine has a direction mismatch.\n");
    }
#if CMK_GPU
    if (p.gpu_size() != gpuBufSize || p.deviceManifestIdx != nGpuBufs)
    {
      CkError(
          "ERROR! Array element claimed %zu device bytes in %zu buffers to a "
          "sizing PUP::er, but copied %zu device bytes in %zu buffers into the "
          "packing PUP::er!\n",
          gpuBufSize, nGpuBufs, p.gpu_size(), p.deviceManifestIdx);
      CkAbort("Array element's pup routine has a device direction mismatch.\n");
    }
#endif
  }

#if CMK_GPU
  // The element is destroyed below, and its destructor frees the buffers the
  // pack copies may still be reading. A device pool source was noted as read
  // on the migration stream, so its free waits for the copy on the device; a
  // source from anywhere else has no such ordering, and the host waits for
  // the copies here.
  if (gpuBufSize > 0 && !packSourcesAllPool)
    hapiCheck(hapiStreamSynchronize(migStream));
#endif

  DEBM((AA "Migrated index size %s to %d \n" AB, idx2str(idx), toPe));

  CkMigrationStarted();
  thisProxy[toPe].immigrate(msg);

#if CMK_GPU
  if (gpuBufSize > 0)
  {
    // Dispatch the device payload from a fresh entry method rather than
    // sending it here: the element this migration is tearing down is still
    // the running one at this point, and the payload belongs to the runtime
    // rather than to it. sendGPUMsg runs once this call has returned and the
    // element is gone.
    sendGPUBuffers[id] = GPUMigrateData(toPe, gpuBufSize, gpuMsg, (void*)migStream,
                                        std::move(emigBlocks));
    thisProxy[CkMyPe()].sendGPUMsg(id);
  }
  else if (needsReservation)
  {
    // Size 0: reserve the blocks, there is nothing to pull. The destination
    // grants to itself and releases the element's own message.
    thisProxy[toPe].requestArrival(id, 0, CkMyPe(), (int)emigBlocks.size(),
                                   emigBlocks.data());
  }
#endif

  duringMigration = true;
  for (auto itr = managers.begin(); itr != managers.end(); ++itr)
  {
    itr->second->deleteElt(id);
  }
  duringMigration = false;
  // Held here for an element of a bound array not created yet: it will be created
  // where its siblings are.
  if (hasBufferedMsgs(id)) notifyArrays(id, toPe);

  CkLocEntry moved;
  moved.id = id;
  moved.pe = toPe;
  moved.epoch = newEpoch;
  moved.life = life;
  informHome(idx, moved);

#if CMK_GLOBAL_LOCATION_UPDATE
  // Other processes recorded this move before it was acted on (UpdateLocation, from
  // the balancer's decision), with an epoch counted from their own entry. This
  // broadcast carries the element's true epoch, so a process whose count fell short
  // cannot have the entry overwritten by an older reply still in flight. The home
  // was told above and ignores the duplicate by epoch. Cost: one group broadcast
  // per migration, in this build mode only.
  DEBM((AA "Global location update. idx %s assigned to %d \n" AB, idx2str(idx), toPe));
  thisProxy.updateLocation(idx, moved);
#endif

  CK_MAGICNUMBER_CHECK
}

#if CMK_LBDB_ON
void CkLocMgr::informLBPeriod(CkLocRec* rec, int lb_ideal_period)
{
  callMethod(rec, &CkMigratable::recvLBPeriod, (void*)&lb_ideal_period);
}

void CkLocMgr::metaLBCallLB(CkLocRec* rec)
{
  callMethod(rec, &CkMigratable::metaLBCallLB);
}

void CkLocMgr::lbCheckWaitRelease(CkLocRec* rec)
{
  callMethod(rec, &CkMigratable::lbCheckWaitRelease);
}

// Each element of the location in turn, in the managers' order (unspecified).
double CkLocMgr::staticStepLoad(void* rec, double measured)
{
  CkLocRec* r = (CkLocRec*)rec;
  r->getLocMgr()->callMethod(r, &CkMigratable::lbStepLoad, &measured);
  return measured;
}

// A model-loaded element's load is the value it set, used once: a step at
// which it set none reads 0, as an element that is not measured did before.
// Then the element's own figure for the step.
void CkMigratable::lbStepLoad(void* data)
{
  double& load = *(double*)data;
  if (!usesAutoMeasure)
  {
    load = modelLoad;
    modelLoad = 0.0;
  }
  load = predictLBLoad(load);
  if (!std::isfinite(load) || load < 0.0)
    CkAbort("predictLBLoad of element %s returned %g: a load is a time in seconds, 0 or more "
            "[combo M74]",
            idx2str(thisIndexMax), load);
}
#endif

/**
  Migrating array element is arriving on this processor.
*/
void CkLocMgr::immigrate(CkArrayElementMigrateMessage* msg)
{
  const CkArrayIndex& idx = msg->idx;

  if (!hasManagersFor(msg))
  {
    // Some array managers haven't registered yet -- buffer the message
    DEBM((AA "Buffering %s immigrate msg waiting for array registration\n" AB,
          idx2str(idx)));
    pendingImmigrate.push_back(msg);
    return;
  }

#if CMK_GPU
  // The device payload is a separate send and may not be here yet. Hold the
  // host message until it lands; immigrateGPU resumes from the other side.
  if (msg->hasGPUMsg && receivedDeviceMsgs.find(msg->id) == receivedDeviceMsgs.end())
  {
    bufferedHostMigrateMsgs[msg->id] = msg;
    return;
  }
  // Device state but no payload: held until the admission check has reserved
  // the element's blocks; admitArrivals releases it.
  if (msg->needsReservation && grantedArrivals.find(msg->id) == grantedArrivals.end())
  {
    bufferedHostMigrateMsgs[msg->id] = msg;
    return;
  }
  immigrateWithDevice(msg);
}

/// Both halves of the migration are in hand: unpack the element, reading its
/// device state out of the landed payload.
void CkLocMgr::immigrateWithDevice(CkArrayElementMigrateMessage* msg)
{
  const CkArrayIndex& idx = msg->idx;
  void* gpuData = nullptr;
  if (msg->hasGPUMsg)
  {
    auto it = receivedDeviceMsgs.find(msg->id);
    CmiAssert(it != receivedDeviceMsgs.end());
    gpuData = it->second;
    receivedDeviceMsgs.erase(it);
  }
  PUP::fromMem p(msg->packData, gpuData, PUP::er::IS_MIGRATION);
  // Every device buffer of the unpack is checked against the sender's
  // manifest. In arena mode pup_buffer_device rebinds into the receive arena
  // instead of copying out of it; PUPMode::DEVICE buffers are still copied,
  // on the unpack stream.
  const bool gpuArena = msg->hasGPUMsg && ckMigrateArenaMode();
  if (msg->hasGPUMsg)
  {
    p.deviceManifestIn = msg->gpuManifest;
    p.deviceManifestCount = (size_t)msg->nGpuBufs;
    p.deviceRebind = gpuArena;
    p.gpuStream = (void*)ckUnpackStream();
  }
#else
  PUP::fromMem p(msg->packData, PUP::er::IS_MIGRATION);
#endif

  insertID(idx, msg->id);

  if (elementNrec(msg->id) != nullptr)
    CkAbort("Array element %s arrived on PE %d after an element of an array bound to its"
            " array was inserted there. Do not insert a bound element while the other"
            " elements of its index may be migrating; insert it before, or after the"
            " migration has completed [combo M95].",
            idx2str(idx), CkMyPe());

  // Create a record for this element. The record tells the balancer of an
  // arrival it holds its barrier for; an asynchronous one is reported below,
  // once the element has registered.
  CkLocRec* rec = createLocal(idx, true, msg->ignoreArrival || msg->asyncArrival || msg->persistentArrival,
                              false /* home told on departure */, msg->epoch, msg->life);
  rec->demandCreated = msg->demandCreated;
#if CMK_LBDB_ON
  // Reported once the owner's origins have acknowledged their access updates
  // (CkPersistentArrived), with the move ledger's ack below.
  if (msg->persistentArrival)
  {
    rec->arrivalReportHeld = true;
    rec->heldLedgerSrcPe = msg->lbLedgerSrcPe;
    rec->heldLedgerStep = msg->lbLedgerStep;
  }
#endif

  CmiAssert(CpvAccess(newZCPupGets).empty());  // Ensure that vector is empty
  // Create the new elements as we unpack the message
#if CMK_GPU
  // What the unpack allocates is the arriving element's, though its entry
  // method is not what is running, and it is served from the arrival set the
  // admission check took for it, if any.
  hapiFootprintBegin(rec);
  {
    auto ls = arrivalSets.find(msg->id);
    hapiPreallocBegin(ls != arrivalSets.end() ? &ls->second : nullptr);
  }
#endif
  pupElementsFor(p, rec, CkElementCreation_migrate);
#if CMK_GPU
  hapiPreallocEnd();
  hapiFootprintEnd();
  // A grant without a payload is retired here, once the element it was
  // reserved for has unpacked (a payload's is retired by immigrateGPU taking
  // its arena).
  if (msg->needsReservation) grantedArrivals.erase(msg->id);
#endif
  bool zcRgetsActive = !CpvAccess(newZCPupGets).empty();
#if CMK_GPU
  // What the unpack did not take goes back: here if the element waits for
  // zerocopy gets, else once ckJustMigrated has run (below).
  if (zcRgetsActive) releaseArrivalSet(msg->id);
#endif
  if (zcRgetsActive)
  {
    // newZCPupGets is not empty, rgets need to be launched
    // newZCPupGets is populated with NcpyOperationInfo during pupElementsFor by
    // pup_buffer calls that require Rgets Issue Rgets using the populated newZCPupGets
    // vector
    zcPupIssueRgets(msg->id, this);
  }
  CpvAccess(newZCPupGets).clear();  // Clear this to reuse the vector
  if (p.size() != msg->length)
  {
    CkError(
        "ERROR! Array element claimed it was %d bytes to a"
        "packing PUP::er, but %zu bytes in the unpacking PUP::er!\n",
        msg->length, p.size());

    CkAbort("Array element's pup routine has a direction mismatch.\n");
  }

#if CMK_LBDB_ON
  // An asynchronous arrival, reported once the element is registered as a
  // client of the AtSync barrier: CentralLB tallies these in
  // future_migrates_completed and holds the end of the step -- and with it the
  // next step -- until every one of them is in, and the last one can release
  // the barrier inside this call, which must not fire without the element.
  if (!msg->ignoreArrival && msg->asyncArrival)
    getLBMgr()->Migrated(rec->getLdHandle(), false);
  // The element is registered here: retire its entry in the source's move
  // ledger. This ack is what releases the source's share of the step's resume.
  if (msg->lbLedgerSrcPe >= 0 && !msg->persistentArrival)
    CProxy_LBManager(_lbmgr)[msg->lbLedgerSrcPe].ledgerRetire(thisgroup.idx, msg->id,
                                                              msg->lbLedgerStep);
#endif

#if CMK_GPU
  if (msg->hasGPUMsg)
  {
    // An unpack that asked for fewer device buffers than were packed is a
    // direction mismatch too, one the per-buffer check cannot see.
    if (p.deviceManifestIdx != p.deviceManifestCount)
      CkAbort("Device pup direction mismatch: sender packed %zu device buffers "
              "but the unpack consumed only %zu",
              p.deviceManifestCount, p.deviceManifestIdx);
    // The copies out of the receive arena finish before the element runs, and
    // before the arena can be freed. Rebound buffers need no copy.
    if (p.deviceManifestIdx > p.deviceReboundCount)
      hapiCheck(hapiStreamSynchronize(ckUnpackStream()));
    if (p.deviceReboundCount > 0)
    {
      // The arena is the element's storage now: hapiFreeMigratable of its
      // last rebound buffer frees it. Its extent is the packed region's,
      // recomputed from the manifest.
      size_t extent = 0;
      for (int i = 0; i < msg->nGpuBufs; ++i)
        extent = PUP::alignDeviceOffset(extent) + msg->gpuManifest[i];
      hapiArenaRegister(gpuData, extent, p.deviceReboundCount);
      // And it is the element's footprint on this PE: charged to it, so the
      // element does not read as holding nothing. Its free takes it back.
      hapiFootprintCharge(gpuData, extent, rec);
    }
    else
    {
      // The element's own device buffers now hold copies of everything in
      // the received payload, so the receive buffer is finished with. The
      // sender's staged copy is not this side's concern: its source callback
      // releases it.
      hapiCheck(hapiFree(gpuData));
    }
    // Either way the landing is over: the block is freed, or it is the
    // element's own storage from here on.
    ckLandingDeviceBlocksHeld.fetch_sub(1, std::memory_order_relaxed);
  }
#endif

  if (!zcRgetsActive)
  {
    CkMigrationFinished();
    // an owner's regions are complete: its origins get their access updates
    persistentArrived(rec);
#if CMK_GPU
    // The element's blocks were reserved with what it allocates in
    // ckJustMigrated (charged to it at its source), so the set serves these
    // calls too and goes back only after them: given back earlier, it could
    // be granted to a held arrival first.
    {
      auto ls = arrivalSets.find(msg->id);
      hapiPreallocBegin(ls != arrivalSets.end() ? &ls->second : nullptr);
    }
#endif
    // The listeners, ckJustMigrated, the missed broadcasts (callArrived)
    if (callArrived(rec)) callMethod(rec, &CkMigratable::lbCheckWaitRelease);
#if CMK_GPU
    hapiPreallocEnd();
    releaseArrivalSet(msg->id);
#endif
  }

  delete msg;
}

#if CMK_GPU
/// Source callback for a migration payload: the transport has finished reading
/// the staged copy, so it goes back to the device allocator.
///
/// CkCallback(CkCallbackFn, param) records the PE that built it and routes back
/// there however far the buffer travelled, so this runs on the sending PE --
/// the same context the old finishGPUSend entry method ran in. `param` names
/// the staged block and the location manager, which is told the block is free.
struct CkStagedPayload
{
  CkGroupID mgr;
  void* data;
};
static void gpuMigrateStagedFree(void* param, void* msg)
{
  CkStagedPayload* s = (CkStagedPayload*)param;
  hapiCheck(hapiFree(s->data));
  ckStagedDeviceBlocksHeld.fetch_sub(1, std::memory_order_relaxed);
  CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(s->mgr);
  if (mgr != nullptr) mgr->stagedPayloadSent();
  delete s;
}

void CkLocMgr::stagedPayloadSent()
{
  // The freed block may be what a held arrival on this PE waits for.
  if (!heldArrivals.empty()) admitArrivals();
}

void CkLocMgr::sendGPUMsg(CmiUInt8 id)
{
  if (ckAdmissionOn())
  {
    // Ask to be admitted first; the payload waits in its block until the
    // destination grants it.
    const GPUMigrateData& gpuData = sendGPUBuffers.at(id);
    thisProxy[gpuData.toPe].requestArrival(
        id, (int)gpuData.size, CkMyPe(), (int)gpuData.blocks.size(),
        const_cast<CmiUInt8*>(gpuData.blocks.data()));
    return;
  }
  dispatchGPUMsg(id);
}

void CkLocMgr::arrivalGranted(CmiUInt8 id)
{
  if (sendGPUBuffers.find(id) == sendGPUBuffers.end())
    CkAbort("PE %d: arrival granted for migration %llu, which has no payload here",
            CkMyPe(), (unsigned long long)id);
  dispatchGPUMsg(id);
}

void CkLocMgr::dispatchGPUMsg(CmiUInt8 id)
{
  auto it = sendGPUBuffers.find(id);
  CmiAssert(it != sendGPUBuffers.end());
  const GPUMigrateData gpuData = it->second;  // by value: the entry goes now
  sendGPUBuffers.erase(it);

  // The staged block has to outlive this send -- the transport may still be
  // reading it -- but the zerocopy layer already reports exactly that, through
  // the buffer's source callback. Hand it ownership rather than keeping the
  // entry alive and waiting for the destination to send an ack back. The
  // buffer names the stream the pack copied on, so the transport reads the
  // block only after those copies.
  CkStagedPayload* staged = new CkStagedPayload{ckGetGroupID(), gpuData.data};
  thisProxy[gpuData.toPe].immigrateGPU(
      id, (int)gpuData.size,
      CkDeviceBuffer(gpuData.data, CkCallback(gpuMigrateStagedFree, staged),
                     (hapiStream_t)gpuData.stream));
}

// Destination: grant the arrival now, or hold it until the pool can take it
// above the floor.
void CkLocMgr::requestArrival(CmiUInt8 id, int size, int srcPe, int n, CmiUInt8* blocks)
{
  HeldArrival d;
  d.id = id;
  d.size = size;
  d.srcPe = srcPe;
  d.blocks.assign(blocks, blocks + n);
  d.footprint = 0;
  d.largest = hapiDevPoolBlockFor((size_t)size);
  for (int k = 0; k + 1 < n; k += 2)
  {
    d.footprint += (size_t)blocks[k] * (size_t)blocks[k + 1];
    d.largest = std::max(d.largest, (size_t)blocks[k]);
  }
  d.since = CkWallTimer();
  // Until its grant the element exists nowhere -- packed at the source, not
  // yet created here -- and no message for it is in flight: counted for
  // quiescence detection, which would otherwise see none.
  QdCreate(1);
  heldArrivals.push_back(d);
  admitArrivals();
}

// The admitted element has unpacked and, unless it waits for zerocopy gets
// (then this runs right after the unpack), run ckJustMigrated, served from its
// arrival set. Whatever it did not take -- everything, for an element that
// rebound its buffers into the arena -- goes back to the pool, where a held
// arrival may fit now.
void CkLocMgr::releaseArrivalSet(CmiUInt8 id)
{
  auto it = arrivalSets.find(id);
  if (it == arrivalSets.end()) return;
  for (auto& e : it->second) hapiDevPoolFree(e.second);
  arrivalSets.erase(it);
  if (!heldArrivals.empty()) admitArrivals();
}

// Not re-entrant: the loop holds a reference into heldArrivals while it
// takes memory and sends the grant, and a nested call -- a free that admits --
// would pop that entry from under it, granting it twice. A nested call only
// asks the running loop for another round.
void CkLocMgr::admitArrivals()
{
  if (admittingArrivals)
  {
    admitArrivalsAgain = true;
    return;
  }
  admittingArrivals = true;
  do
  {
    admitArrivalsAgain = false;
    admitArrivalsLoop();
  } while (admitArrivalsAgain && !heldArrivals.empty());
  admittingArrivals = false;
}

void CkLocMgr::admitArrivalsLoop()
{
  // A held arrival is tried again from the scheduler, after 2 ms at first and
  // twice as long each time it is still held, up to 100 ms. Frees, payload
  // completions and arrivals on this PE try it at once; the timer covers what
  // they do not see (a pack on another PE of the device, another process).
  // The timer carries the group id, not this: the manager is deleted with its
  // last array (deleteManager), and the timer cannot be cancelled.
  auto scheduleRetry = [this]() {
    if (arrivalRetryScheduled) return;
    arrivalRetryScheduled = true;
    CcdCallFnAfter(
        [](void* gid, double) {
          CkLocMgr* m = (CkLocMgr*)CkLocalBranch(*(CkGroupID*)gid);
          delete (CkGroupID*)gid;
          if (m == nullptr) return;
          m->arrivalRetryScheduled = false;
          m->admitArrivals();
        },
        new CkGroupID(ckGetGroupID()), arrivalRetryMs);  // milliseconds
    arrivalRetryMs = std::min(arrivalRetryMs * 2.0, 100.0);
  };
  // Strictly in arrival order: a large arrival is not starved by smaller ones
  // taking the bytes it waits for.
  while (!heldArrivals.empty())
  {
    HeldArrival& d = heldArrivals.front();
    size_t reach = 0, floor = 0;
    // An arrival that has waited this long is past anything the plan accounted
    // for -- memory another allocation took, or a cycle of payloads each
    // waiting on the other's arrival. It is taken anyway: the allocation then
    // succeeds or fails as it would with no admission check, rather than
    // hanging the job.
    static const double timeout = 120.0;
    const double waited = CkWallTimer() - d.since;
    const bool expired = waited > timeout;
    if (expired)  // printed once: an expired arrival is admitted in this pass
      CkPrintf("[%d] WARNING: admitting a %d-byte migration arrival (+%zu bytes of "
               "element state) after %.0f s without the admission check's guarantee\n",
               CkMyPe(), d.size, d.footprint, waited);
    // The arrival stays held: reported once per PE, warned once at 30 s.
    auto hold = [&]() {
      if (!d.reported && arrivalHolds++ == 0)
        CkPrintf("[%d] memory contract: a migration arrival waits for device memory "
                 "(admission check)\n", CkMyPe());
      d.reported = true;
      if (waited > 30.0 && !d.warned)
      {
        d.warned = true;
        CkPrintf("[%d] WARNING: a %d-byte migration arrival (+%zu bytes of element "
                 "state) has waited %.0f s for device memory (pool free and growable %zu, "
                 "owed packs on this device %zu). The balancer planned this step against "
                 "more memory than the device has now.\n",
                 CkMyPe(), d.size, d.footprint, waited, reach, floor);
      }
      scheduleRetry();
    };
    const size_t need = hapiDevPoolBlockFor((size_t)d.size) + d.footprint;
    if (!expired && !ckArrivalAdmissible(need, d.largest, &reach, &floor))
    {
      hold();
      return;
    }
    // Admissible by bytes: now take the arena and the element's blocks for
    // real, each from what the pool has free first, else by growing into the
    // device memory the check counted. By shape they may not fit, which the
    // byte check cannot see, or another process may have taken that memory:
    // this then waits, like any other held arrival, for a free.
    char* arena = nullptr;
    std::multimap<size_t, void*> set;
    const bool taken = expired || ckTakeArrivalSet(d.size, d.blocks, &arena, set);
    if (!taken)
    {
      hold();
      return;
    }
    if (expired && d.size > 0)
    {
      // Past the timeout: the arena the plain way, growing the pool if it
      // must; the element's unpack then allocates for itself.
      hapiFootprintBegin(nullptr);
      const hapiError_t err = hapiMalloc((void**)&arena, (size_t)d.size);
      hapiFootprintEnd();
      if (err != hapiSuccess)
        CkAbort("PE %d: a migration arrival from PE %d waited %.0f s for device memory "
                "and the device still has no room for its %d-byte receive buffer (pool "
                "free and growable %zu). Moves in both directions between two nearly "
                "full devices can wait on each other, each device's memory held by "
                "payloads staged for the other; leave more device memory free.\n",
                CkMyPe(), d.srcPe, waited, d.size, hapiDevPoolReachBytes(d.largest));
    }
    const CmiUInt8 id = d.id;
    const int size = d.size;
    const int srcPe = d.srcPe;
    grantedArrivals[id] = arena;
    if (!set.empty()) arrivalSets[id] = std::move(set);
    heldArrivals.pop_front();
    QdProcess(1);  // the hold counted in requestArrival
    arrivalRetryMs = 2.0;
    if (size == 0)
    {
      // Nothing to pull: this grant only reserves the arriving element's
      // blocks, and the element's own message is what waits for it. Released
      // through the scheduler, since immigrate() ends in releaseArrivalSet,
      // which admits. If the grant beat the message, immigrate() finds the id
      // in grantedArrivals when it arrives.
      auto h = bufferedHostMigrateMsgs.find(id);
      if (h != bufferedHostMigrateMsgs.end())
      {
        CkArrayElementMigrateMessage* m = h->second;
        bufferedHostMigrateMsgs.erase(h);
        thisProxy[CkMyPe()].immigrate(m);
      }
    }
    else
    {
      thisProxy[srcPe].arrivalGranted(id);
    }
  }
}

/// Post variant: supply the device buffer the payload should land in. The
/// transport writes into it and then runs the delivery variant below.
///
/// The buffer is recorded here under the element's id; the delivery variant
/// also receives it as its `data` argument.
void CkLocMgr::immigrateGPU(CmiUInt8& id, int& size, char*& data,
                            CkDeviceBufferPost* post)
{
  // Under +gpupool hapiMalloc is the device pool, and the receive buffer is
  // the arena the arriving element's buffers are rebound into, taken when the
  // admission check granted the arrival (every payload asks first). Without
  // the pool it is allocated here. Charged to nobody here; the unpack charges
  // it to the element it becomes storage for.
  void* recvBuf = nullptr;
  auto granted = grantedArrivals.find(id);
  if (granted != grantedArrivals.end())
  {
    recvBuf = granted->second;
    grantedArrivals.erase(granted);
  }
  if (recvBuf == nullptr)
  {
    hapiFootprintBegin(nullptr);
    const hapiError_t err = hapiMalloc(&recvBuf, (size_t)size);
    hapiFootprintEnd();
    if (err != hapiSuccess)
      CkAbort("PE %d: no device memory for the %d-byte receive buffer of an arriving "
              "element's device state; leave more device memory free, or move fewer "
              "elements at once.\n",
              CkMyPe(), size);
  }
  ckLandingDeviceBlocksHeld.fetch_add(1, std::memory_order_relaxed);
  if (ckMigrateArenaMode()) post[0].hapi_stream = ckArrivalStream();
  data = (char*)recvBuf;
  postedDeviceBuffers[id] = recvBuf;
}

void CkLocMgr::immigrateGPU(CmiUInt8 id, int size, char* data)
{
  // Only now has the transfer landed. The buffer moves from posted to
  // received here and not in the post method above, because immigrate() reads
  // receivedDeviceMsgs to decide whether the device half is ready -- seeing a
  // merely posted buffer there would let it unpack from memory the transport
  // has not written yet.
  auto posted = postedDeviceBuffers.find(id);
  CmiAssert(posted != postedDeviceBuffers.end());
  receivedDeviceMsgs[id] = posted->second;
  postedDeviceBuffers.erase(posted);

  // If the host message beat us here it is parked; this was the missing half.
  auto host = bufferedHostMigrateMsgs.find(id);
  if (host != bufferedHostMigrateMsgs.end())
  {
    CkArrayElementMigrateMessage* msg = host->second;
    bufferedHostMigrateMsgs.erase(host);
    immigrateWithDevice(msg);
  }
}
#endif

void CkLocMgr::restore(const CkArrayIndex& idx, CmiUInt8 id, PUP::er& p)
{
  insertID(idx, id);

  // Directories are rebuilt from the restored elements, so tell the home.
  CkLocRec* rec = createLocal(idx, false, false, true);

  // Create the new elements as we unpack the message
  {
#if CMK_GPU
    CkDeviceChargeScope charge(rec);  // device memory the element rebuilds is its own
#endif
    pupElementsFor(p, rec, CkElementCreation_restore);
  }

  callMethod(rec, &CkMigratable::ckJustRestored);
}

/// Insert and unpack this array element from this checkpoint (e.g., from CkLocation::pup)
void CkLocMgr::resume(const CkArrayIndex& idx, CmiUInt8 id, PUP::er& p, bool notify,
                      bool rebuild, int epoch, CmiUInt8 life)
{
  insertID(idx, id);

  CkLocRec* rec = createLocal(idx, false, false, notify /* home doesn't know yet */,
                              epoch, life);

  // Create the new elements as we unpack the message
  {
#if CMK_GPU
    CkDeviceChargeScope charge(rec);  // device memory the element rebuilds is its own
#endif
    pupElementsFor(p, rec, CkElementCreation_resume, rebuild);
  }

  callArrived(rec);
}

/********************* LocMgr: UTILITY ****************/
void CkMagicNumber_impl::badMagicNumber(int expected, const char* file, int line,
                                        void* obj) const
{
  CkError(
      "FAILURE on pe %d, %s:%d> Expected %p's magic number "
      "to be 0x%08x; but found 0x%08x!\n",
      CkMyPe(), file, line, obj, expected, magic);
  CkAbort(
      "Bad magic number detected!  This implies either\n"
      "the heap or a message was corrupted!\n");
}
CkMagicNumber_impl::CkMagicNumber_impl(int m) : magic(m) {}

/// Return true if this array element lives on another processor
bool CkLocMgr::isRemote(const CkArrayIndex& idx, int* onPe) const
{
  int pe = whichPe(idx);
  /* not definitely a remote element */
  if (pe == -1 || pe == CkMyPe())
    return false;
  // element is indeed remote
  *onPe = pe;
  return true;
}

static const char* rec2str[] = {
    "base (INVALID)",  // Base class (invalid type)
    "local",           // Array element that lives on this Pe
};

// If we are deleting our last array manager set duringDestruction to true to
// avoid sending out unneeded reclaimRemote messages.
void CkLocMgr::setDuringDestruction(bool _duringDestruction)
{
  duringDestruction = (_duringDestruction && managers.size() == 1);
}

// Add given element array record at idx, replacing the existing record
void CkLocMgr::insertRec(CkLocRec* rec, const CmiUInt8& id)
{
  CkLocRec* old_rec = elementNrec(id);
  hash[id] = rec;
  delete old_rec;
}

// Call this on an unrecognized array index
static void abort_out_of_bounds(const CkArrayIndex& idx)
{
  CkPrintf("ERROR! Unknown array index: %s\n", idx2str(idx));
  CkAbort("Array index out of bounds\n");
}

// Look up array element in hash table.  Return NULL if not there.
CkLocRec* CkLocMgr::elementNrec(const CmiUInt8 id) const
{
  LocRecHash::const_iterator it = hash.find(id);
  return it == hash.end() ? NULL : it->second;
}

struct LocalElementCounter : public CkLocIterator
{
  unsigned int count;
  LocalElementCounter() : count(0) {}
  void addLocation(CkLocation& loc) { ++count; }
};

unsigned int CkLocMgr::numLocalElements()
{
  LocalElementCounter c;
  iterate(c);
  return c.count;
}

/********************* LocMgr: LOAD BALANCE ****************/

#if !CMK_LBDB_ON
// Empty versions of all load balancer calls
void CkLocMgr::startInserting(void) {}
void CkLocMgr::doneInserting(void) {}
#endif

#if CMK_LBDB_ON
void CkLocMgr::initLB(CkGroupID lbmgrID_, CkGroupID metalbID_)
{  // Find and register with the load balancer
  lbmgr = (LBManager*)CkLocalBranch(lbmgrID_);
  if (lbmgr == nullptr)
    CkAbort("LBManager not yet created?\n");
  DEBL((AA "Connected to load balancer %p\n" AB, lbmgr));
  if (_lb_args.metaLbOn())
  {
    the_metalb = (MetaBalancer*)CkLocalBranch(metalbID_);
    if (the_metalb == 0)
      CkAbort("MetaBalancer not yet created?\n");
  }
  syncBarrier = CkSyncBarrier::object();
  if (syncBarrier == nullptr)
    CkAbort("CkSyncBarrier not yet created?\n");
  // Register myself as an object manager
  LDOMid myId;
  myId.id = thisgroup;
  LDCallbacks myCallbacks;
  myCallbacks.migrate = (LDMigrateFn)CkLocRec::staticMigrate;
  myCallbacks.setStats = NULL;
  myCallbacks.queryEstLoad = NULL;
  myCallbacks.metaLBResumeWaitingChares =
      (LDMetaLBResumeWaitingCharesFn)CkLocRec::staticMetaLBResumeWaitingChares;
  myCallbacks.metaLBCallLBOnChares =
      (LDMetaLBCallLBOnCharesFn)CkLocRec::staticMetaLBCallLBOnChares;
  myCallbacks.stepLoad = CkLocMgr::staticStepLoad;
  myLBHandle = lbmgr->RegisterOM(myId, this, myCallbacks);

  // Tell the lbdb that I'm registering objects
  lbmgr->RegisteringObjects(myLBHandle);

  // Set up callbacks for this LocMgr to call Registering/DoneRegistering during
  // each AtSync.
  lbBarrierBeginReceiver = syncBarrier->addBeginReceiver([=]() {
    DEBL((AA "CkLocMgr AtSync Receiver called\n" AB));
    lbmgr->RegisteringObjects(myLBHandle);
  });
  lbBarrierEndReceiver =
      syncBarrier->addEndReceiver([=]() { lbmgr->DoneRegisteringObjects(myLBHandle); });
}

void CkLocMgr::startInserting(void) { lbmgr->RegisteringObjects(myLBHandle); }
void CkLocMgr::doneInserting(void) { lbmgr->DoneRegisteringObjects(myLBHandle); }
#endif

#include "CkLocation.def.h"
