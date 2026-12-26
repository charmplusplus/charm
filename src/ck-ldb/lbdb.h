/**
 * \addtogroup CkLdb
*/
/*@{*/

#ifndef LBDBH_H
#define LBDBH_H

/* First: reconverse's converse.h does not pull in conv-mach-opt.h, and the
   CMK_GPU / CMK_CUDA tests below must see the build options. */
#include "conv-mach-opt.h"
#include "converse.h"
#include "charm.h"
#include "middle.h"

#ifndef __STDC_FORMAT_MACROS
# define __STDC_FORMAT_MACROS
#endif
#ifndef __STDC_LIMIT_MACROS
# define __STDC_LIMIT_MACROS
#endif
#include <inttypes.h>
#include <cstring>
#include <list>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "pup_stl.h"

class LBManager;//Forward declaration

//typedef float floatType;
// type defined by build option
#ifndef CMK_LBTIME_TYPE
#define CMK_LBTIME_TYPE double
#endif
typedef CMK_LBTIME_TYPE LBRealType;

#define COMPRESS_LDB	1

extern int _lb_version;

  /*  User-defined object ID is 4 ints long (as defined in converse.h) */
  /*  as OBJ_ID_SZ */

#if CMK_LBDB_ON
struct LDHandle {
  void *handle;            // pointer to LBDB
};
#else
typedef int LDHandle;
#endif

struct LDOMid {
  CkGroupID id;
  bool operator==(const LDOMid& omId) const {
    return id == omId.id?true:false;
  }
  bool operator<(const LDOMid& omId) const {
    return id < omId.id?true:false;
  }
  bool operator!=(const LDOMid& omId) const {
    return id == omId.id?false:true;
  }
  inline void pup(PUP::er &p);
};

struct LDOMHandle {
//  void *user_ptr;
  LDOMid id;
  int handle;		// index to LBOM
  inline void pup(PUP::er &p);

  bool operator==(const LDOMHandle &obj) const {
    return (this->handle == obj.handle && this->id == obj.id);
  }
};

/* LDObjKey uniquely identify one object */
struct LDObjKey {
  /// Id of the location manager for this object
  LDOMid omId;
  CmiUInt8 objId;
public:
  bool operator==(const LDObjKey& obj) const {
    return (bool)(omId == obj.omId && objId == obj.objId);
  }
  bool operator<(const LDObjKey& obj) const {
    if (omId < obj.omId) return true;
    else if (omId == obj.omId) return objId < obj.objId;
    else return false;
  }
  inline LDOMid &omID() { return omId; }
  inline CmiUInt8 &objID() { return objId; }
  inline const LDOMid &omID() const { return omId; }
  inline const CmiUInt8 &objID() const { return objId; }
  inline void pup(PUP::er &p);
};

// Hash the complete load-balancing identity. Equality still verifies both
// fields, so hash collisions cannot alias objects from different managers.
struct LDObjKeyHash {
  std::size_t operator()(const LDObjKey &key) const noexcept {
    uint64_t hash = static_cast<uint64_t>(key.objID());
    hash ^= static_cast<uint64_t>(key.omID().id.idx) +
            UINT64_C(0x9e3779b97f4a7c15) + (hash << 6) + (hash >> 2);
    hash ^= hash >> 30;
    hash *= UINT64_C(0xbf58476d1ce4e5b9);
    hash ^= hash >> 27;
    hash *= UINT64_C(0x94d049bb133111eb);
    hash ^= hash >> 31;
    return static_cast<std::size_t>(hash);
  }
};

#if CMK_CUDA
// CUPTI external-correlation IDs carry only 64 bits, while a Charm++ load-
// balancing identity contains both an object-manager ID and an element ID.
// This table assigns process-local tokens without discarding either part of
// that identity.
//
// Append-only for the lifetime of the process: a token is never reassigned,
// reused for a different identity, or dropped. That is what lets each PE cache
// its own lookups without an invalidation protocol, including across migration
// -- a destination PE simply misses once and interns the same token the source
// already holds. Synchronization is left to the owner, which serializes the
// few paths that reach it.
class GpuObjectTokenTable {
public:
  static constexpr uint64_t noObjectToken() { return UINT64_MAX; }

  bool intern(const LDObjKey &key, uint64_t &token) {
    auto found = keyToToken_.find(key);
    if (found != keyToToken_.end()) {
      token = found->second;
      return true;
    }
    if (nextToken_ == noObjectToken()) return false;

    token = nextToken_++;
    keyToToken_.emplace(key, token);
    tokenToKey_.emplace(token, key);
    return true;
  }

  bool resolve(uint64_t token, LDObjKey &key) const {
    auto found = tokenToKey_.find(token);
    if (found == tokenToKey_.end()) return false;
    key = found->second;
    return true;
  }

  std::size_t size() const { return keyToToken_.size(); }

private:
  std::unordered_map<LDObjKey, uint64_t, LDObjKeyHash> keyToToken_;
  std::unordered_map<uint64_t, LDObjKey> tokenToKey_;
  uint64_t nextToken_ = 1;
};
#endif

typedef int LDObjIndex;
typedef int LDOMIndex;

struct LDObjHandle {
  LDOMHandle omhandle;
  CmiUInt8 id;
  LDObjIndex  handle;
  inline const LDOMid &omID() const { return omhandle.id; }
  inline const CmiUInt8 &objID() const { return id; }
  inline void pup(PUP::er &p);
  
  inline bool operator==(const LDObjHandle &obj) const {
    return (this == &obj) || ((this->id == obj.id) &&
      (this->handle == obj.handle) &&
      (this->omhandle == obj.omhandle)
    );
  }
};

// The LB user data record of each object on this PE: the sizes claimed with
// LBRegisterObjUserData, in claim order, and the well-known slots, claimed
// on demand (LBRegisterObjPosition, LBRegisterObjSfcKey). Every PE claims
// the same, in the same order, before its first statistics collection or
// the first statistics message it unpacks (freeze); a claim after that
// aborts.
class LBUserDataLayout {
int length;
int positionOffset;  // of an LBPositionSlot, or -1
int sfcKeyOffset;    // of an LBSfcKeySlot, or -1
bool frozen;
public:
  LBUserDataLayout(): length(0), positionOffset(-1), sfcKeyOffset(-1), frozen(false) {}
  int claim(int size);
  int claimPosition();
  int claimSfcKey();
  void freeze() { frozen = true; }
  int size() const { return length; }
  int position() const { return positionOffset; }
  int sfcKey() const { return sfcKeyOffset; }
  bool hasSlots() const { return positionOffset >= 0 || sfcKeyOffset >= 0; }
};

CkpvExtern(LBUserDataLayout, lbobjdatalayout);

// The well-known slots of a record; present is nonzero when the slot holds a
// value. 16 bytes each, so a claim after them stays 8-byte aligned.
struct LBPositionSlot {
  float pos[3];
  CmiUInt4 present;
};
struct LBSfcKeySlot {
  uint64_t key;
  CmiUInt4 present;
  CmiUInt4 unused;
};

struct LDObjData;

// The records of a container of LDObjData (a statistics message, a
// strategy's statistics, a dump): one buffer of n records of recordSize()
// bytes, in the order of the objects, which point into it.
class LBUserDataBuffer {
  int recSize = 0;
  std::vector<char> bytes;
public:
  int recordSize() const { return recSize; }
  void clear() { recSize = 0; bytes.clear(); }
  // n zero-filled records of size bytes; returns the first (null for 0).
  char* assign(size_t n, int size);
  // Takes n records of this PE's size from bytes and points objs at them;
  // aborts unless the size matches.
  void adopt(std::vector<char>&& bytes, LDObjData* objs, size_t n);
  // The record size and slot offsets once, then the n records in one block;
  // on unpacking, checks the layout against this PE's (which it freezes),
  // allocates and points objs here.
  void pup(PUP::er& p, LDObjData* objs, size_t n);
};

// Moved, not copied, when a vector of them grows: the records' addresses stay.
static_assert(std::is_nothrow_move_constructible<LBUserDataBuffer>::value,
              "LBUserDataBuffer must move without copying its records");

// The records objs[0..n) point to, in one block (empty while nothing is
// claimed).
std::vector<char> LBGatherUserData(const LDObjData* objs, size_t n);

#if CMK_CUDA
// Per-kernel record captured via CUPTI, used for SM-utilization-normalized
// GPU load attribution.
//
// These are consumed entirely within the process that produced them (see
// hapiNormalizeCuptiLoads) and are never shipped to the central LB: every PE
// sharing a GPU is in the same process, so the whole kernel timeline for a
// device is already local. Only the resulting scalar load per object crosses
// the wire, in LDObjData::gpuTime.
struct LBKernelRecord {
  uint64_t start_ns;   // CUPTI device-clock timestamp (ns)
  uint64_t end_ns;     // CUPTI device-clock timestamp (ns)
  uint32_t device_id;  // CUPTI device id this kernel ran on
  int      sms_used;   // Number of SMs occupied while this kernel was running
};
#endif

struct LDObjData {
  LDObjHandle handle;
  LBRealType wallTime;
#if CMK_GPU
  // SM-utilization-normalized GPU load, in seconds of whole-device occupancy.
  // Computed in-process by hapiNormalizeCuptiLoads before the stats are sent.
  LBRealType gpuTime;
#endif
#if CMK_LB_CPUTIMER
  LBRealType cpuTime;
#endif
#if ! COMPRESS_LDB
  LBRealType minWall, maxWall;
#endif
  bool migratable;
  bool asyncArrival;
  // An encoded approximation of the amount of data the object would pack;
  // call pup_decodeSize(pupSize) to get the actual approximate value
  CmiUInt2 pupSize;
#if CMK_GPU
  // Device bytes the object would pack, exactly rather than encoded: a device
  // buffer is sized in megabytes where pupSize's approximation is tuned for
  // host state, and a balancer weighing a migration against free device memory
  // needs the real figure.
  size_t gpuPupSize;
#endif
  // The object's LB user data record. Only LBObj::data points into its
  // LBObj (allocated when the program writes it); every other copy is null,
  // or points into the LBUserDataBuffer of the container that holds it,
  // filled by LBDatabase::GetObjData or unpacked with the container.
  char* userData = nullptr;
  inline const LDOMHandle &omHandle() const { return handle.omhandle; }
  inline const LDOMid &omID() const { return handle.omhandle.id; }
  inline const CmiUInt8 &objID() const { return handle.id; }
  inline const CmiUInt8 &id() const { return handle.id; }
  inline void pup(PUP::er &p);
  void* getUserData(int idx)  { return userData ? userData + idx : nullptr; }

  // The well-known slots, when claimed and set.
  inline bool getPosition(float pos[3]) const;
  inline bool getSfcKey(uint64_t& key) const;
  bool hasPosition() const { float p[3]; return getPosition(p); }
  bool hasSfcKey() const { uint64_t k; return getSfcKey(k); }
  // Into the record; no-ops while the slot is not claimed.
  inline void setPosition(const float pos[3]);
  inline void setSfcKey(uint64_t key);
};

static_assert(std::is_trivially_copyable<LDObjData>::value,
              "LDObjData is copied as bytes; its user data lives outside it");

inline bool LDObjData::getPosition(float pos[3]) const {
  const int off = CkpvAccess(lbobjdatalayout).position();
  if (off < 0 || userData == nullptr) return false;
  LBPositionSlot s;
  memcpy(&s, userData + off, sizeof(s));
  if (!s.present) return false;
  pos[0] = s.pos[0];
  pos[1] = s.pos[1];
  pos[2] = s.pos[2];
  return true;
}

inline bool LDObjData::getSfcKey(uint64_t& key) const {
  const int off = CkpvAccess(lbobjdatalayout).sfcKey();
  if (off < 0 || userData == nullptr) return false;
  LBSfcKeySlot s;
  memcpy(&s, userData + off, sizeof(s));
  if (!s.present) return false;
  key = s.key;
  return true;
}

inline void LDObjData::setPosition(const float pos[3]) {
  const int off = CkpvAccess(lbobjdatalayout).position();
  if (off < 0 || userData == nullptr) return;
  LBPositionSlot s = {{pos[0], pos[1], pos[2]}, 1};
  memcpy(userData + off, &s, sizeof(s));
}

inline void LDObjData::setSfcKey(uint64_t key) {
  const int off = CkpvAccess(lbobjdatalayout).sfcKey();
  if (off < 0 || userData == nullptr) return;
  LBSfcKeySlot s = {key, 1, 0};
  memcpy(userData + off, &s, sizeof(s));
}

/* used by load balancer */
struct LDObjStats {
  int index;
  LDObjData data;
  int from_proc;
  int to_proc;
  inline void pup(PUP::er &p);
};

#define LD_PROC_MSG      1
#define LD_OBJ_MSG       2
#define LD_OBJLIST_MSG   3

struct LDCommDesc {
  char type;
  union {
    int destProc;		/* 1:   processor level message */
    struct{
      LDObjKey  destObj;		/* 2:   object based message    */
      int destObjProc;
    } destObj;
    struct {
      LDObjKey  *objs;
      int len;
    } destObjs;			/* 3:   one to many message     */
  } dest;
  LDCommDesc() : type(0) {}
  LDCommDesc(const LDCommDesc &c) : type(0) { *this = c; }
  ~LDCommDesc() { if (type == LD_OBJLIST_MSG) delete [] dest.destObjs.objs; }
  char &get_type() { return type; }
  char get_type() const { return type; }
  int proc() const { return type==LD_PROC_MSG?dest.destProc:-1; }
  void setProc(int pe) { CmiAssert(type==LD_PROC_MSG); dest.destProc = pe; }
  int lastKnown() const { 
    if (type==LD_OBJ_MSG) return dest.destObj.destObjProc;
    if (type==LD_PROC_MSG) return dest.destProc;
    return -1;
  }
  LDObjKey &get_destObj() 
	{ CmiAssert(type==LD_OBJ_MSG); return dest.destObj.destObj; }
  LDObjKey const &get_destObj() const 
	{ CmiAssert(type==LD_OBJ_MSG); return dest.destObj.destObj; }
  LDObjKey * get_destObjs(int &len) 
	{ CmiAssert(type==LD_OBJLIST_MSG); len=dest.destObjs.len; return dest.destObjs.objs; }
  void init_objmsg(LDOMid &omid, CmiUInt8 &objid, int destObjProc) {
	type=LD_OBJ_MSG; 
  	dest.destObj.destObj.omID()=omid;
  	dest.destObj.destObj.objID() =objid;
  	dest.destObj.destObjProc = destObjProc;
  }
  void init_mcastmsg(LDOMid &omid, CmiUInt8 *objid, int len) {
	type=LD_OBJLIST_MSG; 
	dest.destObjs.len = len;
	dest.destObjs.objs = new LDObjKey[len];
        for (int i=0; i<len; i++) {
  	  dest.destObjs.objs[i].omID()=omid;
  	  dest.destObjs.objs[i].objID() =objid[i];
	}
  }
  inline bool operator==(const LDCommDesc &obj) const;
  inline LDCommDesc &operator=(const LDCommDesc &c);
  inline void pup(PUP::er &p);
};

struct LDCommData {
  int src_proc;			// sender can either be a proc or an obj
  LDObjKey  sender;		// 
  LDCommDesc   receiver;
  int  sendHash, recvHash;
  int messages;
  int bytes;
  inline LDCommData &operator=(const LDCommData &o) {
    if (&o == this) return *this;
    src_proc = o.src_proc;
    sender = o.sender; receiver = o.receiver;
    sendHash = o.sendHash; recvHash = o.recvHash;
    messages = o.messages;
    bytes = o.bytes;
    return *this;
  }
  inline int from_proc() const { return (src_proc != -1); }
  inline int recv_type() const { return receiver.get_type(); }
  inline void pup(PUP::er &p);
  inline void clearHash() { sendHash = recvHash = -1; }
};

/*
 * Callbacks from database to object managers
 */
typedef void (*LDMigrateFn)(LDObjHandle handle, int dest);
typedef void (*LDStatsFn)(LDOMHandle h, int state);
typedef void (*LDQueryEstLoadFn)(LDOMHandle h);
typedef void (*LDMetaLBResumeWaitingCharesFn) (LDObjHandle handle, int lb_ideal_period);
typedef void (*LDMetaLBCallLBOnCharesFn) (LDObjHandle handle);
typedef void (*LDStepObjFn) (void* objUserData, LDObjData& stats);

struct LDCallbacks {
  LDMigrateFn migrate;
  LDStatsFn setStats;
  LDQueryEstLoadFn queryEstLoad;
  LDMetaLBResumeWaitingCharesFn metaLBResumeWaitingChares;
  LDMetaLBCallLBOnCharesFn metaLBCallLBOnChares;
  // The object's entry in the PE's statistics: replaces the measured load
  // (stats.wallTime) and fills the claimed slots of its record when it has
  // one (stats.userData). LBDatabase::GetObjData calls it once per step.
  // Null keeps the measured load.
  LDStepObjFn stepObj = nullptr;
};

/*
 * Local Barrier calls
 */
class LBClient;
typedef std::list<LBClient *>::iterator LDBarrierClient;

class LBReceiver;
typedef std::list<LBReceiver *>::iterator LDBarrierReceiver;

/*
 *  LBDB Configuration calls
 */


#if CMK_LBDB_ON
PUPbytes(LDHandle)
#endif

inline void LDOMid::pup(PUP::er &p) {
  id.pup(p);
}

inline void LDObjKey::pup(PUP::er &p) {
  p|omId;
  p|objId;
}

inline void LDObjStats::pup(PUP::er &p) {
  p|index;
  p|data;
  p|from_proc;
  p|to_proc;
}

inline void LDOMHandle::pup(PUP::er &p) {
  p|id;
  p|handle;
}

inline void LDObjHandle::pup(PUP::er &p) {
  p|omhandle;
  p|id;
  p|handle;
}

// The user data goes with the container (LBUserDataBuffer), once per
// message or dump, never per object.
inline void LDObjData::pup(PUP::er &p) {
  p|handle;
  p|wallTime;
#if CMK_GPU
  p|gpuTime;
#endif
#if CMK_LB_CPUTIMER
  p|cpuTime;
#endif
#if ! COMPRESS_LDB
  p|minWall;
  p|maxWall;
#endif
  p|migratable;
  if (_lb_version > -1) p|asyncArrival;
  p|pupSize;
#if CMK_GPU
  p|gpuPupSize;
#endif
  if (p.isUnpacking()) userData = nullptr;
}

inline bool LDCommDesc::operator==(const LDCommDesc &obj) const {
    if (type != obj.type) return false;
    switch (type) {
    case LD_PROC_MSG: return dest.destProc == obj.dest.destProc;
    case LD_OBJ_MSG:  return dest.destObj.destObj == obj.dest.destObj.destObj;
    case LD_OBJLIST_MSG: { if (dest.destObjs.len != obj.dest.destObjs.len) 
                               return false;
                           for (int i=0; i<dest.destObjs.len; i++)
                             if (!(dest.destObjs.objs[i] == obj.dest.destObjs.objs[i])) return false;
                           return true; }
    }
    return false;
}
inline LDCommDesc & LDCommDesc::operator=(const LDCommDesc &c) {
    if (&c == this) return *this;
    if (type == LD_OBJLIST_MSG) delete [] dest.destObjs.objs;
    type = c.type;
    switch (type) {
    case LD_PROC_MSG: dest.destProc = c.dest.destProc; break;
    case LD_OBJ_MSG:  dest.destObj = c.dest.destObj; break;
    case LD_OBJLIST_MSG: { dest.destObjs.len = c.dest.destObjs.len;
                           dest.destObjs.objs = new LDObjKey[dest.destObjs.len];
                           for (int i=0; i<dest.destObjs.len; i++)
                             dest.destObjs.objs[i] = c.dest.destObjs.objs[i]; 
                           break; }
    }
    return *this;
}
inline void LDCommDesc::pup(PUP::er &p) {
  p|type;
  switch (type) {
  case LD_PROC_MSG:  p|dest.destProc; break;
  case LD_OBJ_MSG:   p|dest.destObj.destObj; 
                     if (_lb_version == -1 && p.isUnpacking()) 
		       dest.destObj.destObjProc = -1;
		     else
		       p|dest.destObj.destObjProc; 
		     break;
  case LD_OBJLIST_MSG:  {  p|dest.destObjs.len; 
                           if (p.isUnpacking()) 
                               dest.destObjs.objs = new LDObjKey[dest.destObjs.len];
                           for (int i=0; i<dest.destObjs.len; i++) p|dest.destObjs.objs[i];
                           break; }
  }   // end of switch
}

inline void LDCommData::pup(PUP::er &p) {
    p|src_proc;
    p|sender;
    p|receiver;
    p|messages;
    p|bytes;
    if (p.isUnpacking()) {
      sendHash = recvHash = -1;
    }
}

#endif /* LBDBH_H */

/*@}*/
