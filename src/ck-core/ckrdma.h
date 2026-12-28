/*
 * Charm Onesided API Utility Functions
 */

#ifndef _CKRDMA_H_
#define _CKRDMA_H_

#include "envelope.h"
#include "ckcallback.h"
#include "conv-rdma.h"
#include <atomic>
#include <climits>
#include <type_traits>
#include <vector>

class Chare;

/*********************************** Zerocopy Direct API
 * **********************************/

#define CK_BUFFER_REG     CMK_BUFFER_REG
#define CK_BUFFER_UNREG   CMK_BUFFER_UNREG
#define CK_BUFFER_PREREG  CMK_BUFFER_PREREG
#define CK_BUFFER_NOREG   CMK_BUFFER_NOREG

#define CK_BUFFER_DEREG     CMK_BUFFER_DEREG
#define CK_BUFFER_NODEREG   CMK_BUFFER_NODEREG

#define CkRdmaAlloc CmiRdmaAlloc
#define CkRdmaFree  CmiRdmaFree

#define CkNcpyStatus CmiNcpyStatus
#define CkNcpyMode CmiNcpyMode


// P2P_SEND mode is used for EM P2P Send API
// BCAST_SEND mode is used for EM BCAST Send API
// P2P_RECV mode is used for the EM Post API, which is point to point only
enum class ncpyEmApiMode : char { P2P_SEND, BCAST_SEND, P2P_RECV };

struct CkNcpyBufferPost;

// NOTE: Inside CkRdmaIssueRgets, a large message allocation is made consisting of space
// for the destination or receiver buffers and some additional information required for processing
// and acknowledgment handling. The space for additional information is typically equal to
// sizeof(NcpyEmInfo) + numops * sizeof(NcpyEmBufferInfo)

// This structure is used to store zerocopy information associated with an entry method
// invocation which uses the RDMA mode of transfer in Zerocopy Entry Method API.
// A variable of the structure stores the information in order to access it after the
// completion of the Rget operation (which is an asynchronous call) in order to invoke
// the entry method
struct NcpyEmInfo{
  int numOps; // number of zerocopy operations i.e number of buffers sent using CkSendBuffer
  std::atomic<int> counter; // completed operations; several threads may complete them
  int pe;
  ncpyEmApiMode mode; // used to distinguish between p2p and bcast
  void *msg; // pointer to the Charm++ message which will be enqueued after completion of all Rgets
  void *forwardMsg; // used for the ncpy broadcast api

  // Post API: the object the message is delivered to; its tags are keyed by it
  Chare *recvObj;
};

// Class to represent an Zerocopy buffer
// CkSendBuffer(....) passed by the user internally translates to a CkNcpyBuffer
class CkNcpyBuffer : public CmiNcpyBuffer {
  public:

  // callback to be invoked on the sender/receiver
  CkCallback cb;

  /* reconverse's CmiNcpyBuffer sets deviceRdmaOpInfo only in the two explicit
   * constructors; the default constructor, init() and pup() all leave it
   * alone, and Charm++ reaches CmiNcpyBuffer exclusively through those three.
   * CkRdmaDirectAckHandler uses a non-null deviceRdmaOpInfo to tell a device
   * (D2D) completion from a host one, so a host-side buffer must carry a
   * definite null there rather than whatever was on the stack. */
  void clearDeviceRdmaOpInfo() {
    deviceRdmaOpInfo = nullptr;
  }

  CkNcpyBuffer() : CmiNcpyBuffer() { clearDeviceRdmaOpInfo(); }

  explicit CkNcpyBuffer(const void *ptr_, size_t cnt_, unsigned short int regMode_=CK_BUFFER_REG, unsigned short int deregMode_=CK_BUFFER_DEREG) {
    cb = CkCallback(CkCallback::ignore);
    clearDeviceRdmaOpInfo();
    CmiNcpyBuffer::init(ptr_, cnt_, regMode_, deregMode_);
  }

  explicit CkNcpyBuffer(const void *ptr_, size_t cnt_, CkCallback &cb_, unsigned short int regMode_=CK_BUFFER_REG, unsigned short int deregMode_=CK_BUFFER_DEREG) {
    init(ptr_, cnt_, cb_, regMode_, deregMode_);
  }

  void print() {
    CkPrintf("[%d][%d][%d] CkNcpyBuffer print: ptr:%p, size:%zu, pe:%d, regMode=%d, deregMode=%d, ref:%p, refAckInfo:%p\n", CmiMyPe(), CmiMyNode(), CmiMyRank(), ptr, cnt, pe, regMode, deregMode, ref, refAckInfo);
  }

  void init(const void *ptr_, size_t cnt_, CkCallback &cb_, unsigned short int regMode_=CK_BUFFER_REG, unsigned short int deregMode_=CK_BUFFER_DEREG) {
    cb   = cb_;
    clearDeviceRdmaOpInfo();
    CmiNcpyBuffer::init(ptr_, cnt_, regMode_, deregMode_);
  }

  CkNcpyStatus get(CkNcpyBuffer &source);
  CkNcpyStatus put(CkNcpyBuffer &destination);

  void pup(PUP::er &p) {
    CmiNcpyBuffer::pup(p);
    p|cb;
    // Not a transmitted field: it names a local operation, so an unpacked
    // buffer must not inherit the sender's value (or uninitialised memory).
    if (p.isUnpacking()) clearDeviceRdmaOpInfo();
  }

  friend void CkRdmaDirectAckHandler(void *ack);

  friend void CkRdmaEMBcastAckHandler(void *ack);

  friend void constructSourceBufferObject(NcpyOperationInfo *info, CkNcpyBuffer &src);
  friend void constructDestinationBufferObject(NcpyOperationInfo *info, CkNcpyBuffer &dest);

  friend envelope* CkRdmaIssueRgets(envelope *env, ncpyEmApiMode emMode, void *forwardMsg);
  friend void CkRdmaIssueRgets(envelope *env, void **arrPtrs, int *arrSizes, CkNcpyBufferPost *postStructs);

  friend void readonlyGet(CkNcpyBuffer &src, CkNcpyBuffer &dest, void *refPtr);
  friend void readonlyCreateOnSource(CkNcpyBuffer &src);


  friend void performEmApiNcpyTransfer(CkNcpyBuffer &source, CkNcpyBuffer &dest, int opIndex, CmiSpanningTreeInfo *t, NcpyEmInfo *ref, int extraSize, CkNcpyMode ncpyMode, int rootNode, ncpyEmApiMode emMode);

  friend void performEmApiRget(CkNcpyBuffer &source, CkNcpyBuffer &dest, int opIndex, NcpyEmInfo *ref, int extraSize, int rootNode, ncpyEmApiMode emMode);

  friend void performEmApiCmaTransfer(CkNcpyBuffer &source, CkNcpyBuffer &dest, CmiSpanningTreeInfo *t, ncpyEmApiMode emMode);

  friend void performEmApiMemcpy(CkNcpyBuffer &source, CkNcpyBuffer &dest, ncpyEmApiMode emMode);

  friend void deregisterMemFromMsg(envelope *env);
  friend void CkRdmaEMDeregAndAckHandler(void *ack);
};

// Ack handler for the Zerocopy Direct API
// Invoked on the completion of any RDMA operation calling using the Direct API
void CkRdmaDirectAckHandler(void *ack);

// Method to invoke a callback on a particular pe with a CkNcpyBuffer being passed
// as a part of a CkDataMsg. This method is used to invoke callbacks on specific pes
// after the completion of the Zerocopy Direct API operation
void invokeCallback(void *cb, int pe, CkNcpyBuffer &buff);

// Returns CkNcpyMode::MEMCPY if both the PEs are the same and memcpy can be used
// Returns CkNcpyMode::CMA if both the PEs are in the same physical node and CMA can be used
// Returns CkNcpyMode::RDMA if RDMA needs to be used
CkNcpyMode findTransferMode(int srcPe, int destPe);

void invokeSourceCallback(NcpyOperationInfo *info);

void invokeDestinationCallback(NcpyOperationInfo *info);

// Method to enqueue a message after the completion of an payload transfer
void enqueueNcpyMessage(int destPe, void *msg);
// The same for the regular entry method of a post message, host or device;
// kept back on its PE while CkPostTestParkCompletions(true) is in effect.
void enqueuePostCompletion(int destPe, void *env);

// Method to increment Qd counter
inline void zcQdIncrement();

/*********************************** Zerocopy Entry Method API ****************************/
static inline CkNcpyBuffer CkSendBuffer(const void *ptr_, CkCallback &cb_, unsigned short int regMode_=CK_BUFFER_REG, unsigned short int deregMode_=CK_BUFFER_DEREG) {
  return CkNcpyBuffer(ptr_, 0, cb_, regMode_, deregMode_);
}

static inline CkNcpyBuffer CkSendBuffer(const void *ptr_, unsigned short int regMode_=CK_BUFFER_REG, unsigned short int deregMode_=CK_BUFFER_DEREG) {
  return CkNcpyBuffer(ptr_, 0, regMode_, deregMode_);
}

// The first delivery of a post message to recvObj.
void CkRdmaAsyncPostPreprocess(envelope *env, int numops, CkNcpyBufferPost *post, Chare *recvObj);
// The regular entry method of a post message is being delivered: its transfer is over.
void CkRdmaPostDelivered(envelope *env);
// CkRdmaDeviceIssueRgets, before any transfer: the device post message whose
// regular entry method regularEnv carries starts its transfers to obj, which
// hold obj's migration until CkRdmaPostDelivered(regularEnv).
void CkRdmaDevicePostStarts(envelope *regularEnv, Chare *obj);
// The post API's per-PE state and options, at startup.
void CkRdmaPostInit(char **argv);

// This structure is used to store the buffer information specific to each buffer being sent
// using the Zerocopy Entry Method API. A variable of the structure stores the information associated
// with each buffer
struct NcpyEmBufferInfo{
  int index;  // Represents the index of the buffer information (from 0,1... numops - 1)
  NcpyOperationInfo ncpyOpInfo; // Stores all the information required for the zerocopy operation
};


/*
 * Extract ncpy buffer information from the metadata message,
 * allocate buffers and issue ncpy calls (either memcpy or cma read or rdma get)
 */
envelope* CkRdmaIssueRgets(envelope *env, ncpyEmApiMode emMode, void *forwardMsg = NULL);

void CkRdmaIssueRgets(envelope *env, void **arrPtrs, int *arrSizes, CkNcpyBufferPost *postStructs);

void handleEntryMethodApiCompletion(NcpyOperationInfo *info);

void handleReverseEntryMethodApiCompletion(NcpyOperationInfo *info);

// Method called to pack rdma pointers
void CkPackRdmaPtrs(char *msgBuf);

// Method called to pack rdma pointers
void CkUnpackRdmaPtrs(char *msgBuf);

// Determine the number of ncpy ops and the sum of the ncpy buffer sizes
// from the metadata message
void getRdmaNumopsAndBufsize(envelope *env, int &numops, int &bufsize, int &rootNode);

// Ack handler function for the nocopy EM API
void CkRdmaEMAckHandler(int destPe, void *ack);

// Structure is used for storing source buffer info to de-reg and invoke acks after completion of CMA operations
struct NcpyP2PAckInfo{
  int numOps;
  #if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Wpedantic"
  #endif
  CkNcpyBuffer src[0];
  #if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic pop
  #endif
};

/***************************** Zerocopy Bcast Entry Method API ****************************/
struct NcpyBcastAckInfo{
  int numChildren;
#if CMK_SMP
  // Counter is an atomic variable in the SMP mode because on the root node, both the
  // worker thread (in the case of a memcpy transfer) and the comm thread (CMA or RDMA transfer)
  // can increment the variable.
  std::atomic<int> counter;
#else
  int counter;
#endif
  int pe;
  int numops;
  bool isRoot;

#if CMK_SMP
  int getCounter() const {
    return counter.load(std::memory_order_acquire);
  }
  void setCounter(int r) {
    return counter.store(r, std::memory_order_release);
  }
  int incCounter() {
    return counter.fetch_add(1, std::memory_order_release);
  }
  int decCounter() {
    return counter.fetch_sub(1, std::memory_order_release);
  }
#else
  int getCounter() const { return counter; }
  void setCounter(int r) { counter = r; }
  int incCounter() { return counter++; }
  int decCounter() { return counter--; }
#endif
};

struct NcpyBcastRootAckInfo : public NcpyBcastAckInfo {
  #if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Wpedantic"
  #endif
  CkNcpyBuffer src[0];
  #if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic pop
  #endif
};

struct NcpyBcastInterimAckInfo : public NcpyBcastAckInfo {
  void *msg;
};

// Method called on the bcast source to store some information for ack handling
void CkRdmaPrepareBcastMsg(envelope *env);

// Method called on the p2p source to store information for de-reg and ack handling for CMA transfers
void CkRdmaPrepareZCMsg(envelope *env, int node);

// Method called on ZC API source (internally calls CkRdmaPrepareBcastMsg or CkRdmaPrepareZCMsg)
void CkRdmaPrepareP2PMsg(envelope *env);

// Method called to extract the parent bcastAckInfo from the received message for ack handling
const void *getParentBcastAckInfo(void *msg, int &srcPe);

// Allocate a NcpyBcastInterimAckInfo and return the pointer
NcpyBcastInterimAckInfo *allocateInterimNodeAckObj(envelope *myEnv, int pe);

void CkRdmaSendBcastMsgToChildNodes(envelope *env, int rootNode);

void forwardMessageToChildNodes(envelope *myChildrenMsg, UChar msgType);

void forwardMessageToPeerNodes(envelope *myMsg, UChar msgType);

void handleBcastEntryMethodApiCompletion(NcpyOperationInfo *info);

void handleBcastReverseEntryMethodApiCompletion(NcpyOperationInfo *info);

void deregisterMemFromMsg(envelope *env);

void handleMsgUsingCMAPostCompletionForSendBcast(envelope *copyenv, envelope *env, CkNcpyBuffer &source);

void processBcastSendEmApiCompletion(NcpyEmInfo *ncpyEmInfo, int destPe);

// Method called on intermediate nodes after RGET to switch old source pointers with my pointers
void CkReplaceSourcePtrsInBcastMsg(envelope *prevEnv, envelope *env, void *bcastAckInfo, int origPe);

// Method called on the root node and other intermediate parent nodes on completion of RGET through ZC Bcast
void CkRdmaEMBcastAckHandler(void *ack);




/***************************** Zerocopy Readonly Bcast Support ****************************/

/* Support for Zerocopy Broadcast of large readonly variables */

struct NcpyROBcastBuffAckInfo {
  const void *ptr;

  int regMode;

  int pe;

  // machine specific information about the buffer
  #if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Wpedantic"
  #endif
  char layerInfo[CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES];
  #if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic pop
  #endif
};

struct NcpyROBcastAckInfo {
  int numChildren;
  int counter;
  int numops;
  bool isRoot;
  #if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Wpedantic"
  #endif
  NcpyROBcastBuffAckInfo buffAckInfo[0];
  #if defined(__GNUC__) || defined(__clang__)
  #pragma GCC diagnostic pop
  #endif
};

// Readonly arrays and std::vectors of at least CMK_ONESIDED_RO_THRESHOLD bytes
// are broadcast at startup by gets down _topoTree (manual: "Read-only Data").
// On wherever the layer is one-sided; -DCK_READONLY_ZC_BCAST=0 turns it off.
// Reconverse's CMK_ONESIDED_RO_DISABLE is not consulted.
#ifndef CK_READONLY_ZC_BCAST
#define CK_READONLY_ZC_BCAST CMK_ONESIDED_IMPL
#endif
#ifndef CMK_ONESIDED_RO_THRESHOLD
#define CMK_ONESIDED_RO_THRESHOLD 1048576
#endif

void readonlySendToChildNodes(char *msg, int size);
void readonlyForwardHeaderToPeers(envelope *env);
void readonlyZcResetNotes();
void readonlyZcSendSizes();
void readonlyZcReleaseHeldSizes();
void readonlyZcNote(size_t bytes);
bool readonlyZcPreparing();
size_t readonlyZcPrepareNext();
void readonlyZcPrepareDest(void *ptr, size_t bytes);
void readonlyZcPupBuffer(PUP::er &p, void *ptr, size_t bytes, void *vec,
                         void *(*resize)(void *vec, size_t bytes));

// Called by charmxi's pup routine for a readonly array of n elements: returns
// true when the array travels as a zerocopy descriptor (or, in the prepare pass
// run on the sizes message, when its destination has been prepared). Only
// elements that PUP packs as raw bytes (PUP::as_bytes) are sent this way.
template <class T>
bool readonlyZcPupArray(PUP::er &p, T *ptr, size_t n) {
  if constexpr (!PUP::as_bytes<T>::value) {
    return false;
  } else {
    size_t bytes = n * sizeof(T);
    if (bytes < CMK_ONESIDED_RO_THRESHOLD) return false;
    if (readonlyZcPreparing()) {
      if (readonlyZcPrepareNext()) readonlyZcPrepareDest(ptr, bytes);
      return true;
    }
    if (p.isCheckpoint()) return false;
    if (p.isSizing()) readonlyZcNote(bytes);
    readonlyZcPupBuffer(p, ptr, bytes, nullptr, nullptr);
    return true;
  }
}

// The same for a readonly std::vector, whose length is decided on PE 0: a flag
// in the message says whether it was sent as a descriptor. Never for
// std::vector<bool>, which has no contiguous storage.
template <class V>
bool readonlyZcPupVector(PUP::er &p, V &vec) {
  using T = typename V::value_type;
  if constexpr (!PUP::as_bytes<T>::value ||
                std::is_same<V, std::vector<bool>>::value) {
    return false;
  } else {
    if (readonlyZcPreparing()) {
      if (size_t bytes = readonlyZcPrepareNext()) {
        vec.resize(bytes / sizeof(T));
        vec.shrink_to_fit();
        readonlyZcPrepareDest(vec.data(), bytes);
      }
      return true;
    }
    // Checkpoints pack by value and carry no flag, keeping RO.dat's layout.
    if (p.isCheckpoint()) return false;
    bool zc = false;
    if (!p.isUnpacking()) zc = vec.size() != 0 && vec.size() * sizeof(T) >= CMK_ONESIDED_RO_THRESHOLD;
    p | zc;
    if (p.isSizing()) readonlyZcNote(zc ? vec.size() * sizeof(T) : 0);
    if (!zc) return false;
    auto resize = [](void *v, size_t bytes) -> void * {
      V &w = *(V *)v;
      w.resize(bytes / sizeof(T));
      w.shrink_to_fit();
      return w.data();
    };
    readonlyZcPupBuffer(p, vec.data(), vec.size() * sizeof(T), &vec, resize);
    return true;
  }
}

void readonlyUpdateNumops();

void readonlyAllocateOnSource();

void readonlyCreateOnSource(CkNcpyBuffer &src);

void readonlyGet(CkNcpyBuffer &src, CkNcpyBuffer &dest, void *refPtr);

void readonlyGetCompleted(NcpyOperationInfo *ncpyOpInfo);

void sendAckMsgToParent(envelope *env);

/***************************** Other Util Methods ****************************/

// Function declaration for EM Ncpy Ack handler initialization
void initEMNcpyAckHandler(void);

// Broadcast API support
void CmiForwardMsgToPeers(int size, char *msg); // for forwarding messages to my peer PEs

#if CMK_REG_REQUIRED
void CmiInvokeRemoteDeregAckHandler(int pe, NcpyOperationInfo *info);
#endif

inline void invokeRemoteNcpyAckHandler(int pe, void *ref, ncpyHandlerIdx opMode);

// Handler method invoked on the ZC p2p API source for de-registration and ack handling for CMA transfers
void CkRdmaEMDeregAndAckHandler(void *ack);

inline bool isDeregReady(CkNcpyBuffer &buffInfo);

inline void deregisterDestBuffer(NcpyOperationInfo *ncpyOpInfo);
inline void deregisterSrcBuffer(NcpyOperationInfo *ncpyOpInfo);

inline void invokeCmaDirectRemoteDeregAckHandler(CkNcpyBuffer &buffInfo, ncpyHandlerIdx opMode);
int getRootNode(envelope *env);


// Function declaration for EM Ncpy Ack handler initialization
void initEMNcpyAckHandler(void);

struct zcPupPendingRgetsMsg {
  char cmicore[CmiMsgHeaderSizeBytes];
  CmiUInt8 id;
  int numops;
  CkGroupID locMgrId;
#if CMK_SMP
  int pe;
#endif
};


void zcPupGetCompleted(NcpyOperationInfo *ncpyOpInfo);

void _zcpyPupCompleteHandler(zcPupPendingRgetsMsg *msg);

class CkLocMgr;
void zcPupIssueRgets(CmiUInt8 id, CkLocMgr *locMgr);
// Tests: while on, this PE keeps the zero-copy pup gets of the elements that
// arrive here unissued, so each waits as if they were in flight (they are not
// counted for quiescence detection); off issues the kept ones.
// CkZcPupTestParked: how many are kept. For the tests of cell M124 zcPupWindow.
void CkZcPupTestParkGets(bool on);
int CkZcPupTestParked();

void CkRdmaZCPupCustomHandler(void *ack);

void _ncpyAckHandler(ncpyHandlerMsg *msg);

void setNcpyEmInfo(NcpyEmInfo *ref, envelope *env, int &numops, void *forwardMsg, ncpyEmApiMode emMode);

// Struct is used to store posted buffer information
// Information passed in a CkPostBuffer call is used to construct CkPostedBuffer
struct CkPostedBuffer {
  void *buffer;
  int bufferSize;
};

// Struct passed in a ZC Post Entry Method to allow receiver side to post
// This structure variable is passed in a CkMatchBuffer call in the Post EM
struct CkNcpyBufferPost {
  // Ignored by the runtime system: a posted buffer is registered only for an
  // RDMA get, and that registration is released when the message has arrived.
  // Kept so that code setting them compiles.
  unsigned short int regMode = CK_BUFFER_REG;
  unsigned short int deregMode = CK_BUFFER_DEREG;

  // index within message
  int index;

  bool postAsync;

  size_t tag;

  // NcpyEmInfo
  NcpyEmInfo *ncpyEmInfo;
};

int CkNewPostTag();

void CkMatchBuffer(CkNcpyBufferPost *post, int index, int tag);

void CkMatchNodeBuffer(CkNcpyBufferPost *post, int index, int tag);

// Set by the generated wrapper of a [threaded] entry around its post entry
// method, which runs outside the entry's thread and must not suspend. With
// error checking, a suspend of the thread that runs it aborts.
#if CMK_ERROR_CHECKING
struct CkThreadedPostScope {
  CthThread prevThread;
  int prevEp;
  explicit CkThreadedPostScope(int ep);
  ~CkThreadedPostScope();
};
void CkThreadedPostCheckSuspend();
void CkThreadedPostCheckInit();
#else
struct CkThreadedPostScope {
  explicit CkThreadedPostScope(int) {}
};
#endif

void CkPerformRget(CkNcpyBufferPost &post, void *destBuffer, int destSize);
// Aborts unless the buffer posted for operation op of the post message env
// fits the source: of the same size, or for a late post (CkPostBuffer) at least
// as large; aborts for a source of 2 GiB or more. tag is printed for a late post.
void CkPostCheckSize(envelope *env, int op, bool device, bool late, int tag, size_t posted, size_t source);

void initPostStruct(CkNcpyBufferPost *ncpyPost, int index);

void CkPostBufferInternal(void *destBuffer, size_t destSize, int tag, Chare *obj = nullptr);
void CkPostNodeBufferInternal(void *destBuffer, size_t destSize, int tag);

namespace sizeofutils {
  template <typename T>
  static inline constexpr size_t safe_sizeof(T * ptr)
  {
      return sizeof(T);
  }
  
  template <>
  inline constexpr size_t safe_sizeof(void * ptr)
  {
      return 1;
  }
}

// the bytes of size elements of T (size bytes for void); CkPostBufferInternal
// and CkPostNodeBufferInternal clamp them to INT_MAX
template <typename T>
static inline size_t CkPostedBytes(T *buffer, size_t size) {
  return (std::is_same<T, void>::value) ? size : sizeofutils::safe_sizeof(buffer) * size;
}

template <typename T>
void CkPostBuffer(T *buffer, size_t size, int tag) {
  CkPostBufferInternal((void *)buffer, CkPostedBytes(buffer, size), tag);
}

// The same for the messages of obj, for a library that posts for its own
// object from a call another object makes (CkIO's ReadAssembler).
template <typename T>
void CkPostBuffer(T *buffer, size_t size, int tag, Chare *obj) {
  CkPostBufferInternal((void *)buffer, CkPostedBytes(buffer, size), tag, obj);
}

class CkLocRec;
class CkMigratable;
// Post API rules at a migration and a destruction (ckrdma.C, Post rules;
// doc/internals/zerocopy-post.md). A point-to-point post transfer holds its
// element's migration from its start to its regular entry method.
// Generated post entry code, before the post entry method: true if obj's
// migration is pending; the message is kept and delivered again after it.
bool CkRdmaPostHeldBack(envelope *env, Chare *obj);
// emigrate, after ckAboutToMigrate: a transfer started since aborts; el's
// unmatched posts are dropped, its point-to-point matches waiting for a buffer
// go in the migration message (a broadcast one aborts), and messages kept back
// for it are sent after it.
void CkPostPackElement(CkMigratable *el);
// pupElementsFor at a migration: el's waiting matches, which wait again at
// the new PE.
void CkPostPupElement(PUP::er &p, CkMigratable *el);
// _migrateResumeHandler: rec's deferred migration is no longer pending and
// its elements stayed: messages kept back are delivered here.
void CkPostMigrationResumed(CkLocRec *rec);
// ArrayElement::ckDestroy: aborts on a transfer in flight, with a message for
// a whole-array destruction and one for CkPostRemovalScope (the in-memory
// checkpoint rollback); waiting and unstarted posts are dropped quietly.
void CkPostElementDestroyed(CkMigratable *el, bool wholeArray);
// ~ArrayElement, while el's record is linked: its started transfers end and
// release their holds (bound elements keep the record); messages kept for it
// are dropped.
void CkPostElementGone(CkMigratable *el);
// ~CkLocRec: checks, in builds with error checking, that nothing of the post
// API refers to rec.
void CkPostRecGone(CkLocRec *rec);
// ~Chare: aborts if a transfer to obj is in flight (a chare deleted by
// ckDestroy or delete); obj's posts and waiting messages are dropped.
void CkPostObjectGone(Chare *obj);
// While one exists on a PE, the runtime removes the array elements
// (flushLocalRecs: an in-memory checkpoint rollback, CkRemoveArrayElements): a
// transfer in flight aborts, naming that combination, which is not supported.
struct CkPostRemovalScope {
  CkPostRemovalScope();
  ~CkPostRemovalScope();
};

// This PE's post API counts, for tests.
struct CkPostCounts {
  long long holds = 0;              // transfers that held their element's migration
  long long releases = 0;           // holds released
  long long releasesDeferred = 0;   // released while a migration of the element waited
  long long heldBack = 0;           // messages kept while their element's migration was pending
  long long heldBackHere = 0;       // delivered again here: the element stayed
  long long heldBackForwarded = 0;  // sent after the element at its pack
  long long carriedOut = 0;         // messages whose waiting match went with the element
  long long carriedIn = 0;          // such matches waiting again at the new PE
  long long waitWarnings = 0;       // warnings printed for messages waiting for a buffer
  long long partialWaitWarnings = 0;  // the other warning, printed instead for a message with a transfer
                                      // started while its element's migration is pending
};
CkPostCounts CkPostCountsForTest();
// Tests: while on, this PE keeps each point-to-point post completion instead of
// enqueueing it; off enqueues the kept ones, oldest first or newest first.
// CkPostTestParked: how many are kept.
void CkPostTestParkCompletions(bool on, bool newestFirst = false);
int CkPostTestParked();

template <typename T>
void CkPostNodeBuffer(T *buffer, size_t size, int tag) {
  CkPostNodeBufferInternal((void *)buffer, CkPostedBytes(buffer, size), tag);
}

#endif
