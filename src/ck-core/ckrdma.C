/*
 * Charm Onesided API Utility Functions
 */

#include "converse.h"
#include "cmirdmautils.h"
#include "charm++.h"
#include "ck.h"
#include "spanningTree.h"
#include <algorithm>
#include <climits>
#include <iterator>
#include "ckarray.h"
#include "cklocation.h"

void CmiFreeBroadcastAllExceptMeFn(int size, char *msg);

#if CMK_SMP
/*readonly*/ extern CProxy_ckcallback_group _ckcallbackgroup;
static int zcpy_pup_complete_handler_idx;
#endif

// Integer used to store the ncpy ack handler idx
static int ncpy_handler_idx;

CkpvExtern(ObjTagPostMap, ncpyPostedReqMap);
CkpvExtern(ObjTagBufferMap, ncpyPostedBufferMap);
CkpvExtern(int, ncpyPostNextTag);
CpvExtern(std::vector<NcpyOperationInfo *>, newZCPupGets);
CksvExtern(ObjNumRdmaOpsMap, pendingZCOps);
CksvExtern(CmiNodeLock, _nodeZCPendingLock);

CksvExtern(ReqTagPostMap, ncpyPostedReqNodeMap);
CksvExtern(ReqTagBufferMap, ncpyPostedBufferNodeMap);
CksvExtern(CmiNodeLock, _nodeZCPostReqLock);
CksvExtern(CmiNodeLock, _nodeZCBufferReqLock);

// Post rules (end of this file)
static Chare *postCallerObject(const char *call, int tag);
static const char *postDescribe(const Chare *obj, char *b, size_t n, const envelope *env = nullptr);
static void postMessageWaits(NcpyEmInfo *info);
static void postTransferStarts(NcpyEmInfo *info);
static void enqueuePostCompletion(int destPe, void *env);

/*********************************** Zerocopy Direct API **********************************/

// Perform a nocopy get operation into this destination using the passed source
CkNcpyStatus CkNcpyBuffer::get(CkNcpyBuffer &source){
  if(regMode == CK_BUFFER_NOREG || source.regMode == CK_BUFFER_NOREG) {
    CkAbort("Cannot perform RDMA operations in CK_BUFFER_NOREG mode\n");
  }

  // Check that the source buffer fits into the destination buffer
  if(cnt < source.cnt)
    CkAbort("CkNcpyBuffer::get (destination.cnt < source.cnt) Destination buffer is smaller than the source buffer\n");

  // Check that this object is local when get is called
  CkAssert(CkNodeOf(pe) == CkMyNode());

  CkNcpyMode transferMode = findTransferMode(source.pe, pe);

  //Check if it is a within-process sending
  if(transferMode == CkNcpyMode::MEMCPY) {
    memcpyGet(source);

#if CMK_REG_REQUIRED
    // De-register source
    if(source.isRegistered && source.deregMode == CMK_BUFFER_DEREG)
      deregisterBuffer(source);
#endif

    //Invoke the source callback
    source.cb.send(sizeof(CkNcpyBuffer), &source);

#if CMK_REG_REQUIRED
    // De-register destination
    if(isRegistered && deregMode == CMK_BUFFER_DEREG)
      deregisterBuffer(*this);
#endif

    //Invoke the destination callback
    cb.send(sizeof(CkNcpyBuffer), this);

    // rdma data transfer complete
    return CkNcpyStatus::complete;

#if CMK_USE_CMA
  } else if(transferMode == CkNcpyMode::CMA) {

    cmaGet(source);

#if CMK_REG_REQUIRED
    // De-register source and invoke cb
    if(source.isRegistered && source.deregMode == CMK_BUFFER_DEREG)
      invokeCmaDirectRemoteDeregAckHandler(source, ncpyHandlerIdx::CMA_DEREG_ACK_DIRECT); // Send a message to de-register source buffer and invoke callback
    else
#endif
      source.cb.send(sizeof(CkNcpyBuffer), &source); //Invoke the source callback

#if CMK_REG_REQUIRED
    // De-register destination
    if(isRegistered && deregMode == CMK_BUFFER_DEREG)
      deregisterBuffer(*this);
#endif

    //Invoke the destination callback
    cb.send(sizeof(CkNcpyBuffer), this);

    // rdma data transfer complete
    return CkNcpyStatus::complete;

#endif // end of CMK_USE_CMA
  } else if (transferMode == CkNcpyMode::RDMA) {

    zcQdIncrement();

    rdmaGet(source, sizeof(CkCallback), (char *)&source.cb, (char *)&cb);

    // rdma data transfer incomplete
    return CkNcpyStatus::incomplete;

  } else {
    CkAbort("CkNcpyBuffer::get : Invalid CkNcpyMode");
  }
}

// Perform a nocopy put operation into the passed destination using this source
CkNcpyStatus CkNcpyBuffer::put(CkNcpyBuffer &destination){
  if(regMode == CK_BUFFER_NOREG || destination.regMode == CK_BUFFER_NOREG) {
    CkAbort("Cannot perform RDMA operations in CK_BUFFER_NOREG mode\n");
  }
  // Check that the source buffer fits into the destination buffer
  if(destination.cnt < cnt)
    CkAbort("CkNcpyBuffer::put (destination.cnt < source.cnt) Destination buffer is smaller than the source buffer\n");

  // Check that this object is local when put is called
  CkAssert(CkNodeOf(pe) == CkMyNode());

  CkNcpyMode transferMode = findTransferMode(pe, destination.pe);

  //Check if it is a within-process sending
  if(transferMode == CkNcpyMode::MEMCPY) {
    memcpyPut(destination);

#if CMK_REG_REQUIRED
    // De-register destination
    if(destination.isRegistered && destination.deregMode == CMK_BUFFER_DEREG)
      deregisterBuffer(destination);
#endif

    //Invoke the destination callback
    destination.cb.send(sizeof(CkNcpyBuffer), &destination);

#if CMK_REG_REQUIRED
    // De-register source
    if(isRegistered && deregMode == CMK_BUFFER_DEREG)
      deregisterBuffer(*this);
#endif

    //Invoke the source callback
    cb.send(sizeof(CkNcpyBuffer), this);

    // rdma data transfer complete
    return CkNcpyStatus::complete;

#if CMK_USE_CMA
  } else if(transferMode == CkNcpyMode::CMA) {
    cmaPut(destination);

#if CMK_REG_REQUIRED
    // De-register destination invoke cb
    if(destination.isRegistered && destination.deregMode == CMK_BUFFER_DEREG)
      invokeCmaDirectRemoteDeregAckHandler(destination, ncpyHandlerIdx::CMA_DEREG_ACK_DIRECT); // Send a message to de-register dest buffer and invoke callback
    else
#endif
      destination.cb.send(sizeof(CkNcpyBuffer), &destination); //Invoke the destination callback

#if CMK_REG_REQUIRED
    // De-register source
    if(isRegistered && deregMode == CMK_BUFFER_DEREG)
      deregisterBuffer(*this);
#endif

    //Invoke the source callback
    cb.send(sizeof(CkNcpyBuffer), this);

    // rdma data transfer complete
    return CkNcpyStatus::complete;

#endif
  } else if (transferMode == CkNcpyMode::RDMA) {

    zcQdIncrement();

    rdmaPut(destination, sizeof(CkCallback), (char *)&cb, (char *)&destination.cb);

    // rdma data transfer incomplete
    return CkNcpyStatus::incomplete;

  } else {
    CkAbort("CkNcpyBuffer::put : Invalid CkNcpyMode");
  }
}

// reconstruct the CkNcpyBuffer object for the source
void constructSourceBufferObject(NcpyOperationInfo *info, CkNcpyBuffer &src) {
  src.ptr = info->srcPtr;
  src.pe  = info->srcPe;
  src.cnt = info->srcSize;
  src.ref = info->srcRef;
  src.regMode = info->srcRegMode;
  src.deregMode = info->srcDeregMode;
  src.isRegistered = info->isSrcRegistered;
  memcpy((char *)(&src.cb), info->srcAck, info->srcAckSize); // initialize cb
  memcpy((char *)(src.layerInfo), info->srcLayerInfo, info->srcLayerSize); // initialize layerInfo
}

// reconstruct the CkNcpyBuffer object for the destination
void constructDestinationBufferObject(NcpyOperationInfo *info, CkNcpyBuffer &dest) {
  dest.ptr = info->destPtr;
  dest.pe  = info->destPe;
  dest.cnt = info->destSize;
  dest.ref = info->destRef;
  dest.regMode = info->destRegMode;
  dest.deregMode = info->destDeregMode;
  dest.isRegistered = info->isDestRegistered;
  memcpy((char *)(&dest.cb), info->destAck, info->destAckSize); // initialize cb
  memcpy((char *)(dest.layerInfo), info->destLayerInfo, info->destLayerSize); // initialize layerInfo
}

void invokeSourceCallback(NcpyOperationInfo *info) {
  CkCallback *srcCb = (CkCallback *)(info->srcAck);
  if(srcCb->requiresMsgConstruction()) {
    if(info->ackMode == CMK_SRC_DEST_ACK || info->ackMode == CMK_SRC_ACK) {
      CkNcpyBuffer src;
      constructSourceBufferObject(info, src);
      //Invoke the sender's callback
      invokeCallback(info->srcAck, info->srcPe, src);
    }
  }
}

void invokeDestinationCallback(NcpyOperationInfo *info) {
  CkCallback *destCb = (CkCallback *)(info->destAck);
  if(destCb->requiresMsgConstruction()) {
    if(info->ackMode == CMK_SRC_DEST_ACK || info->ackMode == CMK_DEST_ACK) {
      CkNcpyBuffer dest;
      constructDestinationBufferObject(info, dest);
      //Invoke the receiver's callback
      invokeCallback(info->destAck, info->destPe, dest);
    }
  }
}

void handleDirectApiCompletion(NcpyOperationInfo *info) {

  int freeMe = info->freeMe;

  if(CmiMyNode() == CmiNodeOf(info->destPe)) {
#if CMK_REG_REQUIRED
    if(info->isDestRegistered == 1 && info->destDeregMode == CK_BUFFER_DEREG)
      deregisterDestBuffer(info);
#endif

    // Invoke the destination callback
    invokeDestinationCallback(info);

#if CMK_REG_REQUIRED
    // send a message to the source to de-register and invoke callback
    if(info->isSrcRegistered == 1 && info->srcDeregMode == CK_BUFFER_DEREG) {
      freeMe = CMK_DONT_FREE_NCPYOPINFO; // don't free info here, it'll be freed by the machine layer
      QdCreate(1); // Matching QdProcess in CkRdmaDirectAckHandler
      CmiInvokeRemoteDeregAckHandler(info->srcPe, info);
    } else
#endif
      invokeSourceCallback(info);
  }

  if(CmiMyNode() == CmiNodeOf(info->srcPe)) {
#if CMK_REG_REQUIRED
    if(info->isSrcRegistered == 1 && info->srcDeregMode == CK_BUFFER_DEREG)
      deregisterSrcBuffer(info);
#endif

    // Invoke the source callback
    invokeSourceCallback(info);

#if CMK_REG_REQUIRED
    // send a message to the destination to de-register and invoke callback
    if(info->isDestRegistered == 1 && info->destDeregMode == CK_BUFFER_DEREG) {
      freeMe = CMK_DONT_FREE_NCPYOPINFO; // don't free info here, it'll be freed by the machine layer
      QdCreate(1); // Matching QdProcess in CkRdmaDirectAckHandler
      CmiInvokeRemoteDeregAckHandler(info->destPe, info);
    } else
#endif
      invokeDestinationCallback(info);
  }

  if(freeMe == CMK_FREE_NCPYOPINFO)
    CmiFree(info);
}

// Ack handler function which invokes the callback
void CkRdmaDirectAckHandler(void *ack) {

#if CMK_GPU && CMK_GPU_COMM
  /* Inter-node device (D2D) transfers ride this same ack path, but their
   * completion bookkeeping is entirely different -- see ckrdmadevice.C. They
   * are recognised by the deviceRdmaOpInfo the device path attaches to the
   * destination buffer; every host-side buffer leaves it null.
   *
   * Dispatching here is deliberate. The obvious alternative -- having the
   * device path call CmiSetDirectNcpyAckHandler(CkRdmaDeviceRecvHandler) when
   * it posts a get -- swaps a process-wide function pointer, so from the first
   * inter-node D2D message onward every host-side Direct-API and nocopy
   * entry-method ack would also be delivered to the device handler and
   * dereference a null deviceRdmaOpInfo.
   *
   * The device handler does its own QD accounting, so return before the
   * QdProcess below rather than after it. */
  if (((NcpyOperationInfo *)ack)->deviceRdmaOpInfo != nullptr) {
    CkRdmaDeviceRecvHandler(ack);
    return;
  }
#endif

  // Process QD to mark completion of the outstanding RDMA operation
  QdProcess(1);

  NcpyOperationInfo *info = (NcpyOperationInfo *)(ack);

  switch(info->opMode) {
    case CMK_DIRECT_API             : handleDirectApiCompletion(info); // Ncpy Direct API
                                      break;

    case CMK_EM_API                 : handleEntryMethodApiCompletion(info); // Ncpy EM API invoked through a GET
                                      break;

    case CMK_EM_API_SRC_ACK_INVOKE  : invokeSourceCallback(info);
                                      break;

    case CMK_EM_API_DEST_ACK_INVOKE : invokeDestinationCallback(info);
                                      break;

    case CMK_EM_API_REVERSE         : handleReverseEntryMethodApiCompletion(info); // Ncpy EM API invoked through a PUT
                                      break;

    case CMK_BCAST_EM_API           : handleBcastEntryMethodApiCompletion(info); // Ncpy EM Bcast API
                                      break;

    case CMK_BCAST_EM_API_REVERSE   : handleBcastReverseEntryMethodApiCompletion(info); // Ncpy EM Bcast API invoked through a PUT
                                      break;

    case CMK_READONLY_BCAST         : readonlyGetCompleted(info);
                                      break;

    case CMK_ZC_PUP                 : zcPupGetCompleted(info);
                                      break;

    default                         : CkAbort("CkRdmaDirectAckHandler: Unknown ncpyOpInfo->opMode");
                                      break;
  }
}

// Helper methods
void invokeCallback(CkNcpyBuffer &buff) {
#if CMK_SMP
    //call to callbackgroup to call the callback when calling from comm thread
    //this adds one more trip through the scheduler
    _ckcallbackgroup[buff.pe].call(buff.cb, sizeof(CkNcpyBuffer), (const char *)(&buff));
#else
    //Invoke the callback
    buff.cb.send(sizeof(CkNcpyBuffer), &buff);
#endif
}

void invokeCallback(void *cb, int pe, CkNcpyBuffer &buff) {
#if CMK_SMP
    //call to callbackgroup to call the callback when calling from comm thread
    //this adds one more trip through the scheduler
    _ckcallbackgroup[pe].call(*(CkCallback *)(cb), sizeof(CkNcpyBuffer), (const char *)(&buff));
#else
    //Invoke the destination callback
    ((CkCallback *)(cb))->send(sizeof(CkNcpyBuffer), &buff);
#endif
}

void enqueueNcpyMessage(int destPe, void *msg){
  // Always through the scheduler: a completion can run inside progress() called
  // from a send, e.g. in the middle of CkLocMgr::emigrate.
  CmiPushPE(CmiRankOf(destPe), msg);
}

inline void zcQdIncrement() {
    int outstandingRdmaOps = 1; // used by true-RDMA layers

#if CMK_ONESIDED_IMPL
#if CMK_CONVERSE_MPI
    outstandingRdmaOps += 1; // MPI layer invokes CmiDirectAckHandler twice as sender and receiver post separately
#endif
#else
    outstandingRdmaOps += 1; // non-RDMA layers invoke CmiDirectAckHandler twice using regular messages
#endif

    // Create QD to ensure that outstanding rdmaGet call is accounted for
    QdCreate(outstandingRdmaOps);
}


/*********************************** Zerocopy Entry Method API ****************************/

/************************* Zerocopy Entry Method API - Utility functions ******************/

void performRget(NcpyEmInfo *ref, int index, int extraSize) {
  // Launch rget
  NcpyEmBufferInfo *ncpyEmBufferInfo = (NcpyEmBufferInfo *)((char *)ref + sizeof(NcpyEmInfo) + index *(sizeof(NcpyEmBufferInfo) + extraSize));
  NcpyOperationInfo *ncpyOpInfo = &(ncpyEmBufferInfo->ncpyOpInfo);
  zcQdIncrement();
  CmiIssueRget(ncpyOpInfo);
}

void performRgets(NcpyEmInfo *ref, int numops, int extraSize) {
  // Launch rgets
  for(int i=0; i<numops; i++){
    performRget(ref, i, extraSize);
  }
}

CmiSpanningTreeInfo* getSpanningTreeInfo(int startNode) {
  return (startNode == 0) ? _topoTree : ST_RecursivePartition_getTreeInfo(startNode);
}

inline bool isDeregReady(CkNcpyBuffer &buffInfo) {
#if CMK_REG_REQUIRED
  return (buffInfo.regMode != CK_BUFFER_UNREG && buffInfo.deregMode != CK_BUFFER_NODEREG);
#endif
  return false;
}

inline void deregisterDestBuffer(NcpyOperationInfo *ncpyOpInfo) {
  CmiDeregisterMem(ncpyOpInfo->destPtr, ncpyOpInfo->destLayerInfo + CmiGetRdmaCommonInfoSize(), ncpyOpInfo->destPe, ncpyOpInfo->destRegMode);
  ncpyOpInfo->isDestRegistered = 0;
}

inline void deregisterSrcBuffer(NcpyOperationInfo *ncpyOpInfo) {
  CmiDeregisterMem(ncpyOpInfo->srcPtr, ncpyOpInfo->srcLayerInfo + CmiGetRdmaCommonInfoSize(), ncpyOpInfo->srcPe, ncpyOpInfo->srcRegMode);
  ncpyOpInfo->isSrcRegistered = 0;
}

// Method called on completion of an Zcpy EM API (Send or Recv, P2P or BCAST)
void CkRdmaEMAckHandler(int destPe, void *ack) {

  if(_topoTree == NULL) CkAbort("CkRdmaIssueRgets:: topo tree has not been calculated \n");

  NcpyEmBufferInfo *emBuffInfo = (NcpyEmBufferInfo *)(ack);

  char *ref = (char *)(emBuffInfo);

  int layerInfoSize = CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES;
  int ncpyObjSize = getNcpyOpInfoTotalSize(
                    layerInfoSize,
                    sizeof(CkCallback),
                    layerInfoSize,
                    0);


  NcpyEmInfo *ncpyEmInfo = (NcpyEmInfo *)(ref - (emBuffInfo->index) * (sizeof(NcpyEmBufferInfo) + ncpyObjSize - sizeof(NcpyOperationInfo)) - sizeof(NcpyEmInfo));
  ncpyEmInfo->counter++; // Operation completed, update counter

#if CMK_REG_REQUIRED
  CmiSpanningTreeInfo *t = NULL;
  if(ncpyEmInfo->mode == ncpyEmApiMode::BCAST_SEND || ncpyEmInfo->mode == ncpyEmApiMode::BCAST_RECV)
    t = getSpanningTreeInfo(getRootNode((envelope *)ncpyEmInfo->msg));

  NcpyOperationInfo *ncpyOpInfo = &(emBuffInfo->ncpyOpInfo);

  // De-register the destination on a node with no children to rget from it.
  // The Send API allocated it; the Post API registered the posted buffer for
  // this message, in a handle the user never sees, so it is released
  // whatever the posted deregMode says.
  if(ncpyEmInfo->mode == ncpyEmApiMode::P2P_SEND || ncpyEmInfo->mode == ncpyEmApiMode::P2P_RECV ||
     ((ncpyEmInfo->mode == ncpyEmApiMode::BCAST_SEND || ncpyEmInfo->mode == ncpyEmApiMode::BCAST_RECV) &&
      t->child_count == 0)) {
    deregisterDestBuffer(ncpyOpInfo);
  }
#endif

  if(ncpyEmInfo->counter == ncpyEmInfo->numOps) {
    // All operations have been completed

    switch(ncpyEmInfo->mode) {
      case ncpyEmApiMode::P2P_SEND    : enqueueNcpyMessage(destPe, ncpyEmInfo->msg);
                                        break;

      case ncpyEmApiMode::P2P_RECV    : // Since P2P_RECV messages are enqueued twice (first with Post EM
                                        // and the next time with Regular EM), hence QdCounter should be added
                                        QdCreate(1);
                                        CMI_ZC_MSGTYPE(ncpyEmInfo->msg) = CMK_REG_NO_ZC_MSG;
                                        enqueuePostCompletion(destPe, ncpyEmInfo->msg);
                                        CmiFree(ncpyEmInfo);
                                        break;

      case ncpyEmApiMode::BCAST_SEND  : processBcastSendEmApiCompletion(ncpyEmInfo, destPe);
                                        break;

      case ncpyEmApiMode::BCAST_RECV  : processBcastRecvEmApiCompletion(ncpyEmInfo, destPe);
                                        break;

      default                         : CmiAbort("Invalid operation mode");
                                        break;
    }
  }
}

void performEmApiMemcpy(CkNcpyBuffer &source, CkNcpyBuffer &dest, ncpyEmApiMode emMode) {
  dest.memcpyGet(source);

  if(emMode == ncpyEmApiMode::P2P_SEND || emMode == ncpyEmApiMode::P2P_RECV) {

    // De-register source
    if(isDeregReady(source))
      deregisterBuffer(source);

    // De-register the posted buffer if its handle registered it (any deregMode)
    if(emMode == ncpyEmApiMode::P2P_RECV && dest.isRegistered)
      deregisterBuffer(dest);

    // Invoke source callback
    source.cb.send(sizeof(CkNcpyBuffer), &source);

  } // send a message to the parent to indicate completion
  else if (emMode == ncpyEmApiMode::BCAST_SEND || emMode == ncpyEmApiMode::BCAST_RECV) {
    // De-register the posted buffer if its handle registered it (any deregMode)
    if(emMode == ncpyEmApiMode::BCAST_RECV && dest.isRegistered)
      deregisterBuffer(dest);
  }
}

#if CMK_USE_CMA
void performEmApiCmaTransfer(CkNcpyBuffer &source, CkNcpyBuffer &dest, CmiSpanningTreeInfo *t, ncpyEmApiMode emMode) {
  dest.cmaGet(source);

  if(emMode == ncpyEmApiMode::P2P_SEND || emMode == ncpyEmApiMode::P2P_RECV) {

    // De-register the posted buffer if its handle registered it (any deregMode)
    if(emMode == ncpyEmApiMode::P2P_RECV && dest.isRegistered)
      deregisterBuffer(dest);

    if(source.refAckInfo == NULL) { // Not a part of a de-registration group
      // Invoke source callback
      source.cb.send(sizeof(CkNcpyBuffer), &source);
    }
  }
  else if (emMode == ncpyEmApiMode::BCAST_SEND || emMode == ncpyEmApiMode::BCAST_RECV) {
    if(t->child_count != 0) {
      if(dest.regMode == CK_BUFFER_UNREG) {
        // register it because it is required for RGET performed by child nodes
        CmiSetRdmaBufferInfo(dest.layerInfo + CmiGetRdmaCommonInfoSize(), dest.ptr, dest.cnt, dest.regMode);
        dest.isRegistered = true;
      }
      // Buffers on intermediate nodes are left registered to have their child nodes rget from them
    } else {
      // De-register the posted buffer on child nodes if its handle registered it
      if(emMode == ncpyEmApiMode::BCAST_RECV && dest.isRegistered)
        deregisterBuffer(dest);
    }
  }
}
#endif

void performEmApiRget(CkNcpyBuffer &source, CkNcpyBuffer &dest, int opIndex, NcpyEmInfo *ref, int extraSize, int rootNode, ncpyEmApiMode emMode) {

  int layerInfoSize = CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES;
  if(dest.regMode == CK_BUFFER_UNREG) {
    // register it because it is required for RGET
    CmiSetRdmaBufferInfo(dest.layerInfo + CmiGetRdmaCommonInfoSize(), dest.ptr, dest.cnt, dest.regMode);

    dest.isRegistered = true;
  }

  NcpyEmBufferInfo *ncpyEmBufferInfo = (NcpyEmBufferInfo *)((char *)ref + sizeof(NcpyEmInfo) + opIndex *(sizeof(NcpyEmBufferInfo) + extraSize));
  ncpyEmBufferInfo->index = opIndex;

  NcpyOperationInfo *ncpyOpInfo = &(ncpyEmBufferInfo->ncpyOpInfo);
  setNcpyOpInfo(source.ptr,
                (char *)(source.layerInfo),
                layerInfoSize,
                (char *)(&source.cb),
                sizeof(CkCallback),
                source.cnt,
                source.regMode,
                source.deregMode,
                source.isRegistered,
                source.pe,
                source.ref,
                dest.ptr,
                (char *)(dest.layerInfo),
                layerInfoSize,
                NULL,
                0,
                dest.cnt,
                dest.regMode,
                dest.deregMode,
                dest.isRegistered,
                dest.pe,
                (char *)(ncpyEmBufferInfo), // destRef
                rootNode,
                ncpyOpInfo
                // reconverse's setNcpyOpInfo takes one more argument than
                // classic's: the device RDMA op info. This is a host-side
                // operation, so it carries none. Leaving the argument off
                // compiled and linked (extern "C"), and the callee then read
                // stack garbage into deviceRdmaOpInfo, which CUDA builds use
                // to route acks to the device handler.
                , nullptr
                );

  // set opMode
  if(emMode == ncpyEmApiMode::BCAST_SEND || emMode == ncpyEmApiMode::BCAST_RECV)
    ncpyOpInfo->opMode = CMK_BCAST_EM_API;  // mode for bcast
  else if(emMode == ncpyEmApiMode::P2P_SEND || emMode == ncpyEmApiMode::P2P_RECV)
    ncpyOpInfo->opMode = CMK_EM_API;  // mode for p2p
  else
    CmiAbort("Invalid Mode\n");

  ncpyOpInfo->freeMe = CMK_DONT_FREE_NCPYOPINFO; // Since ncpyOpInfo is a part of the charm message, don't explicitly free it
                                                 // It'll be freed when the message is freed by the RTS after the execution of the entry method
  ncpyOpInfo->refPtr = ncpyEmBufferInfo;

  // Do not launch Rgets here as they could potentially cause a race condition in the SMP mode
  // The race condition is caused when an RGET completes and invokes the CkRdmaDirectAckHandler
  // on the comm. thread as the message is being inside this for loop on the worker thread
}

void performEmApiNcpyTransfer(CkNcpyBuffer &source, CkNcpyBuffer &dest, int opIndex, CmiSpanningTreeInfo *t, NcpyEmInfo *ref, int extraSize, CkNcpyMode ncpyMode, int rootNode, ncpyEmApiMode emMode){

  switch(ncpyMode) {
    case CkNcpyMode::MEMCPY: performEmApiMemcpy(source, dest, emMode);
                                   break;
#if CMK_USE_CMA
    case CkNcpyMode::CMA   : performEmApiCmaTransfer(source, dest, t, emMode);
                                   break;
#endif
    case CkNcpyMode::RDMA  : performEmApiRget(source, dest, opIndex, ref, extraSize, rootNode, emMode);
                                   break;

    default                      : CkAbort("Invalid Mode");
                                   break;
  }
}


void preprocessRdmaCaseForRgets(int &layerInfoSize, int &ncpyObjSize, int &extraSize, int &totalMsgSize, int &numops) {
    layerInfoSize = CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES;

    ncpyObjSize = getNcpyOpInfoTotalSize(
                  layerInfoSize,
                  sizeof(CkCallback),
                  layerInfoSize,
                  0);

    extraSize = ncpyObjSize - sizeof(NcpyOperationInfo);

    totalMsgSize += sizeof(NcpyEmInfo) + numops*(sizeof(NcpyEmBufferInfo) + extraSize);
}

void setNcpyEmInfo(NcpyEmInfo *ncpyEmInfo, envelope *env, int &numops, void *forwardMsg, ncpyEmApiMode emMode) {

    ncpyEmInfo->numOps = numops;
    ncpyEmInfo->counter = 0;
    ncpyEmInfo->msg = env;

    ncpyEmInfo->forwardMsg = forwardMsg; // useful only for Send Bcast, NULL for others
    ncpyEmInfo->pe = CkMyPe();
    ncpyEmInfo->mode = emMode; // P2P or BCAST

    ncpyEmInfo->tagArray = nullptr;
    ncpyEmInfo->peerAckInfo = nullptr;
    ncpyEmInfo->recvObj = nullptr;
}

/* Zerocopy Entry Method API Functions */
// Method called to unpack rdma pointers
void CkPackRdmaPtrs(char *msgBuf){
  PUP::toMem p((void *)msgBuf);
  PUP::fromMem up((void *)msgBuf);
  int numops, rootNode;
  up|numops;
  up|rootNode;
  p|numops;
  p|rootNode;

  // Pack ncpy pointers in CkNcpyBuffer
  for(int i=0; i<numops; i++){
    CkNcpyBuffer w;
    up|w;
    w.ptr = (void *)((char *)w.ptr - (char *)msgBuf);
    p|w;
  }
}

// Method called to unpack rdma pointers
void CkUnpackRdmaPtrs(char *msgBuf){
  PUP::toMem p((void *)msgBuf);
  PUP::fromMem up((void *)msgBuf);
  int numops, rootNode;
  up|numops;
  up|rootNode;
  p|numops;
  p|rootNode;

  // Unpack ncpy pointers in CkNcpyBuffer
  for(int i=0; i<numops; i++){
    CkNcpyBuffer w;
    up|w;
    w.ptr = (void *)((char *)msgBuf + (size_t)w.ptr);
    p|w;
  }
}


// Determine the number of ncpy ops and the sum of the ncpy buffer sizes
// from the metadata message
void getRdmaNumopsAndBufsize(envelope *env, int &numops, int &bufsize, int &rootNode) {
  numops = 0;
  bufsize = 0;
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);
  up|numops;
  up|rootNode;
  for(int i=0; i<numops; i++){
    CkNcpyBuffer w;
    up|w;
    bufsize += CK_ALIGN(w.cnt, 16);
  }
}

int getSrcPe(envelope *env) {
  int numops, rootNode;
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);
  up|numops;
  up|rootNode;
  CkEnforce(numops > 0);
  CkNcpyBuffer w;
  up|w;
  return w.pe;
}

int getRootNode(envelope *env) {
  int numops;
  int rootNode;
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);
  up|numops;
  up|rootNode;
  return rootNode;
}

void handleEntryMethodApiCompletion(NcpyOperationInfo *info) {

#if CMK_REG_REQUIRED
  // send a message to the source to de-register and invoke callback
  if(info->srcDeregMode == CK_BUFFER_DEREG) {
    QdCreate(1); // Matching QdProcess in CkRdmaDirectAckHandler
    CmiInvokeRemoteDeregAckHandler(info->srcPe, info);
  } else // Do not de-register source when srcDeregMode != CK_BUFFER_DEREG
#endif
    invokeSourceCallback(info);

  if(info->ackMode == CMK_SRC_DEST_ACK || info->ackMode == CMK_DEST_ACK) {
    // Invoke the ackhandler function to update the counter
    CkRdmaEMAckHandler(info->destPe, info->refPtr);
  }
}

void handleReverseEntryMethodApiCompletion(NcpyOperationInfo *info) {

  if(info->ackMode == CMK_SRC_DEST_ACK || info->ackMode == CMK_DEST_ACK) {
    // Send a message to the receiver to invoke CkRdmaEMAckHandler to update the counter
    invokeRemoteNcpyAckHandler(info->destPe, info->refPtr, ncpyHandlerIdx::EM_ACK);
  }

#if CMK_REG_REQUIRED
  // De-register source only when srcDeregMode == CK_BUFFER_DEREG
  if(info->srcDeregMode == CK_BUFFER_DEREG) {
    deregisterSrcBuffer(info);
  }
#endif

  invokeSourceCallback(info);

  if(info->freeMe == CMK_FREE_NCPYOPINFO)
    CmiFree(info);
}

/******************************* Zerocopy P2P EM SEND API Functions ***********************/

/*
 * Extract ncpy buffer information from the metadata message, used passed buffers
 * and issue ncpy calls (either memcpy or cma read or rdma get). Main method called on
 * the destination to perform zerocopy operations as a part of the Zerocopy Entry Method
 * API
 */
envelope* CkRdmaIssueRgets(envelope *env, ncpyEmApiMode emMode, void *forwardMsg){

  int numops=0, bufsize=0, msgsize=0, rootNode = -1;

  CkUnpackMessage(&env); // Unpack message to access msgBuf inside getRdmaNumopsAndBufsize
  getRdmaNumopsAndBufsize(env, numops, bufsize, rootNode);
  CkPackMessage(&env); // Pack message to ensure corret copying into copyenv

  msgsize = env->getTotalsize();
  int totalMsgSize = CK_ALIGN(msgsize, 16) + bufsize;
  NcpyEmInfo *ncpyEmInfo;
  int layerInfoSize, ncpyObjSize, extraSize;

  CmiSpanningTreeInfo *t = NULL;

  CkNcpyMode ncpyMode = findTransferMode(env->getSrcPe(), CkMyPe());
  if(_topoTree == NULL) CkAbort("CkRdmaIssueRgets:: topo tree has not been calculated \n");
  if(emMode == ncpyEmApiMode::BCAST_SEND || emMode == ncpyEmApiMode::BCAST_RECV)
    t = getSpanningTreeInfo(rootNode);

  layerInfoSize = CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES;

  if(ncpyMode == CkNcpyMode::RDMA) {
    preprocessRdmaCaseForRgets(layerInfoSize, ncpyObjSize, extraSize, totalMsgSize, numops);
  }

  // Allocate the new message which stores the receiver buffers
  envelope *copyenv = (envelope *)CmiAlloc(totalMsgSize);

  //Copy the metadata message(without the machine specific info) into the buffer
  memcpy(copyenv, env, msgsize);

  /* Set the total size of the message excluding the receiver's machine specific info
   * which is not required when the receiver's entry method executes
   */
  copyenv->setTotalsize(totalMsgSize);

  if(ncpyMode == CkNcpyMode::RDMA) {
    ncpyEmInfo = (NcpyEmInfo *)((char *)copyenv + CK_ALIGN(msgsize, 16) + bufsize);
    setNcpyEmInfo(ncpyEmInfo, copyenv, numops, forwardMsg, emMode);
  }

  char *buf = (char *)copyenv + CK_ALIGN(msgsize, 16);

  CkUnpackMessage(&copyenv);

  // Mark the message to be a SEND_DONE message to prevent message handler on the receiver
  // from intercepting it and pack pointers when forwarded to peers/children
  CMI_ZC_MSGTYPE(copyenv) = CMK_ZC_SEND_DONE_MSG;

  PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(copyenv))->msgBuf));
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(copyenv))->msgBuf);
  up|numops;
  up|rootNode;
  p|numops;
  p|rootNode;

  // source buffer
  CkNcpyBuffer source;

  bool sendBackToSourceForDereg = false; // used for CMA transfers

  for(int i=0; i<numops; i++){
    up|source;

#if CMK_USE_CMA && CMK_REG_REQUIRED
    if(!sendBackToSourceForDereg && ncpyMode == CkNcpyMode::CMA && source.refAckInfo != NULL)
      sendBackToSourceForDereg = true;
#endif

    // destination buffer
    CkNcpyBuffer dest((const void *)buf, source.cnt, CK_BUFFER_UNREG);

    performEmApiNcpyTransfer(source, dest, i, t, ncpyEmInfo, extraSize, ncpyMode, rootNode, emMode);

    //Update the CkRdmaWrapper pointer of the new message
    source.ptr = buf;

    source.isRegistered = dest.isRegistered;

    source.regMode = dest.regMode;

    source.deregMode = dest.deregMode;

    memcpy(source.layerInfo, dest.layerInfo, layerInfoSize);

    //Update the pointer
    buf += CK_ALIGN(source.cnt, 16);
    p|source;
  }


  if(emMode == ncpyEmApiMode::P2P_SEND) {
    switch(ncpyMode) {
      case CkNcpyMode::MEMCPY:  return copyenv;
                                break;
      case CkNcpyMode::CMA   :  if(sendBackToSourceForDereg) {
                                  // Send back to source process to de-register
                                  invokeRemoteNcpyAckHandler(source.pe, (void *)source.refAckInfo, ncpyHandlerIdx::CMA_DEREG_ACK);
                                }
                                return copyenv;
                                break;

      case CkNcpyMode::RDMA  :  performRgets(ncpyEmInfo, numops, extraSize);
                                break;

      default                :  CmiAbort("Invalid transfer mode\n");
                                break;
    }
  } else if(emMode == ncpyEmApiMode::BCAST_SEND) {
    switch(ncpyMode) {
      case CkNcpyMode::MEMCPY:  // Invoke the bcast Ack Handler after 'numops' memcpy operations are complete
                                CkAssert(source.refAckInfo != NULL);
                                CkRdmaEMBcastAckHandler((void *)source.refAckInfo);
                                forwardMessageToPeerNodes(copyenv, copyenv->getMsgtype());
                                return copyenv;
                                break;

      case CkNcpyMode::CMA   :  CkPackMessage(&copyenv);
                                handleMsgUsingCMAPostCompletionForSendBcast(copyenv, env, source);
                                break;

      case CkNcpyMode::RDMA  :  performRgets(ncpyEmInfo, numops, extraSize);
                                break;

      default                :  CmiAbort("Invalid transfer mode\n");
                                break;
    }
  } else {
    CmiAbort("Invalid operation mode\n");
  }
  return NULL;
}


/******************************* Zerocopy P2P EM RECV API Functions ***********************/
/*
 * Extract ncpy buffer information from the metadata message
 * and issue ncpy calls (either memcpy or cma read or rdma get). Main method called on
 * the destination to perform zerocopy operations as a part of the Zerocopy Entry Method
 * API
 */
void CkRdmaIssueRgets(envelope *env, void **arrPtrs, int *arrSizes, int arrayIndex, CkNcpyBufferPost *postStructs){

  int numops, rootNode;
  int refSize = 0;
  NcpyEmInfo *ncpyEmInfo = postStructs[0].ncpyEmInfo;
  int layerInfoSize, ncpyObjSize, extraSize;

  ncpyEmApiMode emMode = (CMI_ZC_MSGTYPE(env) == CMK_ZC_BCAST_RECV_MSG) ? ncpyEmApiMode::BCAST_RECV : ncpyEmApiMode::P2P_RECV;
  postTransferStarts(ncpyEmInfo);  // a point-to-point message's transfer, until its regular entry method

  CkNcpyMode ncpyMode = findTransferMode(getSrcPe(env), CkMyPe());
  CmiSpanningTreeInfo *t = NULL;

  layerInfoSize = CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES;

  PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);
  up|numops;
  up|rootNode;
  p|numops;
  p|rootNode;

  if(emMode == ncpyEmApiMode::BCAST_SEND || emMode == ncpyEmApiMode::BCAST_RECV) {
    if(_topoTree == NULL) CkAbort("CkRdmaIssueRgets:: topo tree has not been calculated \n");
    t = getSpanningTreeInfo(rootNode);
  }

  if(ncpyMode == CkNcpyMode::RDMA) {
    preprocessRdmaCaseForRgets(layerInfoSize, ncpyObjSize, extraSize, refSize, numops);
  }

  // source buffer
  CkNcpyBuffer source;

  bool sendBackToSourceForDereg = false;

  for(int i=0; i<numops; i++){
    up|source;

    if((size_t)arrSizes[i] > source.cnt)
      CkAbort("CkPostBuffer: posted buffer of %zu bytes is larger than the %zu bytes available (operation %d): the source's size, or in a broadcast the size the first receiver posted; the posted size must not be larger",
              (size_t)arrSizes[i], source.cnt, i);

#if CMK_USE_CMA && CMK_REG_REQUIRED
    if(!sendBackToSourceForDereg && ncpyMode == CkNcpyMode::CMA && source.refAckInfo != NULL)
      sendBackToSourceForDereg = true;
#endif

    // destination buffer
    CkNcpyBuffer dest((const void *)arrPtrs[i], arrSizes[i], postStructs[i].regMode, postStructs[i].deregMode);

    performEmApiNcpyTransfer(source, dest, i, t, ncpyEmInfo, extraSize, ncpyMode, rootNode, emMode);

    //Update the CkRdmaWrapper pointer of the new message
    source.ptr = arrPtrs[i];
    // Later readers (other elements, child nodes) get at most what was posted
    source.cnt = arrSizes[i];

    source.isRegistered = dest.isRegistered;

    source.regMode = dest.regMode;

    source.deregMode = dest.deregMode;

    source.ncpyEmInfo = postStructs[i].ncpyEmInfo;

    memcpy(source.layerInfo, dest.layerInfo, layerInfoSize);

    p|source;
  }


  if(emMode == ncpyEmApiMode::P2P_RECV) {
    // Make the message a regular message to prevent message handler on the receiver
    // from intercepting it
    CMI_ZC_MSGTYPE(env) = CMK_REG_NO_ZC_MSG;

    switch(ncpyMode) {
      case CkNcpyMode::MEMCPY:  QdCreate(1);
                                enqueuePostCompletion(CkMyPe(), env);
                                CmiFree(ncpyEmInfo);
                                break;
      case CkNcpyMode::CMA   :  if(sendBackToSourceForDereg) {
                                  // Send back to source process to de-register
                                  invokeRemoteNcpyAckHandler(source.pe, (void *)source.refAckInfo, ncpyHandlerIdx::CMA_DEREG_ACK);
                                }
                                QdCreate(1);
                                enqueuePostCompletion(CkMyPe(), env);
                                CmiFree(ncpyEmInfo);
                                break;

      case CkNcpyMode::RDMA  :  performRgets(ncpyEmInfo, numops, extraSize);
                                break;

      default                :  CmiAbort("Invalid transfer mode\n");
                                break;
    }
  } else if(emMode == ncpyEmApiMode::BCAST_RECV) {
    switch(ncpyMode) {
      case CkNcpyMode::MEMCPY:  // Invoke the bcast Ack Handler after 'numops' memcpy operations are complete
                                CkAssert(source.refAckInfo != NULL);
                                CkRdmaEMBcastAckHandler((void *)source.refAckInfo);
                                handleMsgOnChildPostCompletionForRecvBcast(env, ncpyEmInfo);
                                break;

      case CkNcpyMode::CMA   :  // Invoke the Ack handler on the parent node to signal completion
                                sendAckMsgToParent(env);
                                if(t->child_count == 0) {
                                  handleMsgOnChildPostCompletionForRecvBcast(env, ncpyEmInfo);
                                } else {
                                  // Allocate a structure NcpyBcastInterimAckInfo to maintain state for ack handling
                                  NcpyBcastInterimAckInfo *bcastAckInfo = allocateInterimNodeAckObj(env, NULL, CkMyPe());
                                  bcastAckInfo->ncpyEmInfo = ncpyEmInfo;
                                  handleMsgOnInterimPostCompletionForRecvBcast(env, bcastAckInfo, CkMyPe());
                                }
                                break;

      case CkNcpyMode::RDMA  :  performRgets(ncpyEmInfo, numops, extraSize);
                                break;

      default                :  CmiAbort("Invalid transfer mode\n");
                                break;
    }
  } else {
    CmiAbort("Invalid operation mode\n");
  }
}

/***************************** Zerocopy Bcast Entry Method API ****************************/

/********************** Zerocopy Bcast Entry Method API - Utility functions ***************/

void CkRdmaPrepareZCMsg(envelope *env, int node) {
  if(CMI_IS_ZC_BCAST(env)) {
    CkRdmaPrepareBcastMsg(env);

// De-registration in this case is not applicable for non-CMA supported layers or layers not requiring registration
#if CMK_USE_CMA && CMK_REG_REQUIRED
  } else if(CMI_IS_ZC_P2P(env) && env->getSrcPe() == CkMyPe()) {
    // The condition env->getSrcPe() == CkMyPe() was added because messages for chare arrays
    // are forwarded after migration and there is a possibility of routing messages through
    // the chare's previous home PE. In such cases, we don't want to do anything, i.e. we prepare
    // the P2P message only on the source buffer's PE (when env->getSrcPe() == CkMyPe())
    CkNcpyMode transferMode = findTransferModeWithNodes(CkMyNode(), node);
    if(transferMode == CkNcpyMode::CMA)
      CkRdmaPrepareP2PMsg(env);
#endif
  }
}

#if CMK_USE_CMA && CMK_REG_REQUIRED
void CkRdmaEMDeregAndAckDirectHandler(void *ack) {

  CkNcpyBuffer buffInfo;
  PUP::fromMem implP(ack);

  implP|buffInfo;

  // De-register source buffer
  deregisterBuffer(buffInfo);

  // Invoke Callback
  invokeCallback(buffInfo);
}

void CkRdmaEMDeregAndAckHandler(void *ack) {

  NcpyP2PAckInfo *p2pAckInfo = (NcpyP2PAckInfo *)ack;

  CkEnforce(p2pAckInfo->numOps > 0);

  for(int i = 0; i < p2pAckInfo->numOps; i++) {
    CkNcpyBuffer &source = p2pAckInfo->src[i];

    // De-register source buffer
    deregisterBuffer(source);

    // Invoke Callback
    invokeCallback(source);
  }
}

void CkRdmaPrepareP2PMsg(envelope *env) {
  int numops, rootNode;
  CkUnpackMessage(&env);
  PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);

  up|numops;
  up|rootNode;

  int numToBeDeregOps = 0;

  // Determine number of zc ops for which de-reg is required
  for(int i=0; i<numops; i++) {
    CkNcpyBuffer source;
    up|source;
    if(isDeregReady(source))
      numToBeDeregOps++;
  }


  if(numToBeDeregOps > 0) { // Allocate structure only if numToBeDeregOps > 0
    up.reset(); // Reset PUP::fromMem to the original buffer
    up|numops;
    up|rootNode;
    p|numops;
    p|rootNode;

    // Allocate a structure to de-register after completion and invoke acks
    NcpyP2PAckInfo *p2pAckInfo = (NcpyP2PAckInfo *)CmiAlloc(sizeof(NcpyP2PAckInfo) + numops * sizeof(CkNcpyBuffer));
    p2pAckInfo->numOps  = numops;

    for(int i=0; i<numops; i++) {
      CkNcpyBuffer source;
      up|source;
      source.refAckInfo = p2pAckInfo; // Update refAckInfo with p2pAckInfo
      p2pAckInfo->src[i] = source;      // Store the source into the allocated structure
      p|source;
    }
  }
  CkPackMessage(&env);
}
#endif

// Method called on the bcast source to store some information for ack handling
void CkRdmaPrepareBcastMsg(envelope *env) {

  int numops, rootNode;
  CkUnpackMessage(&env);
  PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);

  up|numops;
  up|rootNode;
  p|numops;
  p|rootNode;

  NcpyBcastRootAckInfo *bcastAckInfo = (NcpyBcastRootAckInfo *)CmiAlloc(sizeof(NcpyBcastRootAckInfo) + numops * sizeof(CkNcpyBuffer));

  CmiSpanningTreeInfo &t = *(getSpanningTreeInfo(CkMyNode()));
  bcastAckInfo->numChildren = t.child_count + 1;
  bcastAckInfo->setCounter(0);
  bcastAckInfo->isRoot  = true;
  bcastAckInfo->numops  = numops;
  bcastAckInfo->pe = CkMyPe();

  for(int i=0; i<numops; i++) {
    CkNcpyBuffer source;
    up|source;

    bcastAckInfo->src[i] = source;

    source.refAckInfo = bcastAckInfo;

    p|source;
  }
  CkPackMessage(&env);
}

// Method called to extract the parent bcastAckInfo from the received message for ack handling
// Requires message to be unpacked
const void *getParentBcastAckInfo(void *msg, int &srcPe) {
  int numops, rootNode;
  CkNcpyBuffer source;
  envelope *env = (envelope *)msg;
  PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);

  up|numops;
  up|rootNode;
  p|numops;
  p|rootNode;

  CkAssert(numops >= 1);

  up|source;
  p|source;

  srcPe = source.pe;
  return source.refAckInfo;
}

// Called only on intermediate nodes
// Allocate a NcpyBcastInterimAckInfo and return it
NcpyBcastInterimAckInfo *allocateInterimNodeAckObj(envelope *myEnv, envelope *myChildEnv, int pe) {

  CkUnpackMessage(&myEnv);
  CmiSpanningTreeInfo &t = *(getSpanningTreeInfo(getRootNode(myEnv)));
  CkPackMessage(&myEnv);

  // Allocate a NcpyBcastInterimAckInfo object
  NcpyBcastInterimAckInfo *bcastAckInfo = (NcpyBcastInterimAckInfo *)CmiAlloc(sizeof(NcpyBcastInterimAckInfo));

  // Initialize fields of bcastAckInfo
  bcastAckInfo->numChildren = t.child_count;
  bcastAckInfo->counter = 0;
  bcastAckInfo->isRoot = false;
  bcastAckInfo->pe = pe;

  // Recv Bcast API uses myEnv as myChildEnv (and myChildEnv is NULL)
  bcastAckInfo->isRecv = (myChildEnv == NULL);
  bcastAckInfo->isArray = (myEnv->getMsgtype() == ArrayBcastFwdMsg);

  // initialize derived calss NcpyBcastInterimAckInfo fields
  bcastAckInfo->msg = myEnv; // this message will be enqueued after the completion of all operations

  bcastAckInfo->ncpyEmInfo = nullptr;

  return bcastAckInfo;
}

// Method called on the root node and other intermediate parent nodes on completion of RGET through ZC Bcast
void CkRdmaEMBcastAckHandler(void *ack) {
  NcpyBcastAckInfo *bcastAckInfo = (NcpyBcastAckInfo *)ack;

  // Increment counter to indicate that another child was completed
  // Since incCounter() is equivalent to counter++, it returns the value of 'counter' before incrementing it by 1.
  // For that reason, the comparison is performed with bcastAckInfo->incCounter() + 1 to compare with the updated value
  if(bcastAckInfo->incCounter() + 1 == bcastAckInfo->numChildren) {
    // All child nodes have completed RGETs

    // TODO: replace with a swtich with 3 cases
    if(bcastAckInfo->isRoot) {

      NcpyBcastRootAckInfo *bcastRootAckInfo = (NcpyBcastRootAckInfo *)(bcastAckInfo);
      // invoke the callback with the pointer
      for(int i=0; i<bcastRootAckInfo->numops; i++) {
#if CMK_REG_REQUIRED
        // Deregister source buffer respecting source buffer's dereg mode
        if(isDeregReady(bcastRootAckInfo->src[i]))
          deregisterBuffer(bcastRootAckInfo->src[i]);
#endif

        invokeCallback(&(bcastRootAckInfo->src[i].cb),
                       bcastRootAckInfo->pe,
                       bcastRootAckInfo->src[i]);
      }

      CmiFree(bcastRootAckInfo);

    } else {

      NcpyBcastInterimAckInfo *bcastInterimAckInfo = (NcpyBcastInterimAckInfo *)(bcastAckInfo);
      // This node should send a message to its parent
      envelope *myMsg = (envelope *)(bcastInterimAckInfo->msg);

      CkUnpackMessage(&myMsg);
      CkPackMessage(&myMsg);

      if(bcastInterimAckInfo->isRecv)  { // bcast post api
        // deregister using the message
#if CMK_REG_REQUIRED
        deregisterMemFromMsg(myMsg, true);
#endif
        CMI_ZC_MSGTYPE(myMsg) = CMK_ZC_BCAST_RECV_DONE_MSG;

        CkUnpackMessage(&myMsg); // DO NOT REMOVE THIS

        if(bcastInterimAckInfo->isArray) {
          handleArrayMsgOnChildPostCompletionForRecvBcast(myMsg, bcastInterimAckInfo->ncpyEmInfo);
        } else if(myMsg->getMsgtype() == ForBocMsg) {
          handleGroupMsgOnChildPostCompletionForRecvBcast(myMsg, bcastInterimAckInfo->ncpyEmInfo);
        } else if(myMsg->getMsgtype() == ForNodeBocMsg) {
          handleNGMsgOnChildPostCompletionForRecvBcast(myMsg, bcastInterimAckInfo->ncpyEmInfo);
        }

        CmiFree(bcastInterimAckInfo);

      } else { // bcast send api

        // deregister using the message
#if CMK_REG_REQUIRED
        deregisterMemFromMsg(myMsg, false);
#endif
        forwardMessageToPeerNodes(myMsg, myMsg->getMsgtype());

        // enquque message to execute EM on the intermediate node
        enqueueNcpyMessage(bcastAckInfo->pe, bcastInterimAckInfo->msg);

        CmiFree(bcastInterimAckInfo);
      }
    }
  }
}

// Sends a packed zerocopy bcast message to my children in the tree rooted at
// rootNode. Acks are counted along this tree (getSpanningTreeInfo), so the
// message must travel along it rather than the runtime's broadcast tree.
void CkRdmaSendBcastMsgToChildNodes(envelope *env, int rootNode) {
  CmiSpanningTreeInfo *t = getSpanningTreeInfo(rootNode);
  for (int i = 0; i < t->child_count; i++)
    CmiSyncNodeSend(t->children[i], env->getTotalsize(), (char *)env);
}

// Called only on intermediate nodes
// Method forwards a message to all the children
void forwardMessageToChildNodes(envelope *myChildrenMsg, UChar msgType) {
  CkUnpackMessage(&myChildrenMsg);
  int rootNode = getRootNode(myChildrenMsg);
  CkPackMessage(&myChildrenMsg);
  CkRdmaSendBcastMsgToChildNodes(myChildrenMsg, rootNode);
}

// Method forwards a message to all the peer nodes
void forwardMessageToPeerNodes(envelope *myMsg, UChar msgType) {
#if CMK_SMP
#if CMK_NODE_QUEUE_AVAILABLE
  if(msgType == ForBocMsg) {
#endif // CMK_NODE_QUEUE_AVAILABLE
    if(CMI_ZC_MSGTYPE(myMsg) == CMK_ZC_SEND_DONE_MSG)
      CkPackMessage(&myMsg);
    CmiForwardMsgToPeers(myMsg->getTotalsize(), (char *)myMsg);
#if CMK_NODE_QUEUE_AVAILABLE
  }
#endif // CMK_NODE_QUEUE_AVAILABLE
#endif
}

void handleBcastEntryMethodApiCompletion(NcpyOperationInfo *info){

// The following CMK_REG_REQUIRED is only used by the UCX layer. For CMK_REG_REQUIRED
// layers (GNI, OFI and Verbs), the code simply returns from LrtsInvokeRemoteDeregAckHandler.
#if CMK_REG_REQUIRED

  NcpyEmBufferInfo *emBuffInfo = (NcpyEmBufferInfo *)(info->refPtr);

  char *ref = (char *)(emBuffInfo);

  int layerInfoSize = CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES;
  int ncpyObjSize = getNcpyOpInfoTotalSize(
                    layerInfoSize,
                    sizeof(CkCallback),
                    layerInfoSize,
                    0);


  NcpyEmInfo *ncpyEmInfo = (NcpyEmInfo *)(ref - (emBuffInfo->index) * (sizeof(NcpyEmBufferInfo) + ncpyObjSize - sizeof(NcpyOperationInfo)) - sizeof(NcpyEmInfo));

  int rootNode = getRootNode((envelope *)ncpyEmInfo->msg);
  CmiSpanningTreeInfo *t = getSpanningTreeInfo(rootNode);

  // De-register source for reverse operations when regMode == UNREG and deregMode == DEREG
  // on the first level of intermediate nodes i.e. t->parent == rootNode.
  // This is only required for the UCX layer since the UCX layer (unlike GNI, OFI and Verbs) doesn't
  // implement the GET for an UNREG source with a REG and PUT operation, since PUT doesn't guarantee
  // remote destination data transfer completion. In the UCX layer, since a GET for an UNREG source
  // is implemented with a remote REG and send-back mechanism, followed by a GET, it is important
  // to de-register the root's source buffer now.
  if(t->parent == rootNode &&
     info->isSrcRegistered == 1 &&
     info->srcRegMode == CK_BUFFER_UNREG &&
     info->srcDeregMode == CK_BUFFER_DEREG) {
    CmiInvokeRemoteDeregAckHandler(info->srcPe, info);
  }
#endif

  if(info->ackMode == CMK_SRC_DEST_ACK || info->ackMode == CMK_DEST_ACK) {
    // invoking the entry method
    // Invoke the ackhandler function to update the counter
    CkRdmaEMAckHandler(info->destPe, info->refPtr);
  }
}

void handleBcastReverseEntryMethodApiCompletion(NcpyOperationInfo *info) {
  if(info->ackMode == CMK_SRC_DEST_ACK || info->ackMode == CMK_DEST_ACK) {
    // Invoke the remote ackhandler function
    invokeRemoteNcpyAckHandler(info->destPe, info->refPtr, ncpyHandlerIdx::EM_ACK);
  }
#if CMK_REG_REQUIRED
  // De-register source for reverse operations when regMode == UNREG and deregMode == DEREG on the root node
  if(info->rootNode == CkMyNode())
    if(info->isSrcRegistered == 1 && info->srcRegMode == CK_BUFFER_UNREG && info->srcDeregMode == CK_BUFFER_DEREG)
      deregisterSrcBuffer(info);
#endif

  if(info->freeMe == CMK_FREE_NCPYOPINFO)
    CmiFree(info);
}

void deregisterMemFromMsg(envelope *env, bool isRecv) {
  CkUnpackMessage(&env);
  PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);
  int numops, rootNode;
  up|numops;
  up|rootNode;
  p|numops;
  p|rootNode;

  CkNcpyBuffer dest;

  for(int i=0; i<numops; i++){
    up|dest;

    // De-register the destination: with the ZC Bcast Send API (isRecv false)
    // the runtime allocated it; with the Post API it is the posted buffer,
    // registered for this message whatever its deregMode
    if(!isRecv || dest.isRegistered)
      deregisterBuffer(dest);

    p|dest;
  }
  CkPackMessage(&env);
}

/****************************** Zerocopy BCAST EM SEND API Functions ***********************/

void handleMsgUsingCMAPostCompletionForSendBcast(envelope *copyenv, envelope *env, CkNcpyBuffer &source) {

  CkUnpackMessage(&env);
  CmiSpanningTreeInfo &t = *(getSpanningTreeInfo(getRootNode(env)));
  CkPackMessage(&env);

  // Send an ack message to the parent node to signal completion
  invokeRemoteNcpyAckHandler(source.pe, (void *)source.refAckInfo, ncpyHandlerIdx::BCAST_ACK);

  if(t.child_count == 0) { // child node

    // Only forwarding is to peer PEs
    forwardMessageToPeerNodes(copyenv, copyenv->getMsgtype());

    // enqueue message to execute EM on the child node
    enqueueNcpyMessage(CkMyPe(), copyenv);

  } else { // intermediate node

    // Allocate a structure NcpyBcastInterimAckInfo to maintain state for ack handling
    NcpyBcastInterimAckInfo *bcastAckInfo = allocateInterimNodeAckObj(copyenv, env, CkMyPe());

    //// Replace parent pointers with my pointers for my children
    CkReplaceSourcePtrsInBcastMsg(env, copyenv, bcastAckInfo, CkMyPe());

    // Send message to children for them to Rget from me
    forwardMessageToChildNodes(env, copyenv->getMsgtype());
  }
}

void processBcastSendEmApiCompletion(NcpyEmInfo *ncpyEmInfo, int destPe) {
  envelope *myEnv = (envelope *)(ncpyEmInfo->msg);
  CmiSpanningTreeInfo &t = *(getSpanningTreeInfo(getRootNode(myEnv)));

  CkUnpackMessage(&myEnv); // Unpack message before sending it to sendAckMsgToParent
  sendAckMsgToParent(myEnv); // Send a ack message to the parent node to signal completion
  CkPackMessage(&myEnv);

  if(t.child_count == 0) { // Child Node

    // Since I am a child node, no more forwarding to any more childing
    // Only forwarding is to peer PEs
    forwardMessageToPeerNodes(myEnv, myEnv->getMsgtype());

    // enquque message to execute EM on the child node
    enqueueNcpyMessage(destPe, myEnv);

  } else { // Intermediate Node

    envelope *myChildEnv = (envelope *)(ncpyEmInfo->forwardMsg);

    // Allocate a structure NcpyBcastInterimAckInfo to maintain state for ack handling
    NcpyBcastInterimAckInfo *bcastAckInfo = allocateInterimNodeAckObj(myEnv, myChildEnv, ncpyEmInfo->pe);

    // Replace parent pointers with my pointers for my children
    CkReplaceSourcePtrsInBcastMsg(myChildEnv, myEnv, bcastAckInfo, ncpyEmInfo->pe);

    // Send message to children for them to Rget from me
    forwardMessageToChildNodes(myChildEnv, myEnv->getMsgtype());
  }
}

// Method called on intermediate nodes after RGET to switch old source pointers with my pointers
void CkReplaceSourcePtrsInBcastMsg(envelope *prevEnv, envelope *env, void *bcastAckInfo, int origPe) {

  int numops, rootNode;

  CkUnpackMessage(&prevEnv);
  PUP::toMem p_prev((void *)(((CkMarshallMsg *)EnvToUsr(prevEnv))->msgBuf));
  PUP::fromMem up_prev((void *)((CkMarshallMsg *)EnvToUsr(prevEnv))->msgBuf);

  CkUnpackMessage(&env);
  PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);

  up_prev|numops;
  up|numops;

  up_prev|rootNode;
  up|rootNode;

  p|numops;
  p_prev|numops;

  p|rootNode;
  p_prev|rootNode;

  for(int i=0; i<numops; i++){
    // source buffer
    CkNcpyBuffer prev_source, source;

    // unpack from previous message
    up_prev|prev_source;

    // unpack from current message
    up|source;

    const void *bcastAckInfoTemp = source.refAckInfo;
    int orig_source_pe = source.pe;

    source.refAckInfo = bcastAckInfo;
    source.pe = origPe;

    // pack updated CkNcpyBuffer into previous message
    p_prev|source;

    source.refAckInfo = bcastAckInfoTemp;
    source.pe = orig_source_pe;

    // pack back CkNcpyBuffer into current message
    p|source;
  }

  CkPackMessage(&prevEnv);

  CkPackMessage(&env);
}

/****************************** Zerocopy BCAST EM POST API Functions ***********************/

void processBcastRecvEmApiCompletion(NcpyEmInfo *ncpyEmInfo, int destPe) {
  // Send message to all peer elements on this PE
  // Send a message to the worker thread
#if CMK_SMP
  invokeRemoteNcpyAckHandler(destPe, ncpyEmInfo, ncpyHandlerIdx::BCAST_POST_ACK);
#else
  CkRdmaEMBcastPostAckHandler(ncpyEmInfo);
#endif
}

void CkRdmaEMBcastPostAckHandler(void *msg) {
  NcpyEmInfo *ncpyEmInfo = (NcpyEmInfo *)(msg);
  envelope *env = (envelope *)(ncpyEmInfo->msg);

  CmiSpanningTreeInfo &t = *(getSpanningTreeInfo(getRootNode(env)));

  // send an ack message to your parent node
  sendAckMsgToParent(env);

  if(t.child_count == 0) {

    // Send message to all peer elements on this PE
    handleMsgOnChildPostCompletionForRecvBcast(env, ncpyEmInfo);

  } else if(t.child_count !=0 && t.parent != -1) {

    // Allocate a structure NcpyBcastInterimAckInfo to maintain state for ack handling
    NcpyBcastInterimAckInfo *bcastAckInfo = allocateInterimNodeAckObj(env, NULL, ncpyEmInfo->pe);
    bcastAckInfo->ncpyEmInfo = ncpyEmInfo;
    handleMsgOnInterimPostCompletionForRecvBcast(env, bcastAckInfo, ncpyEmInfo->pe);

  } else {
    CmiAbort("parent node reaching CkRdmaEMBcastPostAckHandler\n");
  }

}

void CkReplaceSourcePtrsInBcastMsg(envelope *env, NcpyBcastInterimAckInfo *bcastAckInfo, int origPe) {

  int numops, rootNode;
  CkUnpackMessage(&env);
  //CkUnpackRdmaPtrs((((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);

  up|numops;
  up|rootNode;
  p|numops;
  p|rootNode;

  // source buffer
  CkNcpyBuffer source;

  for(int i=0; i<numops; i++){
    // unpack from current message
    up|source;

    source.refAckInfo = bcastAckInfo;
    source.pe = origPe;

    // pack back CkNcpyBuffer into current message
    p|source;
  }

  // CkPackRdmaPtrs((((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
  CkPackMessage(&env);

#if !CMK_SMP || !CMK_NODE_QUEUE_AVAILABLE
  CMI_SET_BROADCAST_ROOT(env, rootNode+1);
#endif
}


#if CMK_SMP
void sendRecvDoneMsgToPeers(envelope *env, CkArray *mgr) {

  CmiForwardMsgToPeers(env->getTotalsize(), (char *)env);
}
#endif

// Send a message to the parent node to signal completion
void sendAckMsgToParent(envelope *env)  {
  int srcPe;

  // srcPe is passed by reference and written inside the method
  char *ref = (char *)getParentBcastAckInfo(env,srcPe);

  // Invoke BcastAckHandler on the parent node to notify completion
  invokeRemoteNcpyAckHandler(srcPe, ref, ncpyHandlerIdx::BCAST_ACK);
}

CkArray* getArrayMgrFromMsg(envelope *env) {

  CkArray *mgr = NULL;
  CkGroupID gId = env->getGroupNum();
  IrrGroup *obj = _getCkLocalBranchFromGroupID(gId);
  CkAssert(obj!=NULL);
  mgr = (CkArray *)obj;
  return mgr;
}

void freeNcpyEmInfo(NcpyEmInfo *ncpyEmInfo) {
  if(ncpyEmInfo) {
    if(ncpyEmInfo->peerAckInfo)
      delete ncpyEmInfo->peerAckInfo;

    if(ncpyEmInfo->tagArray)
      delete [] ncpyEmInfo->tagArray;

    CmiFree(ncpyEmInfo);
  }
}

void handleArrayMsgOnChildPostCompletionForRecvBcast(envelope *env, NcpyEmInfo *ncpyEmInfo) {

  CMI_ZC_MSGTYPE(env) = CMK_ZC_BCAST_RECV_DONE_MSG;
  CkArray *mgr = getArrayMgrFromMsg(env);
  // Decided before the deliveries below: a secondary can complete inline there
  // (updatePeerCounter sends the final delivery and frees ncpyEmInfo) and then
  // destroy itself, leaving this element alone. This element is the only one
  // either if it was alone when the PE's count was recorded (in
  // CkRdmaAsyncPostPreprocess, which the generated wrapper calls before this
  // element's post entry method), or if it is alone now: an element that was
  // here then may have been destroyed or migrated away since, and nothing
  // removes it from the recorded count.
  NcpyBcastRecvPeerAckInfo *peerAckInfo = ncpyEmInfo ? ncpyEmInfo->peerAckInfo : nullptr;
  const bool onlyElem = (peerAckInfo && peerAckInfo->getNumElems() == 0 && peerAckInfo->getNumPeers() == 0)
                        || mgr->getNumLocalElems() == 1;
  mgr->forwardZCMsgToOtherElems(env);

#if CMK_SMP
  if(CmiMyNodeSize() > 1) {
    sendRecvDoneMsgToPeers(env, mgr);
  } else
#endif
  {
    if(onlyElem) { // this is the only element
      CMI_ZC_MSGTYPE(env) = CMK_ZC_BCAST_RECV_ALL_DONE_MSG;
      QdCreate(1);
      CmiHandleMessage(env);
      freeNcpyEmInfo(ncpyEmInfo);
    }
  }
  //TODO: Equeue the basic message if there are no elements
}

void handleGroupMsgOnChildPostCompletionForRecvBcast(envelope *env, NcpyEmInfo *ncpyEmInfo) {
  CMI_ZC_MSGTYPE(env) = CMK_ZC_BCAST_RECV_DONE_MSG;
#if CMK_SMP
  if(CmiMyNodeSize() > 1) {
    sendRecvDoneMsgToPeers(env, NULL);
  } else
#endif
  {
    CMI_ZC_MSGTYPE(env) = CMK_ZC_BCAST_RECV_ALL_DONE_MSG;
    QdCreate(1);
    CmiHandleMessage(env);
    freeNcpyEmInfo(ncpyEmInfo);
  }
}

void handleNGMsgOnChildPostCompletionForRecvBcast(envelope *env, NcpyEmInfo *ncpyEmInfo) {
  CMI_ZC_MSGTYPE(env) = CMK_ZC_BCAST_RECV_ALL_DONE_MSG;
  QdCreate(1);
  CmiHandleMessage(env);
  freeNcpyEmInfo(ncpyEmInfo);
}

void handleMsgOnChildPostCompletionForRecvBcast(envelope *env, NcpyEmInfo *ncpyEmInfo) {
  switch(env->getMsgtype()) {

    case ArrayBcastFwdMsg : handleArrayMsgOnChildPostCompletionForRecvBcast(env, ncpyEmInfo);
                            break;
    case ForBocMsg        : handleGroupMsgOnChildPostCompletionForRecvBcast(env, ncpyEmInfo);
                            break;
    case ForNodeBocMsg    : handleNGMsgOnChildPostCompletionForRecvBcast(env, ncpyEmInfo);
                            break;
    default               : CmiAbort("Type of message currently not supported\n");
                            break;
  }
}

void handleMsgOnInterimPostCompletionForRecvBcast(envelope *env, NcpyBcastInterimAckInfo *bcastAckInfo, int pe) {
  // Replace parent pointers with my pointers for my children
  CkReplaceSourcePtrsInBcastMsg(env, bcastAckInfo, pe);

  CMI_ZC_MSGTYPE(env) = CMK_ZC_BCAST_RECV_MSG;


  // Send message to children for them to Rget from me
  forwardMessageToChildNodes(env, env->getMsgtype());
}


/***************************** Zerocopy Readonly Bcast Support ****************************/

extern int _roRdmaDoneHandlerIdx,_initHandlerIdx;
CksvExtern(std::atomic<int>, _numPendingRORdmaTransfers);
#if CMK_SMP
extern std::atomic<UInt> numZerocopyROops;
#else
extern UInt  numZerocopyROops;
#endif
extern UInt curROIndex;
extern NcpyROBcastAckInfo *roBcastAckInfo;

// Sends a startup message to the rank 0 PE of each child node of this node in
// _topoTree, the tree whose parents serve the gets and count the completions
// (_roRdmaDoneHandler).
void readonlySendToChildNodes(char *msg, int size) {
  CmiSpanningTreeInfo &t = *_topoTree;
  for (int i = 0; i < t.child_count; i++)
    CmiSyncSend(CmiNodeFirst(t.children[i]), size, msg);
}

// Peer PEs only count the readonly data message and free it, so they share
// one header-only copy by reference.
void readonlyForwardHeaderToPeers(envelope *env) {
#if CMK_SMP
  envelope *hdr = _allocEnv(RODataMsg, 0);
  hdr->setCount(env->getCount());
  hdr->setSrcPe(env->getSrcPe());
  CmiSetHandler(hdr, CmiGetHandler(env));
  CMI_ZC_MSGTYPE(hdr) = CMI_ZC_MSGTYPE(env);
  CmiSetMsgNokeep(hdr, 1);
  CmiForwardMsgToPeers(hdr->getTotalsize(), (char *)hdr);
  CmiFree(hdr);
#endif
}

// Startup state of the readonly zerocopy broadcast, used by the rank 0 PE of
// each node. roZcSizes holds one entry per readonly that can travel as a
// descriptor, in pup order: its size in bytes, or 0 when it is packed. PE 0
// fills it while sizing the readonly data message and sends it ahead down the
// tree (readonlyZcSendSizes); every other node prepares its destinations from
// it (readonlyZcSizesHandler) while its ancestors are still getting.
static std::vector<size_t> roZcSizes;
static size_t roZcSizeCursor = 0;
static bool roZcInPreparePass = false;
static bool roZcPrepared = false;
static bool roZcGetStarted = false;
static std::vector<CkNcpyBuffer> roZcDest;
static size_t roZcDestCursor = 0;
static int roZcSizesHandlerIdx;
bool _roZcSizesLast = false;  // +roZcSizesLast (init.C): test the other order
static char *roZcHeldSizes = nullptr;  // sizes message kept under +roZcSizesLast

void readonlyZcResetNotes() { roZcSizes.clear(); }

void readonlyZcNote(size_t bytes) { roZcSizes.push_back(bytes); }

bool readonlyZcPreparing() { return roZcInPreparePass; }

size_t readonlyZcPrepareNext() {
  CkAssert(roZcSizeCursor < roZcSizes.size());
  return roZcSizes[roZcSizeCursor++];
}

// Touches every page of a destination and registers it.
void readonlyZcPrepareDest(void *ptr, size_t bytes) {
  volatile char *c = (volatile char *)ptr;
  for (size_t i = 0; i < bytes; i += 4096) c[i] = 0;
  roZcDest.emplace_back(ptr, bytes, CK_BUFFER_REG);
}

// The sizes message: the header, then a count and the sizes, each a CmiUInt8,
// copied with memcpy as the header size need not be a multiple of 8.
void readonlyZcSendSizes() {
  CmiUInt8 n = roZcSizes.size();
  int size = CmiMsgHeaderSizeBytes + (n + 1) * sizeof(CmiUInt8);
  char *msg = (char *)CmiAlloc(size);
  memcpy(msg + CmiMsgHeaderSizeBytes, &n, sizeof(n));
  for (CmiUInt8 i = 0; i < n; i++) {
    CmiUInt8 v = roZcSizes[i];
    memcpy(msg + CmiMsgHeaderSizeBytes + (i + 1) * sizeof(CmiUInt8), &v, sizeof(v));
  }
  CmiSetHandler(msg, roZcSizesHandlerIdx);
  readonlySendToChildNodes(msg, size);
  CmiFree(msg);
}

// On the rank 0 PE of a node other than PE 0's: forward the sizes, then run
// the readonly pup routines in the prepare pass (a sizer) so that each one
// that will be got resizes, touches and registers its destination. Every
// other readonly's routine returns before its pup (charmxi emits the check).
// Skipped if the descriptors came first.
static void readonlyZcSizesHandler(char *msg) {
  CmiUInt8 n;
  memcpy(&n, msg + CmiMsgHeaderSizeBytes, sizeof(n));
  if (_roZcSizesLast && !roZcGetStarted) {  // test only: keep it until the descriptors
    CkAssert(roZcHeldSizes == nullptr);
    roZcHeldSizes = msg;
    return;
  }
  readonlySendToChildNodes(msg, CmiMsgHeaderSizeBytes + (n + 1) * sizeof(CmiUInt8));
  if (!roZcGetStarted) {
    roZcSizes.resize(n);
    for (CmiUInt8 i = 0; i < n; i++) {
      CmiUInt8 v;
      memcpy(&v, msg + CmiMsgHeaderSizeBytes + (i + 1) * sizeof(CmiUInt8), sizeof(v));
      roZcSizes[i] = v;
    }
    roZcSizeCursor = 0;
    roZcInPreparePass = true;
    PUP::sizer ps;
    for (size_t i = 0; i < _readonlyTable.size(); i++) _readonlyTable[i]->pupData(ps);
    roZcInPreparePass = false;
    roZcPrepared = true;
  }
  CmiFree(msg);
}

// Under +roZcSizesLast: handles the sizes message kept by
// readonlyZcSizesHandler, once the descriptors have been unpacked.
void readonlyZcReleaseHeldSizes() {
  if (roZcHeldSizes == nullptr) return;
  char *msg = roZcHeldSizes;
  roZcHeldSizes = nullptr;
  readonlyZcSizesHandler(msg);
}

void readonlyZcInitHandlers() {
  roZcSizesHandlerIdx = CmiRegisterHandler((CmiHandler)readonlyZcSizesHandler);
}

// Packs or unpacks one readonly sent as a descriptor. On PE 0 the message
// carries a CkNcpyBuffer for the variable; on every other node rank 0 replaces
// it in place with one for its own copy, which its children get from, and
// starts the get from its parent.
void readonlyZcPupBuffer(PUP::er &p, void *ptr, size_t bytes, void *vec,
                         void *(*resize)(void *vec, size_t bytes)) {
  if (p.isSizing()) {
    CkNcpyBuffer b;
    p | b;
    readonlyUpdateNumops();
  } else if (p.isPacking()) {
    CkNcpyBuffer myBuffer(ptr, bytes, CkNumNodes() > 1 ? CK_BUFFER_REG : CK_BUFFER_UNREG);
    p | myBuffer;
    if (CkNumNodes() > 1) readonlyCreateOnSource(myBuffer);
    envelope *env = UsrToEnv(((PUP::toMem &)p).get_orig_pointer());
    CMI_ZC_MSGTYPE(env) = CMK_ZC_BCAST_SEND_MSG;
  } else {
    PUP::fromMem &in = (PUP::fromMem &)p;
    envelope *env = UsrToEnv(in.get_orig_pointer());
    char *slot = in.get_current_pointer();
    CkNcpyBuffer srcBuffer;
    p | srcBuffer;
    roZcGetStarted = true;
    CkNcpyBuffer myBuffer;
    if (roZcPrepared) {
      CkAssert(roZcDestCursor < roZcDest.size());
      myBuffer = roZcDest[roZcDestCursor++];
      CkAssert(myBuffer.cnt == srcBuffer.cnt);
    } else {
      if (resize) ptr = resize(vec, srcBuffer.cnt);
      myBuffer = CkNcpyBuffer(ptr, srcBuffer.cnt, CK_BUFFER_REG);
    }
    PUP::toMem out(slot);
    out | myBuffer;
    readonlyGet(srcBuffer, myBuffer, (void *)env);
  }
}

void readonlyUpdateNumops() {
  //update numZerocopyROops
  numZerocopyROops++;
}

// Method to allocate an object on the source for de-registration after bcast completes
void readonlyAllocateOnSource() {

  if(_topoTree == NULL) CkAbort("CkRdmaIssueRgets:: topo tree has not been calculated \n");
  CmiSpanningTreeInfo &t = *_topoTree;

  // allocate the buffer to keep track of the completed operations
  roBcastAckInfo = (NcpyROBcastAckInfo *)CmiAlloc(sizeof(NcpyROBcastAckInfo) + numZerocopyROops * sizeof(NcpyROBcastBuffAckInfo));

  roBcastAckInfo->counter = 0;
  roBcastAckInfo->isRoot = (t.parent == -1);
  roBcastAckInfo->numChildren = t.child_count;
  roBcastAckInfo->numops = numZerocopyROops;
}

// Method to initialize the allocated object with each source buffer's information
void readonlyCreateOnSource(CkNcpyBuffer &src) {
  src.refAckInfo = roBcastAckInfo;

  NcpyROBcastBuffAckInfo *buffAckInfo = &(roBcastAckInfo->buffAckInfo[curROIndex]);

  buffAckInfo->ptr = src.ptr;
  buffAckInfo->regMode = src.regMode;
  buffAckInfo->pe = src.pe;

  // store the source layer information for de-registration
  memcpy(buffAckInfo->layerInfo, src.layerInfo, CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES);

  curROIndex++;
}

// Starts the get of one readonly from this node's parent; called on rank 0.
void readonlyGet(CkNcpyBuffer &src, CkNcpyBuffer &dest, void *refPtr) {

  CkAssert(CkMyRank() == 0);

  CmiSpanningTreeInfo &t = *_topoTree;

  // Initialize previously allocated structure for ack tracking on intermediate nodes
  if(t.child_count != 0)
    readonlyCreateOnSource(dest);

  int ackSize = 0;
  int rootNode = 0;// Root Node is always 0 for Readonly bcast (the spanning tree is rooted at Node 0)

  NcpyOperationInfo *ncpyOpInfo = dest.createNcpyOpInfo(src, dest, ackSize, NULL, NULL, rootNode, CMK_READONLY_BCAST, refPtr);

  zcQdIncrement();

  CmiIssueRget(ncpyOpInfo);
}

// Method invoked when an RO RDMA operation is complete. On reconverse it runs
// on whichever PE of the node polls the device.
void readonlyGetCompleted(NcpyOperationInfo *ncpyOpInfo) {

  if(_topoTree == NULL) CkAbort("CkRdmaIssueRgets:: topo tree has not been calculated \n");
  CmiSpanningTreeInfo &t = *_topoTree;

  if(t.child_count == 0) // deregister dest buffer on the child node
    deregisterDestBuffer(ncpyOpInfo);

  // Atomic, as a completion runs on whichever PE polls the device; the release
  // pairs with the acquire load in checkForInitDone.
  if(CksvAccess(_numPendingRORdmaTransfers).fetch_sub(1, std::memory_order_acq_rel) == 1) {

    if(t.child_count != 0) {  // Intermediate Node
      // Send a message to my child nodes
      envelope *env = (envelope *)(ncpyOpInfo->refPtr);
      readonlySendToChildNodes((char *)env, env->getTotalsize());

    } else {

      // Send a message to the parent to signal completion in order to deregister
      QdCreate(1);
      envelope *compEnv = _allocEnv(ROChildCompletionMsg);
      compEnv->setSrcPe(CkMyPe());
      CmiSetHandler(compEnv, _roRdmaDoneHandlerIdx);
      CmiSyncSendAndFree(ncpyOpInfo->srcPe, compEnv->getTotalsize(), (char *)compEnv);
    }

#if CMK_SMP
    // Wake rank 0, which may have every init message already
    QdCreate(1);
    envelope *sigEnv = _allocEnv(ROPeerCompletionMsg);
    sigEnv->setSrcPe(CkMyPe());
    CmiSetHandler(sigEnv, _roRdmaDoneHandlerIdx);
    CmiSyncSendAndFree(CmiNodeFirst(CmiMyNode()), sigEnv->getTotalsize(), (char *)sigEnv);
#else
    checkForInitDone();
#endif

  }

  // Free ncpyOpInfo allocated inside readonlyGet
  if(ncpyOpInfo->freeMe == CMK_FREE_NCPYOPINFO)
    CmiFree(ncpyOpInfo);
}
/***************************** End of Zerocopy Readonly Bcast Support ****************************/

inline void invokeCmaDirectRemoteDeregAckHandler(CkNcpyBuffer &buffInfo, ncpyHandlerIdx opMode) {
  PUP::sizer implSizer;
  implSizer|buffInfo;

  ncpyHandlerMsg *msg = (ncpyHandlerMsg *)CmiAlloc(sizeof(ncpyHandlerMsg) + implSizer.size());

  PUP::toMem implP((void *)((char *)msg + sizeof(ncpyHandlerMsg)));
  implP|buffInfo;

  msg->opMode = opMode;
  CmiSetHandler(msg, ncpy_handler_idx);
  QdCreate(1); // Matching QdProcess in _ncpyAckHandler
  CmiSyncSendAndFree(buffInfo.pe, sizeof(ncpyHandlerMsg) + implSizer.size(), (char *)msg);
}


// Register converse handler for invoking ncpy ack
void initEMNcpyAckHandler(void) {
  ncpy_handler_idx = CmiRegisterHandler((CmiHandler)_ncpyAckHandler);
  readonlyZcInitHandlers();
#if CMK_SMP
  zcpy_pup_complete_handler_idx = CmiRegisterHandler((CmiHandler)_zcpyPupCompleteHandler);
#endif
}

inline void invokeRemoteNcpyAckHandler(int pe, void *ref, ncpyHandlerIdx opMode) {
  ncpyHandlerMsg *msg = (ncpyHandlerMsg *)CmiAlloc(sizeof(ncpyHandlerMsg));
  msg->ref = ref;
  msg->opMode = opMode;

  CmiSetHandler(msg, ncpy_handler_idx);
  QdCreate(1); // Matching QdProcess in _ncpyAckHandler
  CmiSyncSendAndFree(pe, sizeof(ncpyHandlerMsg), (char *)msg);
}

inline void _ncpyAckHandler(ncpyHandlerMsg *msg) {
  QdProcess(1);

  switch(msg->opMode) {
    case ncpyHandlerIdx::EM_ACK                : CkRdmaEMAckHandler(CmiMyPe(), msg->ref);
                                                 break;
    case ncpyHandlerIdx::BCAST_ACK             : CkRdmaEMBcastAckHandler(msg->ref);
                                                 break;
    case ncpyHandlerIdx::BCAST_POST_ACK        : CkRdmaEMBcastPostAckHandler(msg->ref);
                                                 break;
#if CMK_USE_CMA && CMK_REG_REQUIRED
    case ncpyHandlerIdx::CMA_DEREG_ACK         : CkRdmaEMDeregAndAckHandler(msg->ref);
                                                 break;
    case ncpyHandlerIdx::CMA_DEREG_ACK_DIRECT  : CkRdmaEMDeregAndAckDirectHandler((char *)msg + sizeof(ncpyHandlerMsg));
                                                 break;
#endif
    default                                    : CmiAbort("_ncpyAckHandler: Invalid OpMode\n");
                                                 break;
  }

  CmiFree(msg); // Allocated in invokeRemoteNcpyAckHandler
}


/***************************** Zerocopy PUP Support ****************************/

#if CMK_SMP
// Executed on the worker thread to enqueue all buffered messages after Rgets complete
void _zcpyPupCompleteHandler(zcPupPendingRgetsMsg *msg) {
  CProxy_CkLocMgr(msg->locMgrId).ckLocalBranch()->processAfterActiveRgetsCompleted(msg->id);
  CmiFree(msg);
}
#endif

// Executed on the comm. thread in SMP mode
void zcPupGetCompleted(NcpyOperationInfo *info) {
  if(info->ackMode == CMK_SRC_DEST_ACK || info->ackMode == CMK_DEST_ACK) {
    zcPupPendingRgetsMsg *ref = (zcPupPendingRgetsMsg *)(info->destRef);

    // pendingZCOps is shared by the node's PEs, and on reconverse any PE
    // thread runs this completion while another issues gets (zcPupIssueRgets),
    // so the lookup is under the same lock as the insert and the erase.
    CmiLock(CksvAccess(_nodeZCPendingLock));
    auto iter = CksvAccess(pendingZCOps).find(ref->id);
    if(iter != CksvAccess(pendingZCOps).end()) { // Entry found in pendingZCOps

      int counter = --iter->second;
      if(counter == 0) // All Rgets have completed: remove this entry from the map
        CksvAccess(pendingZCOps).erase(iter);
      CmiUnlock(CksvAccess(_nodeZCPendingLock));

      if(counter == 0) {

#if CMK_SMP
        // Send a message to all PEs on this node to handle all buffered messages
        CmiSetHandler(ref, zcpy_pup_complete_handler_idx);
        CmiSyncSend(ref->pe,
                    sizeof(zcPupPendingRgetsMsg),
                    (char *)ref);
#else
        // On worker thread, handle all buffered messages
        CProxy_CkLocMgr(ref->locMgrId).ckLocalBranch()->processAfterActiveRgetsCompleted(ref->id);
#endif
        CmiFree(ref);
      }
    } else {
      CmiUnlock(CksvAccess(_nodeZCPendingLock));
      CmiAbort("zcPupGetCompleted: object not found\n");
    }
    if(info->ackMode == CMK_SRC_DEST_ACK) {
      invokeZCPupHandler((void *)info->srcRef, info->srcPe);

#if CMK_REG_REQUIRED
      // De-register destination buffer
      deregisterDestBuffer(info);
#endif
    }
  } else {
    zcPupDone((void *)info->srcRef);
  }
  if(info->freeMe == CMK_FREE_NCPYOPINFO)
    CmiFree(info);
}

// Issue Rgets for ZC Pup using NcpyOperationInfo stored in newZCPupGets
void zcPupIssueRgets(CmiUInt8 id, CkLocMgr *locMgr) {

  // Allocate a zcPupPendingRgetsMsg that is used for ack handling
  zcPupPendingRgetsMsg *ref = (zcPupPendingRgetsMsg *)CmiAlloc(sizeof(zcPupPendingRgetsMsg));
  ref->id = id;
  ref->numops = CpvAccess(newZCPupGets).size();
  ref->locMgrId = locMgr->getGroupID();
#if CMK_SMP
  ref->pe = CmiMyPe();
#endif

  // Both entries exist before the first Rget is issued: CmiIssueRget may run
  // the completion (zcPupGetCompleted) inline, and it looks them up.
  CmiLock(CksvAccess(_nodeZCPendingLock));
  CksvAccess(pendingZCOps).emplace(id, (CmiUInt1)CpvAccess(newZCPupGets).size());
  CmiUnlock(CksvAccess(_nodeZCPendingLock));
  locMgr->bufferedActiveRgetMsgs.emplace(id, std::vector<CkArrayMessage *>()); // owned by locMgr, no lock

  for(std::vector<NcpyOperationInfo *>::iterator it = CpvAccess(newZCPupGets).begin();
        it != CpvAccess(newZCPupGets).end(); ++it) {
    (*it)->destRef = (char *)ref;
    zcQdIncrement();
    CmiIssueRget(*it); // Issue the Rget
  }
}
/***************************** End of Zerocopy PUP Support ****************************/


/**************************** Zerocopy Post API Async Support **************************/

// Hands out INT_MIN..-2 in turn; -1 marks an unposted buffer in a broadcast's tagArray.
int CkNewPostTag() {
  int &next = CkpvAccess(ncpyPostNextTag);
  int tag = next;
  next = (tag == -2) ? INT_MIN : tag + 1;
  return tag;
}

// PE-level Post method: the buffer for tag of obj, or of the current object
void CkPostBufferInternal(void *destBuffer, size_t destSize, int tag, Chare *obj) {
  if(obj == nullptr) obj = postCallerObject("CkPostBuffer", tag);
  ObjTagPostMap &waiting = CkpvAccess(ncpyPostedReqMap);
  CkPostWaiting *w = waiting.find(obj, tag);

  if(w == nullptr) { // no message waits: the buffer waits for one
    CkPostedBuffer postedBuff;
    postedBuff.buffer = destBuffer;
    postedBuff.bufferSize = destSize;
    if(CkpvAccess(ncpyPostedBufferMap).insert(obj, tag, postedBuff) == nullptr) {
      char b[160];
      CkAbort("CkPostBuffer: tag %d of %s already has a posted buffer; use another tag\n", tag,
              postDescribe(obj, b, sizeof(b)));
    }

  } else { // a message waits for this buffer: perform rget

    // extractStoredBuffer reads the element's buffer from this entry;
    // CkPerformRget gets a copy because the inline delivery erases the entry.
    CkNcpyBufferPost post = w->post;
    w->post.srcBuffer = destBuffer;
    w->post.srcSize = destSize;
    postTransferStarts(post.ncpyEmInfo);
    // By key: the inline delivery may insert into the table.
    if(CkPerformRget(post, destBuffer, destSize))  {
      waiting.erase(obj, tag);
    }

  }
}

// Node-level Post method
void CkPostNodeBufferInternal(void *destBuffer, size_t destSize, int tag) {

  // check if tag exists in posted req node table
  CmiLock(CksvAccess(_nodeZCPostReqLock));
  auto iter = CksvAccess(ncpyPostedReqNodeMap).find(tag);
  CmiUnlock(CksvAccess(_nodeZCPostReqLock));

  if(iter == CksvAccess(ncpyPostedReqNodeMap).end()) {

    CmiLock(CksvAccess(_nodeZCBufferReqLock));
    auto iter2 = CksvAccess(ncpyPostedBufferNodeMap).find(tag);
    CmiUnlock(CksvAccess(_nodeZCBufferReqLock));

    if(iter2 == CksvAccess(ncpyPostedBufferNodeMap).end()) { // not found, insert into ncpyPostedBufferNodeMap
      CkPostedBuffer postedBuff;
      postedBuff.buffer = destBuffer;
      postedBuff.bufferSize = destSize;

      CmiLock(CksvAccess(_nodeZCBufferReqLock));
      CksvAccess(ncpyPostedBufferNodeMap).emplace(tag, postedBuff);
      CmiUnlock(CksvAccess(_nodeZCBufferReqLock));
    } else {
      CkAbort("CkPostNodeBufferInternal: tag %d already exists, use another tag!\n", tag);
    }

  } else { // found, perform rget

    CkNcpyBufferPost post = iter->second;

    // By key: the inline delivery may insert into the table, and a rehash
    // invalidates iter.
    if(CkPerformRget(post, destBuffer, destSize)) {
      CmiLock(CksvAccess(_nodeZCPostReqLock));
      CksvAccess(ncpyPostedReqNodeMap).erase(tag);
      CmiUnlock(CksvAccess(_nodeZCPostReqLock));
    }
  }
}

// PE-level Match method: operation index of a message to post->ncpyEmInfo->recvObj
void CkMatchBuffer(CkNcpyBufferPost *post, int index, int tag) {

  post[index].postAsync = true;
  post[index].tag = tag;
  NcpyEmInfo *info = post[index].ncpyEmInfo;
  if(info->recvObj == nullptr) info->recvObj = postCallerObject("CkMatchBuffer", tag);
  const void *obj = info->recvObj;

  // check if tag exists in posted buffer table
  ObjTagBufferMap &posted = CkpvAccess(ncpyPostedBufferMap);
  CkPostedBuffer *b = posted.find(obj, tag);

  if(b == nullptr) { // no buffer: the match waits for one
    if(CkpvAccess(ncpyPostedReqMap).insert(obj, tag, CkPostWaiting{post[index], CkWallTimer(), 0}) == nullptr) {
      char d[160];
      CkAbort("CkMatchBuffer: a message to %s already waits for the buffer of tag %d; use another tag\n",
              postDescribe(info->recvObj, d, sizeof(d), (envelope *)info->msg), tag);
    }
    postMessageWaits(info);

  } else { // found, perform rget

    CkPostedBuffer buff = *b;
    postTransferStarts(info);
    if(CkPerformRget((post[index]), buff.buffer, buff.bufferSize)) {
      posted.erase(obj, tag);
    }
  }
}

// Node-level Match method
void CkMatchNodeBuffer(CkNcpyBufferPost *post, int index, int tag) {

  post[index].postAsync = true;

  // check if tag exists posted buffer node table
  auto iter = CksvAccess(ncpyPostedBufferNodeMap).find(tag);

  if(iter == CksvAccess(ncpyPostedBufferNodeMap).end()) {

    auto iter2 = CksvAccess(ncpyPostedReqNodeMap).find(tag);

    if(iter2 == CksvAccess(ncpyPostedReqNodeMap).end()) { // not found, insert into ncpyPostedReqNodeMap
      post[index].tag = tag;
      CmiLock(CksvAccess(_nodeZCPostReqLock));
      CksvAccess(ncpyPostedReqNodeMap).emplace(post[index].tag, post[index]);
      CmiUnlock(CksvAccess(_nodeZCPostReqLock));
    } else {
      CkAbort("CkMatchNodeBuffer: tag %d already exists, use another tag!\n", tag);
    }

  } else { // found, perform rget

    CkPostedBuffer *buff = &(iter->second);
    post[index].tag = tag;

    // By key: the inline delivery may insert into the table, and a rehash
    // invalidates iter.
    if(CkPerformRget((post[index]), buff->buffer, buff->bufferSize)) {
      CmiLock(CksvAccess(_nodeZCBufferReqLock));
      CksvAccess(ncpyPostedBufferNodeMap).erase(tag);
      CmiUnlock(CksvAccess(_nodeZCBufferReqLock));
    }
  }
}

void initPostStruct(CkNcpyBufferPost *ncpyPost, int index) {
  CkNcpyBufferPost &ncpyPostElem = ncpyPost[index];
  ncpyPostElem.regMode = CK_BUFFER_REG;
  ncpyPostElem.deregMode = CK_BUFFER_DEREG;
  ncpyPostElem.index = index;
  ncpyPostElem.postAsync = false;
}

void setPostStruct(CkNcpyBufferPost *ncpyPost, int index, CkNcpyBuffer &buffObj, CmiUInt8 elemIndex) {
  CkNcpyBufferPost &ncpyPostElem = ncpyPost[index];
  ncpyPostElem.srcBuffer = (void *)buffObj.ptr;
  ncpyPostElem.srcSize = buffObj.cnt;
  ncpyPostElem.ncpyEmInfo->tagArray = buffObj.ncpyEmInfo->tagArray;
  ncpyPostElem.opIndex = index;
  ncpyPostElem.arrayIndex = elemIndex;
}

// Every receiver on this node is done: send the ALL_DONE message to the first
// receiver's PE and free the transfer's bookkeeping.
static void sendBcastRecvAllDone(NcpyEmInfo *ncpyEmInfo) {
  NcpyBcastRecvPeerAckInfo *peerAckInfo = ncpyEmInfo->peerAckInfo;
  envelope *env = (envelope *)peerAckInfo->msg;
  CMI_ZC_MSGTYPE(env) = CMK_ZC_BCAST_RECV_ALL_DONE_MSG;
  if(env->getMsgtype() == ArrayBcastFwdMsg) {
    QdCreate(1);
    enqueueNcpyMessage(peerAckInfo->peerParentPe, env);
  } else if(env->getMsgtype() == ForBocMsg) {
    QdCreate(1); // Matching the process of the ALL_DONE message on peerParentPe
    CmiPushPE(CmiRankOf(peerAckInfo->peerParentPe), env);
  }
  freeNcpyEmInfo(ncpyEmInfo);
}

void updateTagArray(envelope *env, int localElems) {
  int numops = 0;
  int rootNode;
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);
  up|numops;
  up|rootNode;
  for(int i=0; i<numops; i++){
    CkNcpyBuffer w;
    up|w;
    w.ncpyEmInfo->tagArray[CmiMyRank()].resize(static_cast<size_t>(localElems) * numops);
    std::fill(w.ncpyEmInfo->tagArray[CmiMyRank()].begin(), w.ncpyEmInfo->tagArray[CmiMyRank()].end(), -1);
    NcpyBcastRecvPeerAckInfo *peerAckInfo = w.ncpyEmInfo->peerAckInfo;
    // Add this PE's elements before releasing the count that stood for this PE
    // (see CkRdmaAsyncPostPreprocess), so the count cannot reach zero while an
    // element here is still to receive. It reaches zero here only on a PE with
    // no elements that arrives last.
    peerAckInfo->incNumElems(localElems);
    peerAckInfo->decNumPeers();
    if(peerAckInfo->decNumElems() - 1 == 0)
      sendBcastRecvAllDone(w.ncpyEmInfo);
    break;
  }
}

void updatePeerCounter(NcpyEmInfo *ncpyEmInfo) {
  NcpyBcastRecvPeerAckInfo *peerAckInfo = ncpyEmInfo->peerAckInfo;
  // Read before the decrement: once the count reaches zero another PE may free
  // peerAckInfo.
  envelope *env = (envelope *)peerAckInfo->msg;
  // CmiForwardMsgToPeers shares a nokeep group message with each peer PE by
  // pointer, taking one reference per peer; the peer's read-only deliveries
  // never release it, so the peer does here, once its element is done.
  const bool dropPeerRef = env->getMsgtype() == ForBocMsg && CmiMsgIsNokeep(env);
  // One counter, so that exactly one receiver sees it reach zero (see
  // CkRdmaAsyncPostPreprocess)
  if(peerAckInfo->decNumElems() - 1 == 0)
    sendBcastRecvAllDone(ncpyEmInfo);
  if(dropPeerRef)
    CmiFree(env);
}

void setPosted(std::vector<int> *tagArray, envelope *env, CmiUInt8 elemIndex, int numops, int opIndex) {
  int localIndex = -1;
  if(env->getMsgtype() == ArrayBcastFwdMsg) {
    CkArray *mgr = getArrayMgrFromMsg(env);
    localIndex = mgr->getEltLocalIndex(elemIndex);
    tagArray[CmiMyRank()][localIndex * numops + opIndex] = 0;
  } else {
    localIndex = CmiMyRank();
    tagArray[CmiMyRank()][opIndex] = 0;
  }
}

bool isUnposted(std::vector<int> *tagArray, envelope *env, CmiUInt8 elemIndex, int numops) {
  int opIndex = 0;
  int localIndex = -1;
  if(env->getMsgtype() == ArrayBcastFwdMsg) {
    CkArray *mgr = getArrayMgrFromMsg(env);
    localIndex = mgr->getEltLocalIndex(elemIndex);
    return (tagArray[CmiMyRank()][localIndex * numops + opIndex] == -1);
  } else {
    localIndex = CmiMyRank();
    return (tagArray[CmiMyRank()][opIndex] == -1);
  }
}

void *extractStoredBuffer(std::vector<int> *tagArray, envelope *env, CmiUInt8 elemIndex, int numops, int opIndex) {
  int tag = 0;
  int localIndex = -1;
  void *ptr = nullptr;

  // Retrieve tag
  if(env->getMsgtype() == ArrayBcastFwdMsg) {
    CkArray *mgr = getArrayMgrFromMsg(env);
    localIndex = mgr->getEltLocalIndex(elemIndex);
    tag = tagArray[CmiMyRank()][localIndex * numops + opIndex];

  } else if(env->getMsgtype() == ForBocMsg) {

    localIndex = CmiMyRank();
    tag = tagArray[CmiMyRank()][opIndex];
  }

  // Find buffer pointer using the element's tag
  const void *obj = CkActiveObj();
  ObjTagPostMap &waiting = CkpvAccess(ncpyPostedReqMap);
  ObjTagBufferMap &posted = CkpvAccess(ncpyPostedBufferMap);
  if(CkPostWaiting *w = waiting.find(obj, tag)) {
    ptr = w->post.srcBuffer; // set ptr
    waiting.erase(obj, tag);
  } else if(CkPostedBuffer *b = posted.find(obj, tag)) {
    ptr = b->buffer; // set ptr
    posted.erase(obj, tag);
  } else {
    CkAbort("extractStoredBuffer: Tag:%d not found on Pe:%d\n", tag, CmiMyPe());
  }
  return ptr;
}

#if CMK_ERROR_CHECKING
// The thread running the post entry method of a [threaded] entry, and that
// entry, while it runs (CkThreadedPostScope).
CkpvStaticDeclare(CthThread, _threadedPostThread);
CkpvStaticDeclare(int, _threadedPostEp);

CkThreadedPostScope::CkThreadedPostScope(int ep)
  : prevThread(CkpvAccess(_threadedPostThread)), prevEp(CkpvAccess(_threadedPostEp)) {
  CkpvAccess(_threadedPostThread) = CthSelf();
  CkpvAccess(_threadedPostEp) = ep;
}

CkThreadedPostScope::~CkThreadedPostScope() {
  CkpvAccess(_threadedPostThread) = prevThread;
  CkpvAccess(_threadedPostEp) = prevEp;
}

void CkThreadedPostCheckSuspend() {
  if (CkpvAccess(_threadedPostThread) != CthSelf()) return;
  const int ep = CkpvAccess(_threadedPostEp);
  CkAbort("The post entry method of the [threaded] entry method %s::%s suspended (CthSuspend, "
          "a [sync] call, or a wait on a future or a callback). A post entry method runs "
          "without a thread of its own and must not suspend; only the regular entry method "
          "runs in the entry's thread.",
          _chareTable[_entryTable[ep]->chareIdx]->name, _entryTable[ep]->name);
}

static void _threadedPostMainSuspend(struct CthThreadListener *) {
  CkThreadedPostCheckSuspend();
}

void CkThreadedPostCheckInit() {
  CkpvInitialize(CthThread, _threadedPostThread);
  CkpvAccess(_threadedPostThread) = nullptr;
  CkpvInitialize(int, _threadedPostEp);
  CkpvAccess(_threadedPostEp) = -1;
  // The scheduler's own thread: the threads of [threaded] entry methods check
  // in their own listener (CkChareThreadListener_suspend, ck.C).
  auto *l = new CthThreadListener();
  l->suspend = _threadedPostMainSuspend;
  CthAddListener(CthSelf(), l);
}
#endif

// Preprocess method executed for primary element (that performs the zcpy operation)
void CkRdmaAsyncPostPreprocess(envelope *env, int numops, CkNcpyBufferPost *post, Chare *recvObj) {

  int refSize = 0;
  NcpyEmInfo *ncpyEmInfo = nullptr;
  int layerInfoSize, ncpyObjSize, extraSize;

  ncpyEmApiMode emMode = (CMI_ZC_MSGTYPE(env) == CMK_ZC_BCAST_RECV_MSG) ? ncpyEmApiMode::BCAST_RECV : ncpyEmApiMode::P2P_RECV;

  CkNcpyMode ncpyMode = findTransferMode(getSrcPe(env), CkMyPe());

  layerInfoSize = CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES;

  if(ncpyMode == CkNcpyMode::RDMA) {
    preprocessRdmaCaseForRgets(layerInfoSize, ncpyObjSize, extraSize, refSize, numops);
    ncpyEmInfo = (NcpyEmInfo *)CmiAlloc(refSize);
    setNcpyEmInfo(ncpyEmInfo, env, numops, NULL, emMode);

  } else {
    ncpyEmInfo = (NcpyEmInfo *)CmiAlloc(sizeof(NcpyEmInfo));
    refSize = sizeof(NcpyEmInfo);
    setNcpyEmInfo(ncpyEmInfo, env, numops, NULL, emMode);
  }

  std::vector<int> *tagArray = NULL;
  NcpyBcastRecvPeerAckInfo *peerAckInfo = NULL;

  if(emMode == ncpyEmApiMode::BCAST_RECV) {
    if(env->getMsgtype() == ArrayBcastFwdMsg) {
      CkArray *mgr = getArrayMgrFromMsg(env);
      int numElems = mgr->getNumLocalElems();

      tagArray = new std::vector<int>[CmiMyNodeSize()];
      tagArray[CmiMyRank()].resize(static_cast<size_t>(numElems) * numops);
      std::fill(tagArray[CmiMyRank()].begin(), tagArray[CmiMyRank()].end(), -1);

      // The count of receivers still to finish: the other local elements, plus
      // one for each peer PE until that PE adds its own elements
      // (updateTagArray). Whoever brings it to zero sends the ALL_DONE message.
      peerAckInfo = new NcpyBcastRecvPeerAckInfo();
      peerAckInfo->init(numElems - 1 + CmiMyNodeSize() - 1, CmiMyNodeSize() - 1, env, CmiMyPe());
    }
#if CMK_SMP
    else if(env->getMsgtype() == ForBocMsg) {

      int numElems = CmiMyNodeSize();

      tagArray = new std::vector<int>[CmiMyNodeSize()];
      for(int i=0; i < CmiMyNodeSize(); i++) {
        tagArray[i].resize(numops);
        std::fill(tagArray[i].begin(), tagArray[i].end(), -1);
      }

      peerAckInfo = new NcpyBcastRecvPeerAckInfo();
      peerAckInfo->init(numElems - 1, 0, env, CmiMyPe());
    }
#endif
  }

  ncpyEmInfo->tagArray = tagArray;
  ncpyEmInfo->peerAckInfo = peerAckInfo;
  ncpyEmInfo->recvObj = recvObj;

  for(int i=0; i<numops; i++) {
    post[i].ncpyEmInfo = ncpyEmInfo;
  }
}

// Preprocess method executed for the secondary element
void CkRdmaAsyncPostPreprocess(envelope *env, int numops, CkNcpyBufferPost *post, CmiUInt8 arrayIndex, void *peerAckInfo) {

  ncpyEmApiMode emMode = (CMI_ZC_MSGTYPE(env) == CMK_ZC_BCAST_RECV_MSG) ? ncpyEmApiMode::BCAST_RECV : ncpyEmApiMode::P2P_RECV;

  NcpyEmInfo *ncpyEmInfo = (NcpyEmInfo *)CmiAlloc(sizeof(NcpyEmInfo));
  setNcpyEmInfo(ncpyEmInfo, env, numops, NULL, emMode);
  ncpyEmInfo->recvObj = CkActiveObj();

  for(int i=0; i<numops; i++) {
    post[i].ncpyEmInfo = ncpyEmInfo;
  }
}

int CkPerformRget(CkNcpyBufferPost &post, void *destBuffer, int destSize) {

  envelope *env = (envelope *)post.ncpyEmInfo->msg;
  int numops = post.ncpyEmInfo->numOps;
  ncpyEmApiMode emMode = post.ncpyEmInfo->mode;

  if(CMI_IS_ZC_RECV(env)) {
    int destIndex = post.index;
    int refSize = 0;
    NcpyEmInfo *ncpyEmInfo;
    int layerInfoSize, ncpyObjSize, extraSize;
    int rootNode;

    layerInfoSize = CMK_COMMON_NOCOPY_DIRECT_BYTES + CMK_NOCOPY_DIRECT_BYTES;

    CkNcpyMode ncpyMode = findTransferMode(getSrcPe(env), CkMyPe());

    CmiSpanningTreeInfo *t = NULL;
    ncpyEmInfo = post.ncpyEmInfo;

    PUP::toMem p((void *)(((CkMarshallMsg *)EnvToUsr(env))->msgBuf));
    PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);
    up|numops;
    up|rootNode;
    p|numops;
    p|rootNode;

    if(emMode == ncpyEmApiMode::BCAST_RECV) {
      if(_topoTree == NULL) CkAbort("CkPostBufferInternal: topo tree has not been calculated \n");
      t = getSpanningTreeInfo(rootNode);
    }

    if(ncpyMode == CkNcpyMode::RDMA) {
      preprocessRdmaCaseForRgets(layerInfoSize, ncpyObjSize, extraSize, refSize, numops);
    }

    // source buffer
    CkNcpyBuffer source;

    bool sendBackToSourceForDereg = false;
    for(int i=0; i<numops; i++){
      up|source;

      if(i == destIndex) {

        if((size_t)destSize > source.cnt)
          CkAbort("CkPostBuffer: posted buffer of %zu bytes is larger than the %zu bytes available (tag %zu): the source's size, or in a broadcast the size the first receiver posted; the posted size must not be larger",
                  (size_t)destSize, source.cnt, post.tag);

#if CMK_USE_CMA && CMK_REG_REQUIRED
        if(!sendBackToSourceForDereg && ncpyMode == CkNcpyMode::CMA && source.refAckInfo != NULL)
          sendBackToSourceForDereg = true;
#endif

        // destination buffer
        CkNcpyBuffer dest((const void *)destBuffer, destSize, post.regMode, post.deregMode);

        performEmApiNcpyTransfer(source, dest, i, t, ncpyEmInfo, extraSize, ncpyMode, rootNode, emMode);

        //Update the CkRdmaWrapper pointer of the new message
        source.ptr = destBuffer;
        // Later readers (other elements, child nodes) get at most what was posted
        source.cnt = destSize;

        source.isRegistered = dest.isRegistered;

        source.regMode = dest.regMode;

        source.deregMode = dest.deregMode;

        source.ncpyEmInfo = post.ncpyEmInfo;

        memcpy(source.layerInfo, dest.layerInfo, layerInfoSize);
      }
      p|source;
    }

    bool allOpsComplete = false;

    // check for completion
    if(ncpyMode != CkNcpyMode::RDMA) { //operation is complete

      if(numops == 1) // complete
        allOpsComplete = true;

      else { // update counter
        ncpyEmInfo->counter++;
        if(ncpyEmInfo->counter == ncpyEmInfo->numOps) {
          allOpsComplete = true;
        }
      }
    } else {
      performRget(ncpyEmInfo, destIndex, extraSize);
    }

    if(!allOpsComplete) // wait for all ops to be complete
      return true;

    if(emMode == ncpyEmApiMode::P2P_RECV) {

      CMI_ZC_MSGTYPE(env) = CMK_REG_NO_ZC_MSG;
      CmiFree(ncpyEmInfo);

      switch(ncpyMode) {
        case CkNcpyMode::MEMCPY:  QdCreate(1);
                                  enqueuePostCompletion(CkMyPe(), env);
                                  break;
        case CkNcpyMode::CMA   :  if(sendBackToSourceForDereg) {
                                    // Send back to source process to de-register
                                    invokeRemoteNcpyAckHandler(source.pe, (void *)source.refAckInfo, ncpyHandlerIdx::CMA_DEREG_ACK);
                                  }
                                  QdCreate(1);
                                  enqueuePostCompletion(CkMyPe(), env);
                                  break;

        default                :  CmiAbort("Invalid transfer mode\n");
                                  break;
      }
    } else if(emMode == ncpyEmApiMode::BCAST_RECV) {

      switch(ncpyMode) {
        case CkNcpyMode::MEMCPY:  // Invoke the bcast Ack Handler after 'numops' memcpy operations are complete
                                  CkAssert(source.refAckInfo != NULL);
                                  CkRdmaEMBcastAckHandler((void *)source.refAckInfo);
                                  handleMsgOnChildPostCompletionForRecvBcast(env, ncpyEmInfo);
                                  break;

        case CkNcpyMode::CMA   :  // Invoke the Ack handler on the parent node to signal completion
                                  sendAckMsgToParent(env);
                                  if(t->child_count == 0) {
                                    handleMsgOnChildPostCompletionForRecvBcast(env, ncpyEmInfo);
                                  } else {
                                    // Allocate a structure NcpyBcastInterimAckInfo to maintain state for ack handling
                                    NcpyBcastInterimAckInfo *bcastAckInfo = allocateInterimNodeAckObj(env, NULL, CkMyPe());
                                    bcastAckInfo->ncpyEmInfo = ncpyEmInfo;
                                    handleMsgOnInterimPostCompletionForRecvBcast(env, bcastAckInfo, CkMyPe());
                                  }
                                  break;

        default                :  CmiAbort("Invalid transfer mode\n");
                                  break;
      }
    } else {
      CmiAbort("Invalid operation mode\n");
    }
    return true;

  } else if(CMI_ZC_MSGTYPE(env) == CMK_ZC_BCAST_RECV_DONE_MSG) {

    // The node-level receive already completed, so the source size is the one
    // recorded in the post structure rather than one unpacked from the message.
    if((size_t)destSize > post.srcSize)
      CkAbort("CkPostBuffer: posted buffer of %zu bytes is larger than the %zu bytes the first receiver of the broadcast posted (tag %zu); the posted size must not be larger",
              (size_t)destSize, post.srcSize, post.tag);

    // Only the posted size is copied (destSize <= srcSize, checked above), as
    // the first element's transfer does.
    memcpy(destBuffer, post.srcBuffer, destSize);

    post.ncpyEmInfo->counter++;

    if(env->getMsgtype() == ArrayBcastFwdMsg) {

      CkArray *mgr = getArrayMgrFromMsg(env);
      CkMigratable *elem = mgr->getEltFromArrMgr(post.arrayIndex);
      int localIndex = mgr->getEltLocalIndex(post.arrayIndex);
      (post.ncpyEmInfo->tagArray)[CmiMyRank()][localIndex * numops + post.opIndex] = post.tag;

      if(post.ncpyEmInfo->counter == numops) {
        mgr->forwardZCMsgToSpecificElem(env, elem);
        CmiFree(post.ncpyEmInfo);
      }

    } else if(env->getMsgtype() == ForBocMsg) {
      (post.ncpyEmInfo->tagArray)[CmiMyRank()][post.opIndex] = post.tag;

      if(post.ncpyEmInfo->counter == numops) {
        QdCreate(1); // Matching the second _processForBocMsg of the CmiHandleMessage below
        CmiHandleMessage(env);
        CmiFree(post.ncpyEmInfo);
      }
    }
    return false;

  } else {

    CkAbort("CkPerformRget: Incorrect message type\n");
    return false;
  }
}
/************************* End of Zerocopy Post API Async Support **********************/

/******************** Zerocopy Post API: rules (doc/internals/zerocopy-post.md) ********************/

#include "ckpersistent.h"

namespace {

// A point-to-point post message, from its first wait for a buffer or the
// start of its transfer until its regular entry method is delivered. Counted
// as a migration in progress for a disk checkpoint (CkMigrationStarted).
struct PostObj;
struct PostMsg {
  Chare *obj;
  NcpyEmInfo *info;
  bool started;       // its transfer has started
  CkLocRec *rec;      // the record whose migration the transfer holds, or null
  PostObj *po;        // obj's entry in PostPe::objs
  size_t slot;        // this message's index in po->msgs
  double deferredSince = -1, warned = -1;  // postPoll: since when rec's migration waits for it
};

// An object's tracked messages, so that its own are found without a scan. It
// stays when its list empties, until the object is deleted (CkPostObjectGone).
struct PostObj {
  int started = 0;  // of msgs, those whose transfer has started
  std::vector<envelope *> msgs;
};

// A message delivered while its element's migration was pending: its post
// entry method has not run (CkRdmaPostHeldBack).
struct PostHeldBack {
  Chare *obj;
  envelope *env;
};

// A message whose match waited for a buffer when its element migrated: it goes
// in the migration message with its matched operations (CkPostPupElement).
struct PostCarried {
  envelope *env;
  int numOps;
  std::vector<CkNcpyBufferPost> ops;  // index, tag, regMode, deregMode
};

struct PostPe {
  std::unordered_map<envelope *, PostMsg> msgs;
  std::unordered_map<const Chare *, PostObj> objs;
  std::unordered_map<CkLocRec *, std::vector<PostHeldBack>> heldBack;
  std::unordered_map<const Chare *, std::vector<PostCarried>> carry;  // from the pack to the pup
  int removing = 0;           // CkPostRemovalScope: the runtime removes array elements (rollback)
  int held = 0;               // tracked messages whose transfer holds their record
  bool pollOn = false;
  double warnSeconds = 10;    // +zc_post_warn_seconds
  bool parkCompletions = false;  // tests: completions kept until released
  std::vector<std::pair<int, void *>> parked;
  CkPostCounts counts;
};

CkpvStaticDeclare(PostPe *, postPe);
inline PostPe &ppe() { return *CkpvAccess(postPe); }
inline bool postInitialized() { return CkpvInitialized(postPe) && CkpvAccess(postPe) != nullptr; }

// A waiting message's warning repeats.
const double kWaitEvery = 60.0;

bool p2pMessage(const NcpyEmInfo *info) {
  return info->mode == ncpyEmApiMode::P2P_RECV && CMI_ZC_MSGTYPE((envelope *)info->msg) == CMK_ZC_P2P_RECV_MSG;
}

// obj's migration is pending: deferred by migration holds, or its resume
// message queued.
bool migrationPending(const Chare *obj, CkLocRec *&rec) {
  rec = obj != nullptr ? const_cast<Chare *>(obj)->getCkLocRec() : nullptr;
  return rec != nullptr && (rec->pendingMigrateTo != -1 || rec->resumePosted);
}

void postPoll(void *, double);

void startPoll() {
  PostPe &P = ppe();
  if (P.pollOn) return;
  P.pollOn = true;
  CcdCallFnAfter(postPoll, nullptr, std::min(1000.0, 500.0 * P.warnSeconds));
}

// The message's tracking, made at its first wait or transfer; m.po is its
// object's entry (elements of an unordered_map keep their address).
PostMsg &messageOf(NcpyEmInfo *info) {
  PostPe &P = ppe();
  auto r = P.msgs.try_emplace((envelope *)info->msg, PostMsg{info->recvObj, info, false, nullptr, nullptr, 0});
  PostMsg &m = r.first->second;
  if (r.second) {
    CkMigrationStarted();
    m.po = &P.objs[info->recvObj];
    m.slot = m.po->msgs.size();
    m.po->msgs.push_back((envelope *)info->msg);
  }
  return m;
}

// A transfer's hold of its record ends; the last release of a deferred
// migration posts its resume message, never migrating inline.
void releaseHold(CkLocRec *rec) {
  PostPe &P = ppe();
  P.held--;
  P.counts.releases++;
  if (rec->pendingMigrateTo != -1) P.counts.releasesDeferred++;
  rec->noteMigrationRelease();
}

// The message's tracking ends: its regular entry method runs, its match goes
// with its element, or its object is gone.
void messageEnds(std::unordered_map<envelope *, PostMsg>::iterator it) {
  PostPe &P = ppe();
  PostMsg m = it->second;
  envelope *env = it->first;
  P.msgs.erase(it);
  CkMigrationFinished();
  // swap-remove from the object's list; the message moved into the slot learns it
  std::vector<envelope *> &v = m.po->msgs;
  if (m.slot >= v.size() || v[m.slot] != env)
    CkAbort("messageEnds: a zero-copy post message's slot in its object's list is wrong\n");
  if (m.slot + 1 != v.size()) {
    v[m.slot] = v.back();
    P.msgs.at(v[m.slot]).slot = m.slot;
  }
  v.pop_back();
  if (m.started) m.po->started--;
  if (m.rec != nullptr) releaseHold(m.rec);
}

// The envelopes of obj's tracked messages, copied (messageEnds changes them).
std::vector<envelope *> messagesOf(const Chare *obj) {
  PostPe &P = ppe();
  auto o = P.objs.find(obj);
  return o == P.objs.end() ? std::vector<envelope *>() : o->second.msgs;
}

bool startedFor(const Chare *obj) {
  PostPe &P = ppe();
  if (P.objs.empty()) return false;
  auto o = P.objs.find(obj);
  return o != P.objs.end() && o->second.started > 0;
}

}  // namespace

void CkRdmaPostInit(char **argv) {
  CkpvInitialize(PostPe *, postPe);
  CkpvAccess(postPe) = new PostPe;
  CmiGetArgDoubleDesc(argv, "+zc_post_warn_seconds", &ppe().warnSeconds,
                      "Seconds before a warning about a zero-copy post message that waits for its buffer");
  if (ppe().warnSeconds <= 0) ppe().warnSeconds = 10;
}

static Chare *postCallerObject(const char *call, int tag) {
  Chare *obj = CkPostCurrentObject();
  if (obj == nullptr)
    CkAbort("%s: called with no current object (tag %d). Tags belong to the object that receives the message: "
            "call it from an entry method or constructor of that object, or from an array element's "
            "ckJustMigrated or ResumeFromSync; a library posting for its own object passes it: CkPostBuffer(buffer, size, tag, obj)\n",
            call, tag);
  return obj;
}

// A plain chare has no type of its own (ckGetChareType is negative): a
// message's entry method names it.
static const char *postDescribe(const Chare *obj, char *b, size_t n, const envelope *env) {
  int idx = obj->ckGetChareType();
  if (idx < 0 && env != nullptr) idx = _entryTable[const_cast<envelope *>(env)->getEpIdx()]->chareIdx;
  const char *type = idx >= 0 ? _chareTable[idx]->name : "chare";
  char d[128];
  CkDescribeObject(const_cast<Chare *>(obj), d, sizeof(d));
  snprintf(b, n, "%s (%s)", d, type);
  return b;
}

static void postMessageWaits(NcpyEmInfo *info) {
  if (info->recvObj != nullptr && p2pMessage(info)) messageOf(info);
  startPoll();
}

// The transfer holds its element's migration from here until the regular entry
// method (CkLocRec::noteMigrationHold, as device channels hold). Device post
// transfers take no hold (charm#4459).
static void postTransferStarts(NcpyEmInfo *info) {
  if (info->recvObj == nullptr || !p2pMessage(info)) return;
  PostMsg &m = messageOf(info);
  if (m.started) return;
  m.started = true;
  PostPe &P = ppe();
  m.po->started++;
  CkLocRec *rec = m.obj->getCkLocRec();
  if (rec == nullptr) return;
  m.rec = rec;
  rec->noteMigrationHold();
  P.held++;
  P.counts.holds++;
  startPoll();  // reports a migration that waits for it too long
}

static void enqueuePostCompletion(int destPe, void *env) {
  PostPe &P = ppe();
  if (P.parkCompletions) P.parked.emplace_back(destPe, env);
  else enqueueNcpyMessage(destPe, env);
}

bool CkRdmaPostHeldBack(envelope *env, Chare *obj) {
  if (CMI_ZC_MSGTYPE(env) != CMK_ZC_P2P_RECV_MSG) return false;
  CkLocRec *rec;
  if (!migrationPending(obj, rec)) return false;
  PostPe &P = ppe();
  P.heldBack[rec].push_back(PostHeldBack{obj, env});
  P.counts.heldBack++;
  QdCreate(1);  // processed when it is delivered again or dropped
  return true;
}

void CkRdmaPostDelivered(envelope *env) {
  PostPe &P = ppe();
  if (P.msgs.empty()) return;
  auto it = P.msgs.find(env);
  if (it != P.msgs.end()) messageEnds(it);
}

void CkPostPackElement(CkMigratable *el) {
  PostPe &P = ppe();
  char b[200];
  // emigrate waited for every transfer in flight; one started since began in
  // ckAboutToMigrate (Kale's decision Q72)
  if (startedFor(el))
    CkAbort("Migration of %s: the transfer of a zero-copy post message to it started in ckAboutToMigrate, "
            "after the migration's wait for transfers in flight. Post buffers in ckJustMigrated, not in "
            "ckAboutToMigrate\n",
            postDescribe(el, b, sizeof(b), nullptr));
  // messages kept back while the migration was pending follow the element: the
  // array manager finds it gone and forwards them
  if (!P.heldBack.empty()) {
    auto hb = P.heldBack.find(el->getCkLocRec());
    if (hb != P.heldBack.end()) {
      std::vector<PostHeldBack> &v = hb->second;
      for (size_t k = 0; k < v.size();)
        if (v[k].obj == el) {
          envelope *env = v[k].env;
          v.erase(v.begin() + k);
          QdProcess(1);
          P.counts.heldBackForwarded++;
          CkArrayManagerDeliver(CkMyPe(), EnvToUsr(env), 0);
        } else {
          k++;
        }
      if (v.empty()) P.heldBack.erase(hb);
    }
  }
  ObjTagBufferMap &posted = CkpvAccess(ncpyPostedBufferMap);
  ObjTagPostMap &waiting = CkpvAccess(ncpyPostedReqMap);
  // a point-to-point message whose match waits for a buffer goes with the
  // element (its post entry method does not run again); the re-post in
  // ckJustMigrated matches it
  if (ObjTagPostMap::Tags *tags = waiting.of(el)) {
    std::vector<PostCarried> carried;
    std::unordered_map<envelope *, size_t> slot;
    for (auto &kv : *tags) {
      NcpyEmInfo *info = kv.second.post.ncpyEmInfo;
      envelope *env = (envelope *)info->msg;
      if (!p2pMessage(info))
        CkAbort("Migration of %s while a broadcast zero-copy post message to it waits for its buffer (tag %d): "
                "a broadcast post message's match does not go with a migrating element. Post the buffer before "
                "the element's AtSync() or migrateMe\n",
                postDescribe(el, b, sizeof(b), env), kv.first);
      auto s = slot.try_emplace(env, carried.size());
      if (s.second) carried.push_back(PostCarried{env, info->numOps, {}});
      CkNcpyBufferPost op = kv.second.post;
      op.tag = kv.first;
      carried[s.first->second].ops.push_back(op);
    }
    waiting.eraseObj(el);
    for (PostCarried &c : carried) {
      auto m = P.msgs.find(c.env);
      NcpyEmInfo *info = c.ops[0].ncpyEmInfo;
      if (m != P.msgs.end()) messageEnds(m);
      CmiFree(info);
      CkPackMessage(&c.env);  // its pointers into itself become offsets, as for a send
      P.counts.carriedOut++;
    }
    if (!carried.empty()) {
      std::vector<PostCarried> &out = P.carry[el];
      out.insert(out.end(), carried.begin(), carried.end());
    }
  }
  // unmatched posts are dropped: the pack frees their buffers
  posted.eraseObj(el);
}

void CkPostPupElement(PUP::er &p, CkMigratable *el) {
  PostPe &P = ppe();
  std::vector<PostCarried> *out = nullptr;
  int n = 0;
  if (!p.isUnpacking() && !P.carry.empty()) {
    auto it = P.carry.find(el);
    if (it != P.carry.end()) {
      out = &it->second;
      n = (int)out->size();
    }
  }
  p | n;
  for (int k = 0; k < n; k++) {
    int size = 0, numOps = 0, nOps = 0;
    envelope *env = nullptr;
    if (!p.isUnpacking()) {
      env = (*out)[k].env;
      size = env->getTotalsize();
      numOps = (*out)[k].numOps;
      nOps = (int)(*out)[k].ops.size();
    }
    p | size;
    if (p.isUnpacking()) env = (envelope *)CmiAlloc(size);
    p((char *)env, size);
    if (p.isUnpacking()) CkUnpackMessage(&env);
    p | numOps;
    p | nOps;
    std::vector<CkNcpyBufferPost> post(p.isUnpacking() ? numOps : 0);
    if (p.isUnpacking()) {
      for (int i = 0; i < numOps; i++) initPostStruct(post.data(), i);
      CkRdmaAsyncPostPreprocess(env, numOps, post.data(), static_cast<Chare *>(el));
    }
    for (int i = 0; i < nOps; i++) {
      int index = 0, tag = 0;
      unsigned short regMode = 0, deregMode = 0;
      if (!p.isUnpacking()) {
        const CkNcpyBufferPost &op = (*out)[k].ops[i];
        index = op.index;
        tag = (int)op.tag;
        regMode = op.regMode;
        deregMode = op.deregMode;
      }
      p | index;
      p | tag;
      p | regMode;
      p | deregMode;
      if (p.isUnpacking()) {  // the match waits again, here, for the element's post
        post[index].regMode = regMode;
        post[index].deregMode = deregMode;
        CkMatchBuffer(post.data(), index, tag);
      }
    }
    if (p.isUnpacking()) P.counts.carriedIn++;
  }
  if (p.isPacking() && out != nullptr) {
    for (PostCarried &c : *out) CmiFree(c.env);
    P.carry.erase(el);
  }
}

void CkPostMigrationResumed(CkLocRec *rec) {
  PostPe &P = ppe();
  if (P.heldBack.empty()) return;
  auto hb = P.heldBack.find(rec);
  if (hb == P.heldBack.end()) return;
  std::vector<PostHeldBack> v = std::move(hb->second);
  P.heldBack.erase(hb);
  for (PostHeldBack &h : v) {
    QdProcess(1);
    P.counts.heldBackHere++;
    CkArrayManagerDeliver(CkMyPe(), EnvToUsr(h.env), 0);
  }
}

void CkPostElementDestroyed(CkMigratable *el, bool wholeArray) {
  if (!startedFor(el)) return;  // waiting and unstarted posts and matches are dropped quietly
  char b[200];
  if (ppe().removing > 0)  // a combination not supported: refused (feature-combination guideline G2)
    CkAbort("Removal of array elements (in-memory checkpoint rollback) with a zero-copy post transfer to %s in "
            "flight is not supported: the removal deletes the element while the transfer may still write into "
            "its buffer. Use the disk checkpoint (CkStartCheckpoint) with the zero-copy post API, or the "
            "zero-copy send API with the in-memory checkpoint\n",
            postDescribe(el, b, sizeof(b), nullptr));
  if (wholeArray)
    CkAbort("Destruction of the whole array of %s while the transfer of a zero-copy post message to that element "
            "is in flight: the transfer may still write into the deleted element. Pause zero-copy messages to an "
            "array's elements before destroying it\n",
            postDescribe(el, b, sizeof(b), nullptr));
  CkAbort("ckDestroy of %s while the transfer of a zero-copy post message to it is in flight. Pause zero-copy "
          "messages to an element before destroying it\n",
          postDescribe(el, b, sizeof(b), nullptr));
}

void CkPostElementGone(CkMigratable *el) {
  if (!postInitialized()) return;
  PostPe &P = ppe();
  // its started transfers end here and release their holds, since the record
  // can stay for bound elements. Every deletion with a transfer in flight
  // aborts first (CkPostElementDestroyed, CkPostPackElement), so none is
  // expected; a hold must still never outlive its element.
  if (startedFor(el))
    for (envelope *env : messagesOf(el)) {
      auto m = P.msgs.find(env);
      if (m != P.msgs.end() && m->second.started) messageEnds(m);
    }
  // messages kept back for it are dropped
  if (P.heldBack.empty()) return;
  auto hb = P.heldBack.find(el->getCkLocRec());
  if (hb == P.heldBack.end()) return;
  std::vector<PostHeldBack> &v = hb->second;
  for (size_t k = 0; k < v.size();)
    if (v[k].obj == el) {
      CmiFree(v[k].env);
      QdProcess(1);
      v.erase(v.begin() + k);
    } else {
      k++;
    }
  if (v.empty()) P.heldBack.erase(hb);
}

void CkPostRecGone(CkLocRec *rec) {
#if CMK_ERROR_CHECKING
  // a record dies after its last element's ~ArrayElement (CkPostElementGone)
  if (!postInitialized()) return;
  PostPe &P = ppe();
  if (P.held > 0)
    for (auto &kv : P.msgs)
      if (kv.second.rec == rec) CkAbort("CkPostRecGone: a post transfer still holds a dying location record\n");
  if (P.heldBack.count(rec)) CkAbort("CkPostRecGone: post messages are still kept for a dying location record\n");
#else
  (void)rec;
#endif
}

void CkPostObjectGone(Chare *obj) {
  if (!postInitialized()) return;
  PostPe &P = ppe();
  auto o = P.objs.find(obj);
  // an array element's started transfers ended in ~ArrayElement; any here are
  // a chare's, deleted (ckDestroy or delete) with a transfer in flight (Q58).
  // User group and nodegroup branches are not destroyed.
  if (o != P.objs.end() && o->second.started > 0) {
    char b[200];
    CkAbort("Deletion of %s (ckDestroy or delete) while the transfer of a zero-copy post message to it is in "
            "flight. Pause zero-copy messages to a chare before deleting it\n",
            postDescribe(obj, b, sizeof(b), o->second.msgs.empty() ? nullptr : o->second.msgs[0]));
  }
  ObjTagBufferMap &posted = CkpvAccess(ncpyPostedBufferMap);
  ObjTagPostMap &waiting = CkpvAccess(ncpyPostedReqMap);
  if (posted.byObj.empty() && waiting.byObj.empty() && o == P.objs.end() && P.carry.empty()) return;
  posted.eraseObj(obj);
  waiting.eraseObj(obj);
  if (o != P.objs.end()) {
    // its tracked messages wait for buffers (none started: that aborts above)
    // and are freed
    const std::vector<envelope *> envs = o->second.msgs;  // messageEnds changes the list
    for (envelope *env : envs) {
      auto it = P.msgs.find(env);
      NcpyEmInfo *info = it->second.info;
      messageEnds(it);
      CmiFree(info);
      CmiFree(env);
    }
    P.objs.erase(o);
  }
  if (!P.carry.empty()) P.carry.erase(obj);
}

CkPostRemovalScope::CkPostRemovalScope() {
  if (postInitialized()) ppe().removing++;
}
CkPostRemovalScope::~CkPostRemovalScope() {
  if (postInitialized()) ppe().removing--;
}

CkPostCounts CkPostCountsForTest() { return ppe().counts; }

void CkPostTestParkCompletions(bool on, bool newestFirst) {
  PostPe &P = ppe();
  P.parkCompletions = on;
  if (on) return;
  std::vector<std::pair<int, void *>> v = std::move(P.parked);
  P.parked.clear();
  if (newestFirst) std::reverse(v.begin(), v.end());
  for (auto &c : v) enqueueNcpyMessage(c.first, c.second);
}

int CkPostTestParked() { return (int)ppe().parked.size(); }

namespace {

void postPoll(void *, double) {
  PostPe &P = ppe();
  const double now = CkWallTimer();
  bool printed = false;
  char b[200];
  for (auto &o : CkpvAccess(ncpyPostedReqMap).byObj)
    for (auto &kv : o.second) {
      CkPostWaiting &w = kv.second;
      if (now - w.since < P.warnSeconds || (w.warned > 0 && now - w.warned < kWaitEvery)) continue;
      w.warned = now;
      printed = true;
      envelope *env = (envelope *)w.post.ncpyEmInfo->msg;
      const Chare *obj = (const Chare *)o.first;
      const char *ep = _entryTable[env->getEpIdx()]->name;  // its name, without the parameters
      const int epLen = strchr(ep, '(') != nullptr ? (int)(strchr(ep, '(') - ep) : (int)strlen(ep);
      postDescribe(obj, b, sizeof(b), env);  // the object lives: nodegroups too, until exit
      // another buffer of the same message is being filled: the message holds
      // the element's migration until this one is posted too (Q74). rec is set
      // only for an array element, which is alive while its message is tracked.
      auto m = P.msgs.find(env);
      if (m != P.msgs.end() && m->second.started && m->second.rec != nullptr &&
          (m->second.rec->pendingMigrateTo != -1 || m->second.rec->resumePosted)) {
        P.counts.partialWaitWarnings++;
        CkPrintf("[%d] Warning: a zero-copy post message to %s (entry method %.*s) has waited %.0f s for the "
                 "buffer of tag %d while its other buffers are being filled, and the element's migration waits "
                 "for the whole message. An element does not call AtSync() or migrateMe() while a message with "
                 "several nocopypost buffers has some of its buffers posted and others not; a buffer held back "
                 "until after the migration (ckJustMigrated or ResumeFromSync) is never posted\n",
                 CkMyPe(), b, epLen, ep, now - w.since, kv.first);
        continue;
      }
      P.counts.waitWarnings++;
      CkPrintf("[%d] Warning: a zero-copy post message to %s has waited %.0f s for its buffer: tag %d has no "
               "CkPostBuffer from that object. A migration drops an object's unmatched posts; if it migrated "
               "since posting, post again in ckJustMigrated\n",
               CkMyPe(), b, now - w.since, kv.first);
    }
  // a migration that has waited too long for a transfer in flight (the hold's
  // fallback must warn when it persists)
  if (P.held > 0)
    for (auto &kv : P.msgs) {
      PostMsg &m = kv.second;
      if (m.rec == nullptr) continue;
      if (m.rec->pendingMigrateTo == -1 && !m.rec->resumePosted) {
        m.deferredSince = -1;
        continue;
      }
      if (m.deferredSince < 0) m.deferredSince = now;
      if (now - m.deferredSince < P.warnSeconds || (m.warned > 0 && now - m.warned < kWaitEvery)) continue;
      m.warned = now;
      printed = true;
      P.counts.holdWarnings++;
      const char *ep = _entryTable[kv.first->getEpIdx()]->name;
      const char *paren = strchr(ep, '(');
      CkPrintf("[%d] Warning: the migration of %s has waited %.0f s for the transfer of a zero-copy post message "
               "(entry method %.*s) to it. The element migrates after the message's regular entry method; pause "
               "zero-copy messages to an element before its AtSync() or migrateMe\n",
               CkMyPe(), postDescribe(m.obj, b, sizeof(b), kv.first), now - m.deferredSince,
               paren != nullptr ? (int)(paren - ep) : (int)strlen(ep), ep);
    }
  if (printed) fflush(stdout);  // the warnings outlast an abort that may follow
  P.pollOn = !CkpvAccess(ncpyPostedReqMap).empty() || P.held > 0;
  if (P.pollOn) CcdCallFnAfter(postPoll, nullptr, std::min(1000.0, 500.0 * P.warnSeconds));
}

}  // namespace
/********************** End of Zerocopy Post API rules **********************/
