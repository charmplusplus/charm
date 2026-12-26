/*
 * Direct GPU Messaging
 *
 * Uses host-bypass mechanisms to directly transfer data between GPU devices.
 *
 * 1) Intra-process (intra-node): The sender sends a metadata message to the
 *    receiver containing the pointer to the source GPU buffer. There is
 *    no setup needed on the sender side. The receiver invokes device-to-device
 *    transfer from the source GPU buffer to the destination GPU buffer.
 *
 * 2) Inter-process (intra-node): The pointer to the source GPU buffer will be
 *    invalid on the receiver as it is a different process. Thus CUDA IPC is
 *    used to create a handle to the source GPU buffer, which can be opened on
 *    the receiver side to initiate the data transfer. To mitigate the overheads
 *    of creating and destroying IPC handles, the runtime first allocates a
 *    'device communication buffer' on each GPU device, creates IPC handles
 *    only for these buffers, and then exchanges the handles between processes
 *    on the same physical node. This means each process will have IPC handles
 *    for all device communication buffers on the same host (that are potentially
 *    managed by other processes) and can perform data transfers using these
 *    handles. Each GPU-GPU data transfer invovles requesting a block from the
 *    device communication buffer on the sender, copying the source GPU buffer
 *    to the allocated block, sending a metadata message to the receiver
 *    (that contains the offset of the allocated block), and performing a
 *    transfer from the block on the sender's device communication buffer to
 *    the destination GPU buffer. CUDA Events are used to enforce the correct
 *    ordering between these data transfers. Because multiple PEs can be mapped
 *    to the same GPU and hence concurrently request allocations from the same
 *    device communication buffer, a thread-safe allocator using the buddy
 *    allocation algorithm was implemented. The allocator first calls cudaMalloc
 *    to obtain a relatively large chunk of memory and then services allocation
 *    and deallocation requests from PEs that are mapped to its GPU device.
 *    The buddy algorithm was used to minimize the external fragmentation that
 *    could occur from concurrent manipulations of the device communication
 *    buffer.
 *
 * TODO
 * 3) Inter-node: This currently uses a simple host-staged mechanism to perform
 *    a device-to-host copy of the source GPU buffer to a message, which is sent
 *    to the receiver. The receiver then performs a host-to-device copy to the
 *    destination GPU buffer. This will be updated to use GPUDirect RDMA to
 *    directly performa true device-to-device transfer.
 */

#include <atomic>
#ifndef _WIN32
#include <pthread.h>
#endif
#include "envelope.h"
#include "charm++.h"
#include "ck.h"
#include "ckrdmadevice.h"

/* Stage 9.1 boundary: this file is the classic D2D implementation, written
 * against the classic half of ckrdmadevice.h (cuda_* fields, 4-param
 * CmiSendDevice). The reconverse D2D implementation arrives with stage 9.2
 * (see doc/reconverse-migration-ledger.README.md); until then reconverse
 * CUDA builds compile this file empty, and device-RDMA entry parameters
 * fail at link with these symbols missing. */

/* ==========================================================================
 * Reconverse D2D  --  GPU migration plan stage 9.2
 *
 * The classic half above is left byte-for-byte alone; this is the same design
 * expressed against the reconverse interfaces. Three differences are worth
 * knowing before reading:
 *
 *  - findTransferModeDevice() is defined here rather than in
 *    conv-core/conv-rdmadevice.C, because that file belongs to Converse and is
 *    not compiled at all in a reconverse build (reconverse replaces the
 *    machine layer wholesale). Everything the D2D path needs therefore has to
 *    live on the ck-core side.
 *
 *  - The inter-node leg is a real RDMA get through reconverse's ncpy Direct
 *    API (CmiNcpyBuffer::rdmaGet), not the host-staged device-to-host /
 *    host-to-device round trip the classic half falls back to. CMK_GPU_COMM is
 *    unconditionally 1 for reconverse (see conv-rdmadevice.h), so the
 *    host-staged branches are omitted here instead of being carried as dead
 *    #if arms; the classic half above still has them if a non-RDMA reconverse
 *    backend ever needs one.
 *
 *  - Completions arrive on whichever PE in the process the backend happened to
 *    progress, which need not be the destination PE. loopback_bridge bounces
 *    them to the right PE; see CkRdmaDeviceRecvHandler.
 * ========================================================================== */
#if CMK_GPU

#include "hapi.h"
#include "gpumanager.h"

CsvExtern(GPUManager, gpu_manager);
CpvExtern(int, my_device_id);

CmiNcpyModeDevice findTransferModeDevice(int srcPe, int dstPe) {
  CmiEnforce((srcPe >= 0) && (srcPe <= CmiNumPes()));
  CmiEnforce((dstPe >= 0) && (dstPe <= CmiNumPes()));

  if (CmiNodeOf(srcPe) == CmiNodeOf(dstPe)) {
    // Same logical node
    return CmiNcpyModeDevice::MEMCPY;
  } else if (CmiPeOnSamePhysicalNode(srcPe, dstPe)) {
    // Different logical nodes, same physical node
    return CmiNcpyModeDevice::IPC;
  } else {
    // Different physical nodes, requires GPUDirect RDMA
    return CmiNcpyModeDevice::RDMA;
  }
}

// Carrier for bouncing a completion to the destination PE within this process.
struct LoopBackMsg {
  char header[CmiMsgHeaderSizeBytes];
  void* msg;
};

extern "C" {
  void* loopback_bridge(void* arg) {
    LoopBackMsg* recv_msg = (LoopBackMsg*)arg;
    void* op_info_copy = recv_msg->msg;
    QdProcess(1);  // matches the QdCreate in CkRdmaDeviceRecvHandler
    CkRdmaDeviceRecvHandler(op_info_copy);
    // This NcpyOperationInfo is our own copy -- reconverse frees the original
    // as soon as the ack handler returns -- so it is ours to release. (Not to
    // be confused with the DeviceRdmaInfo the handler may free; separate
    // allocation.)
    CmiFree(op_info_copy);
    CmiFree(recv_msg);
    return NULL;
  }

  int loopback_handler;
}

/* Registration release for the inter-node (RDMA) device path
 * (charmplusplus/charm#3960).  Both ends of every device get are registered
 * per message -- the sender in CkRdmaDeviceOnSender (CmiNcpyBuffer ctor), the
 * receiver in CkRdmaDeviceIssueRgets -- and, before this, neither was ever
 * released: the completion returns from CkRdmaDirectAckHandler before the
 * host path's deregistration, and CkRdmaDeviceRecvHandler had none of its
 * own.  With LCI's registration cache off that exhausts the NIC's
 * registration table (ENOSPC in fi_mr_regattr) after ~1e5 messages per
 * rank; with the cache on it pins every region at a refcount that never
 * returns to zero.
 *
 * The destination registration belongs to this process, so it is released
 * in place when the get completes.  The source registration belongs to the
 * sender's process; the sender is told with a DeviceDeregMsg carrying only
 * what CmiDeregisterMem needs.  PE 0 prints once that releases are in
 * force, so a run states its own configuration. */
struct DeviceDeregMsg {
  char header[CmiMsgHeaderSizeBytes];
  const void* ptr;
  int pe;
  unsigned short regMode;
  char mr[CMK_NOCOPY_DIRECT_BYTES];  // the layer's memory-region handle
};

extern "C" {
  void* device_dereg_bridge(void* arg) {
    DeviceDeregMsg* m = (DeviceDeregMsg*)arg;
    QdProcess(1);  // matches the QdCreate in releaseDeviceRegistrations
    CmiDeregisterMem(m->ptr, m->mr, m->pe, m->regMode);
    CmiFree(m);
    return NULL;
  }
  int device_dereg_handler;
}

/* The registered device pool.
 *
 * An ordinary device buffer is registered per message and released when the
 * get completes (fix (a) above): that is the only behaviour the runtime
 * offers, and holding a registration across messages for a buffer whose
 * lifetime the runtime does not own is the network layer's job -- LCI's
 * registration cache -- not this file's. That cache does not see cudaFree,
 * so it can keep a registration for freed device memory
 * (uiuc-hpc/lci#238, charmplusplus/reconverse#362).
 *
 * The one exception is memory the runtime does own: the device pool
 * (hapiDevPool* in hapi_impl.cpp), which CkDeviceMalloc(size) /
 * CkDeviceFree(ptr) hand out and, under +gpupool, hapiMalloc and the
 * migration runtime too.  The pool maps segments -- buddy arenas, or runs of
 * vmm chunks -- that it never unmaps.  A segment is registered LAZILY, whole,
 * on the first send or receive post that falls in it, so segments that never
 * cross the network are never pinned; the pool owns the segment's lifetime,
 * which is what makes that registration safe without allocator hooks.
 * Registered segments live in one map per process, keyed by (base, extent)
 * as hapiDevPoolSegmentOf names them, with the layer's memory-region handle.
 *
 * The send path (CkRdmaDeviceOnSender) and the receive path
 * (CkRdmaDeviceIssueRgets) look a buffer up by its segment; a hit reuses the
 * segment's handle and marks the buffer NODEREG so the completion-time
 * release above leaves it alone; a miss -- any buffer not from the pool --
 * takes the per-message registration that fix (a) releases. */
#include <mutex>
#include <map>
#include <utility>

struct DeviceRegion { char layerInfo[CMK_NOCOPY_DIRECT_BYTES]; };
static std::map<std::pair<uintptr_t, size_t>, DeviceRegion> device_regions;   // (base, extent) -> registered segment
static std::mutex device_reg_mutex;

// Under device_reg_mutex.  The registered segment [ptr, ptr+cnt) lies in,
// registered on first use; null for a buffer that is not the pool's.
static const DeviceRegion* deviceRegionFind(const void* ptr, size_t cnt) {
  void* base = nullptr;
  size_t extent = 0;
  if (!hapiDevPoolSegmentOf(ptr, cnt, &base, &extent)) return nullptr;
  if ((uintptr_t)ptr + cnt > (uintptr_t)base + extent) return nullptr;  // past what is mapped
  const auto key = std::make_pair((uintptr_t)base, extent);
  auto it = device_regions.find(key);
  if (it != device_regions.end()) return &it->second;
  DeviceRegion r;
  // The length is an int; the pool keeps every segment below 2^31 bytes.
  CmiSetRdmaBufferInfo(r.layerInfo, base, extent, CMK_BUFFER_REG);
  if (hapiDevPoolVerbose())
    CmiPrintf("CkRdmaDevice> [%d] device pool %s at %p (%zu MB) registered on first use\n",
              CkMyPe(), hapiDevPoolIsVmm() ? "chunk" : "arena", base, extent >> 20);
  return &device_regions.emplace(key, r).first->second;
}

void* CkDeviceMalloc(size_t size) {
  void* p = hapiDevPoolMalloc(size);
  if (p == nullptr && size > 0)
    CkAbort("CkDeviceMalloc: no device memory for %zu bytes on device %d", size,
            hapiDevPoolDevice());
  return p;
}

void CkDeviceFree(void* ptr) { hapiDevPoolFree(ptr); }

bool CkDevicePoolOn() { return hapiDevPoolOn(); }

// Initialise 'b' for ptr/cnt: from the pool arena that covers it, if any
// (kept handle, never released per message), else registered per message
// and released on completion.
static void deviceNcpyBufferInit(CmiNcpyBuffer& b, const void* ptr, size_t cnt, void* opinfo) {
  b.deviceRdmaOpInfo = opinfo;
  {
    std::lock_guard<std::mutex> g(device_reg_mutex);
    const DeviceRegion* r = deviceRegionFind(ptr, cnt);
    if (r) {
      b.init(ptr, cnt, CMK_BUFFER_UNREG, CMK_BUFFER_NODEREG);  // common info only, no registration
      memcpy(b.layerInfo + CmiGetRdmaCommonInfoSize(), r->layerInfo, CMK_NOCOPY_DIRECT_BYTES);
      b.regMode = CMK_BUFFER_REG;   // rdmaGet must not register it again
      b.isRegistered = true;
      return;
    }
  }
  b.init(ptr, cnt, CMK_BUFFER_REG, CMK_BUFFER_DEREG);  // per message; released on completion
}

/* Piggybacked acknowledgements for the RDMA path.
 *
 * Two things the sender needs to learn after a get completes on the far
 * side: that a per-message registration may be released (fix (a)), and,
 * if it asked, that the source buffer may be reused (the source callback).
 * Both used to cost one message per buffer.  Now the sender mints an 8-byte
 * id per buffer that needs either, keeps the work in a per-process table,
 * and the receiver hands the id back inside the next device message it
 * sends to that PE (CkDeviceBuffer::acks, capacity CK_DEVICE_ACK_CAP, on the
 * first buffer of the message).  Ids that find no such message go out in a
 * standalone DeviceAckMsg when the block fills, and at idle.  A stencil
 * therefore sends no standalone acks at all in steady state.
 *
 * The two are not equally urgent, so they are not treated alike.  A release
 * that waits costs only a registration held longer than necessary, which
 * nothing observes.  A source callback that waits is the application waiting:
 * it is the only signal that the send buffer may be written again, and
 * holding it behind the receiver's own outgoing traffic can stall a sender
 * behind a receiver's compute phase -- indefinitely, if the receiver neither
 * sends to that PE nor goes idle.  So an id carrying a callback is flushed
 * the moment the get completes and is never aggregated, and only
 * release-only ids ride the piggyback.  The receiver cannot see inside an id
 * (the record is the sender's), so the sender marks it: DEVICE_ACK_URGENT.
 * The flush takes the whole block, so any release-only ids owed to that PE
 * go out in the same message for free.
 *
 * CK_GPU_ACK_NOPIGGY in the environment flushes every id at once, for
 * measurement of what the piggyback saves. */
#include <vector>

struct DevicePendingAck {
  const void* ptr; size_t cnt;
  unsigned char needs_dereg; unsigned char has_cb;
  char mr[CMK_NOCOPY_DIRECT_BYTES];
  CkCallback cb;
};
struct DeviceAckMsg {
  char header[CmiMsgHeaderSizeBytes];
  int count;
  uint64_t ids[CK_DEVICE_ACK_CAP];
};
static std::unordered_map<uint64_t, DevicePendingAck> device_pending;
static std::unordered_map<int, std::vector<uint64_t>> device_ack_acc;  // dest PE -> ids owed
static std::mutex device_ack_mutex;
static uint64_t device_ack_seq = 0;
static int device_ack_nopiggy = -1;

// Top bit of an ack id: this one carries a source callback, so the receiver
// must not sit on it.  Set at mint time and left in the key device_pending is
// looked up by, so resolution needs no masking; 63 bits of sequence remain.
static const uint64_t DEVICE_ACK_URGENT = (uint64_t)1 << 63;

static void deviceResolveAck(uint64_t id) {
  DevicePendingAck rec;
  {
    std::lock_guard<std::mutex> g(device_ack_mutex);
    auto it = device_pending.find(id);
    if (it == device_pending.end()) {
      CmiPrintf("[%d] CkRdmaDevice> WARNING: ack for unknown id %llu\n", CmiMyPe(), (unsigned long long)id);
      return;
    }
    rec = it->second;
    device_pending.erase(it);
  }
  if (rec.needs_dereg) CmiDeregisterMem(rec.ptr, rec.mr, CkMyPe(), CMK_BUFFER_REG);
  if (rec.has_cb) rec.cb.send();
}

extern "C" {
  void* device_ack_bridge(void* arg) {
    DeviceAckMsg* m = (DeviceAckMsg*)arg;
    QdProcess(1);
    for (int i = 0; i < m->count; i++) deviceResolveAck(m->ids[i]);
    CmiFree(m);
    return NULL;
  }
  int device_ack_handler;
}

static void deviceSendAcks(int pe, const uint64_t* ids, int n) {
  for (int off = 0; off < n; off += CK_DEVICE_ACK_CAP) {
    int k = std::min(n - off, (int)CK_DEVICE_ACK_CAP);
    DeviceAckMsg* m = (DeviceAckMsg*)CmiAlloc(sizeof(DeviceAckMsg));
    m->count = k;
    memcpy(m->ids, ids + off, k * sizeof(uint64_t));
    CmiSetHandler(m, device_ack_handler);
    QdCreate(1);
    CmiSyncSendAndFree(pe, sizeof(DeviceAckMsg), m);
  }
}

static void deviceFlushAcks(int pe) {
  std::vector<uint64_t> ids;
  {
    std::lock_guard<std::mutex> g(device_ack_mutex);
    auto it = device_ack_acc.find(pe);
    if (it == device_ack_acc.end()) return;
    ids.swap(it->second);
    device_ack_acc.erase(it);
  }
  QdProcess((int)ids.size());
  deviceSendAcks(pe, ids.data(), (int)ids.size());
}

static void deviceFlushAllAcks(void*) {
  std::vector<int> pes;
  {
    std::lock_guard<std::mutex> g(device_ack_mutex);
    if (device_ack_acc.empty()) return;
    for (auto& kv : device_ack_acc) pes.push_back(kv.first);
  }
  for (int pe : pes) deviceFlushAcks(pe);
}

void CkRdmaDeviceInit(char** argv) {
  if (sizeof(GPUManager) != hapiGPUManagerSize)
    CkAbort("GPUManager is %zu bytes in ck-core but %zu in HAPI: the two were "
            "built with different options", sizeof(GPUManager), hapiGPUManagerSize);
  CcdCallOnConditionKeep(CcdPROCESSOR_STILL_IDLE, (CcdCondFn)deviceFlushAllAcks, NULL);
}

// The receiver owes 'id' to 'pe'.  Held for the next device message to that
// PE; sent now if it carries a source callback (the application is waiting on
// it), if the block is full, or if piggybacking is disabled.
static void deviceQueueAck(int pe, uint64_t id) {
  if (device_ack_nopiggy < 0) {
    device_ack_nopiggy = (getenv("CK_GPU_ACK_NOPIGGY") != nullptr) ? 1 : 0;
    if (device_ack_nopiggy && CkMyPe() == 0)
      CmiPrintf("CkRdmaDevice> acks sent standalone, one per buffer (CK_GPU_ACK_NOPIGGY)\n");
  }
  size_t n;
  {
    std::lock_guard<std::mutex> g(device_ack_mutex);
    auto& v = device_ack_acc[pe];
    v.push_back(id);
    n = v.size();
  }
  QdCreate(1);
  // The flush takes the whole block, so release-only ids already owed to this
  // PE leave with the urgent one rather than costing a message of their own.
  if (device_ack_nopiggy || (id & DEVICE_ACK_URGENT) || n >= CK_DEVICE_ACK_CAP)
    deviceFlushAcks(pe);
}

// Sender side: drain what this PE owes 'pe' into the first buffer of the
// message about to go there.
static void deviceDrainAcksInto(int pe, CkDeviceBuffer* b) {
  b->ack_count = 0;
  int n = 0;
  {
    std::lock_guard<std::mutex> g(device_ack_mutex);
    auto it = device_ack_acc.find(pe);
    if (it == device_ack_acc.end()) return;
    auto& v = it->second;
    n = std::min((int)v.size(), (int)CK_DEVICE_ACK_CAP);
    memcpy(b->acks, v.data(), n * sizeof(uint64_t));
    v.erase(v.begin(), v.begin() + n);
    if (v.empty()) device_ack_acc.erase(it);
  }
  b->ack_count = (unsigned char)n;
  QdProcess(n);
}

// Sender side: mint an id for a buffer that will need a release and/or a
// source callback when the far side's get completes.  0 if neither.  An id
// with a callback is marked urgent, so the receiver returns it at once
// instead of holding it for the piggyback.
static uint64_t deviceMintAck(CmiNcpyBuffer& nb, CkCallback& cb) {
  DevicePendingAck rec;
  rec.ptr = nb.ptr; rec.cnt = nb.cnt;
  rec.needs_dereg = (nb.isRegistered && nb.deregMode == CMK_BUFFER_DEREG) ? 1 : 0;
  rec.has_cb = (cb.type != CkCallback::ignore) ? 1 : 0;
  if (!rec.needs_dereg && !rec.has_cb) return 0;
  if (rec.needs_dereg) memcpy(rec.mr, nb.layerInfo + CmiGetRdmaCommonInfoSize(), CMK_NOCOPY_DIRECT_BYTES);
  if (rec.has_cb) { rec.cb = cb; cb = CkCallback(CkCallback::ignore); }  // the sender fires it, not the receiver
  uint64_t id;
  {
    std::lock_guard<std::mutex> g(device_ack_mutex);
    id = ++device_ack_seq;
    if (rec.has_cb) id |= DEVICE_ACK_URGENT;
    device_pending.emplace(id, rec);
  }
  return id;
}

static void deviceDeregAnnounce() {
  static bool done = false;
  if (!done) {
    done = true;
    if (CkMyPe() == 0)
      CmiPrintf("CkRdmaDevice> device RDMA registrations released on completion\n");
  }
}

static void releaseDeviceRegistrations(NcpyOperationInfo* info, uint64_t ack_id) {
  deviceDeregAnnounce();
  if (info->isDestRegistered && info->destDeregMode == CMK_BUFFER_DEREG) {
    CmiDeregisterMem(info->destPtr,
                     info->destLayerInfo + CmiGetRdmaCommonInfoSize(),
                     info->destPe, info->destRegMode);
    info->isDestRegistered = 0;
  }
  if (ack_id != 0) {
    // The sender minted an id: it releases its own registration and fires
    // its own callback when the id comes back, piggybacked or flushed.
    deviceQueueAck(info->srcPe, ack_id);
    info->isSrcRegistered = 0;
    return;
  }
  if (info->isSrcRegistered && info->srcDeregMode == CMK_BUFFER_DEREG) {
    DeviceDeregMsg* m = (DeviceDeregMsg*)CmiAlloc(sizeof(DeviceDeregMsg));
    m->ptr = info->srcPtr;
    m->pe = info->srcPe;
    m->regMode = info->srcRegMode;
    memcpy(m->mr, info->srcLayerInfo + CmiGetRdmaCommonInfoSize(),
           CMK_NOCOPY_DIRECT_BYTES);
    CmiSetHandler(m, device_dereg_handler);
    QdCreate(1);  // matched in device_dereg_bridge
    CmiSyncSendAndFree(info->srcPe, sizeof(DeviceDeregMsg), m);
    info->isSrcRegistered = 0;
  }
}

// Completion of an inter-node (RDMA) device transfer. Reached through
// CkRdmaDirectAckHandler, which routes any NcpyOperationInfo carrying a
// deviceRdmaOpInfo here; 'data' is that NcpyOperationInfo.
void CkRdmaDeviceRecvHandler(void* data)
{
  NcpyOperationInfo* ncpy_op_info = (NcpyOperationInfo*)data;
  DeviceRdmaOp* op = (DeviceRdmaOp*)(ncpy_op_info->deviceRdmaOpInfo);

  // The get is complete: release both registrations now, before any bounce.
  // This runs on the PE the backend raised the completion on, and the
  // registrations are process-level state, so no hand-off is needed; the
  // flags it clears keep the loopback copy below from releasing them twice.
  releaseDeviceRegistrations(ncpy_op_info, op->tag);
  // The id is now queued back to the sender. The loopback copy below shares
  // this op and runs this function again on the destination PE; it must not
  // queue the id a second time.
  op->tag = 0;

  // The backend raises the completion on whichever PE of this process was
  // progressing the network, which is not necessarily the PE that posted the
  // get. rdma_info below is per-destination-PE bookkeeping, so hand the
  // completion to the destination PE before touching it.
  if (op->dest_pe != CmiMyPe()) {
    int infoSize = ncpy_op_info->ncpyOpInfoSize;
    NcpyOperationInfo* copy = (NcpyOperationInfo*)CmiAlloc(infoSize);
    memcpy(copy, ncpy_op_info, infoSize);

    LoopBackMsg* conv_msg = (LoopBackMsg*)CmiAlloc(sizeof(LoopBackMsg));
    conv_msg->msg = copy;

    QdCreate(1);
    CmiSetHandler(conv_msg, loopback_handler);
    CmiPushPE(CmiRankOf(op->dest_pe), conv_msg);
    return;
  }

  // Matches the QdCreate issued when the get was posted in
  // CkRdmaDeviceIssueRgets.
  QdProcess(1);

  DeviceRdmaInfo* info = op->info;

  // Invoke source callback
  if (op->src_cb) {
    CkCallback* cb = (CkCallback*)op->src_cb;
    cb->send();
    delete cb;
  }

  // Update counter (there may be multiple buffers in transit)
  info->counter++;

  // Once every buffer has landed, run the real entry method. The counter is
  // safe to touch unguarded because both completion routes -- the stream
  // callback and, via loopback_bridge, the network ack -- run on this PE.
  if (info->counter == info->n_ops) {
    QdCreate(1);
    enqueuePostCompletion(op->dest_pe, info->msg);
    // 'info' is the whole rdma_data block CkRdmaDeviceIssueRgets allocated,
    // save_op included; the last completion is the last reader of it, so this
    // is where it goes. (The source branch leaves this free commented out and
    // leaks the block once per message.)
    CmiFree(info);
  }
}

// Completion of an intra-node device transfer (MEMCPY or IPC). Invoked from
// the HAPI stream-completion poll, so 'data' is the DeviceRdmaOp directly.
void CkRdmaDeviceRecvHandler(void* data, void* msg)
{
  DeviceRdmaOp* op = (DeviceRdmaOp*)data;
  DeviceRdmaInfo* info = op->info;

  // Invoke source callback
  if (op->src_cb) {
    CkCallback* cb = (CkCallback*)op->src_cb;
    cb->send();
    delete cb;
  }

  info->counter++;

  if (info->counter == info->n_ops) {
    QdCreate(1);
    enqueuePostCompletion(op->dest_pe, info->msg);
    CmiFree(info);
  }
}

// Completion of a device copy from a buffer its sender registered for a
// destination it could not name (CK_DEVICE_DEST_UNKNOWN) and that turned out
// to be in this process. The sender's record for the ack id is in this
// process's table: release the registration and send the source callback
// here, then finish as any intra-node transfer.
static void deviceUnknownDestCopied(void* data, void* msg)
{
  DeviceRdmaOp* op = (DeviceRdmaOp*)data;
  if (op->tag != 0) deviceResolveAck(op->tag);
  CkRdmaDeviceRecvHandler(data, msg);
}

/****************************** Recv Entry Method API ******************************/

// Invoked after post entry method
void CkRdmaDeviceIssueRgets(envelope *env, Chare *recvObj, int numops, void **arrPtrs, int *arrSizes, CkDeviceBufferPost *postStructs) {
  // Change message header to invoke regular entry method
  CMI_ZC_MSGTYPE(env) = CMK_REG_NO_ZC_MSG;

  // Create a copy of this message for regular entry method invocation
  // FIXME: Reuse the old message instead of creating a new one
  void* old_msg = EnvToUsr(env);
  envelope* new_env = UsrToEnv(CkCopyMsg(&old_msg));

  // The transfers hold the receiving element's migration until the regular
  // entry method is delivered from new_env (CkRdmaPostDelivered), in every
  // mode below; doc/internals/zerocopy-post.md, "Device posts".
  if (recvObj == nullptr)
    CkAbort("CkRdmaDeviceIssueRgets: no receiving object for the device post of entry method %s",
            _entryTable[env->getEpIdx()]->name);
  CkRdmaDevicePostStarts(new_env, recvObj);

  // Retarget the copied message's device buffers to the buffers this receiver
  // posted. The transfers below land in arrPtrs[], but the copy still carries
  // the SENDER's CkDeviceBuffer::ptr, and the entry method delivered from it
  // reads that pointer as its data. Within one process the sender's pointer is
  // a valid local address holding the same bytes, so this went unnoticed;
  // across processes it names memory in another address space and the first
  // kernel touching it faults. Rewriting in place is safe because re-pupping a
  // CkDeviceBuffer writes exactly the bytes the walk just read: its width
  // varies only with ack_count, and only ptr changes value here.
  {
    char* new_buf = ((CkMarshallMsg*)EnvToUsr(new_env))->msgBuf;
    PUP::fromMem walk(new_buf);
    int copy_numops;
    walk | copy_numops;
    for (int i = 0; i < numops && i < copy_numops; i++) {
      const size_t field_off = walk.size();
      CkDeviceBuffer db;
      walk | db;
      db.ptr = arrPtrs[i];
      PUP::toMem patch(new_buf + field_off);
      patch | db;
    }
  }

  // Start unpacking marshalled message
  PUP::fromMem up((void *)((CkMarshallMsg *)EnvToUsr(env))->msgBuf);
  int received_numops;
  up|received_numops;
  CkAssert(numops == received_numops);

  CkDeviceBuffer source;

  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // Find which mode of transfer should be used
  const CkNcpyModeDevice pair_mode = findTransferModeDevice(env->getSrcPe(), CkMyPe());

  // Allocate and fill in metadata for this zerocopy operation
  void* rdma_data = CmiAlloc(sizeof(DeviceRdmaInfo) + sizeof(DeviceRdmaOp) * numops);
  CmiEnforce(rdma_data);
  DeviceRdmaInfo* rdma_info = (DeviceRdmaInfo*)rdma_data;
  rdma_info->n_ops = numops;
  rdma_info->counter = 0;
  rdma_info->msg = new_env;

  for (int i = 0; i < numops; i++) {
    // Unpack source buffer from sender
    up|source;
    // Acks the sender owes THIS PE ride on its first buffer: resolve them.
    if (i == 0)
      for (int k = 0; k < source.ack_count; k++) deviceResolveAck(source.acks[k]);

    // a device post has no late form: the posted size must equal the source's
    CkPostCheckSize(env, i, true, false, 0, (size_t)arrSizes[i], source.cnt);
    const size_t bytes = source.cnt;

    // Store information about this buffer
    DeviceRdmaOp& save_op = *(DeviceRdmaOp*)((char*)rdma_data
        + sizeof(DeviceRdmaInfo) + sizeof(DeviceRdmaOp) * i);
    // The completion has to re-enqueue the message on the PE that posted these
    // gets -- this one -- which is not always the PE the sender addressed. A
    // nodegroup entry method runs on whichever PE of the destination process
    // picks the message up, so the sender can only ever name the process.
    save_op.dest_pe  = CkMyPe();
    save_op.dest_ptr = arrPtrs[i];
    save_op.size = bytes;
    save_op.info = rdma_info;
    save_op.src_cb = (source.cb.type != CkCallback::ignore) ? new CkCallback(source.cb) : nullptr;
    save_op.dst_cb = nullptr;
    save_op.tag = 0;

    // What has to hold is that the sender picked the same transfer mode we are
    // about to use, and mode is a property of the process pair, not the PE
    // pair: MEMCPY means "sender's pointer is valid in this address space", IPC
    // means "reachable through this process's IPC handles". So compare
    // processes. A stricter PE-equality test would reject every nodegroup
    // message that lands on a PE other than the one the sender named.
    // TODO: Handle a genuinely migrated object instead of aborting.
    //
    // A sender that had no location for the element (CK_DEVICE_DEST_UNKNOWN)
    // named no process: it registered the buffer, which is right for every
    // receiver outside its own process, whether or not this pair could have
    // used the shared-memory IPC path. Inside its process the pointer is valid
    // here, so copy on the device and release the registration afterwards.
    const bool unknown_dest = (source.dest_pe == CK_DEVICE_DEST_UNKNOWN);
    CkNcpyModeDevice mode = pair_mode;
    // A sender whose communication buffer was full sent this one by RDMA and
    // gave it no IPC event slot (CkRdmaDeviceOnSender).
    if ((unknown_dest || source.event_idx < 0) && mode == CkNcpyModeDevice::IPC)
      mode = CkNcpyModeDevice::RDMA;
    if (!unknown_dest && CmiNodeOf(source.dest_pe) != CmiMyNode()) {
      CmiPrintf("PE %d (process %d) received a device buffer the sender (PE %d) "
                "addressed to PE %d (process %d)\n",
          CkMyPe(), CmiMyNode(), env->getSrcPe(), source.dest_pe,
          CmiNodeOf(source.dest_pe));
      CkAbort("Destination process does not match the one the sender determined. "
          "Please enable CMK_GLOBAL_LOCATION_UPDATE.");
    }

    // Destination buffer (on this receiver)
    CkDeviceBuffer dest((const void *)arrPtrs[i], bytes);

    // Perform data transfers
    if (mode == CkNcpyModeDevice::MEMCPY) {
      // Source and destination PEs are in the same process (logical node),
      // so the source pointer is valid here: copy straight across.
      hapiCheck(hapiMemcpyAsync((void*)dest.ptr, source.ptr, dest.cnt,
            hapiMemcpyDeviceToDevice, postStructs[i].hapi_stream));
      if (unknown_dest) {
        // As on the RDMA path: with an ack id the sender's record holds the
        // source callback, and resolving the id sends it.
        save_op.tag = source.ack_id;
        if (save_op.tag != 0 && save_op.src_cb) { delete (CkCallback*)save_op.src_cb; save_op.src_cb = nullptr; }
        hapiAddCallback(postStructs[i].hapi_stream, CkCallback(deviceUnknownDestCopied, &save_op));
        continue;
      }
    } else if (mode == CkNcpyModeDevice::IPC &&
               csv_gpu_manager.ipcPath(CmiNodeOf(env->getSrcPe()), CmiMyNode())) {
      // Inter-process, same physical node, and this process opened the
      // sender's handles: read out of the sender's device communication
      // buffer through its IPC handle.
      hapi_ipc_device_info& device_info =
        csv_gpu_manager.hapi_ipc_device_infos[source.device_idx];

#if !HAPI_HAS_IPC_EVENT_ORDERING
      // On HIP an event opened from another process does not order work: it
      // reports complete before the work recorded ahead of it has finished,
      // and a stream wait on it waits for nothing (ROCm 6.2.4 and 6.4.2 on
      // MI250X, shown without Charm++ by a two-process program; 7.14.1 orders
      // correctly, and the first fixed release is not known). So the sender has
      // already finished its copy into the comm buffer before sending (see
      // CkRdmaDeviceOnSender), and this side finishes its copy out before
      // telling the sender the block is free.
      hapiCheck(hapiMemcpyAsync((void*)dest.ptr,
            (void*)((char*)device_info.buffer + source.comm_offset),
            dest.cnt, hapiMemcpyDeviceToDevice, postStructs[i].hapi_stream));
      hapiCheck(hapiStreamSynchronize(postStructs[i].hapi_stream));
#else
      // 1. Make the user-provided stream wait on the sender's IPC event
      //    (source buffer -> device comm buffer, recorded on the sender)
      hapiCheck(hapiStreamWaitEvent(postStructs[i].hapi_stream,
            device_info.src_event_pool[source.event_idx], 0));

      // 2. Copy from the sender's device comm buffer to the destination buffer
      hapiCheck(hapiMemcpyAsync((void*)dest.ptr,
            (void*)((char*)device_info.buffer + source.comm_offset),
            dest.cnt, hapiMemcpyDeviceToDevice, postStructs[i].hapi_stream));

      // 3. Record the IPC event the sender polls to decide when the block in
      //    its device comm buffer (and the event pair) can be released. The
      //    event belongs to the device this process's rank 0 opened it on;
      //    where the record on this stream fails, finish the copy here
      //    instead, and the sender's query of the event then reports complete.
      if (hapiEventRecord(device_info.dst_event_pool[source.event_idx],
            postStructs[i].hapi_stream) != hapiSuccess) {
        (void)hapiGetLastError();
        hapiCheck(hapiStreamSynchronize(postStructs[i].hapi_stream));
      }
#endif

      // 4. Tell the sender, through shared memory, that step 3 has been issued
      //    and the event is now worth querying (on HIP: that the copy is done)
      hapi_ipc_event_shared* shm_event_shared =
        (hapi_ipc_event_shared*)((char*)csv_gpu_manager.shm_ptr
            + csv_gpu_manager.shm_chunk_size * source.device_idx
            + sizeof(hapiIpcMemHandle_t)) + source.event_idx;
      __atomic_store_n(&shm_event_shared->dst_flag, 1, __ATOMIC_RELEASE);
    } else {
      // Inter-node (or intra-node without the shared-memory IPC path): pull the
      // source buffer over the network with a device-to-device RDMA get.
      // Completion arrives at CkRdmaDeviceRecvHandler(void*) by way of
      // CkRdmaDirectAckHandler, which recognises the operation as a device one
      // from the deviceRdmaOpInfo we attach to the destination buffer here.
      QdCreate(1);
      // With an ack id the SENDER fires its source callback (on ack), not us.
      save_op.tag = source.ack_id;
      if (save_op.tag != 0 && save_op.src_cb) { delete (CkCallback*)save_op.src_cb; save_op.src_cb = nullptr; }
      CmiNcpyBuffer lci_dest_ncpy_buffer;
      deviceNcpyBufferInit(lci_dest_ncpy_buffer, arrPtrs[i], bytes, (void*)(&save_op));
      lci_dest_ncpy_buffer.rdmaGet(source.lci_ncpy_buffer, 0, nullptr, nullptr);
      continue;  // no stream callback: the network, not the GPU, completes this
    }

    // Intra-node transfers finish on the stream, so hang the completion off it
    hapiAddCallback(postStructs[i].hapi_stream, CkCallback(CkRdmaDeviceRecvHandler, &save_op));
  }
}

// Whether this process has printed that a send fell back to RDMA, and how
// many have since CkRdmaDeviceTakeCommFallbacks last asked.
static std::atomic<bool> commBufferFallbackReported{false};
static std::atomic<int> commBufferFallbacks{0};

int CkRdmaDeviceTakeCommFallbacks() { return commBufferFallbacks.exchange(0); }

// Hands out a free IPC event slot from this PE's slice of the pool, for the
// block at comm_offset. On CUDA two events are used per message:
//   1) recorded by the sender after 'source buffer -> device comm buffer'.
//      The receiver's stream waits on it before its own copy.
//   2) recorded by the receiver after 'device comm buffer -> dest buffer'.
//      The sender queries it (hapiReclaimCommBlocks) to know when the
//      comm-buffer block is reusable.
// On HIP neither event orders anything: the sender finishes its copy on the
// host before the message leaves, the receiver finishes its copy before it
// sets the slot's shared-memory flag, and the sender frees the block on that
// flag alone.
// Returns -1 when the slice is exhausted.
static int findFreeIpcEvent(DeviceManager* dm, const size_t comm_offset, int cpv_my_device_id) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  int pool_size = csv_gpu_manager.hapi_ipc_event_pool_size_pe;
  int pool_start = hapiIpcEventSlot() * pool_size;
  const int my_device_index =
    csv_gpu_manager.device_count * CmiMyNodeRankLocal() + cpv_my_device_id;
  hapi_ipc_device_info& my_device_info =
    csv_gpu_manager.hapi_ipc_device_infos[my_device_index];

  for (int i = pool_start; i < pool_start + pool_size; i++) {
    int& event_flag = my_device_info.event_pool_flags[i];
    size_t& buff_offset = my_device_info.event_pool_buff_offsets[i];
    if (event_flag == 0) {
      event_flag = 1;
      buff_offset = comm_offset;
      return i;
    }
  }

  return -1;
}

// Performs sender-side operations necessary for device zerocopy
void CkRdmaDeviceOnSender(int dest_pe, int numops, CkDeviceBuffer** buffers) {
  // TODO: Need to handle the case where the destination PE could be wrong
  //       (due to migration, etc.). Currently the code relies on a global
  //       location update after migration (with CMK_GLOBAL_LOCATION_UPDATE).
  //
  // An array element this PE has no location for arrives as
  // CK_DEVICE_DEST_UNKNOWN: the message goes through the element's home, and
  // the receiver may be in any process. With one process it is this one.
  // Otherwise register the buffers (the RDMA preparation below): a receiver in
  // another process reads them over the network, on this host or another, and
  // a receiver in this process copies on the device and releases the
  // registration (CkRdmaDeviceIssueRgets).
  if (dest_pe == CK_DEVICE_DEST_UNKNOWN && CkNumNodes() == 1) dest_pe = CkMyPe();
  const bool unknown_dest = (dest_pe == CK_DEVICE_DEST_UNKNOWN);
  CkNcpyModeDevice transfer_mode = unknown_dest ? CkNcpyModeDevice::RDMA
                                                : findTransferModeDevice(CkMyPe(), dest_pe);

  for (int i = 0; i < numops; i++) {
    buffers[i]->dest_pe = dest_pe;
    buffers[i]->dest_mpi_rank = unknown_dest ? -1 : CmiNodeOf(dest_pe);
    buffers[i]->src_pe = CmiMyPe();
    buffers[i]->src_mpi_rank = CmiNodeOf(CmiMyPe());
  }

  if (transfer_mode == CkNcpyModeDevice::MEMCPY) {
    // The receiver dereferences buffers[i]->ptr directly, so the producing
    // kernel/copy has to have retired before the metadata message goes out.
    for (int i = 0; i < numops; i++)
      hapiCheck(hapiStreamSynchronize(buffers[i]->hapi_stream));
    return;
  }

  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  int cpv_my_device_id = CpvAccess(my_device_id);

  if (!unknown_dest && transfer_mode == CkNcpyModeDevice::IPC &&
      csv_gpu_manager.ipcPath(CmiMyNode(), CmiNodeOf(dest_pe))) {
    // Stage each buffer into this device's communication buffer, which the
    // receiving process reaches through the IPC handle it opened at startup.
    DeviceManager* dm = csv_gpu_manager.device_map[CkMyPe()];

    for (int i = 0; i < numops; i++) {
      // A buffer that already lives inside the comm buffer (the LB region)
      // needs no staging copy -- it is already visible through the handle.
      bool is_lb_buffer = ((size_t)((char*)(buffers[i]->ptr)
            - (char*)(dm->comm_buffer->base_ptr)) < dm->comm_buffer->total_size);
#if CMK_SMP
      CmiLock(dm->lock);
#endif
      hapiReclaimCommBlocks(dm, false);
      void* alloc_comm_buffer;
      if (is_lb_buffer) {
        alloc_comm_buffer = const_cast<void*>(buffers[i]->ptr);
      } else {
        alloc_comm_buffer = dm->alloc_comm_buffer(buffers[i]->cnt);
        if (alloc_comm_buffer == nullptr) {
          hapiReclaimCommBlocks(dm, true);
          alloc_comm_buffer = dm->alloc_comm_buffer(buffers[i]->cnt);
        }
      }
      int event_idx = -1;
      if (alloc_comm_buffer != nullptr) {
        buffers[i]->comm_offset = (char*)alloc_comm_buffer - (char*)dm->comm_buffer->base_ptr;
        event_idx = findFreeIpcEvent(dm, buffers[i]->comm_offset, cpv_my_device_id);
        if (event_idx == -1 && !is_lb_buffer) dm->free_comm_buffer(buffers[i]->comm_offset);
      }
#if CMK_SMP
      CmiUnlock(dm->lock);
#endif
      if (event_idx == -1) {
        // The communication buffer or this PE's event slots are full: this
        // buffer goes by RDMA, as to another host. The receiver reads a
        // buffer without an event slot that way.
        commBufferFallbacks++;
        if (!commBufferFallbackReported.exchange(true))
          CkPrintf("HAPI> PE %d: device communication buffer or IPC event slots full; "
                   "such sends go by RDMA (reported once; +LBDebug counts them at each "
                   "balancing step)\n", CkMyPe());
        buffers[i]->event_idx = -1;
        hapiCheck(hapiStreamSynchronize(buffers[i]->hapi_stream));
        deviceNcpyBufferInit(buffers[i]->lci_ncpy_buffer, buffers[i]->ptr, buffers[i]->cnt, nullptr);
        buffers[i]->ack_id = deviceMintAck(buffers[i]->lci_ncpy_buffer, buffers[i]->cb);
        continue;
      }
      buffers[i]->device_idx = csv_gpu_manager.device_count * CmiMyNodeRankLocal() + cpv_my_device_id;
      buffers[i]->event_idx = event_idx;

      if (!is_lb_buffer) {
        hapiCheck(hapiMemcpyAsync(alloc_comm_buffer, buffers[i]->ptr, buffers[i]->cnt,
              hapiMemcpyDeviceToDevice, buffers[i]->hapi_stream));
      }

      hapi_ipc_device_info& my_device_info =
        csv_gpu_manager.hapi_ipc_device_infos[buffers[i]->device_idx];
      hapiCheck(hapiEventRecord(my_device_info.src_event_pool[buffers[i]->event_idx],
            buffers[i]->hapi_stream));
#if !HAPI_HAS_IPC_EVENT_ORDERING
      // The receiver cannot wait on this event on HIP (see the IPC branch of
      // CkRdmaDeviceIssueRgets), so the copy into the comm buffer is finished
      // here, before the metadata message leaves.
      hapiCheck(hapiStreamSynchronize(buffers[i]->hapi_stream));
#endif
    }
  } else {
    // Inter-node: expose the source buffer for the receiver's RDMA get. The
    // registration travels to the receiver inside lci_ncpy_buffer when the
    // CkDeviceBuffer is PUP'd into the metadata message.
    for (int i = 0; i < numops; i++) {
      hapiCheck(hapiStreamSynchronize(buffers[i]->hapi_stream));
      deviceNcpyBufferInit(buffers[i]->lci_ncpy_buffer, buffers[i]->ptr, buffers[i]->cnt, nullptr);
      buffers[i]->ack_id = deviceMintAck(buffers[i]->lci_ncpy_buffer, buffers[i]->cb);
    }
  }
  // Whatever this PE owes the destination rides on the first buffer; nothing
  // when the destination PE is not known.
  if (numops > 0) {
    if (unknown_dest) buffers[0]->ack_count = 0;
    else deviceDrainAcksInto(dest_pe, buffers[0]);
  }
}

#endif // CMK_GPU
