/*
 * Device channels: see CkChannel in ckdevicechannel.h and the manual,
 * "GPU Channels".
 *
 * Sections: the endpoint transport (IPC mappings, the per-process
 * registration table, the receiver's read); the protocol messages and per-PE
 * tables; same-host signalling through shared memory; the watchdog; the
 * Converse handlers; batched device copies; CkChannel itself; the
 * migration hooks called from CkLocMgr::emigrate.
 */
#include "charm++.h"
#include "ck.h"
#include "envelope.h"
#include "ckrdmadevice.h"

#if CMK_GPU

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <ctime>
#include <errno.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hapi.h"
#include "hapi_mapping.h"

// CHARM_DEBUG_CHANNEL: one line per protocol event (resolve, credit, closing,
// ack, staged put, read), and the stall scan every 10 s.
static bool deviceChannelDebug() {
  static const bool on = (getenv("CHARM_DEBUG_CHANNEL") != NULL);
  return on;
}

// The element whose entry method is running, or that the runtime is calling
// under a CkPersistentScope (its ckJustMigrated, ResumeFromSync,
// ckAboutToMigrate, ckJustRestored, its pup at a migration, its deletion), or
// NULL (a group, the main chare, a Converse handler).
static CkLocRec* chanActiveRec() {
  Chare* obj = CkPostCurrentObject();
  return (obj && obj->ckInitialized) ? obj->getCkLocRec() : NULL;
}

/****************************** Endpoints ******************************/

static std::atomic<bool> channel_exiting{false};   // set once a PE's exit sequence reaches ConverseExit

// Called on each PE when its exit sequence reaches ConverseExit (init.C):
// after it the network layer is gone, and an endpoint closed at process exit
// drops its entry without deregistering.
// CHARM_CHANNEL_STATS: per PE, printed at exit, how long the protocol's waits
// lasted: a receiving element's move held for its sender's closing ack, a
// sender's attach waiting for its answer, and a staged put waiting until the
// receiver read it at its new home. Also how many copies went out in a batched
// copy, and how many batches the runtime refused, whose copies then went one by
// one. Collected always; printed on request.
static bool deviceChannelStats() {
  static const bool on = (getenv("CHARM_CHANNEL_STATS") != NULL);
  return on;
}
struct ChanWaitStat {
  long n = 0;
  double sum = 0.0, max = 0.0;
  void add(double s) { n++; sum += s; if (s > max) max = s; }
};
static thread_local ChanWaitStat chan_stat_close, chan_stat_attach, chan_stat_staged;
static thread_local long chan_stat_batched_copies = 0, chan_stat_refused_batches = 0;

void CkRdmaDeviceExit() {
  channel_exiting = true;
  if (!deviceChannelStats()) return;
  const ChanWaitStat* s[3] = {&chan_stat_close, &chan_stat_attach, &chan_stat_staged};
  double mean[3];
  for (int i = 0; i < 3; i++) mean[i] = s[i]->n ? 1e3 * s[i]->sum / s[i]->n : 0.0;
  CmiPrintf("[CHAN-STATS %d] move held for the closing ack: %ld, mean %.2f ms, max %.2f ms; "
            "attach answered: %ld, mean %.2f ms, max %.2f ms; staged put read: %ld, mean %.2f ms, max %.2f ms\n",
            CkMyPe(), s[0]->n, mean[0], 1e3 * s[0]->max, s[1]->n, mean[1], 1e3 * s[1]->max, s[2]->n, mean[2],
            1e3 * s[2]->max);
  CmiPrintf("[CHAN-STATS %d] batched copies: %ld; batches refused and copied one by one: %ld\n", CkMyPe(),
            chan_stat_batched_copies, chan_stat_refused_batches);
}

// IPC mappings of other processes' allocations, one per process, shared by
// every holder on every PE of the process and reference counted. A handle
// that did not open is kept with base null and no references, so that the
// failure is reported once. The tables of this section are never destroyed,
// so that an endpoint released at exit can still use them.
struct ChanIpcMap { void* base; int refs; };
static std::mutex& chan_ipc_lock = *new std::mutex;
static std::map<std::string, ChanIpcMap>& chan_ipc = *new std::map<std::string, ChanIpcMap>;

CkDeviceChannelEndpoint::CkDeviceChannelEndpoint(const void* ptr_, size_t cnt_)
  : ptr(ptr_), cnt(cnt_) {
  pe = CkMyPe();
  node = CkMyNode();
  phys_node = CmiPhysicalNodeID(CkMyPe());
}

void* CkDeviceChannelEndpoint::view() const {
  if (ipc_open) return ipc_ptr;
  if (!ipc_valid) return nullptr;
  std::string key((const char*)&ipc_handle, sizeof(hapiIpcMemHandle_t));
  std::lock_guard<std::mutex> g(chan_ipc_lock);
  auto it = chan_ipc.find(key);
  void* base = nullptr;
  if (it != chan_ipc.end()) {
    base = it->second.base;
    if (base) it->second.refs++;
  } else {
    if (hapiIpcOpenMemHandle(&base, ipc_handle, hapiIpcMemLazyEnablePeerAccess) != hapiSuccess) {
      (void)hapiGetLastError();
      CmiPrintf("[%d] CkChannel> IPC open of PE %d's buffer failed; RDMA is used for it\n", CkMyPe(), pe);
      base = nullptr;
    }
    chan_ipc[key] = ChanIpcMap{ base, base ? 1 : 0 };
  }
  ipc_open = true;
  ipc_ptr = base ? (char*)base + ipc_offset : nullptr;
  return ipc_ptr;
}

// A channel releases only when none of its copies through the mapping are in
// flight, so the last release can close the mapping at once. A holder that
// cannot tell (CkDyn) asks for a device synchronize before the close.
void CkDeviceChannelEndpoint::releaseView(bool synchronize) const {
  if (!ipc_open) return;
  ipc_open = false;
  void* p = ipc_ptr;
  ipc_ptr = nullptr;
  if (!p) return;
  std::string key((const char*)&ipc_handle, sizeof(hapiIpcMemHandle_t));
  std::lock_guard<std::mutex> g(chan_ipc_lock);
  auto it = chan_ipc.find(key);
  if (it == chan_ipc.end() || --it->second.refs > 0) return;
  if (!channel_exiting) {
    if (synchronize) hapiCheck(hapiDeviceSynchronize());
    hapiCheck(hapiIpcCloseMemHandle(it->second.base));
  }
  chan_ipc.erase(it);
}

void CkDeviceChannelEndpoint::takeView(const CkDeviceChannelEndpoint& o) const {
  CmiAssert(!ipc_open);
  ipc_ptr = o.ipc_ptr; ipc_open = o.ipc_open;
  o.ipc_ptr = nullptr; o.ipc_open = false;
}

int CkDeviceChannelEndpoint::mode() const {
  if (node == CkMyNode()) return 0;
  if (phys_node == CmiPhysicalNodeID(CkMyPe()) && ipc_valid && view() != nullptr) return 1;
  return 2;
}

// Network registrations of opened buffers, one table per process. open() adds
// an entry and close() removes it; the memory is registered the first time a
// transfer needs RDMA, so a run that never needs it (one process, or IPC on
// one host) never registers device memory with the network.
struct ChanReg {
  const void* ptr;
  size_t cnt;              // the length registered (cnt at open())
  int state = 0;           // 0 not yet registered, 1 registered, -1 cannot be registered
  const char* why = "";    // the reason for state -1
  CmiNcpyBuffer ncpy;
};
static std::mutex& chan_reg_lock = *new std::mutex;
static std::map<uint64_t, ChanReg>& chan_reg = *new std::map<uint64_t, ChanReg>;
static std::atomic<uint64_t> chan_next_id{1};

// An id is node (20 bits) | run token (16 bits) | counter (28 bits). The token
// differs between a run and its restart from a checkpoint, so an object
// restored from the checkpoint does not name a buffer opened in the new run.
static uint64_t chanRunToken() {
  static const uint64_t token = ((uint64_t)time(nullptr) ^ ((uint64_t)getpid() << 5)) & 0xffff;
  return token;
}

// Registers r once; called with chan_reg_lock held.
static void chanRegisterLocked(ChanReg& r) {
  if (r.state != 0) return;
  if (r.cnt > (size_t)INT_MAX) {
    r.state = -1;
    r.why = "the buffer is 2 GiB or larger, and the network registration takes an int length";
    return;
  }
  r.ncpy.deviceRdmaOpInfo = nullptr;
  memset(r.ncpy.layerInfo, 0, sizeof(r.ncpy.layerInfo));   // stays zero if nothing is registered
  r.ncpy.init(r.ptr, r.cnt, CMK_BUFFER_REG, CMK_BUFFER_NODEREG);   // released by close()
  // The memory region handle is the first field of the layer information
  // (CmiSetRdmaBufferInfo); the backend leaves it null when it registered nothing.
  void* mr = nullptr;
  memcpy(&mr, r.ncpy.layerInfo + CmiGetRdmaCommonInfoSize(), sizeof(mr));
  if (!r.ncpy.isRegistered || mr == nullptr) {
    r.state = -1;
    r.why = "the network layer did not register the device memory";
    return;
  }
  r.state = 1;
}

void CkDeviceChannelEndpoint::open() {
  if (pe != CkMyPe()) CkAbort("CkChannel: a buffer of PE %d opened on PE %d", pe, CkMyPe());
  if (id != 0) close();
  uintptr_t base = 0;
  if (hapiAllocationBase(ptr, &base) && hapiIpcGetMemHandle(&ipc_handle, (void*)ptr) == hapiSuccess) {
    ipc_offset = (size_t)((uintptr_t)ptr - base);
    ipc_valid = true;
  } else {
    (void)hapiGetLastError();
    ipc_valid = false;
  }
  id = ((uint64_t)CkMyNode() << 44) | (chanRunToken() << 28) | (chan_next_id++ & 0xfffffff);
  rdma_valid = false;
  ChanReg r;
  r.ptr = ptr;
  r.cnt = cnt;
  std::lock_guard<std::mutex> g(chan_reg_lock);
  chan_reg.emplace(id, r);
}

void CkDeviceChannelEndpoint::close() {
  if (id == 0) return;
  if (node == CkMyNode()) {
    std::lock_guard<std::mutex> g(chan_reg_lock);
    auto it = chan_reg.find(id);
    if (it != chan_reg.end()) {
      if (it->second.state == 1 && !channel_exiting) it->second.ncpy.deregisterMem();
      chan_reg.erase(it);
    }
  }
  id = 0;
  rdma_valid = false;
}

bool CkDeviceChannelEndpoint::registration(CmiNcpyBuffer* out, const char** why) const {
  const char* reason = "";
  bool ok = false;
  if (id == 0) reason = "the buffer was not opened";
  else if (node != CkMyNode()) reason = "the buffer belongs to another process";
  else {
    std::lock_guard<std::mutex> g(chan_reg_lock);
    auto it = chan_reg.find(id);
    if (it == chan_reg.end()) reason = "the buffer was closed";
    else {
      chanRegisterLocked(it->second);
      if (it->second.state != 1) reason = it->second.why;
      else if (cnt > it->second.cnt) reason = "the transfer is larger than the buffer at open()";
      else {
        *out = it->second.ncpy;
        out->cnt = cnt;
        out->deviceRdmaOpInfo = nullptr;
        ok = true;
      }
    }
  }
  if (why) *why = reason;
  return ok;
}

void CkDeviceChannelEndpoint::pup(PUP::er& p) {
  p((char*)&ptr, sizeof(ptr));
  p|cnt;
  p|pe;
  p|node;
  p|phys_node;
  p((char*)&ipc_handle, sizeof(ipc_handle));
  p|ipc_offset;
  p|ipc_valid;
  p|id;
  p|rdma_valid;
  if (rdma_valid) p|rdma;
  if (p.isUnpacking()) {
    ipc_ptr = nullptr;
    ipc_open = false;
  }
}

static void chanCheckRdmaUsable() {
  if (CmiUseCopyBasedRDMA)
    CkAbort("CkChannel: a put between PEs on different hosts, or whose IPC handle did not open, is "
            "read with RDMA, but this run moves RDMA data through host memory (the LCW backend, or "
            "+nordma), which cannot read or write device memory");
}

static void chanIssueGet(CmiNcpyBuffer d, CmiNcpyBuffer s, const CkCallback& done) {
  d.deviceRdmaOpInfo = nullptr;
  s.deviceRdmaOpInfo = nullptr;
  CkCallback srcAck(CkCallback::ignore), dstAck(done);
  QdCreate(1);   // matched in CkRdmaDirectAckHandler
  d.rdmaGet(s, sizeof(CkCallback), (char*)&srcAck, (char*)&dstAck);
}

static void endpointAskRegistration(const CkDeviceChannelEndpoint& src, const CmiNcpyBuffer& d, size_t bytes,
                                    const CkCallback& done, bool channel);

// The receiver's read of an announced put into its buffer: a copy within the
// process or through the IPC mapping, or an RDMA get. A pull-mode announce
// carries the source's registration; a staged put's does not, and the reader
// asks the source's process for it, so that a staged put read through IPC is
// never registered. done runs on this PE once the bytes are in place. Nothing
// blocks the PE.
static void chanRead(const CkDeviceChannelEndpoint& dst, const CkDeviceChannelEndpoint& src, size_t bytes,
                     const CkCallback& done) {
  const int m = src.mode();
  if (m == 2) {
    chanCheckRdmaUsable();
    if (src.id == 0)
      CkAbort("CkChannel: PE %d reads a put from PE %d with RDMA, but the source buffer was not opened\n",
              CkMyPe(), src.pe);
    CmiNcpyBuffer d;
    const char* why = "";
    CkDeviceChannelEndpoint dd = dst;
    dd.cnt = bytes;
    if (!dd.registration(&d, &why))
      CkAbort("CkChannel: the receive buffer on PE %d cannot be registered with the network: %s\n",
              CkMyPe(), why);
    if (!src.rdma_valid) {
      endpointAskRegistration(src, d, bytes, done, true);
      return;
    }
    CmiNcpyBuffer s = src.rdma;
    s.cnt = bytes;
    chanIssueGet(d, s, done);
    return;
  }
  const void* from = (m == 0) ? src.ptr : src.view();
  hapiCheck(hapiMemcpyAsync((void*)dst.ptr, from, bytes, hapiMemcpyDefault, hapiStreamPerThread));
  hapiAddCallback(hapiStreamPerThread, done);
}

/****************************** Endpoint transfers (CkDyn) ******************************/
//
// CkDyn's persistent device buffers (ckdyn.C) are endpoints read or written by
// any peer holding the handle, with no channel around them. A get copies a
// peer's buffer into this process's buffer, a put the other way. Across hosts
// (or where the IPC handle does not open) both are RDMA gets: by this PE for a
// get; for a put, by the destination's PE, which then acknowledges, because an
// RDMA put completes at its source before the data is visible at the
// destination. The source's registration is asked of its process the first
// time and kept by id; a channel reading a staged put asks the same way and
// does not keep it. Before an RDMA transfer the local buffer's stream is
// synchronized.

int device_endpoint_reg_req_handler;
int device_endpoint_reg_rep_handler;
int device_endpoint_put_handler;
int device_endpoint_ack_handler;
static int endpoint_verbose = 0;   // +gpupersistverbose

// Other processes' registrations, by endpoint id (under chan_reg_lock).
static std::map<uint64_t, CmiNcpyBuffer>& chan_remote = *new std::map<uint64_t, CmiNcpyBuffer>;

// With +gpupersistverbose: one line per process, operation and mode the first
// time it is used, so that a run states which path it took.
static void endpointAnnounce(const char* what, int mode) {
  if (!endpoint_verbose) return;
  static std::mutex lock;
  static std::map<std::string, int> said;
  {
    std::lock_guard<std::mutex> g(lock);
    std::string key = std::string(what) + (char)('0' + mode);
    if (said.count(key)) return;
    said[key] = 1;
  }
  static const char* names[3] = {
    "copy on the device (one process)",
    "CUDA/HIP IPC between processes on one host",
    "RDMA on registered device memory" };
  CmiPrintf("[%d] CkDyn> persistent %s: %s\n", CkMyPe(), what, names[mode]);
}

// The registration of b, a buffer of this process, for a transfer of bytes.
static CmiNcpyBuffer endpointLocalNcpy(const CkDeviceChannelEndpoint& b, size_t bytes) {
  CkDeviceChannelEndpoint t = b;
  t.cnt = bytes;
  CmiNcpyBuffer n;
  const char* why = "";
  if (!t.registration(&n, &why))
    CkAbort("CkDyn: an RDMA transfer of %zu bytes on PE %d's persistent device buffer cannot use it: %s",
            bytes, b.pe, why);
  return n;
}

// channel: a channel's read of an announced put, whose source is read once,
// so its registration is not kept.
struct EndpointPending { CmiNcpyBuffer d; size_t bytes; int src_pe; CkCallback done; bool channel; };
struct EndpointRegReqMsg {
  char header[CmiMsgHeaderSizeBytes];
  int issuer;
  uint64_t id;
  uint64_t pending;
};
struct EndpointRegRepMsg {
  char header[CmiMsgHeaderSizeBytes];
  uint64_t id;
  uint64_t pending;
  int ok;
  size_t cnt;
  char why[128];
  CmiNcpyBuffer ncpy;
};

static void endpointRdmaGet(const CkDeviceChannelEndpoint& dst, const CkDeviceChannelEndpoint& src, size_t bytes,
                            const CkCallback& done) {
  chanCheckRdmaUsable();
  if (src.id == 0)
    CkAbort("CkDyn: an RDMA transfer from PE %d's persistent device buffer, which was not opened", src.pe);
  CmiNcpyBuffer d = endpointLocalNcpy(dst, bytes);
  CmiNcpyBuffer s;
  bool have = false;
  {
    std::lock_guard<std::mutex> g(chan_reg_lock);
    auto it = chan_remote.find(src.id);
    if (it != chan_remote.end()) { s = it->second; have = true; }
  }
  if (have) {
    if (bytes > s.cnt)
      CkAbort("CkDyn: a transfer of %zu bytes from PE %d's persistent device buffer exceeds the %zu bytes it "
              "had at open()", bytes, src.pe, s.cnt);
    s.cnt = bytes;
    chanIssueGet(d, s, done);
    return;
  }
  endpointAskRegistration(src, d, bytes, done, false);
}

// Asks src's process for src's registration; the get into d is issued when it
// replies.
static void endpointAskRegistration(const CkDeviceChannelEndpoint& src, const CmiNcpyBuffer& d, size_t bytes,
                                    const CkCallback& done, bool channel) {
  if (channel && deviceChannelDebug())
    CmiPrintf("[CHAN-REG-ASK %d] asks PE %d to register the source of a put (%zu bytes)\n", CkMyPe(), src.pe,
              bytes);
  EndpointRegReqMsg* m = (EndpointRegReqMsg*)CmiAlloc(sizeof(EndpointRegReqMsg));
  m->issuer = CkMyPe();
  m->id = src.id;
  m->pending = (uint64_t)(uintptr_t)new EndpointPending{ d, bytes, src.pe, done, channel };
  CmiSetHandler(m, device_endpoint_reg_req_handler);
  QdCreate(1);
  CmiSyncSendAndFree(src.pe, sizeof(EndpointRegReqMsg), (char*)m);
}

// On the source's process: register the buffer if needed and reply.
extern "C" void* device_endpoint_reg_req_bridge(void* arg) {
  EndpointRegReqMsg* m = (EndpointRegReqMsg*)arg;
  QdProcess(1);
  EndpointRegRepMsg* r = (EndpointRegRepMsg*)CmiAlloc(sizeof(EndpointRegRepMsg));
  r->id = m->id;
  r->pending = m->pending;
  r->ok = 0;
  r->cnt = 0;
  r->why[0] = '\0';
  {
    std::lock_guard<std::mutex> g(chan_reg_lock);
    auto it = chan_reg.find(m->id);
    if (it == chan_reg.end()) {
      snprintf(r->why, sizeof(r->why), "the buffer's owner closed it");
    } else {
      chanRegisterLocked(it->second);
      r->cnt = it->second.cnt;
      if (it->second.state == 1) { r->ok = 1; r->ncpy = it->second.ncpy; }
      else snprintf(r->why, sizeof(r->why), "%s", it->second.why);
    }
  }
  CmiSetHandler(r, device_endpoint_reg_rep_handler);
  QdCreate(1);
  CmiSyncSendAndFree(m->issuer, sizeof(EndpointRegRepMsg), (char*)r);
  CmiFree(m);
  return NULL;
}

// On the issuing PE: keep the source's registration (CkDyn) and issue the get.
extern "C" void* device_endpoint_reg_rep_bridge(void* arg) {
  EndpointRegRepMsg* r = (EndpointRegRepMsg*)arg;
  QdProcess(1);
  EndpointPending* p = (EndpointPending*)(uintptr_t)r->pending;
  if (!r->ok && p->channel)
    CkAbort("CkChannel: PE %d reads a put from PE %d with RDMA (another host, or an IPC handle that did not "
            "open), and the source cannot be registered with the network: %s", CkMyPe(), p->src_pe, r->why);
  if (!r->ok)
    CkAbort("CkDyn: a transfer needs RDMA on PE %d's persistent device buffer of %zu bytes, but it cannot be "
            "registered with the network: %s", p->src_pe, r->cnt, r->why);
  CmiNcpyBuffer s = r->ncpy;
  s.deviceRdmaOpInfo = nullptr;
  if (!p->channel) {
    std::lock_guard<std::mutex> g(chan_reg_lock);
    chan_remote[r->id] = s;
  }
  if (p->bytes > s.cnt)
    CkAbort("%s: a transfer of %zu bytes from PE %d's device buffer exceeds the %zu bytes it had at open()",
            p->channel ? "CkChannel" : "CkDyn", p->bytes, p->src_pe, s.cnt);
  s.cnt = p->bytes;
  chanIssueGet(p->d, s, p->done);
  delete p;
  CmiFree(r);
  return NULL;
}

struct EndpointPutMsg {
  char header[CmiMsgHeaderSizeBytes];
  int issuer;
  int len;
  uint64_t rec;     // the issuer's done callback
  size_t bytes;
  CmiNcpyBuffer src;
  // then the pupped destination endpoint
};
struct EndpointAckMsg {
  char header[CmiMsgHeaderSizeBytes];
  uint64_t rec;
};
struct EndpointPutAck { int issuer; uint64_t rec; };

static void endpointPutGot(void* param, void* msg) {
  if (msg) CkFreeMsg(msg);
  EndpointPutAck* a = (EndpointPutAck*)param;
  EndpointAckMsg* m = (EndpointAckMsg*)CmiAlloc(sizeof(EndpointAckMsg));
  m->rec = a->rec;
  CmiSetHandler(m, device_endpoint_ack_handler);
  QdCreate(1);
  CmiSyncSendAndFree(a->issuer, sizeof(EndpointAckMsg), (char*)m);
  delete a;
}

// On the destination's PE: get the source into the destination.
extern "C" void* device_endpoint_put_bridge(void* arg) {
  EndpointPutMsg* m = (EndpointPutMsg*)arg;
  QdProcess(1);
  CkDeviceChannelEndpoint dst;
  PUP::fromMem up((char*)m + sizeof(EndpointPutMsg));
  up | dst;
  CmiNcpyBuffer s = m->src;
  s.cnt = m->bytes;
  chanIssueGet(endpointLocalNcpy(dst, m->bytes), s, CkCallback(endpointPutGot, new EndpointPutAck{ m->issuer, m->rec }));
  CmiFree(m);
  return NULL;
}

// On the issuing PE: the destination has the bytes.
extern "C" void* device_endpoint_ack_bridge(void* arg) {
  EndpointAckMsg* m = (EndpointAckMsg*)arg;
  QdProcess(1);
  CkCallback* done = (CkCallback*)(uintptr_t)m->rec;
  done->send(NULL);
  delete done;
  CmiFree(m);
  return NULL;
}

void CkDeviceEndpointGet(const CkDeviceChannelEndpoint& dst, const CkDeviceChannelEndpoint& src, size_t bytes,
                         hapiStream_t stream, const CkCallback& done) {
  const int m = src.mode();
  endpointAnnounce("get", m);
  if (m == 2) {
    hapiCheck(hapiStreamSynchronize(stream));   // earlier work on the destination is done
    endpointRdmaGet(dst, src, bytes, done);
    return;
  }
  const void* from = (m == 0) ? src.ptr : src.view();
  hapiCheck(hapiMemcpyAsync((void*)dst.ptr, from, bytes, hapiMemcpyDeviceToDevice, stream));
  hapiAddCallback(stream, done);
}

void CkDeviceEndpointPut(const CkDeviceChannelEndpoint& dst, const CkDeviceChannelEndpoint& src, size_t bytes,
                         hapiStream_t stream, const CkCallback& done) {
  const int m = dst.mode();
  endpointAnnounce("put", m);
  if (m == 2) {
    chanCheckRdmaUsable();
    if (dst.id == 0)
      CkAbort("CkDyn: an RDMA transfer into PE %d's persistent device buffer, which was not opened", dst.pe);
    CmiNcpyBuffer s = endpointLocalNcpy(src, bytes);
    hapiCheck(hapiStreamSynchronize(stream));   // the source's data is complete
    CkDeviceChannelEndpoint dcopy = dst;
    PUP::sizer ps;
    ps | dcopy;
    const int len = (int)ps.size();
    EndpointPutMsg* msg = (EndpointPutMsg*)CmiAlloc(sizeof(EndpointPutMsg) + len);
    msg->issuer = CkMyPe();
    msg->len = len;
    msg->rec = (uint64_t)(uintptr_t)new CkCallback(done);
    msg->bytes = bytes;
    msg->src = s;
    PUP::toMem pm((char*)msg + sizeof(EndpointPutMsg));
    pm | dcopy;
    CmiSetHandler(msg, device_endpoint_put_handler);
    QdCreate(1);
    CmiSyncSendAndFree(dst.pe, sizeof(EndpointPutMsg) + len, (char*)msg);
    return;
  }
  void* to = (m == 0) ? (void*)dst.ptr : dst.view();
  hapiCheck(hapiMemcpyAsync(to, src.ptr, bytes, hapiMemcpyDeviceToDevice, stream));
  hapiAddCallback(stream, done);
}

void CkDeviceEndpointForget(const CkDeviceChannelEndpoint& peer) {
  if (peer.node == CkMyNode()) return;
  {
    std::lock_guard<std::mutex> g(chan_reg_lock);
    chan_remote.erase(peer.id);
  }
  peer.releaseView(/*synchronize=*/true);
}

/****************************** Protocol messages and per-PE tables ******************************/

int device_channel_credit_handler;
int device_channel_closing_handler;
int device_channel_closeack_handler;
int device_channel_resolved_handler;
int device_channel_done_handler;
int device_channel_probe_handler;

struct DeviceChannelCredit {
  char core[CmiMsgHeaderSizeBytes];
  uint64_t token;
  uint64_t channel;
  uint64_t seq;
  uint64_t epoch;   // the resolution the credit belongs to
  int dst_pe;       // where it was addressed (a misdelivery is a transport fault, printed at once)
  int src_pe;
};
// Watchdog probe: a sender whose put waits for a credit asks its owner to
// print its own view of the channel.
struct DeviceChannelProbe {
  char core[CmiMsgHeaderSizeBytes];
  uint64_t channel;
  uint64_t token;
  uint64_t epoch;
  uint64_t seq;
  int pe;
  int owner_known;      // the owner element as the copy knows it
  uint64_t owner_id;
  CkGroupID owner_mgr;
};
struct DeviceChannelClosing {
  char core[CmiMsgHeaderSizeBytes];
  uint64_t token;
  uint64_t channel;
  uint64_t generation;
  uint64_t epoch;   // the resolution being closed
  int owner_pe;
  int flags;        // CHAN_CLOSING_*
};
enum {
  CHAN_CLOSING_DESTROYED = 1,   // the owner destroyed the channel: no put may follow
  CHAN_CLOSING_NOACK = 2        // the answer to an attach made after the destroy: nothing to acknowledge
};
struct DeviceChannelCloseAck {
  char core[CmiMsgHeaderSizeBytes];
  uint64_t channel;
  uint64_t token;
  int pe;
  uint64_t last_seq;    // the sender's last put written into the buffer (UINT64_MAX: unknown, the copy had left)
  uint64_t last_bytes;  // its size
};
struct DeviceChannelDone {   // the receiver has read put `seq`: the sender's source is free
  char core[CmiMsgHeaderSizeBytes];
  uint64_t token;
  uint64_t channel;
  uint64_t seq;
};
struct DeviceChannelResolved {
  char core[CmiMsgHeaderSizeBytes];
  uint64_t token;
  uint64_t channel;
  uint64_t generation;
  uint64_t epoch;   // this resolution's number; its credits and closing carry it
  int owner_pe;
  int free;
  uint64_t taken_seq;   // the last put of this sender's in the buffer at the reply (free says whether it is still held)
  int desc_bytes;   // the pup of the receiver's endpoint follows the struct
  int dst_pe;       // addressed to; a misdelivery is printed at once
  int src_pe;
  int credit_pe;    // same-host sender: the owner's shared-memory area and slot for its credits
  int credit_slot;  // (-1: credits are messages)
};

// Each PE's last watchdog tick, by rank: a sibling that stops ticking is
// spinning or blocked, and a stuck PE never reports itself.
static double device_channel_last_tick[2048];
// Set once a PE of this process has held a sender or owner copy. Set where a
// copy enters the tables, not at the tick: a PE that takes its first copy and
// then blocks never ticks again.
static std::atomic<bool> device_channel_held{false};
static inline void deviceChannelMarkHeld() {
  if (!device_channel_held.load(std::memory_order_relaxed))
    device_channel_held.store(true, std::memory_order_relaxed);
}
// Watchdog counters (per PE): what arrived for nobody, or was refused.
static thread_local long device_channel_credits_dropped = 0;
static thread_local DeviceChannelCredit device_channel_last_dropped_credit;
static thread_local long device_channel_credits_refused = 0;
static thread_local char device_channel_last_refused[200];
static thread_local long device_channel_resolved_older = 0;   // resolutions ignored: older than (or equal to) the one held
static thread_local char device_channel_last_resolved_older[200];
static thread_local long device_channel_credits_early = 0;
static thread_local char device_channel_last_early[200];
static thread_local long device_channel_resolved_dropped = 0;
static thread_local char device_channel_last_resolved_dropped[200];
static thread_local long device_channel_closing_acked_blind = 0;
static thread_local char device_channel_last_closing_blind[200];

typedef std::unordered_map<uint64_t, CkChannel*> DeviceChannelTable;
CkpvStaticDeclare(DeviceChannelTable*, device_channel_senders);
CkpvStaticDeclare(DeviceChannelTable*, device_channel_owners);
// Channels destroyed here whose owner object is gone: a late attach or
// announce still learns of the destroy.
CkpvStaticDeclare(std::unordered_set<uint64_t>*, device_channel_destroyed);
CkpvStaticDeclare(uint64_t, device_channel_counter);
// Credits that arrived ahead of the resolution they belong to, by sender
// token: the owner replies to a resolve and releases the buffer afterwards,
// and the two messages can reach the sender in either order. A credit for a
// later epoch than the copy's current one can only be the owner's answer to
// this copy's outstanding resolve, so it is kept and applied when that
// resolution arrives.
struct DeviceChannelEarlyCredit { uint64_t epoch, seq; };
typedef std::unordered_map<uint64_t, std::vector<DeviceChannelEarlyCredit>> DeviceChannelEarlyCredits;
CkpvStaticDeclare(DeviceChannelEarlyCredits*, device_channel_early_credits);
// Staging buffers of puts made while the receiver's channel was closed
// (issueStaged), by (sender token, seq): freed by the receiver's DONE, which
// finds them here even if the sending element's channel copy is gone.
struct DeviceChannelStaged {
  void* buf;
  CkDeviceChannelEndpoint ep;   // the staging buffer as announced (its registration is closed with it)
  CkGroupID holder_mgr;
  CmiUInt8 holder_elem;
  bool holder_known;
  double t0;                    // when the put was staged (CHARM_CHANNEL_STATS)
};
typedef std::map<std::pair<uint64_t, uint64_t>, DeviceChannelStaged> DeviceChannelStagedTable;
CkpvStaticDeclare(DeviceChannelStagedTable*, device_channel_staged);
// The puts a PE issues on one producing stream within one entry method become
// one batched copy with one completion callback (deviceChannelBatchFlush).
// Flushed when the stream changes, when full, when the entry method returns,
// at every scheduler iteration and at idle: a batch never outlives the entry
// method that opened it.
struct DeviceChannelBatchEntry { uint64_t token; uint64_t seq; CkCallback user; CkCallback note; void* note_msg; };
struct DeviceChannelBatch {
  hapiStream_t stream;
  bool in_entry;   // opened inside an element's entry method: CkCallstackPop flushes it; otherwise the scheduler loop does
  std::vector<void*> dsts;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;
  std::vector<DeviceChannelBatchEntry> entries;
};
CkpvStaticDeclare(DeviceChannelBatch*, device_channel_batch);
static const size_t kChanBatchMax = 256;
static thread_local bool device_channel_batch_ready = false;   // this PE's tables exist (CkDeviceChannelInit ran)
static void deviceChannelBatchFlush();
// Channel events handled on this PE (puts, releases, resolves, credits,
// completions): the watchdog reads it every 10 s.
CkpvStaticDeclare(uint64_t, device_channel_progress);
CkpvStaticDeclare(uint64_t, device_channel_progress_seen);
CkpvStaticDeclare(int, device_channel_quiet_ticks);
CkpvStaticDeclare(bool, device_channel_late_init_done);
static inline void deviceChannelProgress() { ++CkpvAccess(device_channel_progress); }
static void deviceChannelLateInit();

// The protocol's control messages: the closing, its ack, the resolution, the
// credit and the DONE. Sent urgent, so that the destination PE runs them ahead
// of its queued work (a send to this same PE would otherwise wait behind its
// whole scheduler queue); no step of the protocol relies on message order.
static inline void chanSendControl(int pe, int size, void* m) {
  CmiSyncSendAndFreeUrgent(pe, size, (char*)m);
}

/****************************** Same host: shared memory ******************************/
//
// A credit or an arrival note between two processes on one host would be a
// message through the network's loopback. Instead every PE of the host owns an
// area in one segment: credit slots the PE grants to same-host senders (a word
// the owner increments at release(), the sender reads), and a ring of arrival
// notes other PEs' completions write and this PE's scheduler-loop poll turns
// into the local event. Cross-host pairs and pairs inside one process keep
// their messages (the latter are a local queue push already).
//
// The segment's pages are zero when created, and zero is the empty state of
// everything in it, so no rendezvous is needed: each process opens-or-creates
// the file, sizes it (idempotent) and maps it. The name carries the host and
// the job step (a step killed mid-way leaves the segment behind with live
// state; the next step must not open it), and is unlinked at exit.
namespace {
constexpr int CHAN_SHM_CREDITS = 8192;    // credit slots per PE area
constexpr int CHAN_SHM_NOTES = 8192;      // note ring entries per PE area
constexpr int CHAN_SHM_NOTE_MARGIN = 512; // tickets producers may hold between the check and the write

struct ChanShmCredit {
  std::atomic<uint64_t> channel;   // 0: free. Owner sets channel+epoch, sender checks both around its read.
  std::atomic<uint64_t> epoch;
  std::atomic<uint64_t> count;     // credits granted under that resolution
};
struct ChanShmNote {
  std::atomic<uint64_t> ready;     // ticket + 1 once the entry is complete
  CkChannelEvent ev;
  alignas(8) char cb[sizeof(CkCallback)];   // the owner's arrival callback, as the sender's copy holds it
};
struct ChanShmArea {
  ChanShmCredit credit[CHAN_SHM_CREDITS];
  std::atomic<uint64_t> note_head;  // producers' ticket counter
  std::atomic<uint64_t> note_tail;  // consumer's progress, published for the producers' overflow check
  std::atomic<uint64_t> credit_qd;  // credits granted to this PE's senders since its last poll (any owner's slots)
  char pad[64];
  ChanShmNote note[CHAN_SHM_NOTES];
};
// The words live in shared memory, so their atomics must be lock-free; 64-bit
// atomics are on x86-64 and aarch64.

ChanShmArea* chan_shm_base = nullptr;   // per process
int chan_shm_areas = 0;                 // PEs on this host
std::string chan_shm_name;
std::once_flag chan_shm_once;

void chanShmUnlink() { if (!chan_shm_name.empty()) shm_unlink(chan_shm_name.c_str()); }

void chanShmMap() {
  const int host = CmiPhysicalNodeID(CkMyPe());
  chan_shm_areas = CmiNumPesOnPhysicalNode(host);
  // Per host and launch: every process of the launch on this host computes it.
  // With no launch id set, the parent's process id, as when the launcher
  // starts every process of the host itself.
  std::string suffix = hapi_map::shmLaunchSuffix(getenv("SLURM_JOB_ID"), getenv("SLURM_STEP_ID"),
                                                 getenv("PMIX_NAMESPACE"), getenv("LCT_PMI_FILE_DIR"));
  if (suffix.empty()) suffix = "-" + std::to_string((long)getppid());
  chan_shm_name = "charm-chan-" + std::to_string(host) + suffix;
  const size_t bytes = sizeof(ChanShmArea) * (size_t)chan_shm_areas;
  int fd = shm_open(chan_shm_name.c_str(), O_CREAT | O_RDWR, S_IRUSR | S_IWUSR);
  if (fd < 0) CkAbort("CkChannel: shm_open(%s) failed: %s\n", chan_shm_name.c_str(), strerror(errno));
  if (ftruncate(fd, (off_t)bytes) != 0) CkAbort("CkChannel: ftruncate(%s, %zu) failed: %s\n", chan_shm_name.c_str(), bytes, strerror(errno));
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) CkAbort("CkChannel: mmap(%s, %zu) failed: %s\n", chan_shm_name.c_str(), bytes, strerror(errno));
  chan_shm_base = (ChanShmArea*)p;
  atexit(chanShmUnlink);
}

inline ChanShmArea& chanShmArea(int node_local_pe) { return chan_shm_base[node_local_pe]; }
inline int chanShmIndexOf(int pe) { return CmiPhysicalRank(pe); }
// A pair that signals through shared memory: same host, different process.
inline bool chanShmPair(int pe) {
  return chan_shm_base != nullptr && CmiPhysicalNodeID(pe) == CmiPhysicalNodeID(CkMyPe()) &&
         CmiNodeOf(pe) != CmiMyNode();
}

// Owner: a free slot in this PE's area, tagged for (channel, epoch), count 0.
int chanShmAllocCredit(uint64_t channel, uint64_t epoch) {
  static thread_local int next = 0;
  ChanShmArea& a = chanShmArea(chanShmIndexOf(CkMyPe()));
  for (int tries = 0; tries < CHAN_SHM_CREDITS; tries++) {
    const int i = next; next = (next + 1) % CHAN_SHM_CREDITS;
    uint64_t zero = 0;
    if (a.credit[i].channel.compare_exchange_strong(zero, channel, std::memory_order_acq_rel)) {
      a.credit[i].count.store(0, std::memory_order_relaxed);
      a.credit[i].epoch.store(epoch, std::memory_order_release);
      return i;
    }
  }
  return -1;   // none free: this resolution's credits go by message
}

// Sender: the credits granted so far under (channel, epoch), or -1 when the
// slot no longer carries that resolution (freed, or reused by another).
long chanShmReadCredit(int area_pe, int slot, uint64_t channel, uint64_t epoch) {
  ChanShmCredit& c = chanShmArea(area_pe).credit[slot];
  const uint64_t ch1 = c.channel.load(std::memory_order_acquire);
  const uint64_t ep1 = c.epoch.load(std::memory_order_acquire);
  const uint64_t n = c.count.load(std::memory_order_acquire);
  const uint64_t ep2 = c.epoch.load(std::memory_order_acquire);
  const uint64_t ch2 = c.channel.load(std::memory_order_acquire);
  if (ch1 != channel || ch2 != channel || ep1 != epoch || ep2 != epoch) return -1;
  return (long)n;
}

// Senders of this PE with a put queued behind a shared-memory credit.
CkpvStaticDeclare(std::vector<CkChannel*>*, device_channel_shm_waiters);

// The note a put's completion writes into the owner PE's ring, or sends as a
// message when the ring is full.
struct DeviceChannelShmNote {
  int area_pe;
  CkChannelEvent ev;
  CkCallback arrived;
};
void deviceChannelShmNoteFn(void* param, void*) {
  auto* d = (DeviceChannelShmNote*)param;
  ChanShmArea& a = chanShmArea(d->area_pe);
  const uint64_t head = a.note_head.load(std::memory_order_relaxed);
  const uint64_t tail = a.note_tail.load(std::memory_order_acquire);
  if (head - tail < (uint64_t)(CHAN_SHM_NOTES - CHAN_SHM_NOTE_MARGIN)) {
    // Work for quiescence until the owner's poll takes it, as the message it
    // replaces would be until handled.
    QdCreate(1);
    const uint64_t ticket = a.note_head.fetch_add(1, std::memory_order_acq_rel);
    ChanShmNote& e = a.note[ticket % CHAN_SHM_NOTES];
    e.ev = d->ev;
    memcpy(e.cb, &d->arrived, sizeof(CkCallback));
    e.ready.store(ticket + 1, std::memory_order_release);
  } else {
    CkDataMsg* note = CkDataMsg::buildNew((int)sizeof(d->ev), &d->ev);
    CkSetRefNum(note, (CMK_REFNUM_TYPE)d->ev.tag);
    d->arrived.send(note);
  }
  delete d;
}

// This PE's scheduler-loop poll: notes other PEs wrote for it, and credits
// its queued puts wait for.
//
// Quiescence. A note is counted created by its writer and processed here when
// taken. A credit is counted created by the owner that grants it and processed
// here at the first poll after (credit_qd), whether or not a put waits for it:
// a put that does is issued in this same call, below, and a credit no put
// waits for is not work. A credit read only at the sender's next put would
// otherwise keep quiescence from ever being reached.
void deviceChannelShmPoll(void*) {
  if (chan_shm_base == nullptr) return;
  ChanShmArea& a = chanShmArea(chanShmIndexOf(CkMyPe()));
  if (a.credit_qd.load(std::memory_order_relaxed) != 0)
    QdProcess((int)a.credit_qd.exchange(0, std::memory_order_acquire));
  uint64_t tail = a.note_tail.load(std::memory_order_relaxed);
  if (tail != a.note_head.load(std::memory_order_acquire)) {
    int taken = 0;
    while (taken < 64) {
      ChanShmNote& e = a.note[tail % CHAN_SHM_NOTES];
      if (e.ready.load(std::memory_order_acquire) != tail + 1) break;   // not written yet
      CkChannelEvent ev = e.ev;
      CkCallback cb;
      memcpy(&cb, e.cb, sizeof(CkCallback));
      tail++;
      a.note_tail.store(tail, std::memory_order_release);
      CkDataMsg* note = CkDataMsg::buildNew((int)sizeof(ev), &ev);
      CkSetRefNum(note, (CMK_REFNUM_TYPE)ev.tag);
      cb.send(note);
      taken++;
    }
    if (taken > 0) QdProcess(taken);
  }
  std::vector<CkChannel*>& w = *CkpvAccess(device_channel_shm_waiters);
  if (w.empty()) return;
  // pollShmCredit may issue the queued put, and issue() unlists the copy
  // (swap with the back, pop): walk a copy, then drop what no longer waits.
  std::vector<CkChannel*> walk(w);
  for (CkChannel* c : walk) c->pollShmCredit();
  for (size_t i = 0; i < w.size();) {
    if (!w[i]->putQueued()) { w[i] = w.back(); w.pop_back(); } else i++;
  }
}
void deviceChannelShmUnlist(CkChannel* c) {
  std::vector<CkChannel*>& w = *CkpvAccess(device_channel_shm_waiters);
  for (size_t i = 0; i < w.size(); i++) if (w[i] == c) { w[i] = w.back(); w.pop_back(); return; }
}
}  // namespace

/****************************** Watchdog ******************************/

// While the watchdog scans, describeStall tallies into this instead of
// printing every stuck copy (a PE can hold thousands).
struct DeviceChannelWatchTally {
  int s_inflight = 0, s_pending = 0, s_resolving = 0, s_closeack = 0;
  int o_waiting = 0, o_closing = 0, o_pulls = 0, shown = 0;
};
static thread_local DeviceChannelWatchTally* device_channel_watch_tally = nullptr;
static CkChannel* deviceChannelOwner(uint64_t channel);
struct DeviceChannelProbeCtx { int pe; uint64_t token, epoch, seq; };
static thread_local DeviceChannelProbeCtx* device_channel_probe_ctx = nullptr;

extern "C" void* device_channel_probe_bridge(void* arg) {
  QdProcess(1);
  auto* m = (DeviceChannelProbe*)arg;
  DeviceChannelProbeCtx ctx{m->pe, m->token, m->epoch, m->seq};
  device_channel_probe_ctx = &ctx;
  CkChannel* c = deviceChannelOwner(m->channel);
  if (c) c->describeStall("owner");
  int copies = 0;
  for (auto& kv : *CkpvAccess(device_channel_senders))
    if (kv.second->id() == m->channel) { copies++; kv.second->describeStall("sender-copy"); }
  device_channel_probe_ctx = nullptr;
  if (!c) {
    CmiPrintf("[CHAN-PROBE %d] channel %llx asked by pe %d token %llx: no owner registered here (%d sender copies of it here)\n",
              CkMyPe(), (unsigned long long)m->channel, m->pe, (unsigned long long)m->token, copies);
    if (m->owner_known) {
      CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(m->owner_mgr);
      CkLocRec* rec = mgr ? mgr->localRecord(m->owner_id) : NULL;
      CmiPrintf("[CHAN-PROBE %d] the owner element %llu is %s\n", CkMyPe(), (unsigned long long)m->owner_id,
                rec ? "here, but its channel is not registered: arrived without reopen, or packed and not yet gone"
                    : "not on this PE either");
    }
  }
  CmiFree(m);
  return NULL;
}

// Always armed, silent while channels move: after two 10 s ticks without a
// channel event on this PE, the copies that are waiting on something are
// described -- a summary and a few examples -- and again once a minute. A
// process none of whose PEs has held a channel copy prints nothing; in one
// that has, a sibling running one entry method for over 25 s is reported.
static void deviceChannelWatch(void*) {
  const double wall = CkWallTimer();
  if (CkMyRank() < 2048) device_channel_last_tick[CkMyRank()] = wall;
  const uint64_t now = CkpvAccess(device_channel_progress);
  if (now != CkpvAccess(device_channel_progress_seen)) {
    CkpvAccess(device_channel_progress_seen) = now;
    CkpvAccess(device_channel_quiet_ticks) = 0;
    return;
  }
  const int q = ++CkpvAccess(device_channel_quiet_ticks);
  if (q < 2 || (q - 2) % 6 != 0) return;
  if (!device_channel_held.load(std::memory_order_relaxed)) return;
  for (int r = 0; r < CkMyNodeSize() && r < 2048; r++) {
    const double t = device_channel_last_tick[r];
    if (r != CkMyRank() && t > 0.0 && wall - t > 25.0)
      CmiPrintf("[CHAN-WATCH %d] PE %d (rank %d of this process) has not run its watchdog for %.0f s: spinning or blocked\n",
                CkMyPe(), CkNodeFirst(CkMyNode()) + r, r, wall - t);
  }
  DeviceChannelWatchTally t;
  device_channel_watch_tally = &t;
  for (auto& kv : *CkpvAccess(device_channel_senders)) kv.second->describeStall("sender");
  for (auto& kv : *CkpvAccess(device_channel_owners)) kv.second->describeStall("owner");
  device_channel_watch_tally = nullptr;
  if (device_channel_credits_refused > 0)
    CmiPrintf("[CHAN-WATCH %d] credits refused by a copy here: %ld (last: %s)\n", CkMyPe(),
              device_channel_credits_refused, device_channel_last_refused);
  if (device_channel_resolved_older > 0)
    CmiPrintf("[CHAN-WATCH %d] resolutions ignored here as older than the one held: %ld (last: %s)\n", CkMyPe(),
              device_channel_resolved_older, device_channel_last_resolved_older);
  if (device_channel_credits_early > 0)
    CmiPrintf("[CHAN-WATCH %d] credits kept ahead of their resolution here: %ld, %zu still held (last: %s)\n", CkMyPe(),
              device_channel_credits_early, CkpvAccess(device_channel_early_credits)->size(), device_channel_last_early);
  if (device_channel_resolved_dropped > 0)
    CmiPrintf("[CHAN-WATCH %d] resolutions that found no sender copy here: %ld (last: %s)\n", CkMyPe(),
              device_channel_resolved_dropped, device_channel_last_resolved_dropped);
  if (device_channel_closing_acked_blind > 0)
    CmiPrintf("[CHAN-WATCH %d] closings acked for a copy no longer here: %ld (last: %s)\n", CkMyPe(),
              device_channel_closing_acked_blind, device_channel_last_closing_blind);
  if (device_channel_credits_dropped > 0) {
    const DeviceChannelCredit& d = device_channel_last_dropped_credit;
    CmiPrintf("[CHAN-WATCH %d] credits that found no sender copy here: %ld (last: channel %llx token %llx seq %llu epoch %llu from pe %d)\n",
              CkMyPe(), device_channel_credits_dropped, (unsigned long long)d.channel, (unsigned long long)d.token,
              (unsigned long long)d.seq, (unsigned long long)d.epoch, d.src_pe);
  }
  if (t.s_inflight + t.s_pending + t.s_resolving + t.s_closeack + t.o_waiting + t.o_closing + t.o_pulls == 0) return;
  CmiPrintf("[CHAN-WATCH %d] no channel event for %d s (%llu handled): senders in_flight %d, pending %d, "
            "resolving %d, close_ack_due %d; owners holding resolves %d, closing %d, announces queued %d "
            "(%zu senders, %zu owners here)\n",
            CkMyPe(), q * 10, (unsigned long long)now, t.s_inflight, t.s_pending, t.s_resolving, t.s_closeack,
            t.o_waiting, t.o_closing, t.o_pulls, CkpvAccess(device_channel_senders)->size(),
            CkpvAccess(device_channel_owners)->size());
}

static void deviceChannelStallScan(void*) {
  for (auto& kv : *CkpvAccess(device_channel_senders)) kv.second->describeStall("sender");
  for (auto& kv : *CkpvAccess(device_channel_owners)) kv.second->describeStall("owner");
}

static void deviceChannelBatchPoll(void*) { deviceChannelBatchFlush(); }

// The channels with an end on this PE (sender or owner tables); a step
// postpones a rescale request while it is not 0 on some PE.
int CkDeviceChannelCount() {
  if (!CkpvInitialized(device_channel_senders) || CkpvAccess(device_channel_senders) == nullptr) return 0;
  return (int)(CkpvAccess(device_channel_senders)->size() + CkpvAccess(device_channel_owners)->size());
}

void CkDeviceChannelInit(char** argv) {
  if (CmiGetArgFlagDesc(argv, "+gpupersistverbose",
                        "print the mode of CkDyn's persistent device transfers, once per process and mode"))
    endpoint_verbose = 1;
  CkpvInitialize(DeviceChannelTable*, device_channel_senders);
  CkpvAccess(device_channel_senders) = new DeviceChannelTable();
  CkpvInitialize(DeviceChannelTable*, device_channel_owners);
  CkpvAccess(device_channel_owners) = new DeviceChannelTable();
  CkpvInitialize(std::unordered_set<uint64_t>*, device_channel_destroyed);
  CkpvAccess(device_channel_destroyed) = new std::unordered_set<uint64_t>();
  CkpvInitialize(uint64_t, device_channel_counter);
  CkpvAccess(device_channel_counter) = 0;
  CkpvInitialize(DeviceChannelEarlyCredits*, device_channel_early_credits);
  CkpvAccess(device_channel_early_credits) = new DeviceChannelEarlyCredits();
  CkpvInitialize(DeviceChannelStagedTable*, device_channel_staged);
  CkpvAccess(device_channel_staged) = new DeviceChannelStagedTable();
  CkpvInitialize(DeviceChannelBatch*, device_channel_batch);
  CkpvAccess(device_channel_batch) = nullptr;
  device_channel_batch_ready = true;
  CcdCallOnConditionKeep(CcdSCHEDLOOP, deviceChannelBatchPoll, NULL);
  CcdCallOnConditionKeep(CcdPROCESSOR_BEGIN_IDLE, deviceChannelBatchPoll, NULL);
  CcdCallOnConditionKeep(CcdPROCESSOR_STILL_IDLE, deviceChannelBatchPoll, NULL);
  CkpvInitialize(uint64_t, device_channel_progress);
  CkpvAccess(device_channel_progress) = 0;
  CkpvInitialize(uint64_t, device_channel_progress_seen);
  CkpvAccess(device_channel_progress_seen) = 0;
  CkpvInitialize(int, device_channel_quiet_ticks);
  CkpvAccess(device_channel_quiet_ticks) = 0;
  if (deviceChannelDebug()) CcdCallOnConditionKeep(CcdPERIODIC_10seconds, deviceChannelStallScan, NULL);
  CcdCallOnConditionKeep(CcdPERIODIC_10seconds, deviceChannelWatch, NULL);
  CkpvInitialize(std::vector<CkChannel*>*, device_channel_shm_waiters);
  CkpvAccess(device_channel_shm_waiters) = new std::vector<CkChannel*>();
  CkpvInitialize(bool, device_channel_late_init_done);
  CkpvAccess(device_channel_late_init_done) = false;
  // The host topology (which PEs share a host) is computed after this runs
  // (init.C: CmiInitCPUTopology comes later), so the shared-memory segment and
  // its poll wait for the first use: deviceChannelLateInit. Run before the
  // topology, "same host" would silently mean "same process".
}

// Per PE, at the first channel use, once the host topology is known: the
// shared-memory segment and its poll when several processes share this host.
static void deviceChannelLateInit() {
  if (CkpvAccess(device_channel_late_init_done)) return;
  CkpvAccess(device_channel_late_init_done) = true;
  const int host = CmiPhysicalNodeID(CkMyPe());
  if (CmiNumPesOnPhysicalNode(host) > CkMyNodeSize()) {
    std::call_once(chan_shm_once, chanShmMap);
    CcdCallOnConditionKeep(CcdSCHEDLOOP, deviceChannelShmPoll, NULL);
  }
}

// Unique on this PE and distinct from every other PE's: channel ids and sender
// tokens both come from it.
static uint64_t deviceChannelToken() {
  return ((uint64_t)CkMyPe() << 40) | (++CkpvAccess(device_channel_counter));
}

// A sender's copy is bound to the PE whose table holds its token (that of its
// first put or attach): the credits, closings and DONEs for it are handled
// there, on counters that are not atomic. Called by put, attach, a copy, and
// an assignment over or destruction of the copy (retire): it detects a use on
// another PE after the binding. Two first uses of a fresh copy on two PEs at
// the same time are not detected; the token is not claimed atomically.
static inline void chanCheckSenderPe(uint64_t token, uint64_t channel, const char* call) {
  const int bound = (int)(token >> 40);
  if (token != 0 && bound != CkMyPe())
    CkAbort("CkChannel::%s: channel %llx's sending copy is bound to PE %d, where its first put or attach ran, "
            "but is used on PE %d; a nodegroup's entry methods run on any PE of the process, so a nodegroup "
            "sender must make every put on a channel from one PE, and assign over or destroy its copy only there\n",
            call, (unsigned long long)channel, bound, CkMyPe());
}

static CkChannel* deviceChannelSender(uint64_t token) {
  DeviceChannelTable& tab = *CkpvAccess(device_channel_senders);
  auto it = tab.find(token);
  return it == tab.end() ? NULL : it->second;
}

static CkChannel* deviceChannelOwner(uint64_t channel) {
  DeviceChannelTable& tab = *CkpvAccess(device_channel_owners);
  auto it = tab.find(channel);
  return it == tab.end() ? NULL : it->second;
}

// A protocol message: allocated, addressed to its handler, counted for
// quiescence (the handler releases the count).
template <class M>
static M* deviceChannelMsg(int handler, size_t extra = 0) {
  M* m = (M*)CmiAlloc(sizeof(M) + extra);
  CmiEnforce(m);
  CmiSetHandler(m, handler);
  QdCreate(1);
  return m;
}

/****************************** Converse handlers ******************************/

extern "C" void* device_channel_credit_bridge(void* arg) {
  QdProcess(1);
  auto* m = (DeviceChannelCredit*)arg;
  if (m->dst_pe != CkMyPe())
    CmiPrintf("[CHAN-MISDELIVERED %d] credit for channel %llx token %llx epoch %llu from pe %d was addressed to pe %d\n",
              CkMyPe(), (unsigned long long)m->channel, (unsigned long long)m->token, (unsigned long long)m->epoch,
              m->src_pe, m->dst_pe);
  CkChannel* c = deviceChannelSender(m->token);
  // A copy that left this PE re-resolves before its next put and learns the
  // buffer's state then, so a credit that finds nobody is simply dropped.
  if (c) c->onCredit(m->seq, m->epoch);
  else { device_channel_credits_dropped++; device_channel_last_dropped_credit = *m; }
  CmiFree(m);
  return NULL;
}

extern "C" void* device_channel_closing_bridge(void* arg) {
  QdProcess(1);
  auto* m = (DeviceChannelClosing*)arg;
  CkChannel* c = deviceChannelSender(m->token);
  if (c) {
    c->onClosing(m->generation, m->owner_pe, m->epoch, m->flags);
  } else if (!(m->flags & CHAN_CLOSING_NOACK)) {
    // The holder left this PE (its chare migrated or died), so nothing of it is
    // in flight from here: acknowledge for it, or the receiver never moves.
    auto* a = deviceChannelMsg<DeviceChannelCloseAck>(device_channel_closeack_handler);
    a->channel = m->channel;
    a->token = m->token;
    a->pe = CkMyPe();
    a->last_seq = UINT64_MAX;   // nobody here knows what that copy last put
    a->last_bytes = 0;
    chanSendControl(m->owner_pe, sizeof(DeviceChannelCloseAck), a);
    device_channel_closing_acked_blind++;
    snprintf(device_channel_last_closing_blind, sizeof(device_channel_last_closing_blind),
             "channel %llx token %llx epoch %llu gen %llu from pe %d",
             (unsigned long long)m->channel, (unsigned long long)m->token, (unsigned long long)m->epoch,
             (unsigned long long)m->generation, m->owner_pe);
  }
  CmiFree(m);
  return NULL;
}

extern "C" void* device_channel_closeack_bridge(void* arg) {
  QdProcess(1);
  auto* m = (DeviceChannelCloseAck*)arg;
  CkChannel* c = deviceChannelOwner(m->channel);
  if (c) c->onCloseAck(m->pe, m->token, m->last_seq, m->last_bytes);
  CmiFree(m);
  return NULL;
}

extern "C" void* device_channel_done_bridge(void* arg) {
  QdProcess(1);
  auto* m = (DeviceChannelDone*)arg;
  DeviceChannelStagedTable& st = *CkpvAccess(device_channel_staged);
  auto it = st.find(std::make_pair(m->token, m->seq));
  if (it != st.end()) {
    // A staged put was read: its buffer goes back, the sending element is no
    // longer held by it, and its channel copy (if still here) rebalances.
    DeviceChannelStaged d = it->second;
    st.erase(it);
    chan_stat_staged.add(CkWallTimer() - d.t0);
    d.ep.close();
    if (d.buf) CkDeviceFree(d.buf);
    if (d.holder_known) {
      CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(d.holder_mgr);
      CkLocRec* rec = mgr ? mgr->localRecord(d.holder_elem) : NULL;
      if (rec) rec->noteMigrationRelease();
    }
    CkChannel* c = deviceChannelSender(m->token);
    if (c) c->onStagedDone(m->seq);
  } else {
    CkChannel* c = deviceChannelSender(m->token);
    if (c) c->onDone(m->seq);
  }
  CmiFree(m);
  return NULL;
}

// The options of a control event (a resolve, an announce): expedited to the
// element's ckDeviceChannelControl ([expedited]; forwards keep it), none when
// `control` is the application's `arrived`.
static int chanControlOpts(const CkCallback& control) {
  return (control.type == CkCallback::sendArray &&
          control.d.array.ep == CkIndex_ArrayElement::idx_ckDeviceChannelControl_CkMessage())
             ? CK_MSG_EXPEDITED
             : 0;
}

// The announce of a put, sent once the source is complete on the sender's stream.
struct DeviceChannelAnnounce { CkCallback to; CkDataMsg* msg; };
static void deviceChannelAnnounceReadyFn(void* param, void*) {
  auto* a = (DeviceChannelAnnounce*)param;
  a->to.send(a->msg, chanControlOpts(a->to));
  delete a;
}
// The receiver's read of an announced put completed (runs on the receiver PE).
struct DeviceChannelPulled { uint64_t channel; };
static void deviceChannelPulledFn(void* param, void* msg) {
  if (msg) CkFreeMsg(msg);
  auto* d = (DeviceChannelPulled*)param;
  CkChannel* c = deviceChannelOwner(d->channel);
  if (c) c->onPulled();
  else CmiPrintf("[CHAN %d] a read completed for channel %llx, which is no longer open here\n", CkMyPe(), (unsigned long long)d->channel);
  delete d;
}

extern "C" void* device_channel_resolved_bridge(void* arg) {
  QdProcess(1);
  auto* m = (DeviceChannelResolved*)arg;
  if (m->dst_pe != CkMyPe())
    CmiPrintf("[CHAN-MISDELIVERED %d] resolution %llu of channel %llx token %llx from pe %d was addressed to pe %d\n",
              CkMyPe(), (unsigned long long)m->epoch, (unsigned long long)m->channel, (unsigned long long)m->token,
              m->src_pe, m->dst_pe);
  CkChannel* c = deviceChannelSender(m->token);
  if (c) {
    CkDeviceChannelEndpoint ep;
    PUP::fromMem p((char*)m + sizeof(DeviceChannelResolved));
    p | ep;
    c->onResolved(ep, m->generation, m->owner_pe, m->free != 0, m->epoch, m->credit_pe, m->credit_slot,
                  m->taken_seq);
  } else {
    device_channel_resolved_dropped++;
    snprintf(device_channel_last_resolved_dropped, sizeof(device_channel_last_resolved_dropped),
             "channel %llx token %llx epoch %llu gen %llu free %d from pe %d",
             (unsigned long long)m->channel, (unsigned long long)m->token, (unsigned long long)m->epoch,
             (unsigned long long)m->generation, (int)m->free, m->src_pe);
    if (deviceChannelDebug())
      CmiPrintf("[CHAN-DROP %d] resolution with no sender copy here: %s\n", CkMyPe(), device_channel_last_resolved_dropped);
  }
  CmiFree(m);
  return NULL;
}

// A put's bytes on the sending element's edge to the receiver, for the
// balancers' communication graph (what CkArray::recordSend does for a
// message). The destination key is the OWNER's location manager and element:
// keyed with the sender's manager, a put names an unrelated element of the
// sender's array that happens to share the id.
static void deviceChannelRecordSend(CkLocRec* rec, size_t bytes, int dest_pe, bool owner_known,
                                    CkGroupID owner_mgr, CmiUInt8 dest_elem) {
#if CMK_LBDB_ON
  if (rec == NULL || !owner_known) return;
  CkLocMgr* ownerMgr = (CkLocMgr*)CkLocalBranch(owner_mgr);
  if (ownerMgr == NULL || ownerMgr->getLBMgr() == NULL || !ownerMgr->getLBMgr()->CollectingCommStats()) return;
  ownerMgr->getLBMgr()->Send(ownerMgr->getOMHandle(), ownerMgr->lbObjID(dest_elem), (unsigned int)bytes, dest_pe, 1);
#endif
}

// Sender-side completion of a put: the source may be reused. Runs on the
// sender's PE. The copy is found by token, never by pointer: it may have been
// assigned elsewhere since.
struct DeviceChannelSrcDone {
  uint64_t token;
  uint64_t seq;
  CkCallback user;
};

static void deviceChannelSrcDoneFn(void* param, void* msg) {
  auto* d = (DeviceChannelSrcDone*)param;
  CkChannel* c = deviceChannelSender(d->token);
  if (c) c->onSrcDone(d->seq);
  if (d->user.type != CkCallback::ignore) d->user.send(msg);
  delete d;
}

/****************************** Batched copies ******************************/
//
// One copy and one completion flag per put cost the copy engine more than the
// zero-copy path's batched landings (leanmd: 41 ms per 2.5 s step on the GPU
// that set the step). The puts a PE issues on one producing stream within one
// entry method are one batched copy on that stream with one completion
// callback, which delivers every put's note and source-done.
static void deviceChannelBatchDoneFn(void* param, void* msg) {
  auto* b = (DeviceChannelBatch*)param;
  for (const DeviceChannelBatchEntry& e : b->entries) {
    CkChannel* c = deviceChannelSender(e.token);
    if (c) c->onSrcDone(e.seq);
    if (e.user.type != CkCallback::ignore) e.user.send(msg);
    e.note.send(e.note_msg);
  }
  delete b;
}

static void deviceChannelBatchFlush() {
  DeviceChannelBatch*& cur = CkpvAccess(device_channel_batch);
  if (cur == nullptr) return;
  DeviceChannelBatch* b = cur;
  cur = nullptr;
  const size_t n = b->entries.size();
  hapiStream_t st = b->stream;
  if (n < 2 || hapiMemcpyBatchAsync(b->dsts.data(), b->srcs.data(), b->sizes.data(), n, st) != hapiSuccess) {
    if (n >= 2) chan_stat_refused_batches++;
    // hapiMemcpyDefault: a destination may sit on another device (a peer's
    // buffer through its IPC mapping, or a receiver on another GPU).
    for (size_t i = 0; i < n; i++)
      hapiCheck(hapiMemcpyAsync(b->dsts[i], b->srcs[i], b->sizes[i], hapiMemcpyDefault, st));
  } else {
    chan_stat_batched_copies += (long)n;
  }
  hapiAddCallback(st, CkCallback(deviceChannelBatchDoneFn, (void*)b));
}

static void deviceChannelBatchAdd(hapiStream_t stream, void* dst, const void* src, size_t bytes,
                                  const DeviceChannelBatchEntry& e) {
  DeviceChannelBatch*& cur = CkpvAccess(device_channel_batch);
  if (cur != nullptr && cur->stream != stream) deviceChannelBatchFlush();   // one producing stream per batch
  if (cur == nullptr) {
    cur = new DeviceChannelBatch;
    cur->stream = stream;
    cur->in_entry = (chanActiveRec() != NULL);
    cur->dsts.reserve(16); cur->srcs.reserve(16); cur->sizes.reserve(16); cur->entries.reserve(16);
  }
  cur->dsts.push_back(dst);
  cur->srcs.push_back(src);
  cur->sizes.push_back(bytes);
  cur->entries.push_back(e);
  if (cur->entries.size() >= kChanBatchMax) deviceChannelBatchFlush();
}

// From CkCallstackPop: the batch's copies are launched while the element that
// made the puts is still the running object, so per-object device load
// accounting keeps them. Only a batch opened inside an element's entry method:
// one opened from a Converse handler (a credit or a resolution issuing a
// queued put) goes out from the scheduler loop.
void CkDeviceChannelBatchFlush() {
  if (!device_channel_batch_ready) return;
  DeviceChannelBatch* cur = CkpvAccess(device_channel_batch);
  if (cur != nullptr && cur->in_entry) deviceChannelBatchFlush();
}

/****************************** CkChannel ******************************/

CkChannel::CkChannel()
  : arrived(CkCallback(CkCallback::ignore)), control(CkCallback(CkCallback::ignore)),
    channel_id(0), generation(0), cap(0),
    is_owner(false), owner_id(0), owner_known(false), busy(false), taken_seq(0),
    credit_slot_pe(-1), credit_slot(-1), credit_shm_pe(-1), credit_shm_slot(-1), credits_seen(0), shm_waiting(false),
    landed_unseen(0), landed_seq(0), last_put_bytes(0), last_direct_seq(0), sender_pe(-1), sender_token(0),
    sender_known(false), sender_mgr(0), sender_elem(0), closing_gen(0), closing_sent(false), sender_closed(false), pulling(false),
    resolved_during_closing(false), epoch(0), closing_rec(NULL), have_last(false),
    resolved(false), resolving(false), send_seq(0), credits(0), uncredited(0), pull_mode(false), tier(0),
    closed_epoch(0), in_flight(0), staged_outstanding(0), acct_seq(0), occupant_credit_due(false),
    close_ack_due(false), close_ack_pe(-1), my_token(0), sender_rec(NULL), holder_elem(0), holder_known(false),
    unanswered(0), request_held(false),
    destroying(false), destroyed(false), destroy_hold(false), self_owned(false), closing_held(false),
    destroy_cb(CkCallback::ignore), closing_t0(0.0), resolve_t0(0.0), src_ep_last(0) {
  pending.valid = false;
  memset(&last, 0, sizeof(last));
  memset(&pull_ev, 0, sizeof(pull_ev));
}

// The program's promise at a quiet step (cell M147 quietCkChannel), checked in
// error-checking builds on the calling PE.
static void chanCheckNotQuiet(const char* call) {
#if CMK_ERROR_CHECKING && CMK_LBDB_ON
  const LBManager* m = LBManager::Object();
  if (m != nullptr && m->quietStepInFlight())
    CkAbort("%s: called on PE %d during a quiet step [combo M147]: from CkStartQuietStep until its done callback, "
            "no object puts into, attaches to, releases, constructs or destroys a channel, an array element's "
            "ckAboutToMigrate, pup and ckJustMigrated included (reopen and arriving in the receiver's pup are "
            "allowed). Make the call before CkStartQuietStep, or from done on\n",
            call, CkMyPe());
#else
  (void)call;
#endif
}

// A delivery to ckDeviceChannelControl during the PE's quiet step: a sender's
// lookup (RESOLVE) passes; an announced put was still in flight at the call.
bool CkDeviceChannelQuietEntry(int epIdx, void* msg, const char* elt) {
  if (epIdx != CkIndex_ArrayElement::idx_ckDeviceChannelControl_CkMessage()) return false;
  CkDataMsg* m = (CkDataMsg*)msg;
  CkChannelEvent ev;
  if (m->getLength() < (int)sizeof(ev)) return true;   // CkDeviceChannelControl aborts on it
  memcpy(&ev, m->getData(), sizeof(ev));
  if (ev.kind == CkChannelEvent::ANNOUNCE)
    CkAbort("CkPut: put %llu of PE %d into channel %llx of array element %s reached PE %d during a quiet step "
            "[combo M147]: the put was still in flight at CkStartQuietStep. Call CkStartQuietStep only after "
            "every put has landed (its receiver took the arrived event and released it, and its done callback "
            "ran)\n",
            (unsigned long long)ev.seq, ev.sender_pe, (unsigned long long)ev.channel, elt, CkMyPe());
  return ev.kind == CkChannelEvent::RESOLVE;
}

CkChannel::CkChannel(void* dst_, size_t capacity, CkMem kind, int device, const CkCallback& arrived_)
  : CkChannel() {
  chanCheckNotQuiet("CkChannel (constructor)");
  if (kind != CkMem::Device) {
    CkAbort("CkChannel: only device memory (CkMem::Device) is implemented\n");
  }
  const int on = hapiPointerDevice(dst_);
  if (on < 0) CkAbort("CkChannel: the buffer %p is not device memory\n", dst_);
  if (on != device) CkAbort("CkChannel: the buffer %p is on device %d, not on device %d\n", dst_, on, device);
  dst = CkDeviceChannelEndpoint(dst_, capacity);
  arrived = arrived_;
  cap = capacity;
  open();
}

// A copy takes over the original's table entries, its ownership of the
// receive buffer, and the runtime resources it holds (IPC views, registered
// sources): the usual shape is `peer = param;` in an entry method, after which
// the parameter dies.
void CkChannel::takeOver(const CkChannel& c) {
  CkChannel& o = const_cast<CkChannel&>(c);
  chanCheckSenderPe(o.my_token, o.channel_id, "copy");   // the token's table entry is on its own PE
  memcpy(hist, o.hist, sizeof(hist)); hist_n = o.hist_n;
  if (o.my_token != 0) { (*CkpvAccess(device_channel_senders))[o.my_token] = this; deviceChannelMarkHeld(); }
  if (o.channel_id != 0) {
    // The owners table also lists a destroyed owner (late events find it) and
    // an owner that arrived and is not reopened yet.
    DeviceChannelTable& owners = *CkpvAccess(device_channel_owners);
    auto it = owners.find(o.channel_id);
    if (it != owners.end() && it->second == &o) it->second = this;
  }
  // A teardown in progress moves with the ownership.
  o.destroying = false; o.destroy_hold = false; o.closing_held = false;
  o.destroy_cb = CkCallback(CkCallback::ignore);
  o.is_owner = false;
  dst.takeView(o.dst);
  pull_src.takeView(o.pull_src);
  src_ep = o.src_ep; o.src_ep = CkDeviceChannelEndpoint();
  retired_srcs.swap(o.retired_srcs);
  for (CkDeviceChannelEndpoint& v : o.stale_views) {
    stale_views.push_back(v);
    stale_views.back().takeView(v);
  }
  o.stale_views.clear();
  // A put queued for a shared-memory credit is polled on this copy.
  if (o.shm_waiting) {
    deviceChannelShmUnlist(&o);
    o.shm_waiting = false;
    if (pending.valid && !shm_waiting) {
      shm_waiting = true;
      CkpvAccess(device_channel_shm_waiters)->push_back(this);
    }
  }
  // The original is left holding nothing. A put on it would otherwise go out
  // with this copy's token, so that its credit, DONE and closing reached this
  // copy while the original's own count of puts in flight never came down.
  // Every call on it but the queries aborts (checkLive); its destructor and
  // pup touch nothing of this copy's.
  moved_from = o.moved_from;
  if (o.channel_id != 0) o.moved_from = o.channel_id;
  o.channel_id = 0; o.my_token = 0;
  o.resolved = o.resolving = false;
  o.credits = 0; o.uncredited = 0; o.in_flight = 0; o.staged_outstanding = 0;
  o.pending.valid = false;
  o.done_cbs.clear(); o.direct_issued.clear(); o.dones_seen.clear();
  o.close_ack_due = false; o.sender_rec = NULL; o.holder_known = false;
  o.unanswered = 0; o.request_held = false;   // the request hold, if any, is this copy's now
  o.busy = false; o.have_last = false; o.waiting.clear(); o.pulls.clear(); o.pulling = false;
  o.closing_rec = NULL; o.closing_gen = 0; o.closing_sent = false;
}

void CkChannel::checkLive(const char* call) const {
  if (moved_from != 0) {
    CkAbort("CkChannel::%s: this object was copied, and the copy holds channel %llx now (a copy takes "
            "over the original's registrations); call it on the copy\n", call,
            (unsigned long long)moved_from);
  }
}

CkChannel::CkChannel(const CkChannel& o)
  : dst(o.dst), arrived(o.arrived), control(o.control), channel_id(o.channel_id), generation(o.generation),
    cap(o.cap), is_owner(o.is_owner), owner_id(o.owner_id), owner_known(o.owner_known), owner_mgr(o.owner_mgr),
    busy(o.busy), taken_seq(o.taken_seq),
    credit_slot_pe(o.credit_slot_pe), credit_slot(o.credit_slot), credit_shm_pe(o.credit_shm_pe),
    credit_shm_slot(o.credit_shm_slot), credits_seen(o.credits_seen), shm_waiting(false),
    landed_unseen(o.landed_unseen), landed_seq(o.landed_seq), last_put_bytes(o.last_put_bytes),
    last_direct_seq(o.last_direct_seq), sender_pe(o.sender_pe), sender_token(o.sender_token),
    sender_known(o.sender_known), sender_mgr(o.sender_mgr), sender_elem(o.sender_elem),
    closing_gen(o.closing_gen), closing_sent(o.closing_sent),
    sender_closed(o.sender_closed), pulls(o.pulls), pulling(o.pulling), pull_ev(o.pull_ev), pull_src(o.pull_src),
    resolved_during_closing(o.resolved_during_closing), epoch(o.epoch), closing_rec(o.closing_rec),
    waiting(o.waiting), last(o.last), have_last(o.have_last), resolved(o.resolved), resolving(o.resolving),
    send_seq(o.send_seq), credits(o.credits), uncredited(o.uncredited), pull_mode(o.pull_mode), tier(o.tier),
    done_cbs(o.done_cbs), closed_epoch(o.closed_epoch), in_flight(o.in_flight),
    staged_outstanding(o.staged_outstanding), acct_seq(o.acct_seq), occupant_credit_due(o.occupant_credit_due),
    direct_issued(o.direct_issued), dones_seen(o.dones_seen), close_ack_due(o.close_ack_due),
    close_ack_pe(o.close_ack_pe), my_token(o.my_token), sender_rec(o.sender_rec), holder_elem(o.holder_elem),
    holder_mgr(o.holder_mgr), holder_known(o.holder_known), unanswered(o.unanswered), request_held(o.request_held),
    destroying(o.destroying), destroyed(o.destroyed), destroy_hold(o.destroy_hold), self_owned(false), closing_held(o.closing_held), destroy_cb(o.destroy_cb),
    closing_t0(o.closing_t0), resolve_t0(o.resolve_t0), pending(o.pending), src_ep_last(o.src_ep_last) {
  takeOver(o);
}

CkChannel& CkChannel::operator=(const CkChannel& o) {
  if (this == &o) return *this;
  // A channel is sent to its sender once: the same channel assigned again over
  // a copy that has put would restart the copy's put numbering while the
  // receiver goes on counting from the last put it took, and over a copy with a
  // lookup out the receiver could handle that lookup last and take the gone
  // copy for its sender.
  if (!is_owner && channel_id != 0 && o.channel_id == channel_id && (o.send_seq < send_seq || unanswered > 0))
    CkAbort("CkChannel: channel %llx was assigned again over a sender's copy that has made %llu put(s)%s. Send a "
            "channel to its sender once: after either end migrates, the sender looks the receiver up again by itself "
            "(manual, \"GPU Channels\", Ownership)\n",
            (unsigned long long)channel_id, (unsigned long long)send_seq,
            unanswered > 0 ? " and has its lookup of the receiver unanswered" : "");
  retire();   // what this object held goes first, as its destructor would release it
  dst = o.dst; arrived = o.arrived; control = o.control; channel_id = o.channel_id; generation = o.generation;
  cap = o.cap; is_owner = o.is_owner; owner_id = o.owner_id; owner_known = o.owner_known; owner_mgr = o.owner_mgr;
  busy = o.busy; taken_seq = o.taken_seq;
  credit_slot_pe = o.credit_slot_pe; credit_slot = o.credit_slot; credit_shm_pe = o.credit_shm_pe;
  credit_shm_slot = o.credit_shm_slot; credits_seen = o.credits_seen;
  landed_unseen = o.landed_unseen; landed_seq = o.landed_seq; last_put_bytes = o.last_put_bytes;
  last_direct_seq = o.last_direct_seq;
  sender_pe = o.sender_pe; sender_token = o.sender_token; sender_known = o.sender_known;
  sender_mgr = o.sender_mgr; sender_elem = o.sender_elem;
  closing_gen = o.closing_gen; closing_sent = o.closing_sent; sender_closed = o.sender_closed;
  pulls = o.pulls; pulling = o.pulling; pull_ev = o.pull_ev; pull_src = o.pull_src;
  resolved_during_closing = o.resolved_during_closing; epoch = o.epoch; closing_rec = o.closing_rec;
  waiting = o.waiting; last = o.last; have_last = o.have_last;
  resolved = o.resolved; resolving = o.resolving; send_seq = o.send_seq;
  credits = o.credits; uncredited = o.uncredited; pull_mode = o.pull_mode; tier = o.tier; done_cbs = o.done_cbs;
  closed_epoch = o.closed_epoch; in_flight = o.in_flight; staged_outstanding = o.staged_outstanding;
  acct_seq = o.acct_seq; occupant_credit_due = o.occupant_credit_due; direct_issued = o.direct_issued;
  dones_seen = o.dones_seen; close_ack_due = o.close_ack_due; close_ack_pe = o.close_ack_pe;
  my_token = o.my_token; sender_rec = o.sender_rec;
  holder_elem = o.holder_elem; holder_mgr = o.holder_mgr; holder_known = o.holder_known;
  unanswered = o.unanswered; request_held = o.request_held;
  destroying = o.destroying; destroyed = o.destroyed; destroy_hold = o.destroy_hold; closing_held = o.closing_held;
  destroy_cb = o.destroy_cb; closing_t0 = o.closing_t0; resolve_t0 = o.resolve_t0;
  pending = o.pending; src_ep_last = o.src_ep_last;
  takeOver(o);
  return *this;
}

// An owner destroyed without destroy() starts the same teardown, with no
// callback: a copy on the heap takes over the export and the tables, finishes
// the teardown and deletes itself. So does an owner destroyed while its
// teardown is in progress (the copy invokes destroy()'s callback).
CkChannel::~CkChannel() {
  if (is_owner && channel_id != 0 && !destroyed && !channel_exiting) {
    // not the copy a migration leaves: its pack cleared is_owner
    chanCheckNotQuiet("~CkChannel (destructor of an owner)");
    CkChannel* t = new CkChannel(*this);
    t->self_owned = true;
    if (t->destroying) t->destroyCheck();
    else t->startDestroy(CkCallback(CkCallback::ignore), false);
  }
  retire();
}

// What this object holds of the runtime: its table entries, the owner's
// export and registration, its IPC views and registered sources.
void CkChannel::retire() {
  // On another PE the bound PE's table entry would stay, pointing here. Not
  // checked once the exit sequence has begun.
  if (!channel_exiting) chanCheckSenderPe(my_token, channel_id, "assignment or destruction");
  // A sender's copy ends only when its puts are done: a put's migration hold
  // is released through this copy's token, which ends here. A lookup still out
  // is not: its hold ends here, and its answer finds no copy and is dropped.
  if (!is_owner && !channel_exiting && (in_flight > 0 || pending.valid))
    CkAbort("CkChannel: a sender's copy of channel %llx was assigned over or destroyed with %d put(s) not done%s. "
            "Keep the copy until every put's done callback has run; put through a copy you keep (peer = ch;), not "
            "through an entry method's parameter (manual, \"GPU Channels\", Ownership)\n",
            (unsigned long long)channel_id, in_flight + (pending.valid ? 1 : 0),
            pending.valid ? ", one of them queued" : "");
  if (shm_waiting) { deviceChannelShmUnlist(this); shm_waiting = false; }
  if (is_owner) retireCreditSlot();
  if (request_held && !channel_exiting) releaseRequestHold();
  unanswered = 0;
  if (my_token != 0) {
    DeviceChannelTable* tab = CkpvAccess(device_channel_senders);
    auto it = tab->find(my_token);
    if (it != tab->end() && it->second == this) tab->erase(it);
    CkpvAccess(device_channel_early_credits)->erase(my_token);
    my_token = 0;
  }
  // An owner, a destroyed owner (kept listed for late events) or one that
  // arrived and is not reopened yet leaves the owners table.
  if (channel_id != 0) unregisterOwner();
  if (is_owner && channel_id != 0) dst.close();   // the owner's export and registration go with it
  if (destroyed && channel_id != 0 && !channel_exiting) {
    // Only the owner side's ids matter; a sender's copy adds a harmless entry.
    CkpvAccess(device_channel_destroyed)->insert(channel_id);
  }
  is_owner = false;
  // A view or a source still in use by a copy in flight is left as it is:
  // closing a mapping or deregistering memory under a transfer is worse.
  if (in_flight == 0) {
    dst.releaseView();
    for (const CkDeviceChannelEndpoint& v : stale_views) v.releaseView();
  }
  stale_views.clear();
  if (!pulling) pull_src.releaseView();
  closeSources();
}

void CkChannel::registerOwner() {
  (*CkpvAccess(device_channel_owners))[channel_id] = this;
  deviceChannelMarkHeld();
}

void CkChannel::unregisterOwner() {
  DeviceChannelTable* tab = CkpvAccess(device_channel_owners);
  auto it = tab->find(channel_id);
  if (it != tab->end() && it->second == this) tab->erase(it);
}

void CkChannel::open() {
  if (dst.ptr == nullptr || dst.cnt == 0) {
    CkAbort("CkChannel::open: no destination buffer; construct the channel with one\n");
  }
  if (arrived.type == CkCallback::ignore) {
    CkAbort("CkChannel::open: no arrival callback; a channel needs an entry that learns of "
            "each put\n");
  }
  if (channel_id == 0) channel_id = deviceChannelToken();
  generation = 1;
  cap = dst.cnt;
  // The receiving element, for the migration hook. NULL outside an element's
  // entry method (a group, or a call from the main chare): the channel then has
  // no owner to stand down, which is right for a chare that never migrates.
  CkLocRec* rec = chanActiveRec();
  owner_id = rec ? rec->getID() : 0;
  owner_known = (rec != NULL);
  if (rec) owner_mgr = rec->getLocMgr()->ckGetGroupID();
  // Runtime control events (a sender's resolve, an announce) go to the element
  // itself, not through the application's entry: an SDAG `when arrived[step]`
  // would hold them forever. For an array element that is its
  // ckDeviceChannelControl entry; anything else (a group) gets them on
  // `arrived`, where event() hands the application NULL.
  if (rec && arrived.type == CkCallback::sendArray) {
    control = CkCallback(CkIndex_ArrayElement::ckDeviceChannelControl(NULL), rec->getIndex(),
                         CkArrayID(arrived.d.array.id));
  } else {
    control = arrived;
  }
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-OPEN %d] id=%llx owner_id=%llu obj=%p\n", CkMyPe(), (unsigned long long)channel_id,
              (unsigned long long)owner_id, (void*)this);
  dst.open();
  is_owner = true;
  registerOwner();
}

void CkChannel::reopen(void* new_dst) {
  checkLive("reopen");
  if (destroyed) return;   // destroyed before the move: nothing to export
  if (channel_id == 0 || cap == 0) {
    CkAbort("CkChannel::reopen: the channel was never constructed on a buffer\n");
  }
  dst = CkDeviceChannelEndpoint(new_dst, cap);
  generation++;
  dst.open();
  is_owner = true;
  // Every sender of the previous home was closed; each re-resolves before its next put.
  sender_known = false;
  closing_gen = 0;
  closing_sent = false;
  resolved_during_closing = false;
  sender_closed = false;
  closing_rec = NULL;
  registerOwner();
  // Senders that asked while the element was on its way.
  std::vector<Waiting> w;
  w.swap(waiting);
  for (const Waiting& x : w) {
    checkOneSender(x.pe, x.mgr, x.elem);
    replyResolve(x.pe, x.token, x.mgr, x.elem);
  }
  // Announces that travelled with the element: read into the new buffer.
  if (!busy && !pulling) startPull();
}

void CkChannel::destroy(const CkCallback& cb) {
  checkLive("destroy");
  chanCheckNotQuiet("CkChannel::destroy");
  deviceChannelProgress();
  if (destroying || destroyed) {
    CkAbort("CkChannel::destroy: channel %llx is already destroyed\n", (unsigned long long)channel_id);
  }
  if (!is_owner) {
    CkAbort("CkChannel::destroy: called on a copy that does not own channel %llx; the receiver's own "
            "object (reopened after a move) owns it\n", (unsigned long long)channel_id);
  }
  startDestroy(cb, true);
}

// The owner's teardown: no read is started from now on, the announced puts
// not yet read are dropped (their sources go back to their senders), and the
// resolved sender is sent the closing of its resolution, marked as a destroy.
// The teardown completes (destroyCheck) once that closing is acknowledged --
// the sender's puts into the buffer have completed and its IPC view is gone
// -- and a read in progress has completed. hold: keep the element in place
// until then (not when the owner object itself is going away).
void CkChannel::startDestroy(const CkCallback& cb, bool hold) {
  destroying = true;
  destroy_cb = cb;
  note(24, taken_seq, epoch, sender_pe, -1, (int)sender_known);
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-DESTROY %d] channel %llx gen %llu: sender %s (pe %d), closing in flight %d, reading %d, "
              "announces dropped %zu\n", CkMyPe(), (unsigned long long)channel_id, (unsigned long long)generation,
              sender_known && !sender_closed ? "attached" : "detached", sender_pe, (int)closing_sent, (int)pulling,
              pulls.size());
  if (hold && owner_known) {
    CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(owner_mgr);
    CkLocRec* rec = mgr ? mgr->localRecord(owner_id) : NULL;
    if (rec) { rec->noteMigrationHold(CkMigrationHoldKind::DeviceChannel); destroy_hold = true; }
  }
  for (const Queued& q : pulls) dropAnnounce(q.ev);
  pulls.clear();
  // A closing already out (a migration's) is acknowledged first; the sender is
  // then detached, and learns of the destroy at its next attach (if this
  // element still exists: a request to a deleted one is never answered).
  if (sender_known && !sender_closed && !closing_sent) sendClosing(NULL);
  destroyCheck();
}

// The teardown completes once nothing is awaited: the export and the
// registration go, the element may move again, and the callback runs. The
// object stays listed as an owner, so that a late attach or announce finds
// it and the sender learns of the destroy. A heap copy finishing the
// teardown of an owner destroyed without the call deletes itself here.
void CkChannel::destroyCheck() {
  if (!destroying || closing_sent || pulling) return;
  destroying = false;
  destroyed = true;
  note(25, taken_seq, epoch, sender_pe);
  retireCreditSlot();
  dst.close();
  is_owner = false;
  sender_known = false;
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-DESTROY %d] channel %llx: torn down; the buffer may be freed\n", CkMyPe(),
              (unsigned long long)channel_id);
  if (destroy_hold) {
    destroy_hold = false;
    CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(owner_mgr);
    CkLocRec* rec = mgr ? mgr->localRecord(owner_id) : NULL;
    if (rec) rec->noteMigrationRelease();
  }
  CkCallback cb = destroy_cb;
  destroy_cb = CkCallback(CkCallback::ignore);
  if (cb.type != CkCallback::ignore) cb.send();
  if (self_owned) delete this;
}

// An attach made after the destroy began: no endpoint, only the news. The
// sender has nothing of this channel in flight, so no acknowledgement.
static void chanSendDestroyed(uint64_t channel, int pe, uint64_t token) {
  auto* m = deviceChannelMsg<DeviceChannelClosing>(device_channel_closing_handler);
  m->token = token;
  m->channel = channel;
  m->generation = 0;
  m->epoch = 0;
  m->owner_pe = CkMyPe();
  m->flags = CHAN_CLOSING_DESTROYED | CHAN_CLOSING_NOACK;
  chanSendControl(pe, sizeof(DeviceChannelClosing), m);
}
void CkChannel::sendDestroyed(int pe, uint64_t token) { chanSendDestroyed(channel_id, pe, token); }

// An announced put the destroyed owner will not read: its DONE hands the
// source (or the staging buffer) back to the sender.
static void chanDropAnnounce(uint64_t channel, const CkChannelEvent& ev) {
  auto* d = deviceChannelMsg<DeviceChannelDone>(device_channel_done_handler);
  d->token = ev.sender_token;
  d->channel = channel;
  d->seq = ev.seq;
  chanSendControl(ev.sender_pe, sizeof(DeviceChannelDone), d);
}
void CkChannel::dropAnnounce(const CkChannelEvent& ev) { chanDropAnnounce(channel_id, ev); }

// The closing of the current resolution to its sender; hold_rec, if any, is
// held in place until the ack.
void CkChannel::sendClosing(CkLocRec* hold_rec) {
  closing_sent = true;
  resolved_during_closing = false;
  closing_held = (hold_rec != NULL);
  if (hold_rec) hold_rec->noteMigrationHold(CkMigrationHoldKind::DeviceChannel);
  closing_t0 = CkWallTimer();
  auto* m = deviceChannelMsg<DeviceChannelClosing>(device_channel_closing_handler);
  m->token = sender_token;
  m->channel = channel_id;
  m->generation = generation;
  m->epoch = epoch;
  m->owner_pe = CkMyPe();
  m->flags = destroying ? CHAN_CLOSING_DESTROYED : 0;
  chanSendControl(sender_pe, sizeof(DeviceChannelClosing), m);
}

const CkChannelEvent* CkChannel::event(CkDataMsg* m) {
  checkLive("event");
  if (m == NULL || m->getLength() < (int)sizeof(CkChannelEvent)) {
    CkAbort("CkChannel::event: the message is not a channel event (%d bytes, %zu expected)\n",
            m ? m->getLength() : -1, sizeof(CkChannelEvent));
  }
  CkChannelEvent ev;
  memcpy(&ev, m->getData(), sizeof(ev));
  if (ev.kind == CkChannelEvent::ANNOUNCE) {
    // The sender's source follows the event; this side reads it when the
    // buffer is free. The announce followed the element here if it moved, and
    // the source stays valid until this side says DONE.
    if (destroying || destroyed) { dropAnnounce(ev); return NULL; }
    CkDeviceChannelEndpoint src;
    PUP::fromMem p((const char*)m->getData() + sizeof(ev));
    p | src;
    onAnnounce(ev, src);
    return NULL;
  }
  if (ev.channel != channel_id) {
    CkAbort("CkChannel::event: event for channel %llx taken on channel %llx\n",
            (unsigned long long)ev.channel, (unsigned long long)channel_id);
  }
  if (ev.kind == CkChannelEvent::RESOLVE) {
    if (destroying || destroyed) { sendDestroyed(ev.sender_pe, ev.sender_token); return NULL; }
    if (!is_owner) {
      // Packed and on the way to another PE: answered after reopen there.
      Waiting w; w.pe = ev.sender_pe; w.token = ev.sender_token; w.mgr = ev.sender_mgr; w.elem = ev.sender_elem;
      waiting.push_back(w);
      return NULL;
    }
    // Answered even while a migration is pending: the buffer is valid until the
    // pack, and holding the sender would hold the element's own step, which is
    // what it must finish before it can move. The sender is then closed at
    // once, so the stand-down covers its puts too; it re-resolves after the move.
    checkOneSender(ev.sender_pe, ev.sender_mgr, ev.sender_elem);
    replyResolve(ev.sender_pe, ev.sender_token, ev.sender_mgr, ev.sender_elem);
    if (closing_gen == generation && closing_rec != NULL) closingForMigration(closing_rec);
    return NULL;
  }
  // A put whose note arrives after the destroy: nobody takes it.
  if (destroying || destroyed) return NULL;
  if (ev.generation != generation && deviceChannelDebug())
    CmiPrintf("[CHAN-STALE %d] channel %llx: put %llu into generation %llu taken at generation %llu (its bytes came with the pup)\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)ev.seq,
              (unsigned long long)ev.generation, (unsigned long long)generation);
  last = ev;
  have_last = true;
  busy = true;
  taken_seq = ev.seq;
  note(10, ev.seq, epoch, ev.sender_pe, -1, (int)sender_known);
  landed_unseen = 0;
  landed_seq = 0;
  return &last;
}

// One sender per channel. A resolve from another element while the current
// sender's resolution is open would take the credits and the closings from
// it, and both would write the buffer: refused. A resolve from the same
// element (its copy migrated with it) replaces the resolution, and so does any
// resolve once the current one is closed. A second copy in the same element
// breaks the manual's "send a channel to its sender once" and is not detected
// here. An element is (location manager, id); a sender outside an array
// element is not checked.
void CkChannel::checkOneSender(int pe, int mgr, CmiUInt8 elem) const {
  if (!sender_known || sender_closed || mgr == 0 || sender_mgr == 0) return;
  if (mgr == sender_mgr && elem == sender_elem) return;
  CkAbort("CkChannel: channel %llx has a second sender: element %llu of location manager %d (pe %d) "
          "attached to it while element %llu of location manager %d (pe %d) still sends to it. One sender per "
          "channel: construct a channel for each sender\n",
          (unsigned long long)channel_id, (unsigned long long)elem, mgr, pe, (unsigned long long)sender_elem,
          sender_mgr, sender_pe);
}

// The current endpoint to a sender; that sender is the one credits and the
// closing go to from now on.
void CkChannel::replyResolve(int pe, uint64_t token, int mgr, CmiUInt8 elem) {
  deviceChannelProgress();
  deviceChannelLateInit();
  sender_pe = pe;
  sender_token = token;
  sender_known = true;
  sender_mgr = mgr;
  sender_elem = elem;
  sender_closed = false;
  // A closing on its way to the previous resolution may be acked after this
  // reply is out (the sender's request crossed its ack): the ack then closes
  // this resolution too, before the element may move.
  if (closing_sent) resolved_during_closing = true;
  epoch++;
  // The previous resolution's credit slot: a sender reads it only while that
  // resolution is current for it, and checks channel and epoch around the
  // read, so it can go back now.
  retireCreditSlot();
  if (chanShmPair(pe)) {
    credit_slot = chanShmAllocCredit(channel_id, epoch);
    credit_slot_pe = (credit_slot >= 0) ? chanShmIndexOf(CkMyPe()) : -1;
  }
  note(12, taken_seq, epoch, pe, credit_slot, (int)busy);
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-RESOLVE %d] channel %llx gen %llu: resolution %llu to pe %d token %llx (free=%d, closing in flight=%d, pulling=%d taken_seq=%llu pulls=%zu)\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)generation, (unsigned long long)epoch,
              pe, (unsigned long long)token, (int)!busy, (int)closing_sent, (int)pulling, (unsigned long long)taken_seq, pulls.size());
  PUP::sizer sz;
  sz | dst;
  const size_t n = sz.size();
  auto* m = deviceChannelMsg<DeviceChannelResolved>(device_channel_resolved_handler, n);
  m->token = token;
  m->channel = channel_id;
  m->generation = generation;
  m->owner_pe = CkMyPe();
  m->epoch = epoch;
  m->free = busy ? 0 : 1;
  // The last of the sender's puts to have entered the buffer: taken_seq once
  // event() took it; before that, landed_seq, the put that holds the buffer
  // untaken (read by onPulled, or named by a closing ack), zero bytes
  // included. The sender counts only puts after this one as still on their way.
  m->taken_seq = taken_seq;
  if (busy && !have_last && landed_seq <= taken_seq)
    CkAbort("CkChannel %llx: the buffer is held by a put not yet taken, but its sequence number %llu is not after the last taken, %llu\n",
            (unsigned long long)channel_id, (unsigned long long)landed_seq, (unsigned long long)taken_seq);
  if (busy && !have_last && landed_seq > m->taken_seq) m->taken_seq = landed_seq;
  m->desc_bytes = (int)n;
  m->dst_pe = pe;
  m->src_pe = CkMyPe();
  m->credit_pe = credit_slot_pe;
  m->credit_slot = credit_slot;
  PUP::toMem tm((char*)m + sizeof(DeviceChannelResolved));
  tm | dst;
  chanSendControl(pe, (int)(sizeof(DeviceChannelResolved) + n), m);
}

void CkChannel::retireCreditSlot() {
  if (credit_slot < 0) return;
  ChanShmCredit& c = chanShmArea(credit_slot_pe).credit[credit_slot];
  c.epoch.store(0, std::memory_order_release);
  c.channel.store(0, std::memory_order_release);
  credit_slot = -1;
  credit_slot_pe = -1;
}

// Sender: credits granted through shared memory since the last look. A put
// queued behind one is issued here.
void CkChannel::pollShmCredit() {
  if (credit_shm_slot < 0 || !resolved) return;
  const long n = chanShmReadCredit(credit_shm_pe, credit_shm_slot, channel_id, epoch);
  if (n < 0 || (uint32_t)n <= credits_seen) return;
  const uint32_t fresh = (uint32_t)n - credits_seen;
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-CREDIT-RX %d] channel %llx token %llx: %u shm credit(s) from slot %d of area %d under epoch %llu: credits %d pending %d\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)my_token, fresh, credit_shm_slot, credit_shm_pe,
              (unsigned long long)epoch, credits, (int)pending.valid);
  credits_seen = (uint32_t)n;
  note(6, 0, epoch, credit_shm_pe, credit_shm_slot, (int)fresh);
  deviceChannelProgress();
  for (uint32_t i = 0; i < fresh; i++) {
    credits++;
    if (uncredited > 0) uncredited--;
    creditedPut(0);   // the slot carries no sequence: credits come in put order
  }
  if (pending.valid && credits > 0) {
    Pending p = pending;
    pending.valid = false;
    credits--;
    uncredited++;
    issue(p.src, p.bytes, p.stream, p.done, p.tag);
  }
}

void CkChannel::release() {
  checkLive("release");
  chanCheckNotQuiet("CkChannel::release");
  deviceChannelProgress();
  if (!have_last) {
    printHist(is_owner ? "owner" : "copy");
    CkAbort("CkChannel::release: nothing to release; event() records the put first\n");
  }
  have_last = false;
  busy = false;
  if (destroying || destroyed) return;   // no sender to credit, no read to start
  // The next announced put, if one waits and is next in order.
  if (!pulls.empty()) startPull();
  // Every release credits the current sender, after a read put as after a
  // direct one: the sender debits a read staged put at its DONE
  // (onStagedDone), so the two pair off and the balance stays one buffer. No
  // resolved sender (it re-resolves after our migration and learns the buffer
  // is free then): nothing to credit.
  if (!sender_known) return;
  note(11, last.seq, epoch, sender_pe, credit_slot, 0);
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-CREDIT %d] channel %llx: release of put %llu credits pe %d token %llx under epoch %llu via %s\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)last.seq, sender_pe, (unsigned long long)sender_token,
              (unsigned long long)epoch, credit_slot >= 0 ? "shm" : "msg");
  if (credit_slot >= 0) {
    // Same host, other process: one shared-memory increment, no message.
    // Counted for quiescence until the sender's PE polls (deviceChannelShmPoll);
    // the word is written first, so that poll sees the credit it counts.
    chanShmArea(credit_slot_pe).credit[credit_slot].count.fetch_add(1, std::memory_order_acq_rel);
    QdCreate(1);
    chanShmArea(chanShmIndexOf(sender_pe)).credit_qd.fetch_add(1, std::memory_order_release);
    return;
  }
  auto* m = deviceChannelMsg<DeviceChannelCredit>(device_channel_credit_handler);
  m->token = sender_token;
  m->channel = channel_id;
  m->seq = last.seq;
  m->epoch = epoch;
  m->dst_pe = sender_pe;
  m->src_pe = CkMyPe();
  chanSendControl(sender_pe, sizeof(DeviceChannelCredit), m);
}

// Migration of the receiving element (from CkLocMgr::emigrate): the resolved
// sender is told the channel is closing and the element is held by one
// migration hold until the ack. Once per generation.
void CkChannel::closingForMigration(CkLocRec* rec) {
  if (!is_owner || destroying) return;   // a teardown holds the element until it completes
  note(13, taken_seq, epoch, sender_pe, -1, (int)sender_known);
  // The pending migration is noted on every owned channel, resolved sender or
  // not: a sender that resolves while the element stands down (for another
  // channel's ack) is closed at once from event(), or its put could land after
  // the pack.
  closing_gen = generation;
  closing_rec = rec;
  if (!sender_known || sender_closed || closing_sent) return;
  sendClosing(rec);
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-CLOSE %d] channel %llx gen %llu: closing resolution %llu sent to pe %d token %llx; element %llu holds now %d\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)generation, (unsigned long long)epoch, sender_pe,
              (unsigned long long)sender_token, (unsigned long long)rec->getID(), rec->migrationHolds);
}

// The move closingForMigration was for is not made now -- dropped at the safe
// point, or put back to wait for the next one -- and the element stays. The
// move waited for every closing's ack, so none is out; only the mark goes, or
// each later resolve would be closed at once from event() and every put after
// it would go staged.
void CkChannel::migrationDropped() {
  if (!is_owner) return;
  CkAssert(!closing_held);
  closing_gen = 0;
  closing_rec = NULL;
}

void CkChannel::onCloseAck(int pe, uint64_t token, uint64_t last_seq, uint64_t last_bytes) {
  deviceChannelProgress();
  note(14, last_seq, epoch, pe, -1, (int)last_bytes);
  // What the sender put last against what this side has taken: a put that
  // landed while the element was closing has its event still queued, and the
  // element's pup must carry those bytes (unseenBytes()). Not free until the
  // application takes and releases it.
  if (last_seq == UINT64_MAX) landed_unseen = SIZE_MAX;
  else if (last_seq > taken_seq) { landed_unseen = (size_t)last_bytes; landed_seq = last_seq; busy = true; }
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-CLOSE %d] channel %llx: ack from pe %d token %llx (owner=%d closing_gen %llu gen %llu sent=%d closed=%d)\n",
              CkMyPe(), (unsigned long long)channel_id, pe, (unsigned long long)token, (int)is_owner,
              (unsigned long long)closing_gen, (unsigned long long)generation, (int)closing_sent, (int)sender_closed);
  if (!is_owner || !closing_sent) return;
  closing_sent = false;
  if (closing_t0 > 0.0) { chan_stat_close.add(CkWallTimer() - closing_t0); closing_t0 = 0.0; }
  retireCreditSlot();
  CkLocMgr* mgr = owner_known ? (CkLocMgr*)CkLocalBranch(owner_mgr) : NULL;
  CkLocRec* rec = mgr ? mgr->localRecord(owner_id) : NULL;
  const bool held = closing_held;
  closing_held = false;
  const bool reclose = resolved_during_closing;
  resolved_during_closing = false;
  // The sender resolved again while that closing was out (its request crossed
  // the ack): that resolution is closed too, posted before this ack's count-down
  // so the element's count never touches zero in between.
  if (reclose && destroying) sendClosing(NULL);
  else if (reclose && rec) closingForMigration(rec);
  else sender_closed = true;
  if (held && rec) rec->noteMigrationRelease();
  else if (held && deviceChannelDebug())
    CmiPrintf("[CHAN-CLOSE %d] channel %llx: ack but element %llu not found here\n", CkMyPe(),
              (unsigned long long)channel_id, (unsigned long long)owner_id);
  if (destroying) destroyCheck();   // last: a heap copy finishing a teardown deletes itself
}

static const char* const chan_hist_names[] = {
  "put", "pend", "staged", "resolve-req", "resolved", "credit-msg", "credit-shm", "closing-rx", "closeack-tx",
  "srcdone", "taken", "release", "reply", "closing-tx", "closeack-rx", "-", "-", "pack",
  "unpack", "done-rx", "early-credit", "stale-credit", "pulled", "announce-rx", "destroy", "destroyed"};
void CkChannel::note(uint8_t kind, uint64_t seq, uint64_t epoch_, int pe, int slot, int n) {
  Hist& h = hist[hist_n++ % HIST_N];
  h.kind = kind; h.pe = pe; h.slot = slot; h.n = n; h.seq = seq; h.epoch = epoch_; h.t = CkWallTimer();
}
void CkChannel::printHist(const char* role) const {
  char buf[2600]; int off = 0;
  buf[0] = '\0';
  const uint32_t n = hist_n < (uint32_t)HIST_N ? hist_n : (uint32_t)HIST_N;
  const unsigned nnames = sizeof(chan_hist_names) / sizeof(*chan_hist_names);
  for (uint32_t i = 0; i < n; i++) {
    const Hist& h = hist[(hist_n - n + i) % HIST_N];
    off += snprintf(buf + off, sizeof(buf) - off, " [%s s%llu e%llu pe%d sl%d n%d @%.3f]",
                    h.kind < nnames ? chan_hist_names[h.kind] : "?", (unsigned long long)h.seq,
                    (unsigned long long)h.epoch, h.pe, h.slot, h.n, h.t);
    if (off >= (int)sizeof(buf) - 80) break;
  }
  CmiPrintf("[CHAN-HIST %d] %s channel %llx token %llx: credit slot (area %d slot %d) seen %u, credits %d; last %u events:%s\n",
            CkMyPe(), role, (unsigned long long)channel_id, (unsigned long long)my_token,
            is_owner ? credit_slot_pe : credit_shm_pe, is_owner ? credit_slot : credit_shm_slot,
            credits_seen, credits, n, buf);
}

void CkChannel::describeStall(const char* role) const {
  if (const DeviceChannelProbeCtx* pc = device_channel_probe_ctx) {
    CmiPrintf("[CHAN-PROBE %d] %s channel %llx gen %llu, asked by pe %d token %llx (its epoch %llu, seq %llu): "
              "is_owner=%d busy=%d have_last=%d last(seq %llu tag %llu kind %d from pe %d token %llx) epoch=%llu "
              "sender_known=%d sender=%d/%llx sender_closed=%d closing_sent=%d closing_gen=%llu waiting=%zu pulls=%zu taken_seq=%llu unseen=%zu "
              "| as sender: resolved=%d credits=%d in_flight=%d pending=%d token=%llx\n",
              CkMyPe(), role, (unsigned long long)channel_id, (unsigned long long)generation, pc->pe,
              (unsigned long long)pc->token, (unsigned long long)pc->epoch, (unsigned long long)pc->seq,
              (int)is_owner, (int)busy, (int)have_last, (unsigned long long)last.seq, (unsigned long long)last.tag,
              (int)last.kind, last.sender_pe, (unsigned long long)last.sender_token, (unsigned long long)epoch,
              (int)sender_known, sender_pe, (unsigned long long)sender_token, (int)sender_closed, (int)closing_sent,
              (unsigned long long)closing_gen, waiting.size(), pulls.size(), (unsigned long long)taken_seq, landed_unseen,
              (int)resolved, credits, in_flight, (int)pending.valid, (unsigned long long)my_token);
    printHist(role);
    return;
  }
  const bool sender_stuck = pending.valid || resolving || in_flight > 0 || close_ack_due || staged_outstanding > 0;
  const bool owner_stuck = is_owner && (!waiting.empty() || closing_sent || !pulls.empty() || destroying);
  if (!sender_stuck && !owner_stuck) return;
  if (device_channel_watch_tally && !is_owner && pending.valid && resolved && credits <= 0 && in_flight == 0) {
    // Waiting for a credit that is not coming: ask the owner what it thinks.
    auto* m = deviceChannelMsg<DeviceChannelProbe>(device_channel_probe_handler);
    m->channel = channel_id; m->token = my_token; m->epoch = epoch; m->seq = send_seq; m->pe = CkMyPe();
    m->owner_known = owner_known ? 1 : 0; m->owner_id = owner_id; m->owner_mgr = owner_mgr;
    CmiSyncSendAndFree(dst.pe, sizeof(DeviceChannelProbe), (char*)m);
  }
  if (DeviceChannelWatchTally* t = device_channel_watch_tally) {
    t->s_inflight += in_flight > 0; t->s_pending += pending.valid; t->s_resolving += resolving;
    t->s_closeack += close_ack_due;
    if (is_owner) { t->o_waiting += !waiting.empty(); t->o_closing += closing_sent; t->o_pulls += !pulls.empty(); }
    if (t->shown >= 12) return;
    t->shown++;
  }
  // A put in flight: is its stream still working, or did its completion
  // callback get lost?
  const char* stream_state = "-";
  if (in_flight > 0) {
    const hapiError_t q = hapiStreamQuery(last_stream);
    stream_state = (q == hapiSuccess) ? "idle" : (q == hapiErrorNotReady) ? "busy" : hapiGetErrorName(q);
  }
  static const char* const tier_names[3] = {"copy", "ipc", "read"};
  CmiPrintf("[CHAN-STALL %d] %s channel %llx gen %llu owner_pe %d | sender: resolved=%d resolving=%d credits=%d "
            "in_flight=%d(stream %s, tier %s) pending=%d(tag %llu) close_ack_due=%d token=%llx seq=%llu epoch=%llu closed=%llu | owner: is_owner=%d busy=%d pulls=%zu pulling=%d "
            "sender_known=%d sender=%d/%llx closing_gen=%llu sent=%d closed=%d waiting=%zu have_last=%d\n",
            CkMyPe(), role, (unsigned long long)channel_id, (unsigned long long)generation, dst.pe,
            (int)resolved, (int)resolving, credits, in_flight, stream_state,
            !resolved ? "?" : tier_names[tier < 0 || tier > 2 ? 0 : tier],
            (int)pending.valid, (unsigned long long)(pending.valid ? pending.tag : 0), (int)close_ack_due,
            (unsigned long long)my_token, (unsigned long long)send_seq, (unsigned long long)epoch,
            (unsigned long long)closed_epoch, (int)is_owner, (int)busy, pulls.size(), (int)pulling,
            (int)sender_known, sender_pe, (unsigned long long)sender_token, (unsigned long long)closing_gen,
            (int)closing_sent, (int)sender_closed, waiting.size(), (int)have_last);
  if (destroying)
    CmiPrintf("[CHAN-STALL %d]   destroying: the sender's closing ack awaited %d, a read in progress %d\n",
              CkMyPe(), (int)closing_sent, (int)pulling);
  if (staged_outstanding > 0 || !pulls.empty())
    CmiPrintf("[CHAN-STALL %d]   staged puts outstanding %d; queued announces %zu, head seq %llu, taken_seq %llu\n",
              CkMyPe(), staged_outstanding, pulls.size(),
              pulls.empty() ? 0ULL : (unsigned long long)pulls.front().ev.seq, (unsigned long long)taken_seq);
  printHist(role);
}

// Past the stand-down, before the pack: the buffer is about to go.
void CkChannel::packForMigration() {
  if (!is_owner) return;
  note(17, taken_seq, epoch, sender_pe, credit_slot, (int)busy);
  retireCreditSlot();
  dst.close();
  unregisterOwner();
  is_owner = false;
  sender_known = false;
  closing_sent = false;
  resolved_during_closing = false;
  sender_closed = false;
  closing_rec = NULL;
}

CkDeviceStatus CkChannel::put(const void* src, size_t bytes, hapiStream_t stream,
                                    const CkCallback& src_done, uint64_t tag) {
  checkLive("put (CkPut)");
  chanCheckNotQuiet("CkPut (into a CkChannel)");
  chanCheckSenderPe(my_token, channel_id, "put (CkPut)");
  deviceChannelProgress();
  deviceChannelLateInit();
  if (channel_id == 0) {
    CkAbort("CkPut: the channel was never constructed by its receiver\n");
  }
  if (destroyed) {
    CkAbort("CkPut: channel %llx was destroyed by its owner; no put may follow the destroy\n",
            (unsigned long long)channel_id);
  }
  if (bytes > cap) {
    CkAbort("CkPut: %zu bytes into a channel of %zu\n", bytes, cap);
  }
  noteHolder();
  // The put holds the sending element in place from now until its source is
  // done, queued or not: the element does not migrate with a put of its
  // buffers in flight or waiting.
  if (sender_rec) sender_rec->noteMigrationHold(CkMigrationHoldKind::DeviceChannel);
  // The balancers' communication edge, recorded at the put, not when a credit or
  // resolve handler issues it later. LBDatabase::Send takes the source from the
  // running object, so a put in ckJustMigrated or ResumeFromSync is charged to the PE.
  deviceChannelRecordSend(sender_rec, bytes, dst.pe, owner_known, owner_mgr, owner_id);
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-PUT %d] channel %llx token %llx: put tag %llu: resolved %d resolving %d closed_epoch %llu credits %d staged %d pending %d\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)my_token, (unsigned long long)tag, (int)resolved,
              (int)resolving, (unsigned long long)closed_epoch, credits, staged_outstanding, (int)pending.valid);
  // Closed by the receiver's migration, or still behind puts staged while it
  // was: the put goes as a staged announce, holding nothing here.
  if ((!resolved && closed_epoch > 0) || (resolved && staged_outstanding > 0)) {
    issueStaged(src, bytes, stream, src_done, tag);
    return CkDeviceStatus::incomplete;
  }
  if (resolved && !pull_mode && credits == 0 && credit_shm_slot >= 0) pollShmCredit();   // a credit may be waiting in shared memory
  if (resolved && (pull_mode || credits > 0)) {
    if (!pull_mode) { credits--; uncredited++; }
    issue(src, bytes, stream, src_done, tag);
  } else if (!pending.valid) {
    pending.src = src;
    pending.bytes = bytes;
    pending.stream = stream;
    pending.done = src_done;
    pending.tag = tag;
    pending.valid = true;
    note(1, send_seq, epoch, dst.pe, credit_shm_slot, credits);
    if (resolved && credit_shm_slot >= 0 && !shm_waiting) {
      shm_waiting = true;
      CkpvAccess(device_channel_shm_waiters)->push_back(this);
    }
    if (!resolved && !resolving) requestResolve();
  } else {
    CkAbort("CkPut: a put is already queued behind the credit for put %llu on "
            "channel %llx; the receiver's release() frees the buffer, a second channel overlaps\n",
            (unsigned long long)send_seq, (unsigned long long)channel_id);
  }
  return CkDeviceStatus::incomplete;
}

// From the owning element's pup on unpack: this channel arrived with it and is
// reopened later (on the final buffer). In the table from now so that a
// resolve or an announce reaching the element first is queued here, not
// refused. A copy unpacked as an entry-method parameter must not call it: its
// registerOwner would replace the owner's own table entry, so events abort once
// the parameter is destroyed, or, after `peer = param;`, wait unanswered in a
// sender's copy.
void CkChannel::arriving() {
  if (channel_id != 0 && !is_owner) registerOwner();
}

// The sending element: charged with this copy's puts, held in place while one
// is in flight, and named in the attach for the one-sender check.
void CkChannel::noteHolder() {
  if (sender_rec != NULL) return;
  sender_rec = chanActiveRec();
  if (sender_rec) {
    holder_elem = sender_rec->getID();
    holder_mgr = sender_rec->getLocMgr()->ckGetGroupID();
    holder_known = true;
  }
}

void CkChannel::attach() {
  checkLive("attach");
  chanCheckNotQuiet("CkChannel::attach");
  chanCheckSenderPe(my_token, channel_id, "attach");
  if (channel_id == 0) CkAbort("CkChannel::attach: the channel was never constructed by its receiver\n");
  if (destroyed) {
    CkAbort("CkChannel::attach: channel %llx was destroyed by its owner\n", (unsigned long long)channel_id);
  }
  noteHolder();
  if (resolved || resolving) return;
  requestResolve();
}

// The sending element's record on this PE, found by id (some requests are
// sent from a Converse handler), or NULL.
CkLocRec* CkChannel::holderRecord() const {
  CkLocMgr* mgr = holder_known ? (CkLocMgr*)CkLocalBranch(holder_mgr) : NULL;
  return mgr ? mgr->localRecord(holder_elem) : NULL;
}

// An answer to one of this copy's resolve requests: a resolution (used or
// stale) or the news of a destroy. The request hold ends with the last one.
void CkChannel::noteAnswered() {
  if (unanswered > 0) unanswered--;
  if (unanswered == 0 && request_held) releaseRequestHold();
}

void CkChannel::releaseRequestHold() {
  request_held = false;
  CkLocRec* rec = holderRecord();
  if (rec) rec->noteMigrationRelease();
}

CkDeviceStatus CkPut(CkChannel& ch, const void* src, size_t bytes, const CkPutOpts& opts) {
  return ch.put(src, bytes, static_cast<hapiStream_t>(opts.stream_), opts.done_, opts.tag_);
}

void CkChannel::requestResolve() {
  // Credits granted to this PE through shared memory are counted processed by
  // its poll (deviceChannelShmPoll), which must therefore run before the owner
  // can grant the first one.
  deviceChannelLateInit();
  if (my_token == 0) {
    my_token = deviceChannelToken();
    (*CkpvAccess(device_channel_senders))[my_token] = this;
    deviceChannelMarkHeld();
  }
  resolving = true;
  unanswered++;
  // The sending element stays on this PE until every request of this copy is
  // answered: the answer goes to this PE and token, and an element that left
  // with one unanswered could have the receiver handle it after the request
  // of its copy at the new PE, and take the copy that left for the current
  // sender. A put's own hold does not cover this: a staged put's ends at the
  // receiver's DONE, which can come before the answer. Taken before the
  // request, which may be answered at once.
  if (!request_held) {
    CkLocRec* rec = holderRecord();
    if (rec) {
      rec->noteMigrationHold(CkMigrationHoldKind::DeviceChannel);
      request_held = true;
    }
  }
  resolve_t0 = CkWallTimer();
  note(3, send_seq, epoch, dst.pe, -1, credits);
  CkChannelEvent ev;
  memset(&ev, 0, sizeof(ev));
  ev.kind = CkChannelEvent::RESOLVE;
  ev.channel = channel_id;
  ev.sender_pe = CkMyPe();
  ev.sender_token = my_token;
  // The sending element, for the owner's one-sender check: the one charged
  // with this copy's puts, recorded at the first attach or put (none for puts
  // made outside an array element, whose resolutions are not checked).
  if (holder_known) {
    ev.sender_mgr = holder_mgr.idx;
    ev.sender_elem = holder_elem;
  }
  control.send(CkDataMsg::buildNew((int)sizeof(ev), &ev), chanControlOpts(control));
}

// The view of an endpoint this copy no longer uses: released now if nothing of
// this copy is in flight, else when the last put completes (onSrcDone).
void CkChannel::releaseDstView() {
  if (!dst.ipc_open) return;
  if (in_flight == 0) { dst.releaseView(); return; }
  stale_views.push_back(dst);
  stale_views.back().takeView(dst);
}

void CkChannel::onResolved(const CkDeviceChannelEndpoint& ep, uint64_t gen_, int owner_pe,
                                 bool free, uint64_t epoch_, int credit_pe, int credit_slot_,
                                 uint64_t taken_seq_) {
  deviceChannelProgress();
  noteAnswered();
  // Messages between two PEs are not ordered: the closing of this resolution
  // may have come (and been acked) before the resolution itself. An endpoint
  // already closed is never used; the request made at the closing (or the next
  // put) brings the current one.
  if (epoch_ <= closed_epoch) {
    if (deviceChannelDebug())
      CmiPrintf("[CHAN-STALE %d] channel %llx: resolution %llu arrived after its closing was acked (closed %llu); dropped\n",
                CkMyPe(), (unsigned long long)channel_id, (unsigned long long)epoch_, (unsigned long long)closed_epoch);
    return;
  }
  // Two resolutions can be out to one copy at once, and an older one arriving
  // after a newer one must not replace it: the owner's credits are under the
  // newest, and the copy would wait for them under the old one forever. The
  // same one twice would double its credit.
  if (epoch != 0 && epoch_ <= epoch) {
    device_channel_resolved_older++;
    snprintf(device_channel_last_resolved_older, sizeof(device_channel_last_resolved_older),
             "channel %llx token %llx: resolution %llu after %llu (resolved %d, closed %llu)",
             (unsigned long long)channel_id, (unsigned long long)my_token, (unsigned long long)epoch_,
             (unsigned long long)epoch, (int)resolved, (unsigned long long)closed_epoch);
    if (deviceChannelDebug()) CmiPrintf("[CHAN-STALE %d] %s; ignored\n", CkMyPe(), device_channel_last_resolved_older);
    return;
  }
  // The buffer's one credit, reconciled by sequence number rather than reset.
  // The reply's free flag describes the buffer as of the receiver's last take
  // (taken_seq_), and the receiver's DONEs, credits and the reply itself reach
  // this copy in any order. So: a direct put the receiver had not taken at the
  // reply will occupy the buffer (-1; its credit comes under this resolution);
  // a staged put it read after the reply does the same when its DONE is seen,
  // here if the DONE overtook the reply (dones_seen) or in onStagedDone
  // otherwise; a release under this resolution that overtook it (an early
  // credit) is +1 when it frees a put taken after the reply, or the put held
  // at it. Everything up to taken_seq_ is the free flag's.
  if (resolve_t0 > 0.0) { chan_stat_attach.add(CkWallTimer() - resolve_t0); resolve_t0 = 0.0; }
  acct_seq = taken_seq_;
  int c = free ? 1 : 0;
  occupant_credit_due = !free;
  {
    std::vector<uint64_t> keep;
    for (uint64_t sq : direct_issued) if (sq > acct_seq) { keep.push_back(sq); c--; }
    direct_issued.swap(keep);
  }
  for (uint64_t sq : dones_seen) if (sq > acct_seq) c--;
  dones_seen.clear();
  int early_credit = 0;
  if (my_token != 0) {
    DeviceChannelEarlyCredits& early = *CkpvAccess(device_channel_early_credits);
    auto it = early.find(my_token);
    if (it != early.end()) {
      std::vector<DeviceChannelEarlyCredit> keep;
      for (const DeviceChannelEarlyCredit& ec : it->second) {
        if (ec.epoch == epoch_ && (ec.seq > acct_seq || (ec.seq == acct_seq && !free))) {
          c++; early_credit++;
          if (ec.seq == acct_seq) occupant_credit_due = false;
        } else if (ec.epoch > epoch_) keep.push_back(ec);   // of a resolution still to come
      }
      if (keep.empty()) early.erase(it); else it->second.swap(keep);
    }
  }
  note(4, taken_seq_, epoch_, owner_pe, credit_slot_, c);
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-RESOLVED %d] channel %llx token %llx: resolution %llu applied (held %llu resolved %d closed %llu, free %d taken_seq %llu, early %d, direct puts in flight %zu, credits %d)\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)my_token, (unsigned long long)epoch_,
              (unsigned long long)epoch, (int)resolved, (unsigned long long)closed_epoch, (int)free, (unsigned long long)acct_seq,
              early_credit, direct_issued.size(), c);
  epoch = epoch_;
  if (dst.id != ep.id || dst.pe != ep.pe) {
    releaseDstView();
    dst = ep;
  } else {
    // The same buffer: this copy keeps its view of it.
    CkDeviceChannelEndpoint held;
    held.takeView(dst);
    dst = ep;
    dst.takeView(held);
  }
  generation = gen_;
  resolved = true;
  resolving = false;
  credits = c;
  credit_shm_pe = credit_pe;
  credit_shm_slot = credit_slot_;
  credits_seen = 0;
  // How this copy reaches the buffer. A copy (same process) or a copy through
  // the IPC mapping (same host) is issued here and waits for credits; anything
  // else is announced and read by the receiver, which needs no credit: its
  // read completes locally, nothing follows the data on its path, and on
  // Slingshot a read into device memory runs at the link's rate where a write
  // into it does not.
  tier = dst.mode();
  pull_mode = (tier == 2);
  if (pending.valid && (pull_mode || credits > 0)) {
    Pending p = pending;
    pending.valid = false;
    if (!pull_mode) { credits--; uncredited++; }
    issue(p.src, p.bytes, p.stream, p.done, p.tag);
  } else if (pending.valid) {
    // Queued before this resolution (put() lists a copy for the per-PE
    // shared-memory credit poll only when it queues resolved): the credit comes
    // through the word, and the owner's release can precede this reply's
    // application. List it, and read the word now.
    awaitShmCredit();
  }
}

// A put is queued behind a credit that comes through shared memory: list this
// copy for the per-PE poll and read the word once now.
void CkChannel::awaitShmCredit() {
  if (!pending.valid || !resolved || pull_mode || credit_shm_slot < 0) return;
  if (!shm_waiting) {
    shm_waiting = true;
    CkpvAccess(device_channel_shm_waiters)->push_back(this);
  }
  pollShmCredit();
}

void CkChannel::onClosing(uint64_t gen_, int owner_pe, uint64_t epoch_, int flags) {
  deviceChannelProgress();
  (void)gen_;
  if (flags & CHAN_CLOSING_DESTROYED) {
    destroyed = true;
    if (pending.valid) {
      CkAbort("CkPut: a put (tag %llu) waits on channel %llx, which its owner destroyed; no put may follow "
              "the destroy\n", (unsigned long long)pending.tag, (unsigned long long)channel_id);
    }
    if (deviceChannelDebug())
      CmiPrintf("[CHAN-DESTROY %d] channel %llx token %llx: the owner destroyed it (in_flight %d, ack %s)\n",
                CkMyPe(), (unsigned long long)channel_id, (unsigned long long)my_token, in_flight,
                (flags & CHAN_CLOSING_NOACK) ? "none" : "after the puts in flight");
  }
  if (flags & CHAN_CLOSING_NOACK) {
    // The answer to an attach made after the destroy: nothing of this copy
    // reaches the buffer.
    noteAnswered();
    resolved = false;
    resolving = false;
    credit_shm_slot = -1; credit_shm_pe = -1;
    if (shm_waiting) { deviceChannelShmUnlist(this); shm_waiting = false; }
    releaseDstView();
    return;
  }
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-CLOSE %d] channel %llx: closing of resolution %llu received (current %llu resolved %d in_flight %d pending %d)\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)epoch_, (unsigned long long)epoch,
              (int)resolved, in_flight, (int)pending.valid);
  if (epoch_ > closed_epoch) closed_epoch = epoch_;
  close_ack_pe = owner_pe;
  note(7, send_seq, epoch_, owner_pe, -1, in_flight);
  if (resolved && epoch_ < epoch) {
    // A closing of a resolution this copy already left behind: nothing of it is
    // in flight, the owner only needs the ack (it closes the current one next).
    sendCloseAck();
    return;
  }
  resolved = false;
  resolving = false;
  uncredited = 0;   // the next resolution's free flag accounts for the buffer
  credit_shm_slot = -1; credit_shm_pe = -1;
  if (shm_waiting) { deviceChannelShmUnlist(this); shm_waiting = false; }
  // The buffer is about to be freed: this copy's view of it goes with the ack,
  // once nothing of this copy is in flight.
  if (in_flight == 0) { releaseDstView(); sendCloseAck(); }
  else close_ack_due = true;
  // A put queued here for a credit goes to the receiver's new home as a staged
  // announce now, instead of waiting for the next resolution.
  if (pending.valid) {
    Pending p = pending;
    pending.valid = false;
    issueStaged(p.src, p.bytes, p.stream, p.done, p.tag);
  }
}

void CkChannel::sendCloseAck() {
  close_ack_due = false;
  note(8, last_direct_seq, epoch, close_ack_pe, -1, in_flight);
  auto* m = deviceChannelMsg<DeviceChannelCloseAck>(device_channel_closeack_handler);
  m->channel = channel_id;
  m->token = my_token;
  m->pe = CkMyPe();
  // The last put WRITTEN into the buffer: the owner carries its bytes in the
  // pup if their event is still queued. An announced put was read, not
  // written; reporting it would mark the buffer busy for nothing.
  m->last_seq = last_direct_seq;
  m->last_bytes = last_put_bytes;
  chanSendControl(close_ack_pe, sizeof(DeviceChannelCloseAck), m);
}

void CkChannel::onSrcDone(uint64_t seq) {
  deviceChannelProgress();
  if (in_flight > 0) in_flight--;
  note(9, seq, epoch, -1, -1, in_flight);
  if (sender_rec) sender_rec->noteMigrationRelease();
  if (in_flight == 0 && !stale_views.empty()) {
    for (const CkDeviceChannelEndpoint& v : stale_views) v.releaseView();
    stale_views.clear();
  }
  if (close_ack_due && in_flight == 0) { releaseDstView(); sendCloseAck(); }
}

// The receiver has read announced put `seq`: the source may be reused.
void CkChannel::onDone(uint64_t seq) {
  CkCallback cb(CkCallback::ignore);
  auto it = done_cbs.find(seq);
  if (it != done_cbs.end()) { cb = it->second; done_cbs.erase(it); }
  // Replaced sources whose every announced put has now been read.
  for (size_t i = 0; i < retired_srcs.size();) {
    if (done_cbs.empty() || done_cbs.begin()->first > retired_srcs[i].last_seq) {
      retired_srcs[i].ep.close();
      retired_srcs[i] = retired_srcs.back();
      retired_srcs.pop_back();
    } else i++;
  }
  onSrcDone(seq);
  if (cb.type != CkCallback::ignore) cb.send(NULL);
}

// The registered source of pull mode is replaced: closed now if every put
// announced from it has been read, else once the last one has (onDone).
void CkChannel::retireSource(uint64_t through_seq) {
  if (src_ep.id == 0) return;
  const bool outstanding = !done_cbs.empty() && done_cbs.begin()->first <= through_seq;
  if (outstanding) retired_srcs.push_back(Retired{src_ep, through_seq});
  else src_ep.close();
  src_ep = CkDeviceChannelEndpoint();
}

// This copy's registered sources, at its end: closed unless a read of one may
// still be in flight (deregistering memory under a transfer is worse than
// keeping a registration).
void CkChannel::closeSources() {
  if (!done_cbs.empty()) return;
  src_ep.close();
  src_ep = CkDeviceChannelEndpoint();
  for (Retired& r : retired_srcs) r.ep.close();
  retired_srcs.clear();
}

// An announced put: read it now if the buffer is free, else after release().
void CkChannel::onAnnounce(const CkChannelEvent& ev, const CkDeviceChannelEndpoint& src) {
  deviceChannelProgress();
  Queued q; q.ev = ev; q.src = src;
  if (deviceChannelDebug() && !pulls.empty() && ev.seq < pulls.back().ev.seq)
    CmiPrintf("[CHAN-ANNOUNCE-RX %d] channel %llx: put %llu arrived after put %llu (%zu queued, head %llu, "
              "taken_seq %llu, generation %llu)\n", CkMyPe(), (unsigned long long)channel_id,
              (unsigned long long)ev.seq, (unsigned long long)pulls.back().ev.seq, pulls.size(),
              (unsigned long long)pulls.front().ev.seq, (unsigned long long)taken_seq,
              (unsigned long long)generation);
  // Announces can arrive out of put order: one sent to the element's old home
  // is forwarded, and later ones sent to the new home can overtake it. The
  // queue is kept in put order, so its head is always the next put to read.
  pulls.insert(std::upper_bound(pulls.begin(), pulls.end(), ev.seq,
                                [](uint64_t s, const Queued& x) { return s < x.ev.seq; }),
               q);
  note(23, ev.seq, epoch, ev.sender_pe, -1, (int)pulls.size());
  if (is_owner && !busy && !pulling) startPull();
}

void CkChannel::startPull() {
  if (!is_owner || destroying || busy || pulling || pulls.empty()) return;
  // Puts are read in the order they were made: a direct put whose note is
  // still on its way is taken and released before an announced put that
  // followed it is read over the buffer.
  if (pulls.front().ev.seq != taken_seq + 1) return;
  Queued q = pulls.front();
  pulls.erase(pulls.begin());
  pulling = true;
  pull_ev = q.ev;
  pull_src = q.src;
  pull_src.cnt = q.ev.bytes;
  if (pull_src.cnt > cap) {
    CkAbort("CkChannel: announced put of %zu bytes into a channel of %zu\n", pull_src.cnt, cap);
  }
  // The read writes this buffer outside every stream the element uses: the
  // element must not leave with it in flight.
  if (owner_known) {
    CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(owner_mgr);
    CkLocRec* rec = mgr ? mgr->localRecord(owner_id) : NULL;
    if (rec) rec->noteMigrationHold(CkMigrationHoldKind::DeviceChannel);
  }
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-READ %d] channel %llx: put %llu (%zu bytes) from pe %d, %s\n", CkMyPe(),
              (unsigned long long)channel_id, (unsigned long long)pull_ev.seq, pull_src.cnt, pull_ev.sender_pe,
              pull_src.cnt == 0 ? "nothing to read" : pull_src.mode() == 2 ? "RDMA" : "copy");
  if (pull_src.cnt == 0) { onPulled(); return; }   // a zero-byte put: the note alone
  chanRead(dst, pull_src, pull_src.cnt, CkCallback(deviceChannelPulledFn, (void*)new DeviceChannelPulled{channel_id}));
}

// The read completed: the application's DATA event, and DONE to the sender.
void CkChannel::onPulled() {
  deviceChannelProgress();
  pulling = false;
  pull_src.releaseView();
  // The buffer holds unconsumed data from now until release(): the application
  // may take the DATA event much later (an SDAG waits for its tag), and the
  // next announce must not be read over it.
  busy = true;
  // Until event() takes it, these bytes are in the buffer and nowhere else: a
  // pack in between must carry them, and unseenBytes() is how the owner learns
  // that.
  landed_unseen = pull_ev.bytes;
  landed_seq = pull_ev.seq;
  note(22, pull_ev.seq, epoch, pull_ev.sender_pe, -1, (int)pull_ev.bytes);
  if (owner_known) {
    CkLocMgr* mgr = (CkLocMgr*)CkLocalBranch(owner_mgr);
    CkLocRec* rec = mgr ? mgr->localRecord(owner_id) : NULL;
    if (rec) rec->noteMigrationRelease();
  }
  auto* d = deviceChannelMsg<DeviceChannelDone>(device_channel_done_handler);
  d->token = pull_ev.sender_token;
  d->channel = channel_id;
  d->seq = pull_ev.seq;
  chanSendControl(pull_ev.sender_pe, sizeof(DeviceChannelDone), d);
  if (destroying) { destroyCheck(); return; }   // read before the destroy; nobody takes it
  CkChannelEvent ev = pull_ev;
  ev.kind = CkChannelEvent::DATA;
  CkDataMsg* note = CkDataMsg::buildNew((int)sizeof(ev), &ev);
  CkSetRefNum(note, (CMK_REFNUM_TYPE)ev.tag);
  arrived.send(note);
}

void CkChannel::issue(const void* src, size_t bytes, hapiStream_t stream,
                            const CkCallback& src_done, uint64_t tag) {
  const uint64_t seq = ++send_seq;
  note(0, seq, epoch, dst.pe, credit_shm_slot, credits);
  last_stream = stream;
  // What the closing ack reports as written into the owner's buffer and what
  // the credits account for: a direct put (and a zero-byte one, whose note
  // alone goes). An announced put is read by the owner when it is ready, so
  // it is in neither.
  if (!(pull_mode && bytes > 0)) {
    direct_issued.push_back(seq);
    last_put_bytes = bytes;
    last_direct_seq = seq;
  }
  if (shm_waiting && !pending.valid) { deviceChannelShmUnlist(this); shm_waiting = false; }
  if (my_token == 0) {
    my_token = deviceChannelToken();
    (*CkpvAccess(device_channel_senders))[my_token] = this;
    deviceChannelMarkHeld();
  }
  CkChannelEvent ev;
  memset(&ev, 0, sizeof(ev));
  ev.kind = CkChannelEvent::DATA;
  ev.channel = channel_id;
  ev.generation = generation;
  ev.seq = seq;
  ev.bytes = bytes;
  ev.sender_pe = CkMyPe();
  ev.sender_token = my_token;
  ev.tag = tag;
  // Nothing to move: the notification goes now and the source is done. The
  // receiver still releases, as for any put. Not when the receiver reads: a
  // put there is issued without a credit, so this note would overtake the
  // previous put's release at the receiver; the announce queue keeps the
  // order, and the receiver takes a zero-byte announce as the note alone.
  if (bytes == 0 && !pull_mode) {
    in_flight++;
    CkDataMsg* note = CkDataMsg::buildNew((int)sizeof(ev), &ev);
    CkSetRefNum(note, (CMK_REFNUM_TYPE)tag);
    arrived.send(note);
    deviceChannelSrcDoneFn(new DeviceChannelSrcDone{my_token, seq, src_done}, NULL);
    return;
  }
  if (pull_mode) {
    // The receiver reads: the source is opened once per buffer (registered
    // for a reader that cannot map it), the user's source-done waits for the
    // receiver's DONE, and the announce goes when the producing stream is
    // complete. Several puts may be outstanding; the receiver queues them and
    // reads in order as its buffer frees.
    if (bytes > 0) {
      if (src_ep.id == 0 || src_ep.ptr != src || bytes > src_ep.cnt) {
        retireSource(src_ep_last);
        src_ep = CkDeviceChannelEndpoint(src, bytes);
        src_ep.open();
        src_ep.rdma_valid = src_ep.registration(&src_ep.rdma);   // without one the reader must map it
      }
      src_ep_last = seq;
    }
    done_cbs[seq] = src_done;
    in_flight++;
    ev.kind = CkChannelEvent::ANNOUNCE;
    CkDeviceChannelEndpoint a = src_ep;
    a.cnt = bytes;
    if (a.rdma_valid) a.rdma.cnt = bytes;
    PUP::sizer sz;
    sz | a;
    std::vector<char> buf(sizeof(ev) + sz.size());
    memcpy(buf.data(), &ev, sizeof(ev));
    PUP::toMem tm(buf.data() + sizeof(ev));
    tm | a;
    CkDataMsg* ann = CkDataMsg::buildNew((int)buf.size(), buf.data());
    hapiAddCallback(stream, CkCallback(deviceChannelAnnounceReadyFn, (void*)new DeviceChannelAnnounce{control, ann}));
    return;
  }
  // A copy within the process or through the IPC mapping: into this PE's open
  // batch on the producing stream, whose completion delivers the receiver's
  // note (through the owner's shared-memory ring for a same-host pair) and the
  // source-done.
  CkCallback note_cb = arrived;
  void* note_msg = nullptr;
  if (chanShmPair(dst.pe)) {
    note_cb = CkCallback(deviceChannelShmNoteFn, (void*)new DeviceChannelShmNote{chanShmIndexOf(dst.pe), ev, arrived});
  } else {
    CkDataMsg* note = CkDataMsg::buildNew((int)sizeof(ev), &ev);
    CkSetRefNum(note, (CMK_REFNUM_TYPE)tag);
    note_msg = note;
  }
  void* dptr = (tier == 0) ? (void*)dst.ptr : dst.view();
  if (dptr == nullptr)
    CkAbort("CkChannel::put: channel %llx has no mapping of PE %d's buffer\n",
            (unsigned long long)channel_id, dst.pe);
  in_flight++;
  deviceChannelBatchAdd(stream, dptr, src, bytes, DeviceChannelBatchEntry{my_token, seq, src_done, note_cb, note_msg});
}

// A put while the receiver's channel is closed (its element is migrating), or
// while earlier such puts are still unread: the bytes are copied to a staging
// buffer on the producing stream, the application's source is released as soon
// as that copy has read it (src_done), and the staging buffer is announced to
// the receiving element -- an element message, which the location manager
// forwards, so it is waiting at the new home when the element reopens and
// reads it in put order (startPull). Nothing holds the sender; the sending
// element is held by one migration hold until the receiver's DONE frees
// the staging buffer (device_channel_done_bridge), so it does not move with
// one unread. Balance: the receiver's read takes the buffer as a direct put
// would and its release credits, so this side debits one credit at the DONE
// (onStagedDone) and the two pair off.
struct DeviceChannelStagedCopied { CkCallback user; };
static void deviceChannelStagedCopiedFn(void* param, void* msg) {
  auto* d = (DeviceChannelStagedCopied*)param;
  if (d->user.type != CkCallback::ignore) d->user.send(msg);
  delete d;
}

void CkChannel::issueStaged(const void* src, size_t bytes, hapiStream_t stream,
                                  const CkCallback& src_done, uint64_t tag) {
  note(2, send_seq, epoch, dst.pe, -1, staged_outstanding);
  if (my_token == 0) {
    my_token = deviceChannelToken();
    (*CkpvAccess(device_channel_senders))[my_token] = this;
    deviceChannelMarkHeld();
  }
  void* stage = bytes > 0 ? CkDeviceMalloc(bytes) : nullptr;   // aborts when the device has no memory
  const uint64_t seq = ++send_seq;   // in the one sequence with direct puts: the receiver reads in order
  CkDeviceChannelEndpoint sep;
  if (bytes > 0) {
    hapiCheck(hapiMemcpyAsync(stage, src, bytes, hapiMemcpyDeviceToDevice, stream));
    sep = CkDeviceChannelEndpoint(stage, bytes);
    sep.open();   // not registered: a reader that cannot map it asks for the registration (chanRead)
  }
  // The application's source is free once the copy has read it.
  hapiAddCallback(stream, CkCallback(deviceChannelStagedCopiedFn, (void*)new DeviceChannelStagedCopied{src_done}));
  CkChannelEvent ev;
  memset(&ev, 0, sizeof(ev));
  ev.kind = CkChannelEvent::ANNOUNCE;
  ev.channel = channel_id;
  ev.generation = generation;
  ev.seq = seq;
  ev.bytes = bytes;
  ev.sender_pe = CkMyPe();
  ev.sender_token = my_token;
  ev.tag = tag;
  PUP::sizer sz;
  sz | sep;
  std::vector<char> buf(sizeof(ev) + sz.size());
  memcpy(buf.data(), &ev, sizeof(ev));
  PUP::toMem tm(buf.data() + sizeof(ev));
  tm | sep;
  CkDataMsg* ann = CkDataMsg::buildNew((int)buf.size(), buf.data());
  (*CkpvAccess(device_channel_staged))[std::make_pair(my_token, seq)] =
      DeviceChannelStaged{stage, sep, holder_mgr, holder_elem, holder_known, CkWallTimer()};
  staged_outstanding++;
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-STAGED %d] channel %llx token %llx: put %llu (%zu bytes, tag %llu) staged at %p; %d outstanding\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)my_token, (unsigned long long)seq, bytes,
              (unsigned long long)tag, stage, staged_outstanding);
  // Announced once the copy is complete on the stream.
  hapiAddCallback(stream, CkCallback(deviceChannelAnnounceReadyFn, (void*)new DeviceChannelAnnounce{control, ann}));
  // The new home answers after reopen.
  if (!resolved && !resolving) requestResolve();
}

// The receiver read a staged put (its DONE; the staging buffer is already
// freed by the handler): the read took the buffer as a direct put would, and
// the receiver's release of it will credit, so one credit is debited here.
void CkChannel::onStagedDone(uint64_t seq) {
  deviceChannelProgress();
  note(19, seq, epoch, -1, -1, staged_outstanding);
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-DONE-RX %d] channel %llx token %llx: staged put %llu read by the owner: credits %d staged %d pending %d resolved %d epoch %llu\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)my_token, (unsigned long long)seq, credits,
              staged_outstanding, (int)pending.valid, (int)resolved, (unsigned long long)epoch);
  if (staged_outstanding > 0) staged_outstanding--;
  // Unresolved: the next reply's free flag speaks for every put up to its
  // taken_seq, so the DONE is kept and reconciled there. Resolved: a put read
  // after the reply is debited here; one read before it was counted by its
  // free flag.
  if (!resolved) dones_seen.push_back(seq);
  else if (seq > acct_seq) credits--;
  // No put is queued behind staged ones: put() stages while any is outstanding.
  CkAssert(!pending.valid);
}

// A credit under the current resolution frees one put: the one held at the
// reply first (not in direct_issued, which the reply's reconciliation pruned),
// then the oldest direct put. seq names it when the credit came as a message;
// 0 (shared memory) takes the put order.
void CkChannel::creditedPut(uint64_t seq) {
  if (occupant_credit_due && (seq == 0 || seq <= acct_seq)) { occupant_credit_due = false; return; }
  occupant_credit_due = false;
  if (direct_issued.empty()) return;
  if (seq != 0) {
    for (size_t i = 0; i < direct_issued.size(); i++)
      if (direct_issued[i] == seq) { direct_issued.erase(direct_issued.begin() + i); return; }
    if (seq < direct_issued.front()) return;   // a staged put's release: no direct put freed
  }
  direct_issued.erase(direct_issued.begin());
}

void CkChannel::onCredit(uint64_t seq, uint64_t epoch_) {
  deviceChannelProgress();
  note(5, seq, epoch_, -1, -1, credits);
  if (deviceChannelDebug())
    CmiPrintf("[CHAN-CREDIT-RX %d] channel %llx token %llx: credit for put %llu epoch %llu arrives: resolved %d resolving %d epoch %llu credits %d staged %d pending %d uncredited %d\n",
              CkMyPe(), (unsigned long long)channel_id, (unsigned long long)my_token, (unsigned long long)seq, (unsigned long long)epoch_,
              (int)resolved, (int)resolving, (unsigned long long)epoch, credits, staged_outstanding, (int)pending.valid, uncredited);
  if (pull_mode && resolved && epoch_ == epoch) return;   // the receiver reads when it is ready
  // A credit of another resolution (the owner released after it closed this
  // copy, or before it answered the current request) is already in the free
  // flag the next Resolved carries, or will be; counting it would allow two
  // puts into one buffer.
  if (epoch_ > epoch && my_token != 0) {
    // Ahead of its resolution (see device_channel_early_credits).
    (*CkpvAccess(device_channel_early_credits))[my_token].push_back(DeviceChannelEarlyCredit{epoch_, seq});
    device_channel_credits_early++;
    note(20, seq, epoch_, -1, -1, credits);
    snprintf(device_channel_last_early, sizeof(device_channel_last_early),
             "channel %llx put %llu of resolution %llu while current %llu resolved %d resolving %d pending %d",
             (unsigned long long)channel_id, (unsigned long long)seq, (unsigned long long)epoch_,
             (unsigned long long)epoch, (int)resolved, (int)resolving, (int)pending.valid);
    return;
  }
  if (!resolved || epoch_ != epoch) {
    device_channel_credits_refused++;
    note(21, seq, epoch_, -1, -1, credits);
    snprintf(device_channel_last_refused, sizeof(device_channel_last_refused),
             "channel %llx put %llu of resolution %llu while current %llu resolved %d resolving %d pending %d credits %d",
             (unsigned long long)channel_id, (unsigned long long)seq, (unsigned long long)epoch_,
             (unsigned long long)epoch, (int)resolved, (int)resolving, (int)pending.valid, credits);
    if (deviceChannelDebug())
      CmiPrintf("[CHAN-STALE %d] channel %llx: credit for put %llu of resolution %llu dropped (current %llu, resolved %d)\n",
                CkMyPe(), (unsigned long long)channel_id, (unsigned long long)seq, (unsigned long long)epoch_,
                (unsigned long long)epoch, (int)resolved);
    if (pending.valid && !resolved && !resolving) requestResolve();
    return;
  }
  credits++;
  if (uncredited > 0) uncredited--;
  creditedPut(seq);
  // As in pollShmCredit and onResolved: a credit can arrive
  // after a later put's DONE has already debited the count (the two control
  // messages are not ordered), and the buffer then still holds that put.
  if (!pending.valid || credits <= 0) return;
  Pending p = pending;
  pending.valid = false;
  credits--;
  uncredited++;
  issue(p.src, p.bytes, p.stream, p.done, p.tag);
}

void CkChannel::pup(PUP::er& p) {
  p|moved_from;
  if (moved_from != 0) return;   // an original left by a copy carries nothing else
  p|dst;
  p|arrived;
  p|control;
  p|channel_id;
  p|generation;
  p|cap;
  p|owner_id;
  p|owner_known;
  p|owner_mgr;
  p|busy;
  p|epoch;
  p|sender_known;
  p|sender_pe;
  p|sender_token;
  p|sender_mgr;
  p|sender_elem;
  p|destroyed;
  // A receiver may move between event() and release(): the taken event goes
  // with it, so the release at the new home finds it (the credit then goes
  // nowhere, and the sender learns the buffer is free when it re-resolves).
  p|have_last;
  p((char*)&last, sizeof(last));
  p|send_seq;
  p|taken_seq;
  p|landed_unseen;
  p|landed_seq;
  p|last_put_bytes;
  p|last_direct_seq;
  // Direct puts not credited back travel too. A put's bytes are in the
  // receiver's buffer before its note is taken, and the reply to the new
  // home's resolve reports the buffer as of the receiver's last take, so
  // onResolved counts each of these puts after that take against the credit.
  int nd = (int)direct_issued.size();
  p|nd;
  if (p.isUnpacking()) direct_issued.resize(nd);
  for (int i = 0; i < nd; i++) p|direct_issued[i];
  // Announced puts not yet read travel with the element; the sources stay
  // valid until DONE, which the new home sends after reading them.
  int np = (int)pulls.size();
  p|np;
  if (p.isUnpacking()) pulls.resize(np);
  for (int i = 0; i < np; i++) { p((char*)&pulls[i].ev, sizeof(pulls[i].ev)); p|pulls[i].src; }
  int nw = (int)waiting.size();
  p|nw;
  if (p.isUnpacking()) waiting.resize(nw);
  for (int i = 0; i < nw; i++) { p|waiting[i].pe; p|waiting[i].token; p|waiting[i].mgr; p|waiting[i].elem; }
  if (p.isUnpacking()) {
    // A copy, whichever side it lands on, starts unresolved and unregistered:
    // the receiver re-opens it (reopen) and senders re-resolve.
    is_owner = false;
    sender_closed = sender_known;
    closing_gen = 0;
    closing_sent = false;
    resolved_during_closing = false;
    closing_rec = NULL;
    resolved = false;
    resolving = false;
    credits = 0;
    uncredited = 0;
    pull_mode = false;
    tier = 0;
    done_cbs.clear();
    pulling = false;
    memset(&pull_ev, 0, sizeof(pull_ev));
    pull_src = CkDeviceChannelEndpoint();
    closed_epoch = 0;   // a new token: nothing stale can reach this copy
    in_flight = 0;
    staged_outstanding = 0;   // a holder does not move with a staged put unread (it holds the element)
    acct_seq = 0; occupant_credit_due = false;
    // The DONEs seen while unresolved pair with a reply to the old token, which
    // is dropped; the reply to this copy's new resolve comes after those reads,
    // and its taken_seq (landed_seq for a read not yet taken) includes them.
    dones_seen.clear();
    close_ack_due = false;
    close_ack_pe = -1;
    my_token = 0;
    credit_shm_slot = -1; credit_shm_pe = -1; credits_seen = 0; shm_waiting = false;
    credit_slot = -1; credit_slot_pe = -1;
    hist_n = 0; note(18, send_seq, epoch, CkMyPe());
    sender_rec = NULL;
    holder_elem = 0;
    holder_known = false;
    unanswered = 0; request_held = false;
    pending.valid = false;
    src_ep = CkDeviceChannelEndpoint();
    src_ep_last = 0;
    retired_srcs.clear();
    stale_views.clear();
    destroying = false; destroy_hold = false; self_owned = false; closing_held = false;
    destroy_cb = CkCallback(CkCallback::ignore);
    closing_t0 = 0.0; resolve_t0 = 0.0;
    // A restart: the channel is exchanged again, possibly under the same id (operator='s check).
    if (p.isCheckpoint()) send_seq = 0;
  }
}

/****************************** Control events and migration hooks ******************************/

// ArrayElement::ckDeviceChannelControl: a sender's resolve or announce for one
// of this element's channels, delivered where the element lives.
void CkDeviceChannelControl(void* msg) {
  CkDataMsg* m = (CkDataMsg*)msg;
  if (m->getLength() < (int)sizeof(CkChannelEvent)) {
    CkAbort("CkDeviceChannelControl: not a channel event (%d bytes)\n", m->getLength());
  }
  CkChannelEvent ev;
  memcpy(&ev, m->getData(), sizeof(ev));
  CkChannel* c = deviceChannelOwner(ev.channel);
  if (c == NULL && CkpvAccess(device_channel_destroyed)->count(ev.channel)) {
    // Destroyed here, and its owner object is gone.
    if (ev.kind == CkChannelEvent::RESOLVE) chanSendDestroyed(ev.channel, ev.sender_pe, ev.sender_token);
    else if (ev.kind == CkChannelEvent::ANNOUNCE) chanDropAnnounce(ev.channel, ev);
    delete m;
    return;
  }
  if (c == NULL) {
    CkAbort("CkChannel: a control event for channel %llx reached PE %d, where its element "
            "holds no channel of that id; an element's pup must carry its channels, call arriving() on "
            "unpack and reopen() them on the new buffers\n", (unsigned long long)ev.channel, CkMyPe());
  }
  c->event(m);
  delete m;
}

void CkDeviceChannelsBeforeMigrate(CkLocRec* rec) {
  if (!device_channel_batch_ready) return;
  DeviceChannelTable& tab = *CkpvAccess(device_channel_owners);
  if (tab.empty()) return;
  const CmiUInt8 id = rec->getID();
  const int mgr = rec->getLocMgr()->ckGetGroupID().idx;
  std::vector<CkChannel*> owned;
  for (auto& kv : tab)
    if (kv.second->ownedBy(mgr, id)) owned.push_back(kv.second);
  for (CkChannel* c : owned) c->closingForMigration(rec);
}

void CkDeviceChannelsMigrationDropped(CkLocRec* rec) {
  if (!device_channel_batch_ready) return;
  DeviceChannelTable& tab = *CkpvAccess(device_channel_owners);
  if (tab.empty()) return;
  const CmiUInt8 id = rec->getID();
  const int mgr = rec->getLocMgr()->ckGetGroupID().idx;
  for (auto& kv : tab)
    if (kv.second->ownedBy(mgr, id)) kv.second->migrationDropped();
}

void CkDeviceChannelsPack(CkLocRec* rec) {
  if (!device_channel_batch_ready) return;
  DeviceChannelTable& tab = *CkpvAccess(device_channel_owners);
  if (tab.empty()) return;
  const CmiUInt8 id = rec->getID();
  const int mgr = rec->getLocMgr()->ckGetGroupID().idx;
  std::vector<CkChannel*> owned;
  for (auto& kv : tab)
    if (kv.second->ownedBy(mgr, id)) owned.push_back(kv.second);
  for (CkChannel* c : owned) c->packForMigration();
}

#endif // CMK_GPU
