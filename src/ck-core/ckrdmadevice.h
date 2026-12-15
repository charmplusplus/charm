#ifndef _CKRDMADEVICE_H_
#define _CKRDMADEVICE_H_

/* Charm++-level device zerocopy over conv-rdmadevice.h. */
#include "charm-config.h"


#include "ckcallback.h"
#include "conv-rdmadevice.h"

#if CMK_GPU
#include "hapi_portable.h"

#define CkNcpyModeDevice CmiNcpyModeDevice
#define CkDeviceStatus CmiDeviceStatus

#define CK_DEVICE_ACK_CAP 8

// Destination PE of a device send to an array element whose location the
// sending PE does not have (CkLocMgr::whichPe is -1): the message is routed
// through the element's home, so the sender cannot tell which process will
// receive it. CkRdmaDeviceOnSender then registers the buffers with the
// network, which a receiver in any other process can read, and the receiver
// copies on the device instead if it turns out to be in the sender's process.
#define CK_DEVICE_DEST_UNKNOWN (-2)

struct CkDeviceBufferPost {
  // CUDA stream for device transfers
  hapiStream_t hapi_stream;

  // Use per-thread stream by default
  CkDeviceBufferPost() : hapi_stream(hapiStreamPerThread) {}
};

class CkDeviceBuffer : public CmiDeviceBuffer {
public:
  // Callback to be invoked on the sender/receiver
  CkCallback cb;

  // Piggybacked acknowledgements (reconverse RDMA path).  ack_id is the id
  // the sender minted for THIS buffer (0: nothing to acknowledge); the
  // receiver returns it, and the sender resolves it locally to a release
  // of a per-message registration and/or the source callback.  Its top bit
  // says the id carries a source callback, which the receiver returns at
  // once rather than holding for the piggyback.  acks[] is the block of ids
  // this MESSAGE carries back to its destination PE; only the first buffer
  // of a message carries any, the rest pup one zero byte.
  uint64_t ack_id = 0;
  unsigned char ack_count = 0;
  uint64_t acks[CK_DEVICE_ACK_CAP];

  CkDeviceBuffer() : CmiDeviceBuffer() {
    cb = CkCallback(CkCallback::ignore);
  }

  explicit CkDeviceBuffer(const void* ptr_) : CmiDeviceBuffer(ptr_, 0) {
    cb = CkCallback(CkCallback::ignore);
  }

  explicit CkDeviceBuffer(const void* ptr_, const CkCallback& cb_) : CmiDeviceBuffer(ptr_, 0) {
    cb = cb_;
  }

  explicit CkDeviceBuffer(const void* ptr_, hapiStream_t hapi_stream_) : CmiDeviceBuffer(ptr_, 0) {
    cb = CkCallback(CkCallback::ignore);
    hapi_stream = hapi_stream_;
  }

  explicit CkDeviceBuffer(const void* ptr_, const CkCallback& cb_, hapiStream_t hapi_stream_) : CmiDeviceBuffer(ptr_, 0) {
    cb = cb_;
    hapi_stream = hapi_stream_;
  }

  explicit CkDeviceBuffer(const void* ptr_, size_t cnt_) : CmiDeviceBuffer(ptr_, cnt_) {
    cb = CkCallback(CkCallback::ignore);
  }

  explicit CkDeviceBuffer(const void* ptr_, size_t cnt_, const CkCallback& cb_) : CmiDeviceBuffer(ptr_, cnt_) {
    cb = cb_;
  }

  explicit CkDeviceBuffer(const void* ptr_, size_t cnt_, hapiStream_t hapi_stream_) : CmiDeviceBuffer(ptr_, cnt_) {
    cb = CkCallback(CkCallback::ignore);
    hapi_stream = hapi_stream_;
  }

  explicit CkDeviceBuffer(const void* ptr_, size_t cnt_, const CkCallback& cb_, hapiStream_t hapi_stream_) : CmiDeviceBuffer(ptr_, cnt_) {
    cb = cb_;
    hapi_stream = hapi_stream_;
  }

  void pup(PUP::er &p) {
    CmiDeviceBuffer::pup(p);
    p|cb;
    p|ack_id;
    p|ack_count;
    PUParray(p, acks, ack_count);
  }

  friend void CkRdmaDeviceIssueRgets(envelope *env, Chare *recvObj, int numops, void **arrPtrs, int *arrSizes, CkDeviceBufferPost *postStructs);
};

void CkRdmaDeviceRecvHandler(void* data);
void CkRdmaDeviceRecvHandler(void* data, void* msg);
// After a device post entry method of recvObj (null for CkDyn, which does not
// deliver through generated code): issues the transfers of env's buffers.
void CkRdmaDeviceIssueRgets(envelope *env, Chare *recvObj, int numops, void **arrPtrs, int *arrSizes, CkDeviceBufferPost *postStructs);
void CkRdmaDeviceOnSender(int dest_pe, int numops, CkDeviceBuffer** buffers);
// How many device sends of this process went by RDMA because the
// communication buffer or the sending PE's IPC event slots were full
// (+gpushm), since the last call.
int CkRdmaDeviceTakeCommFallbacks();

extern "C" {
  /* implementations arrive with stage 9.2 (reconverse D2D in ckrdmadevice.C);
   * the init.C registration site is gated to match */
  void* loopback_bridge(void* arg);
  extern int loopback_handler;
  void* device_dereg_bridge(void* arg);
  extern int device_dereg_handler;
  void* device_ack_bridge(void* arg);
  extern int device_ack_handler;
}

// Device pool (hapiDevPool* in hapi.h): segments registered lazily, whole, on
// first network use. Every other device buffer is registered per message and
// released on completion; holding registrations across messages is the
// network layer's registration cache to do. Allocation and free are host-side
// bookkeeping; a free does not wait for device work on the block, so a block
// still being read must not be freed (or must go through hapiFreeAsync; a
// pup_buffer_device buffer goes through hapiFreeMigratable once that work is
// done).
// Aborts when the device has no memory for the request (hapiMalloc under
// +gpupool returns the error instead).
void* CkDeviceMalloc(size_t size);
void CkDeviceFree(void* ptr);
// +gpupool: the pool is the runtime's allocation policy (hapiMalloc, migration
// payloads and receive arenas come from it).
bool CkDevicePoolOn();
// Per-PE init of the device zerocopy path (idle-time ack flush, options).
void CkRdmaDeviceInit(char** argv);
// Called on each PE when its exit sequence reaches ConverseExit: after it, a
// device channel closed at process exit does not deregister its buffer.
void CkRdmaDeviceExit();

#include "ckdevicechannel.h"

#endif // CMK_GPU

#endif
