#ifndef _CKRDMAUTILS_H
#define _CKRDMAUTILS_H

/* Declarations that match reconverse's own rdma machinery. */
#include "charm-config.h"


/* CMK_GPU gates the device RDMA declarations below. Under reconverse the
 * converse.h on the include path is reconverse's and does not pull in
 * conv-mach-opt.h, and several translation units (e.g. ckrdma.C) include this
 * header before charm.h. Without this include those builds would silently
 * compile the non-GPU version of this header and then fail later in
 * conv-rdmadevice.h, where CMK_GPU is set. Reconverse's own copy of this
 * header tests CMK_CUDA || CMK_HIP, which its converse_config.h defines; the
 * two agree in every build. */
#include "conv-mach-opt.h"
#include "converse.h"
#include <stdio.h>
#include <stddef.h>

#if CMK_GPU
enum DeviceRecvType {
  DEVICE_RECV_TYPE_CHARM,
  DEVICE_RECV_TYPE_AMPI
};

typedef struct DeviceRdmaInfo_ {
  int n_ops; // Number of RDMA operations, i.e. number of buffers being sent
  int counter; // Used to track the number of completed RDMA operations
  void* msg; // Charm++ message to be (re-)enqueued after all operations complete
} DeviceRdmaInfo;

typedef struct DeviceRdmaOp_ {
  const void* dest_ptr;
  size_t size;
  DeviceRdmaInfo* info;
  void* src_cb;
  void* dst_cb;
  uint64_t tag;
  int dest_pe;
  int src_pe;
  int src_mpi_rank;
  int dest_mpi_rank;
} DeviceRdmaOp;

typedef struct DeviceRdmaOpMsg_ {
  char header[CmiMsgHeaderSizeBytes];
  DeviceRdmaOp* op;
} DeviceRdmaOpMsg;
#endif // CMK_GPU

#ifdef __cplusplus
extern "C" {
#endif

int getNcpyOpInfoTotalSize(
  int srcLayerSize,
  int srcAckSize,
  int destLayerSize,
  int destAckSize);

void setNcpyOpInfo(
  const void *srcPtr,
  char *srcLayerInfo,
  int srcLayerSize,
  char *srcAck,
  int srcAckSize,
  size_t srcSize,
  unsigned short int srcRegMode,
  unsigned short int srcDeregMode,
  unsigned short int isSrcRegistered,
  int srcPe,
  const void *srcRef,
  const void *destPtr,
  char *destLayerInfo,
  int destLayerSize,
  char *destAck,
  int destAckSize,
  size_t destSize,
  unsigned short int destRegMode,
  unsigned short int destDeregMode,
  unsigned short int isdestRegistered,
  int destPe,
  const void *destRef,
  int rootNode,
  NcpyOperationInfo *ncpyOpInfo,
  void *deviceRdmaOpInfo);  // reconverse's definition takes this argument; see performEmApiRget

void resetNcpyOpInfoPointers(NcpyOperationInfo *ncpyOpInfo);

void setReverseModeForNcpyOpInfo(NcpyOperationInfo *ncpyOpInfo);

#ifdef __cplusplus
}
#endif

#endif
