// AMPI_GPU_Iinvoke_wr and AMPI_GPU_Invoke_wr, on a CUDA or a HIP build.
//
// Each rank enqueues a work request with one buffer: HAPI copies it to the
// device, the request's runKernel sets every byte there with hapiMemsetAsync
// (so the test needs no device code and builds with ampicxx alone), and HAPI
// copies it back. The rank blocks in MPI_Wait, or inside AMPI_GPU_Invoke_wr,
// until HAPI's completion callback resumes it, and then checks the bytes. The
// value differs per rank and per call, so a request that completed another
// rank's buffer, or returned before the copy back, is caught.
#include <stdio.h>
#include <string.h>
#include "mpi.h"
#include "hapi.h"

static void setBytes(hapiWorkRequest* wr, hapiStream_t stream, void** deviceBuffers)
{
  const unsigned char value = *(const unsigned char*)wr->getUserData();
  hapiCheck(hapiMemsetAsync(deviceBuffers[wr->getBufferID(0)], value,
                            wr->buffers[0].size, stream));
}

// HAPI owns the request and frees it, and the device buffer, on completion.
static hapiWorkRequest* makeRequest(unsigned char* buf, size_t n, unsigned char value)
{
  memset(buf, 0, n);
  hapiWorkRequest* wr = hapiCreateWorkRequest();
  wr->addBuffer(buf, n, true, true, true);
  wr->setRunKernel(setBytes);
  wr->copyUserData(&value, sizeof(value));
  return wr;
}

static int countWrong(const unsigned char* buf, size_t n, unsigned char value,
                      int rank, const char* call)
{
  size_t wrong = 0;
  for (size_t i = 0; i < n; i++)
    if (buf[i] != value) wrong++;
  if (wrong != 0)
    printf("[%d] FAIL %s: %zu of %zu bytes are not 0x%02x (byte 0 is 0x%02x)\n",
           rank, call, wrong, n, value, buf[0]);
  return wrong != 0;
}

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  // Per-rank state lives on the stack: AMPI ranks on one PE share globals.
  const size_t n = 1 << 20;
  unsigned char* buf = NULL;
  hapiCheck(hapiMallocHost((void**)&buf, n));
  int errors = 0;

  const unsigned char first = (unsigned char)(0x10 + rank % 100);
  MPI_Request req;
  int rc = AMPI_GPU_Iinvoke_wr(makeRequest(buf, n, first), &req);
  if (rc != MPI_SUCCESS) {
    printf("[%d] FAIL AMPI_GPU_Iinvoke_wr returned %d\n", rank, rc);
    errors++;
  }
  MPI_Wait(&req, MPI_STATUS_IGNORE);
  errors += countWrong(buf, n, first, rank, "AMPI_GPU_Iinvoke_wr + MPI_Wait");

  const unsigned char second = (unsigned char)(0x80 + rank % 100);
  rc = AMPI_GPU_Invoke_wr(makeRequest(buf, n, second));
  if (rc != MPI_SUCCESS) {
    printf("[%d] FAIL AMPI_GPU_Invoke_wr returned %d\n", rank, rc);
    errors++;
  }
  errors += countWrong(buf, n, second, rank, "AMPI_GPU_Invoke_wr");

  hapiCheck(hapiFreeHost(buf));

  int total = 0;
  MPI_Allreduce(&errors, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) {
    if (total == 0) printf("gpu_invoke_wr test passed on %d ranks\n", size);
    else printf("gpu_invoke_wr test FAILED: %d errors\n", total);
  }
  // AMPI's MPI_Finalize never returns (it ends in AMPI_Exit(0)), so a
  // failure must be reported through the exit status of MPI_Abort.
  if (total != 0) MPI_Abort(MPI_COMM_WORLD, 1);
  MPI_Finalize();
  return 0;
}
