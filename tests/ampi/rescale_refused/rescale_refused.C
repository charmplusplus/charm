// An AMPI program in 2 processes asks for a rescale that removes PE 1. It must
// be refused, and the ranks must go on.

#include <stdio.h>
#include <string.h>

#include "charm++.h"
#include "ckrescale.h"
#include "mpi.h"

static int replies = 0;

static void reply(void *, void *msg) {
  const CkRescaleReply *r = (CkRescaleReply *)((CkDataMsg *)msg)->getData();
  if (r->outcome != CK_RESCALE_REFUSED || strstr(r->text, "[combo P72]") == nullptr ||
      strstr(r->text, "[combo P26]") != nullptr)
    CkAbort("rescale_refused: outcome %d: %s\n", r->outcome, r->text);
  replies++;
  delete (CkDataMsg *)msg;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (rank == 0) {
    if (CkMyPe() != 0 || CkNumPes() != 2)
      CkAbort("rescale_refused: run it with +p2 +vp4, rank 0 on PE 0\n");
    const char keep[2] = {1, 0};
    CkRescaleRequest(1, keep, CkCallback(reply, nullptr));
  }
  int sum = 0;
  for (int i = 0; i < 100; i++)
    MPI_Allreduce(&rank, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (sum != size * (size - 1) / 2) CkAbort("rescale_refused: wrong sum %d\n", sum);
  if (rank == 0) {
    if (replies != 1) CkAbort("rescale_refused: %d replies\n", replies);
    printf("rescale_refused: PASSED\n");
  }
  MPI_Finalize();
  return 0;
}
