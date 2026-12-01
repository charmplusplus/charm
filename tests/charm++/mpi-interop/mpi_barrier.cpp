// MPI program in which a process blocks in MPI while a Charm++ message it
// sent is still on its way: rank 0 sends a Charm++ message to every other
// process and enters MPI_Barrier without running the Charm++ scheduler; every
// other rank enters the barrier only once the message has arrived. The run
// ends only if the message is delivered while its sender is inside
// MPI_Barrier, which holds when Charm++ messages travel through MPI (the LCW
// backend). With any other transport the program does not run the case: it
// prints a line starting with SKIP and exits with status 0.
// Usage: mpi_barrier <message bytes> [Charm++ args], on at least 2 ranks.
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include "mpi-interoperate.h"
#include "phaselib.h"

int main(int argc, char **argv) {
  int provided = MPI_THREAD_SINGLE;
  bool overMpi = CmiInteropMpiTransport(argv);
  MPI_Init_thread(&argc, &argv,
                  overMpi ? MPI_THREAD_MULTIPLE : MPI_THREAD_SERIALIZED,
                  &provided);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (!overMpi) {
    if (rank == 0) {
      printf("SKIP: Charm++ messages do not travel through MPI in this run "
             "(needs the LCW backend, +backend lcw)\n");
      fflush(stdout);
    }
    MPI_Finalize();
    return 0;
  }
  int bytes = argc > 1 ? atoi(argv[1]) : 0;
  if (bytes <= 0 || size < 2) {
    fprintf(stderr, "usage: %s <message bytes> [Charm++ args], on at least 2 "
            "ranks\n", argv[0]);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  // Drop the size so Charm++ sees only its own arguments.
  for (int i = 1; i + 1 <= argc; i++) argv[i] = argv[i + 1];
  argc--;

  CharmLibInit(MPI_COMM_WORLD, argc, argv);
  if (rank == 0) {
    PhaseBlockSend(bytes);
    printf("rank 0: sent %d bytes to %d processes, entering MPI_Barrier\n",
           bytes, size - 1);
    fflush(stdout);
  } else {
    PhaseBlockWait();
    printf("rank %d: message arrived, entering MPI_Barrier\n", rank);
    fflush(stdout);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  CharmLibExit();
  if (rank == 0) {
    printf("PASS\n");
    fflush(stdout);
  }
  MPI_Finalize();
  return 0;
}
