// Application code that calls MPI from a worker thread while the communication thread
// is sending and receiving Charm++ messages, as Quinoa does when Zoltan2 partitions its
// mesh inside a nodegroup entry method. MPI allows this only at MPI_THREAD_MULTIPLE, which
// +mpi_thread_multiple requests.
//
// One worker thread of each process duplicates a communicator and runs collectives on it,
// checking every result. Meanwhile each PE keeps a message travelling around all PEs.

#include <mpi.h>
#include <vector>
#include "mpi_worker_threads.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Traffic trafficProxy;

static const int ITERS = 2000;

class Main : public CBase_Main {
  CProxy_MpiCaller callers;

public:
  Main(CkArgMsg *m) {
    delete m;
    int level;
    MPI_Query_thread(&level);
    if (level != MPI_THREAD_MULTIPLE) {
      CkPrintf("mpi_worker_threads: MPI does not provide MPI_THREAD_MULTIPLE; skipped\n");
      CkExit();
      return;
    }
    mainProxy = thisProxy;
    trafficProxy = CProxy_Traffic::ckNew();
    callers = CProxy_MpiCaller::ckNew();
    thisProxy.start();
  }

  void start() {
    std::vector<char> data(1000);
    for (int pe = 0; pe < CkNumPes(); pe++)
      trafficProxy[pe].ping(0, data.size(), data.data());
    callers.run(ITERS);
  }

  void mpiDone() {
    trafficProxy.stop();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), mainProxy));
  }

  void quiet() {
    CkPrintf("mpi_worker_threads: PASS, %d iterations on %d processes, %d PEs\n",
             ITERS, CkNumNodes(), CkNumPes());
    CkExit();
  }
};

class MpiCaller : public CBase_MpiCaller {
public:
  MpiCaller() {}

  void run(int iters) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (int i = 0; i < iters; i++) {
      MPI_Comm comm;
      if (i % 100 == 0) {
        // A new communicator now and then, as Teuchos makes for each partitioning problem.
        MPI_Comm_dup(MPI_COMM_WORLD, &comm);
        MPI_Comm_free(&comm);
      }
      int root = i % size, value = rank == root ? i : -1;
      MPI_Bcast(&value, 1, MPI_INT, root, MPI_COMM_WORLD);
      if (value != i) CkAbort("mpi_worker_threads: MPI_Bcast gave %d, expected %d\n", value, i);
      long mine = rank + i, sum = 0, want = (long)size * i + (long)size * (size - 1) / 2;
      MPI_Allreduce(&mine, &sum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
      if (sum != want) CkAbort("mpi_worker_threads: MPI_Allreduce gave %ld, expected %ld\n", sum, want);
    }
    contribute(CkCallback(CkReductionTarget(Main, mpiDone), mainProxy));
  }
};

class Traffic : public CBase_Traffic {
  bool stopped = false;

public:
  Traffic() {}

  void ping(int hops, int n, char *data) {
    if (n != 1000) CkAbort("mpi_worker_threads: message of %d bytes, expected 1000\n", n);
    for (int i = 0; i < n; i++)
      if (data[i] != (char)hops) CkAbort("mpi_worker_threads: corrupted message\n");
    if (stopped) return;
    std::vector<char> next(n, (char)(hops + 1));
    thisProxy[(CkMyPe() + 1) % CkNumPes()].ping(hops + 1, n, next.data());
  }

  void stop() { stopped = true; }
};

#include "mpi_worker_threads.def.h"
