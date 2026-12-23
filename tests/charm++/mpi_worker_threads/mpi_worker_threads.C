// Application code that calls MPI from a worker thread while the communication thread
// is sending and receiving Charm++ messages, as Quinoa does when Zoltan2 partitions its
// mesh inside an entry method. MPI allows this only at MPI_THREAD_MULTIPLE, which
// +mpi_thread_multiple requests.
//
// The PE of rank 0 in each process stays in one entry method that makes MPI calls and
// checks every result. The other PEs pass messages between the processes all that time.
// The MPI loop ends only after every process has seen MIN_HOPS messages arrive during it.

#include <mpi.h>
#include <atomic>
#include <vector>
#include "mpi_worker_threads.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Traffic trafficProxy;

static const int MIN_ITERS = 2000;
static const long MIN_HOPS = 1000;

static std::atomic<long> hopsHere{0};  // messages received by this process

// Alternate small messages and ones large enough for MPI's rendezvous protocol.
static int sizeOf(int hops) { return hops % 2 ? 65536 : 1000; }

class Main : public CBase_Main {
  CProxy_MpiCaller callers;

public:
  Main(CkArgMsg *m) {
    delete m;
    if (CkNumNodes() < 2 || CkMyNodeSize() < 2)
      CkAbort("mpi_worker_threads: needs 2 or more processes with 2 or more PEs each\n");
    int level;
    MPI_Query_thread(&level);
    if (level != MPI_THREAD_MULTIPLE)
      CkAbort("mpi_worker_threads: MPI thread level is %d, not MPI_THREAD_MULTIPLE (%d)\n",
              level, MPI_THREAD_MULTIPLE);
    mainProxy = thisProxy;
    trafficProxy = CProxy_Traffic::ckNew();
    callers = CProxy_MpiCaller::ckNew();
    thisProxy.start();
  }

  void start() {
    trafficProxy[1].watchdog();
    std::vector<char> data(sizeOf(0));
    for (int pe = 0; pe < CkNumPes(); pe++)
      if (CkRankOf(pe) != 0) trafficProxy[pe].ping(0, data.size(), data.data());
    callers.run();
  }

  void mpiDone() {
    trafficProxy.stop();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), mainProxy));
  }

  void quiet() {
    CkPrintf("mpi_worker_threads: PASS on %d processes, %d PEs\n", CkNumNodes(), CkNumPes());
    CkExit();
  }
};

class MpiCaller : public CBase_MpiCaller {
public:
  MpiCaller() {}

  void run() {
    if (CkMyRank() == 0) callMpi();
    contribute(CkCallback(CkReductionTarget(Main, mpiDone), mainProxy));
  }

private:
  void callMpi() {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const long first = hopsHere;
    long minHops = 0;
    int i;
    for (i = 0; i < MIN_ITERS || minHops < MIN_HOPS; i++) {
      if (i % 100 == 0) {
        // A new communicator now and then, as Teuchos makes for each partitioning problem.
        MPI_Comm comm;
        MPI_Comm_dup(MPI_COMM_WORLD, &comm);
        MPI_Comm_free(&comm);
      }
      int root = i % size, value = rank == root ? i : -1;
      MPI_Bcast(&value, 1, MPI_INT, root, MPI_COMM_WORLD);
      if (value != i) CkAbort("mpi_worker_threads: MPI_Bcast gave %d, expected %d\n", value, i);
      long mine = rank + i, sum = 0, want = (long)size * i + (long)size * (size - 1) / 2;
      MPI_Allreduce(&mine, &sum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
      if (sum != want) CkAbort("mpi_worker_threads: MPI_Allreduce gave %ld, expected %ld\n", sum, want);
      long hops = hopsHere - first;
      MPI_Allreduce(&hops, &minHops, 1, MPI_LONG, MPI_MIN, MPI_COMM_WORLD);
    }
    if (rank == 0)
      CkPrintf("mpi_worker_threads: %d iterations; at least %ld messages reached each process meanwhile\n",
               i, minHops);
  }
};

class Traffic : public CBase_Traffic {
  bool stopped = false;

public:
  Traffic() {}

  // Without MPI_THREAD_MULTIPLE the failure is often a hang; end it. PE 1 makes no MPI calls.
  void watchdog() {
    CcdCallFnAfter([](void *, double) { CkAbort("mpi_worker_threads: not finished after 600 s\n"); },
                   nullptr, 600000);
  }

  void ping(int hops, int n, char *data) {
    hopsHere++;
    if (n != sizeOf(hops)) CkAbort("mpi_worker_threads: %d bytes, expected %d\n", n, sizeOf(hops));
    for (int i = 0; i < n; i++)
      if (data[i] != (char)hops) CkAbort("mpi_worker_threads: corrupted message\n");
    if (stopped) return;
    // To the PE of the same rank in the next process, so never to rank 0.
    std::vector<char> next(sizeOf(hops + 1), (char)(hops + 1));
    thisProxy[(CkMyPe() + CkMyNodeSize()) % CkNumPes()].ping(hops + 1, next.size(), next.data());
  }

  void stop() { stopped = true; }
};

#include "mpi_worker_threads.def.h"
