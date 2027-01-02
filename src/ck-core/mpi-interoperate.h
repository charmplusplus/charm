#ifndef _MPI_INTEROPERATE_
#define _MPI_INTEROPERATE_

#include "converse.h"
#include "ck.h"
#include "trace.h"

// CharmLibInit takes an MPI communicator, so it is declared only in a
// translation unit that includes mpi.h before this header (or defines
// CMK_INTEROP_USE_MPI). Merely finding mpi.h on the include path is not
// enough: Open MPI's mpi.h pulls its C++ bindings into every C++ file, which
// then needs libmpi_cxx at link time. libck itself needs no MPI.
#if CMK_CONVERSE_MPI || defined(MPI_VERSION) || defined(CMK_INTEROP_USE_MPI)
#define CMK_INTEROP_HAVE_MPI_H 1
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

void CharmLibInitWorld(int argc, char **argv);
int CharmInteropPickRendezvous(char *host, int hostlen);
void CharmLibInitWorldTcp(int rank, int size, int local_rank, int local_size,
                          const char *host, int port, int argc, char **argv);
void CharmInteropSetTcpBootstrap(int rank, int size, int local_rank,
                                 int local_size, const char *host, int port);
void CharmInteropExpectNumbering(const char *who, int rank, int size);
int CharmMpiMainStart(int serialized, int argc, char **argv);

void CharmBeginInit(int argc, char** argv);
void CharmFinishInit();
void CharmInit(int argc, char** argv);

// Returns the exit code the application gave to CkExit, the same on every
// process; 0 if the exit was started by CharmLibExit itself. After
// CharmLibInit, call it once per process: a second CharmLibExit, or a
// CharmLibInit after it, prints a message and aborts.
int CharmLibExit();

void LibCkExit(void);

void StartCharmScheduler();
void StopCharmScheduler();

#ifdef __cplusplus
}
#endif

#if CMK_INTEROP_HAVE_MPI_H
// The abort hook of CharmLibInit and CharmMpiMain (CmiSetAbortHook): a
// CkAbort or CmiAbort in any
// process ends the whole MPI job. Without it an abort ends only its own
// process, because LCI is bootstrapped over LCT's tcp backend, whose
// process-manager abort reaches no other (over LCW's MPI backend the runtime
// would call MPI_Abort itself, after this hook). CmiAbort has already printed msg;
// the hook says itself that it ends the job, since the MPI library's own
// report can be lost (Open MPI's mpirun drops it at times). It runs on
// whichever PE thread aborted, which with several PEs per process is not the
// thread that initialized MPI (see CharmLibInit). If the program has already
// finalized MPI, it does nothing and CmiAbort goes on as usual.
static inline void CharmInteropAbortHook(int code, const char *msg) {
  (void)msg;
  int finalized = 0;
  MPI_Finalized(&finalized);
  if (finalized) return;
  fprintf(stderr, "MPI interop: ending the MPI job with MPI_Abort(MPI_COMM_WORLD, %d)\n",
          code);
  fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, code);
}

// The part of an MPI interop start that needs MPI, shared by CharmLibInit and
// CharmMpiMain (who names the caller in messages). It registers the abort
// hook and has the runtime check, before any mainchare, that Charm++ process
// i is rank i of userComm (CharmInteropExpectNumbering). It warns if the
// launcher appears to have started every process as its own 1-rank MPI job.
// With the LCW backend over MPI (+backend lcw; CmiInteropMpiTransport),
// Charm++ messages travel through MPI on a duplicate of userComm, which may
// be any intracommunicator, and that is all the set-up there is. Otherwise
// (LCI) it checks that userComm is MPI_COMM_WORLD or congruent to it and
// selects LCT's tcp bootstrap for LCI with the rendezvous at rank 0, so the
// launcher's PMI is left to MPI.
static inline void CharmInteropBootstrap(MPI_Comm userComm, const char *who,
                                         char **argv) {
#if defined(_WIN32)
  fprintf(stderr, "%s: MPI interop is not supported on Windows\n", who);
  fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, 1);
#endif
  int cmp = MPI_UNEQUAL, rank = -1, size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  // A launcher that does not match the MPI library makes every process a
  // 1-rank MPI job; the launcher's own task count still says how many it
  // started. Checked before Charm++ starts, so the warning comes first.
  if (size == 1 && rank == 0) {
    const char *vars[] = {"OMPI_COMM_WORLD_SIZE", "PMI_SIZE",
                          "SLURM_STEP_NUM_TASKS"};
    for (const char *var : vars) {
      const char *val = getenv(var);
      if (val == NULL) continue;
      if (atoi(val) > 1) {
        fprintf(stderr,
                "Warning: %s: MPI_COMM_WORLD has 1 rank, but %s=%s: "
                "the launcher may have started %s processes, each its own MPI "
                "job. Launch with the launcher your MPI requires (for Cray "
                "MPICH under Slurm, srun --mpi=cray_shasta).\n", who, var, val,
                val);
        fflush(stderr);
      }
      break;
    }
  }
  if (CmiInteropMpiTransport(argv)) {
    int inter = 0;
    MPI_Comm_test_inter(userComm, &inter);
    if (inter) {
      fprintf(stderr,
              "%s (rank %d): the communicator is an intercommunicator; "
              "Charm++ needs an intracommunicator, whose ranks are its "
              "processes.\n", who, rank);
      fflush(stderr);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm_rank(userComm, &rank);
    MPI_Comm_size(userComm, &size);
    CharmInteropExpectNumbering(who, rank, size);
    // Before Charm++ starts, so that an abort during startup ends the job too.
    CmiSetAbortHook(CharmInteropAbortHook);
    CmiInteropSetMpiComm(MPI_Comm_c2f(userComm));
    return;
  }
  MPI_Comm_compare(userComm, MPI_COMM_WORLD, &cmp);
  if (cmp != MPI_IDENT && cmp != MPI_CONGRUENT) {
    fprintf(stderr,
            "%s (rank %d): the communicator must be MPI_COMM_WORLD "
            "or congruent to it. With the LCI backend Charm++ runs on every "
            "rank of the job; running it on a subset of ranks (a split "
            "communicator) needs the LCW backend (+backend lcw).\n", who,
            rank);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  char host[256] = {0};
  int port = -1;
  if (rank == 0) port = CharmInteropPickRendezvous(host, sizeof(host));
  MPI_Bcast(&port, 1, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Bcast(host, sizeof(host), MPI_CHAR, 0, MPI_COMM_WORLD);
  if (port < 0) {
    if (rank == 0)
      fprintf(stderr, "%s: no TCP port for the LCI bootstrap\n", who);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Comm local;
  int local_rank = 0, local_size = 1;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                      MPI_INFO_NULL, &local);
  MPI_Comm_rank(local, &local_rank);
  MPI_Comm_size(local, &local_size);
  MPI_Comm_free(&local);
  // Before CharmInteropSetTcpBootstrap, which records a user-set
  // LCT_PMI_BACKEND for the check's message.
  CharmInteropExpectNumbering(who, rank, size);
  // Before Charm++ starts, so that an abort during startup ends the job too.
  CmiSetAbortHook(CharmInteropAbortHook);
  CharmInteropSetTcpBootstrap(rank, size, local_rank, local_size, host, port);
}

// Library mode: starts Charm++ inside an MPI program, on the ranks of
// userComm, with Charm++ process i being rank i of it. After CharmLibExit
// returns the program may keep using MPI and must call MPI_Finalize itself.
// CharmLibExit removes the abort hook.
// With the LCI backend, Charm++ runs on every rank of the job: userComm must
// be MPI_COMM_WORLD or congruent to it. With several PEs per process,
// initialize MPI with MPI_Init_thread(..., MPI_THREAD_SERIALIZED, ...): an
// abort on a PE calls MPI_Abort from a thread MPI did not create, while the
// main thread, inside Charm++, makes no MPI call.
// With the LCW backend over MPI (+backend lcw among argv), userComm may be
// any intracommunicator, and every rank of it must call CharmLibInit; it
// must stay valid until CharmLibInit returns. Every PE calls MPI, so with
// several PEs per process initialize MPI with MPI_THREAD_MULTIPLE; with one,
// any level will do if this thread initialized MPI, else
// MPI_THREAD_SERIALIZED. The run aborts at startup if MPI provides less. The
// program and Charm++ must be built with the same MPI library.
static inline void CharmLibInit(MPI_Comm userComm, int argc, char **argv) {
  CharmInteropBootstrap(userComm, "CharmLibInit", argv);
  CharmLibInitWorld(argc, argv);
}

// CharmMpiMain's exit hook (CmiSetExitHook): the runtime calls it once per
// process, on the thread that called CharmMpiMain, after the exit sequence
// and immediately before exit(code).
static inline void CharmInteropExitHook(int code) {
  (void)code;
  int finalized = 0, isMain = 1;
  MPI_Finalized(&finalized);
  if (finalized) return;
  MPI_Is_thread_main(&isMain);
  if (!isMain) {
    fprintf(stderr, "Warning: CharmMpiMain: MPI_Finalize is called on a thread "
            "other than the one that initialized MPI\n");
    fflush(stderr);
  }
  MPI_Finalize();
}

// Main mode: runs a Charm++ program with a mainchare inside an MPI job as an
// ordinary Charm++ run. Call it from main, on every rank, as
// "return CharmMpiMain(argc, argv);" (charmc -mpi-main supplies such a main).
// It initializes MPI with MPI_THREAD_SERIALIZED (MPI_THREAD_MULTIPLE with the
// LCW backend over MPI, where every PE calls MPI) unless MPI is already
// initialized, starts Charm++ on every rank of MPI_COMM_WORLD with Charm++
// process i being rank i, and does not return: CkExit(code) ends the program
// as in any Charm++ run, MPI_Finalize is called on this thread just before
// each process exits with code, and a CkAbort ends the job through
// MPI_Abort. With several PEs per process the run aborts at startup if MPI
// provides less than MPI_THREAD_SERIALIZED (LCW: MPI_THREAD_MULTIPLE).
static inline int CharmMpiMain(int argc, char **argv) {
  int initialized = 0, provided = MPI_THREAD_SINGLE;
  MPI_Initialized(&initialized);
  if (initialized)
    MPI_Query_thread(&provided);
  else
    MPI_Init_thread(&argc, &argv,
                    CmiInteropMpiTransport(argv) ? MPI_THREAD_MULTIPLE
                                                 : MPI_THREAD_SERIALIZED,
                    &provided);
  CharmInteropBootstrap(MPI_COMM_WORLD, "CharmMpiMain", argv);
  CmiSetExitHook(CharmInteropExitHook);
  return CharmMpiMainStart(provided >= MPI_THREAD_SERIALIZED, argc, argv);
}
#endif

#undef CkExit
#define CkExit LibCkExit

#endif //_MPI_INTEROPERATE_
