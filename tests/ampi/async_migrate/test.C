/**
 * AMPI_Migrate with "ampi_load_balance" = "async": the rank joins the
 * balancing step with AtSync(0) and keeps running; a move the balancer orders
 * for it is made when the rank calls TCHARM_Allow_Migrate.
 *
 * Every iteration each rank spins for its load -- half the ranks are heavy,
 * and the heavy half rotates every lbEvery iterations, so the balancer always
 * has something to move -- then exchanges with its ring neighbours and joins
 * an MPI_Allreduce, checking both results. Those calls block, which is where
 * a stray wake of the rank's thread would show: the resume of an asynchronous
 * step reaches a rank that never stopped for it, on its old PE or on its new
 * one. Every lbEvery iterations the rank calls AMPI_Migrate and then lets a
 * buffered move go. At the end rank 0 checks that ranks moved.
 *
 * Needs a balancer that takes asynchronous arrivals (a CentralLB one, such as
 * GreedyRefineCentralGPULB); TreeLB refuses them.
 */
#include <stdio.h>
#include <stdlib.h>
#include "mpi.h"
#include "tcharmc.h"

static int my_pe()
{
  int flag, *wth;
  MPI_Comm_get_attr(MPI_COMM_WORLD, AMPI_MY_WTH, &wth, &flag);
  return flag ? *wth : -1;
}

static void fail(int rank, const char *what, long got, long want)
{
  printf("[%d] ERROR: %s: got %ld, expected %ld\n", rank, what, got, want);
  fflush(stdout);
  MPI_Abort(MPI_COMM_WORLD, 1);
}

static void spin(double seconds)
{
  const double until = MPI_Wtime() + seconds;
  while (MPI_Wtime() < until) {}
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  MPI_Info hints;
  MPI_Info_create(&hints);
  MPI_Info_set(hints, "ampi_load_balance", "async");

  const int iters = 24, lbEvery = 4;
  int moves = 0, pe = my_pe();
  for (int it = 1; it <= iters; it++)
  {
    const int heavy = (rank + it / lbEvery) % size < size / 2;
    spin(heavy ? 2e-3 : 1e-4);

    const int left = (rank + size - 1) % size, right = (rank + 1) % size;
    int sendv = rank * 1000 + it, recvv = -1;
    MPI_Sendrecv(&sendv, 1, MPI_INT, right, it, &recvv, 1, MPI_INT, left, it,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (recvv != left * 1000 + it) fail(rank, "ring exchange", recvv, left * 1000 + it);

    long mine = rank + it, sum = 0;
    MPI_Allreduce(&mine, &sum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    const long want = (long)size * (size - 1) / 2 + (long)it * size;
    if (sum != want) fail(rank, "allreduce", sum, want);

    if (it % lbEvery == 0) AMPI_Migrate(hints);
    TCHARM_Allow_Migrate();
    const int now = my_pe();
    if (now != pe) { moves++; pe = now; }
  }

  int total = 0;
  MPI_Reduce(&moves, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0)
  {
    printf("async_migrate: %d moves over %d ranks\n", total, size);
    if (argc > 1 && atoi(argv[1]) > 0 && total == 0) fail(0, "moves", 0, 1);
    printf("async_migrate: PASS\n");
  }
  MPI_Info_free(&hints);
  MPI_Finalize();
  return 0;
}
