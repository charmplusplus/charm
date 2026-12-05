#include <stdio.h>
#include <stdlib.h>
#include "mpi.h"
#include <math.h>

#define DIMX 100 
#define DIMY 100
#define DIMZ 100

int NX, NY, NZ;

class chunk {
  public:
    double t[DIMX+2][DIMY+2][DIMZ+2];
    int xidx, yidx, zidx;
    int xm, xp, ym, yp, zm, zp;
};

#ifdef AMPI
void chunk_pup(pup_er p, void *d)
{
  chunk **cpp = (chunk **) d;
  if(pup_isUnpacking(p))
    *cpp = new chunk;
  chunk *cp = *cpp;
  pup_doubles(p, &cp->t[0][0][0], (DIMX+2)*(DIMY+2)*(DIMZ+2));
  pup_int(p, &cp->xidx);
  pup_int(p, &cp->yidx);
  pup_int(p, &cp->zidx);
  /* The neighbor ranks, which the Igets after a migration address. */
  pup_int(p, &cp->xp);
  pup_int(p, &cp->xm);
  pup_int(p, &cp->yp);
  pup_int(p, &cp->ym);
  pup_int(p, &cp->zp);
  pup_int(p, &cp->zm);
  if(pup_isDeleting(p))
    delete cp;
}
#endif

#define abs(x) ((x)<0.0 ? -(x) : (x))

int index1d(int ix, int iy, int iz)
{
  return NY*NZ*ix + NZ*iy + iz;
}

void index3d(int index, int& ix, int& iy, int& iz)
{
  ix = index/(NY*NZ);
  iy = (index%(NY*NZ))/NZ;
  iz = index%NZ;
}

/* Offset of t[x][y][z] in the window, in doubles. */
static MPI_Aint disp(int x, int y, int z)
{
  return ((MPI_Aint)x*(DIMY+2) + y)*(DIMZ+2) + z;
}

/* Waits for a get and copies the plane it fetched into t[sx..ex][sy..ey][sz..ez]. */
static void getin(MPI_Request *req, MPI_Win win, double t[DIMX+2][DIMY+2][DIMZ+2],
                  int sx, int ex, int sy, int ey, int sz, int ez)
{
  MPI_Status sts;
  double *d;
  int i, j, k;
  int l = 0;
  AMPI_Iget_wait(req, &sts, win);
  AMPI_Iget_data((void*)&d, sts);
  for(i=sx; i<=ex; i++)
    for(j=sy; j<=ey; j++)
      for(k=sz; k<=ez; k++, l++)
        t[i][j][k] = d[l];
  AMPI_Iget_free(req, &sts, win);
}

int main(int ac, char** av)
{
  int i,j,k,m,cidx;
  int iter, niter, cp_idx;
  MPI_Status status;
  double error, tval, maxerr, tmpmaxerr, starttime, endtime, itertime;
  double firstmaxerr = 0.0;
  chunk *cp;
  int thisIndex, ierr, nblocks;
  MPI_Request reqxm, reqxp, reqym, reqyp, reqzm, reqzp;;
  MPI_Win win;

  MPI_Init(&ac, &av);
  MPI_Comm_rank(MPI_COMM_WORLD, &thisIndex);
  MPI_Comm_size(MPI_COMM_WORLD, &nblocks);

  if (ac < 4) {
    if (thisIndex == 0)
      printf("Usage: jacobi X Y Z [nIter].\n");
    MPI_Finalize();
    return 1;
  }
  NX = atoi(av[1]);
  NY = atoi(av[2]);
  NZ = atoi(av[3]);
  if (NX*NY*NZ != nblocks) {
    if (thisIndex == 0) 
      printf("%d x %d x %d != %d\n", NX,NY,NZ, nblocks);
    MPI_Finalize();
    return 2;
  }
  if (ac == 5)
    niter = atoi(av[4]);
  else
    niter = 20;

  MPI_Bcast(&niter, 1, MPI_INT, 0, MPI_COMM_WORLD);

  cp = new chunk;
#if defined(AMPI) && ! defined(NO_PUP)
  AMPI_Register_pup((MPI_PupFn)chunk_pup, (void*)&cp, &cp_idx);
#endif

  index3d(thisIndex, cp->xidx, cp->yidx, cp->zidx);
  cp->xp = index1d((cp->xidx+1)%NX,cp->yidx,cp->zidx);
  cp->xm = index1d((cp->xidx+NX-1)%NX,cp->yidx,cp->zidx);
  cp->yp = index1d(cp->xidx,(cp->yidx+1)%NY,cp->zidx);
  cp->ym = index1d(cp->xidx,(cp->yidx+NY-1)%NY,cp->zidx);
  cp->zp = index1d(cp->xidx,cp->yidx,(cp->zidx+1)%NZ);
  cp->zm = index1d(cp->xidx,cp->yidx,(cp->zidx+NZ-1)%NZ);
  for(i=1; i<=DIMZ; i++)
    for(j=1; j<=DIMY; j++)
      for(k=1; k<=DIMX; k++)
        cp->t[k][j][i] = DIMY*DIMX*(i-1) + DIMX*(j-1) + (k-1);
  MPI_Barrier(MPI_COMM_WORLD);
  starttime = MPI_Wtime();

  /* One boundary plane of a neighbour's chunk, ghost layers left out; the
     displacement of the get chooses which of the two planes. */
  int sizes[3] = {DIMX+2, DIMY+2, DIMZ+2};
  int xsub[3] = {1, DIMY, DIMZ}, xstart[3] = {0, 1, 1};
  int ysub[3] = {DIMX, 1, DIMZ}, ystart[3] = {1, 0, 1};
  int zsub[3] = {DIMX, DIMY, 1}, zstart[3] = {1, 1, 0};
  MPI_Datatype xplane, yplane, zplane;
  MPI_Type_create_subarray(3, sizes, xsub, xstart, MPI_ORDER_C, MPI_DOUBLE, &xplane);
  MPI_Type_create_subarray(3, sizes, ysub, ystart, MPI_ORDER_C, MPI_DOUBLE, &yplane);
  MPI_Type_create_subarray(3, sizes, zsub, zstart, MPI_ORDER_C, MPI_DOUBLE, &zplane);
  MPI_Type_commit(&xplane);
  MPI_Type_commit(&yplane);
  MPI_Type_commit(&zplane);

  // The window size is in bytes; disp_unit scales the displacements only.
  MPI_Win_create(cp->t, sizeof(cp->t), sizeof(double), 0, MPI_COMM_WORLD, &win);

  maxerr = 0.0;
  for(iter=1; iter<=niter; iter++) {
    maxerr = 0.0;
    AMPI_Iget(0, DIMY*DIMZ, MPI_DOUBLE, cp->xm, disp(DIMX,0,0), 1, xplane, win, &reqxm);
    AMPI_Iget(0, DIMY*DIMZ, MPI_DOUBLE, cp->xp, disp(1,0,0), 1, xplane, win, &reqxp);
    AMPI_Iget(0, DIMX*DIMZ, MPI_DOUBLE, cp->ym, disp(0,DIMY,0), 1, yplane, win, &reqym);
    AMPI_Iget(0, DIMX*DIMZ, MPI_DOUBLE, cp->yp, disp(0,1,0), 1, yplane, win, &reqyp);
    AMPI_Iget(0, DIMX*DIMY, MPI_DOUBLE, cp->zm, disp(0,0,DIMZ), 1, zplane, win, &reqzm);
    AMPI_Iget(0, DIMX*DIMY, MPI_DOUBLE, cp->zp, disp(0,0,1), 1, zplane, win, &reqzp);

    getin(&reqxm, win, cp->t, 0, 0, 1, DIMY, 1, DIMZ);
    getin(&reqxp, win, cp->t, DIMX+1, DIMX+1, 1, DIMY, 1, DIMZ);
    getin(&reqym, win, cp->t, 1, DIMX, 0, 0, 1, DIMZ);
    getin(&reqyp, win, cp->t, 1, DIMX, DIMY+1, DIMY+1, 1, DIMZ);
    getin(&reqzm, win, cp->t, 1, DIMX, 1, DIMY, 0, 0);
    getin(&reqzp, win, cp->t, 1, DIMX, 1, DIMY, DIMZ+1, DIMZ+1);

    /* The neighbours read this chunk with gets that the runtime serves at
       any time: update it only after every rank has its planes. */
    MPI_Barrier(MPI_COMM_WORLD);

    if(iter > 25 &&  iter < 85 && thisIndex == 35)
      m = 9;
    else
      m = 1;

    for(; m>0; m--)
      for(i=1; i<=DIMZ; i++)
        for(j=1; j<=DIMY; j++)
          for(k=1; k<=DIMX; k++) {
            tval = (cp->t[k][j][i] + cp->t[k][j][i+1] +
                 cp->t[k][j][i-1] + cp->t[k][j+1][i]+ 
                 cp->t[k][j-1][i] + cp->t[k+1][j][i] + cp->t[k-1][j][i])/7.0;
            error = fabs(tval-cp->t[k][j][i]);
            cp->t[k][j][i] = tval;
            if (error > maxerr) maxerr = error;
          }

    MPI_Allreduce(&maxerr, &tmpmaxerr, 1, MPI_DOUBLE, MPI_MAX, 
                   MPI_COMM_WORLD);
    maxerr = tmpmaxerr;
    if (iter == 1)
      firstmaxerr = maxerr;
    endtime = MPI_Wtime();
    itertime = endtime - starttime;
    double  it;
    MPI_Allreduce(&itertime, &it, 1, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD);
    itertime = it/nblocks;
    if (thisIndex == 0)
      printf("iter %d time: %lf maxerr: %lf\n", iter, itertime, maxerr);
    starttime = MPI_Wtime();
#ifdef AMPI
    if(iter%20 == 10) {
      AMPI_Migrate(AMPI_INFO_LB_SYNC);
    }
#endif
  }
  MPI_Win_free(&win);
  MPI_Type_free(&xplane);
  MPI_Type_free(&yplane);
  MPI_Type_free(&zplane);
  if (thisIndex == 0)
    printf("jacobi-get: %d iterations, final maxerr %.17g\n", niter, maxerr);
  /* The relaxation converges, so the error must fall. */
  if (niter > 1 && !(maxerr < firstmaxerr)) {
    if (thisIndex == 0)
      printf("jacobi-get: maxerr grew from %g to %g\n", firstmaxerr, maxerr);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return 0;
}
