#include "pingpong.decl.h"

CProxy_main mainProxy;
bool warmUp;
int minSize, maxSize, smallIter, bigIter;

class main : public CBase_main
{
  CProxy_Ping1 arr1;
  int size;
  public:
  main(CkMigrateMessage *m) {}
  main(CkArgMsg *m)
  {
    if(CkNumPes()>2) {
      CkPrintf("Run this program on 1 or 2 processors only.\n");
      CkExit(1);
    }
    if(m->argc == 5) {
      minSize = atoi(m->argv[1])/2; // Start with a smaller size to run a warm up phase
      maxSize = atoi(m->argv[2]);
      smallIter = atoi(m->argv[3]);
      bigIter = atoi(m->argv[4]);
    } else if(m->argc == 1) {
      // use defaults for benchmarking
      minSize = 512; // Start with a smaller size to run a warm up phase before starting message size at 1024 bytes
      maxSize = 1 << 25;
      smallIter = 1000;
      bigIter = 100;
    } else {
      CkPrintf("Usage: ./pingpong <min size> <max size> <small message iter> <big message iter>\n");
      CkExit(1);
    }
    delete m;
    size = minSize;
    mainProxy = thisProxy;
    warmUp = true;
    CkPrintf("Size (bytes) \t\tIterations\t\tRegular API (one-way us)\tDirect Get Get (one-way us)\tDirect Put Put (one-way us)\n");
    arr1 = CProxy_Ping1::ckNew(2);
    CkStartQD(CkCallback(CkIndex_main::maindone(), mainProxy));
  };

  void maindone(void){
    if(size <= maxSize) {
      arr1[0].start(size);
      size = size << 1;
    } else {
      arr1[0].freeBuffer();
    }
  }
};

static char *alignedBuffer(size_t n)
{
  void *p = NULL;
  if (posix_memalign(&p, 64, n) != 0)
    CkAbort("pingpong: cannot allocate %zu bytes\n", n);
  return (char *)p;
}

class Ping1 : public CBase_Ping1
{
  int size;
  int niter;
  int iterations;
  int counter;
  int otherIndex;
  double start_time, end_time, reg_time, zcpy_time1, zcpy_time2;
  CkNcpyBuffer mySrc;
  CkNcpyBuffer myDest;
  char *nocopyMsg, *otherMsg;

  public:
  Ping1()
  {
    // Each buffer is the destination of a get or a put in one of the
    // phases; 64-byte-aligned destinations are what the manual recommends.
    nocopyMsg = alignedBuffer(maxSize);
    otherMsg = alignedBuffer(maxSize);
    niter = 0;
    otherIndex = (thisIndex + 1) % 2;
  }

  Ping1(CkMigrateMessage *m) {}

  void start(int size)
  {
    counter = 0;
    this->size = size;
    if(size >= 1 << 20)
      iterations = bigIter;
    else
      iterations = smallIter;

    start_time = CkWallTimer();
    // send CkNcpyBuffer to 1
    thisProxy[1].recv(nocopyMsg, size);
  }

  void recv(char *msg, int size) {
    //copy into the user's buffer
    memcpy(otherMsg, msg, size);
    if(thisIndex==0) {
      niter++;
      if(niter==iterations) {
        end_time = CkWallTimer();
        reg_time = 1.0e6*(end_time-start_time)/iterations;
        thisProxy.setupGetGetPingpong(size);
      } else {
        thisProxy[1].recv(nocopyMsg, size);
      }
    } else {
      thisProxy[0].recv(nocopyMsg, size);
    }
  }

  void setupGetGetPingpong(int size) {
    // Source callback and Ncpy object
    CkCallback srcCb = CkCallback(CkCallback::ignore);
    mySrc = CkNcpyBuffer(nocopyMsg, sizeof(char)*size, srcCb, CK_BUFFER_REG, CK_BUFFER_NODEREG); // NODEREG is used to avoid de-reg

    // Destination callback and Ncpy object
    CkCallback destCb = CkCallback(CkIndex_Ping1::callbackGetGetPingpong(), thisProxy[thisIndex]);
    myDest = CkNcpyBuffer(otherMsg, sizeof(char)*size, destCb, CK_BUFFER_REG, CK_BUFFER_NODEREG); // NODEREG is used to avoid de-reg

    thisProxy[0].beginGetGetPingpong();
  }

  void beginGetGetPingpong() {
    counter++;
    if(counter == 2) {
      counter = 0;
      niter=0;
      start_time = CkWallTimer();
      thisProxy[1].recvNcpySrcInfo(mySrc);
    }
  }

  void recvNcpySrcInfo(CkNcpyBuffer otherSrc) {
    myDest.get(otherSrc);
  }

  void callbackGetGetPingpong() {
    if(thisIndex == 0) {
      // iteration completed
      niter++;
      if(niter == iterations) {
        end_time = CkWallTimer();
        zcpy_time1 = 1.0e6*(end_time - start_time)/iterations;
        niter = 0;
        thisProxy.endGetGetPingpong();
      } else {
        thisProxy[1].recvNcpySrcInfo(mySrc);
      }
    } else {
      thisProxy[0].recvNcpySrcInfo(mySrc);
    }
  }

  void endGetGetPingpong() {
    mySrc.deregisterMem();
    myDest.deregisterMem();
    thisProxy[0].doneGetGetPingpong();
  }

  void doneGetGetPingpong() {
    counter++;
    if(counter == 2) {
      counter = 0;
      thisProxy.setupPutPutPingpong(size);
    }
  }

  void setupPutPutPingpong(int size) {

    // Source callback and Ncpy object
    CkCallback srcCb = CkCallback(CkCallback::ignore);
    mySrc = CkNcpyBuffer(nocopyMsg, sizeof(char)*size, srcCb, CK_BUFFER_REG, CK_BUFFER_NODEREG); // NODEREG is used to avoid de-reg

    // Destination callback and Ncpy object
    CkCallback destCb = CkCallback(CkIndex_Ping1::callbackPutPutPingpong(), thisProxy[thisIndex]);
    myDest = CkNcpyBuffer(otherMsg, sizeof(char)*size, destCb, CK_BUFFER_REG, CK_BUFFER_NODEREG); // NODEREG is used to avoid de-reg

    thisProxy[0].beginPutPutPingpong();
  }

  void beginPutPutPingpong() {
    counter++;
    if(counter == 2) {
      counter = 0;
      niter=0;
      start_time = CkWallTimer();
      thisProxy[1].askNcpyDestInfo();
    }
  }

  void askNcpyDestInfo() {
    thisProxy[otherIndex].recvNcpyDestInfo(myDest);
  }

  void recvNcpyDestInfo(CkNcpyBuffer otherDest) {
    mySrc.put(otherDest);
  }

  void callbackPutPutPingpong() {
    if(thisIndex == 0) {
      // iteration completed
      niter++;
      if(niter == iterations) {
        end_time = CkWallTimer();
        zcpy_time2 = 1.0e6*(end_time - start_time)/iterations;
        niter = 0;
        if(warmUp) {
          warmUp = false;
        } else {
          if(size < 1 << 24)
            CkPrintf("%d\t\t\t%d\t\t\t%lf\t\t\t%lf\t\t\t%lf\n", size, iterations, reg_time/2, zcpy_time1/2, zcpy_time2/2);
          else //using different print format for larger numbers for aligned output
            CkPrintf("%d\t\t%d\t\t\t%lf\t\t\t%lf\t\t\t%lf\n", size, iterations, reg_time/2, zcpy_time1/2, zcpy_time2/2);
        }
        thisProxy.endPutPutPingpong();
      } else {
        thisProxy[1].askNcpyDestInfo();
      }
    } else {
      thisProxy[0].askNcpyDestInfo();
    }
  }

  void endPutPutPingpong() {
    mySrc.deregisterMem();
    myDest.deregisterMem();
    thisProxy[0].donePutPutPingpong();
  }

  void donePutPutPingpong() {
    counter++;
    if(counter == 2) {
      counter = 0;
      mainProxy.maindone();
    }
  }

  void freeBuffer(){
    free(nocopyMsg);
    free(otherMsg);
    if(thisIndex == 0){
      thisProxy[1].freeBuffer();
    }
    else{
      CkExit();
    }
  }
};

#include "pingpong.def.h"
