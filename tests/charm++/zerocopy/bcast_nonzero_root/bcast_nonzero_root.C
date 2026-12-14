#include "bcast_nonzero_root.decl.h"
#define NUM_ELEMENTS_PER_PE 10
#define SIZE 129
#define DEBUG(x) //x
// A round with a lost message aborts after this long instead of hanging.
// 300 s per round: the +p12 six-process line oversubscribes CI runners, and
// CI stops a test directory after 900 s.
#define WATCHDOG_MS 300000.0

CProxy_arr arrProxy;
CProxy_grp grpProxy;
CProxy_nodegrp ngProxy;
CProxy_tester testerProxy;
CProxy_main mProxy;
int arrSize;

void assignValuesToIndex(int *arr, int size);
void verifyValuesWithIndex(int *arr, int size);

class main : public CBase_main {
  int testIndex;
  public:
    main(CkArgMsg *m) {
      delete m;

      arrSize = CkNumPes() * NUM_ELEMENTS_PER_PE;
      // Create a chare array
      arrProxy = CProxy_arr::ckNew(arrSize);

      // Create a group
      grpProxy = CProxy_grp::ckNew();

      // Create a nodegroup
      ngProxy = CProxy_nodegrp::ckNew();

      // Create the tester chare
      testerProxy = CProxy_tester::ckNew();

      mProxy = thisProxy;

      CkPrintf("bcast_nonzero_root: %d PEs in %d processes, %d PEs in process 0\n", CkNumPes(),
               CkNumNodes(), CkNodeSize(0));

      testIndex = -1; // will be incremented to 0 in beginTest
      beginTest();
    }

    void beginTest() {
      // testIndex represents the source PE and iterates from 0 to CkNumPes() - 1
      testIndex++;
      if(testIndex == CkNumPes()) {
        CkPrintf("[%d][%d][%d] Testing with %d source pes completed\n", CkMyPe(), CkMyNode(), CkMyRank(), CkNumPes());
        CkExit();
      } else {
        testerProxy[testIndex].beginTest();
      }
    }
};

class tester : public CBase_tester {
  int *srcBuffer;
  int counter;    // reductions of the three broadcasts
  int srcDone;    // source callbacks of the three broadcasts
  int round = 0;  // rounds started on this PE; the watchdog of an earlier round does nothing

  static void watchdogFn(void *arg, double) {
    testerProxy.ckLocalBranch()->watchdog((int)(intptr_t)arg);
  }

  public:
    tester() {}

    // Reports only: the round's state is decided by its messages.
    void watchdog(int armedRound) {
      if (armedRound != round) return;
      CkAbort("bcast_nonzero_root: source PE %d: after %.0f s, %d of 3 reductions and %d of 3 "
              "source callbacks arrived\n", thisIndex, WATCHDOG_MS / 1000, counter, srcDone);
    }

    void beginTest() {
      counter = 0;
      srcDone = 0;
      ++round;
      CcdCallFnAfter(watchdogFn, (void *)(intptr_t)round, WATCHDOG_MS);

      srcBuffer = new int[SIZE];
      assignValuesToIndex(srcBuffer, SIZE);

      DEBUG(CkPrintf("[%d][%d][%d] Broadcasting buffers to send only methods\n", CkMyPe(), CkMyNode(), CkMyRank());)

      // Test bcast sends; the source callback runs on this PE once every node
      // of the broadcast has finished with srcBuffer
      CkCallback srcCb(CkIndex_tester::sourceDone(NULL), thisProxy[thisIndex]);
      arrProxy.recv_zerocopy(CkSendBuffer(srcBuffer, srcCb), SIZE, thisIndex);
      grpProxy.recv_zerocopy(CkSendBuffer(srcBuffer, srcCb), SIZE, thisIndex);
      ngProxy.recv_zerocopy(CkSendBuffer(srcBuffer, srcCb), SIZE, thisIndex);
    }

    void sourceDone(CkDataMsg *m) {
      delete m;
      ++srcDone;
      maybeNext();
    }

    void bcastDone() {
      ++counter;
      maybeNext();
    }

    // srcBuffer is freed only after the three reductions and the three source callbacks
    void maybeNext() {
      if(counter < 3 || srcDone < 3) return;
      counter = srcDone = 0;
      ++round;  // the watchdog of the finished round does nothing

      CkPrintf("[%d][%d][%d] Testing with source pe:%d completed\n", CkMyPe(), CkMyNode(), CkMyRank(), thisIndex);

      delete [] srcBuffer;

      // go on to the next source PE
      mProxy.beginTest();
    }
};


class grp : public CBase_grp {
  public:
    grp() {}

    void recv_zerocopy(int *buffer, size_t size, int testIndex) {
      DEBUG(CkPrintf("[%d][%d][%d] Group Send API: Entry Method\n", CkMyPe(), CkMyNode(), CkMyRank());)
      verifyValuesWithIndex(buffer, SIZE);
      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastDone), testerProxy[testIndex]);
      contribute(doneCb);
    }
};


class arr : public CBase_arr {
  public:
    arr() {}

    void recv_zerocopy(int *buffer, size_t size, int testIndex) {
      DEBUG(CkPrintf("[%d][%d][%d][%d] Array Send API: Entry Method\n", thisIndex, CkMyPe(), CkMyNode(), CkMyRank());)
      verifyValuesWithIndex(buffer, SIZE);
      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastDone), testerProxy[testIndex]);
      contribute(doneCb);
    }
};


class nodegrp : public CBase_nodegrp {
  public:
    nodegrp() {}

    void recv_zerocopy(int *buffer, size_t size, int testIndex) {
      DEBUG(CkPrintf("[%d][%d][%d] Nodegroup Send API: Entry Method\n", CkMyPe(), CkMyNode(), CkMyRank());)
      verifyValuesWithIndex(buffer, SIZE);
      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastDone), testerProxy[testIndex]);
      contribute(doneCb);
    }
};

// Util methods
void assignValuesToIndex(int *arr, int size){
  for(int i=0; i<size; i++)
     arr[i] = i;
}

void verifyValuesWithIndex(int *arr, int size){
  for(int i=0; i<size; i++)
     CkAssert(arr[i] == i);
}

#include "bcast_nonzero_root.def.h"
