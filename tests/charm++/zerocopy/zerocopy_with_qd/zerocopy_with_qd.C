#include "zerocopy_with_qd.decl.h"

#define DEBUG(x) //x

int arr_size;
int vec_size;

int num_arr1[2000000];
std::vector<int> num_vec1;

int numElements;
CProxy_Main mProxy;

static int pendingTest;
static const int qdTimeoutSec = 60;

static void qdTimeout(void *arg, double) {
  int test = (int)(size_t)arg;
  if(pendingTest == test)
    CkAbort("Test %d: QD not reached within %d s\n", test, qdTimeoutSec);
}

static void startQdWithTimeout(int test, const CkCallback &cb) {
  pendingTest = test;
  CcdCallFnAfter(qdTimeout, (void *)(size_t)test, qdTimeoutSec * 1000.0);
  CkStartQD(cb);
}

static char pattern(int i, int seed) { return (char)(i * 7 + seed); }

// The runtime places each nocopy receive buffer CMI_ALLOC_ALIGN-aligned in
// the message it delivers, whatever the sizes of the buffers before it.
static void checkRecvAligned(const char *buf, int which) {
  int off = (int)((uintptr_t)buf % CMI_ALLOC_ALIGN);
  if(off != 0)
    CkAbort("recvEmSendApiBuffer: nocopy buffer %d at %p is %d bytes past a "
            "%d-byte boundary\n", which, (const void *)buf, off, CMI_ALLOC_ALIGN);
}

static void fillPattern(char *buf, int size, int seed) {
  for(int i=0; i<size; i++) buf[i] = pattern(i, seed);
}

static void checkPattern(const char *buf, int size, int seed, int test) {
  for(int i=0; i<size; i++)
    if(buf[i] != pattern(i, seed))
      CkAbort("Test %d: PE %d received wrong data at byte %d of %d\n", test, CkMyPe(), i, size);
}

// Each nocopy receive buffer follows the previous one at its size rounded up
// to CMI_ALLOC_ALIGN.
static void checkRecvSpacing(const char *prev, int prevSize, const char *next, int which) {
  if(next - prev != (ptrdiff_t)CK_ALIGN(prevSize, CMI_ALLOC_ALIGN))
    CkAbort("recvEmSendApiBuffer: nocopy buffer %d is %td bytes after buffer %d "
            "of %d bytes, expected %d\n", which, next - prev, which - 1, prevSize,
            (int)CK_ALIGN(prevSize, CMI_ALLOC_ALIGN));
}

class Main : public CBase_Main {
  int testIndex;
  int srcCompletedCounter;
  int destCompletedCounter;
  CProxy_testArr arr1;
  CProxy_testGroup grp1;
  bool reductionCompleted;

  public:
    Main(CkArgMsg *m) {
      if(m->argc !=2 ) {
        CkAbort("Usage: ./zerocopy_with_qd <array size>, where <array size> is even\n");
      }
      numElements = atoi(m->argv[1]);
      if(numElements % 2 != 0) {
        CkAbort("<array size> argument is not even\n");
      }
      delete m;

      arr_size = 2000000;
      vec_size = 2000000;
      mProxy = thisProxy;

      for(int i=0; i<arr_size; i++) num_arr1[i] = i;
      for(int i=0; i<vec_size; i++) num_vec1.push_back(i);

      reductionCompleted = false;

      srcCompletedCounter = 0;
      destCompletedCounter = 0;
      mProxy = thisProxy;

      testIndex = 1;

      arr1 = CProxy_testArr::ckNew(numElements);
      grp1 = CProxy_testGroup::ckNew();

      // Start QD
      startQdWithTimeout(testIndex, CkCallback(CkIndex_Main::qdReached(), mProxy));
    };

    void done() {
      reductionCompleted = true;
    }

    void qdReached() {

      switch(testIndex) {
        case 1 :  // RO Bcast QD reached
                  CkAssert(reductionCompleted == true);
                  CkPrintf("[%d][%d][%d] Test 1: QD has been reached for RO Variable Bcast\n", CmiMyPe(), CmiMyNode(), CmiMyRank());
                  // Begin Direct API Test
                  testIndex++;

                  reductionCompleted = false;


                  arr1.testDirectApi();

                  // Start QD again for next test
                  startQdWithTimeout(testIndex, CkCallback(CkIndex_Main::qdReached(), mProxy));
                  break;

        case 2 :  // Direct API QD reached

                  CkAssert(srcCompletedCounter == destCompletedCounter);
                  CkAssert(srcCompletedCounter == 3*numElements/2);
                  CkPrintf("[%d][%d][%d] Test 2: QD has been reached for Direct API\n", CmiMyPe(), CmiMyNode(), CmiMyRank());


                  // Reset callback counters
                  srcCompletedCounter = destCompletedCounter = 0;

                  testIndex++;
                  arr1.testEmP2pSendApi();

                  startQdWithTimeout(testIndex, CkCallback(CkIndex_Main::qdReached(), mProxy));
                  break;

        case 3 :  // EM Send API QD reached
                  CkAssert(srcCompletedCounter == 3*numElements/2);
                  CkAssert(reductionCompleted == true);
                  CkPrintf("[%d][%d][%d] Test 3: QD has been reached for EM Send API\n", CmiMyPe(), CmiMyNode(), CmiMyRank());
                  testIndex++;

                  reductionCompleted = false;
                  // Reset callback counters
                  srcCompletedCounter = destCompletedCounter = 0;

                  arr1.testEmP2pPostApi();

                  startQdWithTimeout(testIndex, CkCallback(CkIndex_Main::qdReached(), mProxy));
                  break;

        case 4 :  // EM Post API QD reached
                  CkAssert(srcCompletedCounter == 3*numElements/2);
                  CkAssert(reductionCompleted == true);
                  CkPrintf("[%d][%d][%d] Test 4: QD has been reached for EM Post API\n", CmiMyPe(), CmiMyNode(), CmiMyRank());
                  testIndex++;
                  reductionCompleted = false;
                  srcCompletedCounter = destCompletedCounter = 0;
                  arr1[0].testEmBcastSendApi();
                  startQdWithTimeout(testIndex, CkCallback(CkIndex_Main::qdReached(), mProxy));
                  break;

        case 5 :  // EM Send Bcast API QD reached
                  CkAssert(srcCompletedCounter == 3);
                  CkAssert(reductionCompleted == true);
                  CkPrintf("[%d][%d][%d] Test 5: QD has been reached for EM Bcast Send API\n", CmiMyPe(), CmiMyNode(), CmiMyRank());
                  testIndex++;
                  reductionCompleted = false;
                  srcCompletedCounter = destCompletedCounter = 0;
                  grp1[0].testEmP2pPostApiGroup();
                  startQdWithTimeout(testIndex, CkCallback(CkIndex_Main::qdReached(), mProxy));
                  break;

        case 6 :  // EM Post API to each group branch (CkMatchBuffer, CkPostBuffer) QD reached
                  CkAssert(srcCompletedCounter == 3 * CkNumPes());
                  CkAssert(reductionCompleted == true);
                  CkPrintf("[%d][%d][%d] Test 6: QD has been reached for EM Post API to each group branch\n", CmiMyPe(), CmiMyNode(), CmiMyRank());
                  testIndex++;
                  reductionCompleted = false;
                  srcCompletedCounter = destCompletedCounter = 0;
                  grp1[0].testEmP2pPostApiGroupInline();
                  startQdWithTimeout(testIndex, CkCallback(CkIndex_Main::qdReached(), mProxy));
                  break;

        case 7 :  // EM Post API to each group branch, posted in the post entry method, QD reached
                  CkAssert(srcCompletedCounter == 3 * CkNumPes());
                  CkAssert(reductionCompleted == true);
                  CkPrintf("[%d][%d][%d] Test 7: QD has been reached for EM Post API to each group branch with inline posting\n", CmiMyPe(), CmiMyNode(), CmiMyRank());
                  CkExit();
                  break;


        default:  // Invalid
                  CmiAbort("Test Index Invalid\n");
                  break;
      }
    }

    void zcSrcCompleted(CkDataMsg *m) {
      srcCompletedCounter++;
      DEBUG(CkPrintf("[%d][%d][%d] srcCompleted:%d, completed:%d\n", CmiMyPe(), CmiMyNode(), CmiMyRank(), srcCompletedCounter, CkGetRefNum(m));)
      delete m;
    }

    void zcDestCompleted(CkDataMsg *m) {
      destCompletedCounter++;
      DEBUG(CkPrintf("[%d][%d][%d] destCompleted:%d, completed:%d\n", CmiMyPe(), CmiMyNode(), CmiMyRank(), destCompletedCounter, CkGetRefNum(m));)
      delete m;
    }
};

class testArr : public CBase_testArr {
  int destIndex, size1, size2, size3;
  char *buff1, *buff2, *buff3;

  CkCallback reductionCb, srcCompletionCb, destCompletionCb;

  public:
    testArr() {
      DEBUG(CkPrintf("[%d][%d][%d] testArr element create %d \n", CmiMyPe(), CmiMyNode(), CmiMyRank(), thisIndex);)
      destIndex = numElements - 1 - thisIndex;

      size1 = 2001;
      size2 = 67;
      size3 = 4578;

      buff1 = new char[size1];
      buff2 = new char[size2];
      buff3 = new char[size3];
      // Every element uses the same seeds, so the Direct API and post tests,
      // which write one element's buffers into another's, keep the pattern.
      fillPattern(buff1, size1, 11);
      fillPattern(buff2, size2, 12);
      fillPattern(buff3, size3, 13);

      for(int i=0; i<arr_size; i++) CkAssert(num_arr1[i] == i);
      for(int i=0; i<vec_size; i++) CkAssert(num_vec1[i] == i);

      reductionCb = CkCallback(CkReductionTarget(Main, done), mProxy);

      srcCompletionCb = CkCallback(CkIndex_Main::zcSrcCompleted(NULL), mProxy);

      destCompletionCb = CkCallback(CkIndex_Main::zcDestCompleted(NULL), mProxy);

      // Perform a reduction across all chare array elements to ensure completion of
      // RO transfer and constructor execution
      contribute(reductionCb);
    }

    void testDirectApi() {
      if(thisIndex < numElements/2) {

        // Create CkNcpyBuffer objects  and send it to the other side
        srcCompletionCb.setRefNum(thisIndex);
        CkNcpyBuffer src1(buff1, size1, srcCompletionCb);
        CkNcpyBuffer src2(buff2, size2, srcCompletionCb);
        CkNcpyBuffer src3(buff3, size3, srcCompletionCb);

        thisProxy[destIndex].recvBufferInfo(src1, src2, src3);
      }
    }

    // executed on half of the array elements
    void recvBufferInfo(CkNcpyBuffer src1, CkNcpyBuffer src2, CkNcpyBuffer src3) {
        // Create CkNcpyBuffer objects to serve as destinations and perform get on the data

        destCompletionCb.setRefNum(thisIndex);
        // Create CkNcpyBuffer objects  and send it to the other side
        CkNcpyBuffer dest1(buff1, size1, destCompletionCb);
        dest1.get(src1);

        CkNcpyBuffer dest2(buff2, size2, destCompletionCb);
        dest2.get(src2);

        CkNcpyBuffer dest3(buff3, size3, destCompletionCb);
        dest3.get(src3);

        DEBUG(CkPrintf("[%d][%d][%d] Completed launching Gets %d\n", CmiMyPe(), CmiMyNode(), CmiMyRank(), thisIndex);)
    }

    void testEmP2pSendApi() {
      if(thisIndex < numElements/2) {
        // Create CkNcpyBuffer objects  and send it to the other side
        srcCompletionCb.setRefNum(thisIndex);

        thisProxy[destIndex].recvEmSendApiBuffer(CkSendBuffer(buff1, srcCompletionCb), size1,
                                                 CkSendBuffer(buff2, srcCompletionCb), size2,
                                                 CkSendBuffer(buff3, srcCompletionCb), size3);

        DEBUG(CkPrintf("[%d][%d][%d] Completed sending nocopy buffers %d\n", CmiMyPe(), CmiMyNode(), CmiMyRank(), thisIndex);)
        // Perform a reduction across all chare array elements to ensure that EM Send API
        // sends have been completed by elements with indices < numElements/2
        contribute(reductionCb);
      }
    }

    void recvEmSendApiBuffer(char *buff1, int size1, char *buff2, int size2, char *buff3, int size3) {
      DEBUG(CkPrintf("[%d][%d][%d] Received nocopy buffers %d\n", CmiMyPe(), CmiMyNode(), CmiMyRank(), thisIndex);)
      checkRecvAligned(buff1, 1);
      checkRecvAligned(buff2, 2);
      checkRecvAligned(buff3, 3);
      checkRecvSpacing(buff1, size1, buff2, 2);
      checkRecvSpacing(buff2, size2, buff3, 3);
      checkPattern(buff1, size1, 11, 3);
      checkPattern(buff2, size2, 12, 3);
      checkPattern(buff3, size3, 13, 3);
      // Perform a reduction across all chare array elements to ensure that EM Send API has been received
      // by elements with indices > numElements/2
      contribute(reductionCb);
    }

    void testEmP2pPostApi() {
      if(thisIndex < numElements/2) {
        // Create CkNcpyBuffer objects  and send it to the other side
        srcCompletionCb.setRefNum(thisIndex);

        thisProxy[destIndex].recvEmPostApiBuffer(CkSendBuffer(buff1, srcCompletionCb), size1,
                                                 CkSendBuffer(buff2, srcCompletionCb), size2,
                                                 CkSendBuffer(buff3, srcCompletionCb), size3);

        DEBUG(CkPrintf("[%d][%d][%d] Completed sending nocopypost buffers %d\n", CmiMyPe(), CmiMyNode(), CmiMyRank(), thisIndex);)
        // Perform a reduction across all chare array elements to ensure that EM Send API
        // sends have been completed by elements with indices < numElements/2
        contribute(reductionCb);
      }
    }

    void recvEmPostApiBuffer(char *buff1, int size1, char *buff2, int size2, char *buff3, int size3, CkNcpyBufferPost *ncpyPost) {
      // use member variable buffers (buff1, buff2, buff3) as recipient buffers
      CkMatchBuffer(ncpyPost, 0, thisIndex*3);
      CkMatchBuffer(ncpyPost, 1, thisIndex*3 + 1);
      CkMatchBuffer(ncpyPost, 2, thisIndex*3 + 2);

      CkPostBuffer(this->buff1, size1, thisIndex*3);
      CkPostBuffer(this->buff2, size2, thisIndex*3 + 1);
      CkPostBuffer(this->buff3, size3, thisIndex*3 + 2);
    }

    void recvEmPostApiBuffer(char *buff1, int size1, char *buff2, int size2, char *buff3, int size3) {
      DEBUG(CkPrintf("[%d][%d][%d] Received nocopypost buffers %d\n", CmiMyPe(), CmiMyNode(), CmiMyRank(), thisIndex);)
      // Perform a reduction across all chare array elements to ensure that EM Send API has been received
      // by elements with indices > numElements/2
      contribute(reductionCb);
    }

    // Only executed on index 0
    void testEmBcastSendApi() {
      thisProxy.recvEmSendApiBuffer(CkSendBuffer(buff1, srcCompletionCb), size1,
                                    CkSendBuffer(buff2, srcCompletionCb), size2,
                                    CkSendBuffer(buff3, srcCompletionCb), size3);
    }
};

class testGroup : public CBase_testGroup {
  int size1, size2, size3;
  char *buff1, *buff2, *buff3;
  char *sbuff1, *sbuff2, *sbuff3;

  CkCallback reductionCb, srcCompletionCb;

  public:
    testGroup() {
      size1 = 2001;
      size2 = 67;
      size3 = 4578;

      buff1 = new char[size1];
      buff2 = new char[size2];
      buff3 = new char[size3];

      sbuff1 = new char[size1];
      sbuff2 = new char[size2];
      sbuff3 = new char[size3];

      reductionCb = CkCallback(CkReductionTarget(Main, done), mProxy);
      srcCompletionCb = CkCallback(CkIndex_Main::zcSrcCompleted(NULL), mProxy);
    }

    void fillSendBuffers(int seed) {
      fillPattern(sbuff1, size1, seed);
      fillPattern(sbuff2, size2, seed + 1);
      fillPattern(sbuff3, size3, seed + 2);
    }

    void checkRecvBuffers(int seed, int test) {
      checkPattern(this->buff1, size1, seed, test);
      checkPattern(this->buff2, size2, seed + 1, test);
      checkPattern(this->buff3, size3, seed + 2, test);
    }

    // Only executed on PE 0: one point-to-point message to each branch
    void testEmP2pPostApiGroup() {
      fillSendBuffers(10);
      for(int pe = 0; pe < CkNumPes(); pe++)
        thisProxy[pe].recvEmPostApiBuffer(CkSendBuffer(sbuff1, srcCompletionCb), size1,
                                          CkSendBuffer(sbuff2, srcCompletionCb), size2,
                                          CkSendBuffer(sbuff3, srcCompletionCb), size3);
    }

    void checkPosted(char *b1, char *b2, char *b3, int test) {
      if(b1 != this->buff1 || b2 != this->buff2 || b3 != this->buff3)
        CkAbort("Test %d: PE %d: not its posted buffer\n", test, CkMyPe());
    }

    void recvEmPostApiBuffer(char *buff1, int size1, char *buff2, int size2, char *buff3, int size3, CkNcpyBufferPost *ncpyPost) {
      int tag1 = CkNewPostTag(), tag2 = CkNewPostTag(), tag3 = CkNewPostTag();
      CkMatchBuffer(ncpyPost, 0, tag1);
      CkMatchBuffer(ncpyPost, 1, tag2);
      CkMatchBuffer(ncpyPost, 2, tag3);

      CkPostBuffer(this->buff1, size1, tag1);
      CkPostBuffer(this->buff2, size2, tag2);
      CkPostBuffer(this->buff3, size3, tag3);
    }

    void recvEmPostApiBuffer(char *buff1, int size1, char *buff2, int size2, char *buff3, int size3) {
      checkPosted(buff1, buff2, buff3, 6);
      checkRecvBuffers(10, 6);
      contribute(reductionCb);
    }

    // Only executed on PE 0: one point-to-point message to each branch
    void testEmP2pPostApiGroupInline() {
      fillSendBuffers(20);
      for(int pe = 0; pe < CkNumPes(); pe++)
        thisProxy[pe].recvEmPostApiBufferInline(CkSendBuffer(sbuff1, srcCompletionCb), size1,
                                                CkSendBuffer(sbuff2, srcCompletionCb), size2,
                                                CkSendBuffer(sbuff3, srcCompletionCb), size3);
    }

    void recvEmPostApiBufferInline(char *&buff1, int &size1, char *&buff2, int &size2, char *&buff3, int &size3, CkNcpyBufferPost *ncpyPost) {
      buff1 = this->buff1;
      buff2 = this->buff2;
      buff3 = this->buff3;
    }

    void recvEmPostApiBufferInline(char *buff1, int size1, char *buff2, int size2, char *buff3, int size3) {
      checkPosted(buff1, buff2, buff3, 7);
      checkRecvBuffers(20, 7);
      contribute(reductionCb);
    }
};
#include "zerocopy_with_qd.def.h"
