// Broadcasts to nocopypost entry methods of an array (10 elements per PE), a
// group and a nodegroup, with the buffers posted at different times:
//   EARLY_POST    even elements post before the broadcast, odd elements post
//                 in the post entry method after CkMatchBuffer;
//   DELAYED_POST  odd elements post in the post entry method after
//                 CkMatchBuffer, even elements post later from a separate
//                 entry method;
//   LATE_POST     every element calls CkMatchBuffer in the post entry method
//                 and posts later from a separate entry method;
//   SMALL_POST    (with LATE_POST) odd array elements, all secondaries, post
//                 only the first SIZE/2 elements of their buffer. The rest of
//                 the buffer, and a guard region after it, must keep their
//                 initial values: only the posted size is transferred.
// In each mode the regular entry method checks that it is handed the
// element's own posted buffer, checks the values, and then writes its own
// marker into the buffer. Once every element is done, each element checks that
// its buffer still holds its own marker: no other element wrote into it.
// Within a PE only the first element's buffer receives the transfer; the
// others get a copy of it, so a secondary handed the first element's buffer
// pointer (charm#4461) fails the pointer check.

// Covers: CkPostBufferInternal, CkMatchBuffer, CkPostNodeBufferInternal, CkMatchNodeBuffer,
//   CkRdmaAsyncPostPreprocess, extractStoredBuffer, CkPerformRget, CkArray::forwardZCMsgToOtherElems
// Rules: early, delayed, late: each element gets its own posted buffer, by pointer and contents
//   (#4461); small: a secondary that posts less than the source receives only the posted size
// From: PR #3388 (added); PR #4469 (extended; issue #4461)

#include "bcast_subset_async.decl.h"
#define SIZE 2000
#define GUARD 64 // array elements allocated beyond SIZE, never posted
#define NUM_ELEMENTS_PER_PE 10
#define CONSTANT 188
#define NUM_ARR_ELEMENTS (CkNumPes() * NUM_ELEMENTS_PER_PE)

CProxy_arr arrProxy;
CProxy_grp grpProxy;
CProxy_nodegrp ngProxy;
CProxy_tester chareProxy;

void assignValuesToIndex(int *arr, int size);
void assignValuesToConstant(int *arr, int size, int constantVal);
void verifyValuesWithConstant(int *arr, int size, int constantVal);
void verifyValuesWithIndex(int *arr, int size, int startIndex);
// The value an element writes into its buffer after the regular entry method
// has checked it: distinct per element and per buffer, and never CONSTANT or
// an initial index value.
static int marker(int index, int which) { return -(index + 1) - which * 1000000; }

class main : public CBase_main {
  public:
    main(CkArgMsg *m) {
      delete m;

      // Create a chare array
      arrProxy = CProxy_arr::ckNew(CkNumPes() * NUM_ELEMENTS_PER_PE);

      // Create a group
      grpProxy = CProxy_grp::ckNew();

      // Create a nodegroup
      ngProxy = CProxy_nodegrp::ckNew();

      // Create the tester chare
      chareProxy = CProxy_tester::ckNew();
    }
};

class tester : public CBase_tester {
  int *srcBuffer1;
  int *srcBuffer2;
  int counter;
  public:
    tester() {

      counter = 0;

      srcBuffer1 = new int[SIZE];
      assignValuesToConstant(srcBuffer1, SIZE, CONSTANT);

      srcBuffer2 = new int[SIZE];
      assignValuesToConstant(srcBuffer2, SIZE, CONSTANT);

      // Test bcast sends
#if DELAYED_POST || LATE_POST
      // For delayed and late posting, buffers are posted after the execution of the Post EMs
      arrProxy.recv_zerocopy(CkSendBuffer(srcBuffer1), SIZE);
      grpProxy.recv_zerocopy(CkSendBuffer(srcBuffer1), SIZE, CkSendBuffer(srcBuffer2), SIZE);
      ngProxy.recv_zerocopy(CkSendBuffer(srcBuffer1), SIZE);
#elif EARLY_POST
      // For early posting, post buffers now before the Post EM is called
      arrProxy.postBuffers();
      grpProxy.postBuffers();
      ngProxy.postBuffers();
#endif
    }

    void bcastPostDone() {
      if(++counter == 3) { // All Bcast buffers are posted, call post EMs
        counter = 0;
        arrProxy.recv_zerocopy(CkSendBuffer(srcBuffer1), SIZE);
        grpProxy.recv_zerocopy(CkSendBuffer(srcBuffer1), SIZE, CkSendBuffer(srcBuffer2), SIZE);
        ngProxy.recv_zerocopy(CkSendBuffer(srcBuffer1), SIZE);
      }
    }

    void bcastDone() {
      if(++counter == 3) { // All regular EMs are complete
        counter = 0;
        delete [] srcBuffer1;
        delete [] srcBuffer2;
        arrProxy.verifyOwnBuffers();
        grpProxy.verifyOwnBuffers();
        ngProxy.verifyOwnBuffers();
      }
    }

    void verifyDone() {
      if(++counter == 3) { // Every element still holds its own marker
        counter = 0;
        CkPrintf("[%d][%d][%d] All bcasts tests have successfully completed\n", CkMyPe(), CkMyNode(), CkMyRank());
        CkExit();
      }
    }
};

class arr : public CBase_arr {
  int *destBuffer;
  int tag;
  int posted; // elements of destBuffer that are posted
  bool evenElement;
  public:
    arr() {
      destBuffer = new int[SIZE + GUARD];
      assignValuesToIndex(destBuffer, SIZE + GUARD); // Initial values
      tag = 1 * NUM_ARR_ELEMENTS + thisIndex;
      evenElement = (thisIndex % 2 == 0);
#if SMALL_POST
      posted = evenElement ? SIZE : SIZE / 2;
#else
      posted = SIZE;
#endif
    }

    void recv_zerocopy(int *buffer, size_t size, CkNcpyBufferPost *ncpyPost) {
      CkMatchBuffer(ncpyPost, 0, tag);
      postAfterMatch();
    }

    // Called by the post entry method after CkMatchBuffer.
    void postAfterMatch() {
#if LATE_POST
      thisProxy[thisIndex].readyToPost(); // every element posts from a separate entry method
#else
#if DELAYED_POST
      if(evenElement) // Post buffer now for delayed posting
        thisProxy[thisIndex].readyToPost();
#endif
      if(!evenElement)
        readyToPost();
#endif
    }

    void postBuffers() {
      if(evenElement)
        readyToPost();

      // Reduction to signal to tester chare to call EM
      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastPostDone), chareProxy);
      contribute(doneCb);
    }

    void readyToPost() {
      CkPostBuffer(destBuffer, (size_t) posted, tag);
    }

    void recv_zerocopy(int *buffer, size_t size) {
      CkAssert(size == SIZE); // the sender's size, whatever was posted
      if(buffer != destBuffer)
        CkAbort("arr %d: regular entry method got buffer %p, not its posted buffer %p\n",
                (int)thisIndex, (void *)buffer, (void *)destBuffer);
      verifyValuesWithConstant(buffer, posted, CONSTANT);
      for(int i = posted; i < SIZE + GUARD; i++)
        if(buffer[i] != i)
          CkAbort("arr %d: element %d, beyond the %d posted, was written (%d)\n",
                  (int)thisIndex, i, posted, buffer[i]);
      assignValuesToConstant(buffer, posted, marker(thisIndex, 0)); // modify in place

      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastDone), chareProxy);
      contribute(doneCb);
    }

    void verifyOwnBuffers() {
      verifyValuesWithConstant(destBuffer, posted, marker(thisIndex, 0));
      verifyValuesWithIndex(destBuffer, SIZE + GUARD, posted);
      delete [] destBuffer;
      CkCallback doneCb = CkCallback(CkReductionTarget(tester, verifyDone), chareProxy);
      contribute(doneCb);
    }
};

class grp : public CBase_grp {
  int *destBuffer1;
  int *destBuffer2;
  int tag1, tag2;
  bool evenElement;
  public:
    grp() {
      destBuffer1 = new int[SIZE];
      assignValuesToIndex(destBuffer1, SIZE);
      tag1 = 2 * NUM_ARR_ELEMENTS + thisIndex;

      destBuffer2 = new int[SIZE];
      assignValuesToIndex(destBuffer2, SIZE);
      tag2 = 3 * NUM_ARR_ELEMENTS + thisIndex;

      evenElement = (thisIndex % 2 == 0);
    }

    void recv_zerocopy(int *buffer1, size_t size1, int *buffer2, size_t size2, CkNcpyBufferPost *ncpyPost) {
      CkMatchBuffer(ncpyPost, 0, tag1);
      CkMatchBuffer(ncpyPost, 1, tag2);
      postAfterMatch();
    }

    // Called by the post entry method after CkMatchBuffer.
    void postAfterMatch() {
#if LATE_POST
      thisProxy[thisIndex].readyToPost(); // every element posts from a separate entry method
#else
#if DELAYED_POST
      if(evenElement) // Post buffer now for delayed posting
        thisProxy[thisIndex].readyToPost();
#endif
      if(!evenElement)
        readyToPost();
#endif
    }

    void postBuffers() {
      if(evenElement)
        readyToPost();

      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastPostDone), chareProxy);
      contribute(doneCb);
    }

    void readyToPost() {
      CkPostBuffer(destBuffer1, (size_t) SIZE, tag1);
      CkPostBuffer(destBuffer2, (size_t) SIZE, tag2);
    }

    void recv_zerocopy(int *buffer1, size_t size1, int *buffer2, size_t size2) {
      if(buffer1 != destBuffer1 || buffer2 != destBuffer2)
        CkAbort("grp %d: regular entry method got buffers %p %p, not its posted buffers %p %p\n",
                thisIndex, (void *)buffer1, (void *)buffer2, (void *)destBuffer1, (void *)destBuffer2);
      CkAssert(size1 == SIZE);
      verifyValuesWithConstant(buffer1, SIZE, CONSTANT);
      CkAssert(size2 == SIZE);
      verifyValuesWithConstant(buffer2, SIZE, CONSTANT);
      assignValuesToConstant(buffer1, SIZE, marker(thisIndex, 1)); // modify in place
      assignValuesToConstant(buffer2, SIZE, marker(thisIndex, 2));

      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastDone), chareProxy);
      contribute(doneCb);
    }

    void verifyOwnBuffers() {
      verifyValuesWithConstant(destBuffer1, SIZE, marker(thisIndex, 1));
      verifyValuesWithConstant(destBuffer2, SIZE, marker(thisIndex, 2));
      delete [] destBuffer1;
      delete [] destBuffer2;
      CkCallback doneCb = CkCallback(CkReductionTarget(tester, verifyDone), chareProxy);
      contribute(doneCb);
    }
};

class nodegrp : public CBase_nodegrp {
  int *destBuffer;
  int tag;
  bool evenElement;
  public:
    nodegrp() {
      // The array element and the group set this in their constructors; the
      // nodegroup never did, so an uninitialised byte that was neither 0 nor 1
      // made both `if (evenElement)` and `if (!evenElement)` true, the buffer
      // was posted twice, and the second delivery double-freed destBuffer
      // (Frontier, 2026-09-17, after a system software update changed the heap
      // state at construction; the same binary had passed before).
      evenElement = (thisIndex % 2 == 0);
      destBuffer = new int[SIZE];
      assignValuesToIndex(destBuffer, SIZE);
      tag = 4 * NUM_ARR_ELEMENTS + thisIndex;
    }

    void recv_zerocopy(int *buffer, size_t size, CkNcpyBufferPost *ncpyPost) {
      CkMatchNodeBuffer(ncpyPost, 0, tag);
      postAfterMatch();
    }

    void readyToPost() {
      CkPostNodeBuffer(destBuffer, (size_t) SIZE, tag);
    }

    // Called by the post entry method after CkMatchBuffer.
    void postAfterMatch() {
#if LATE_POST
      thisProxy[thisIndex].readyToPost(); // every element posts from a separate entry method
#else
#if DELAYED_POST
      if(evenElement) // Post buffer now for delayed posting
        thisProxy[thisIndex].readyToPost();
#endif
      if(!evenElement)
        readyToPost();
#endif
    }

    void postBuffers() {
      if(evenElement)
        readyToPost();

      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastPostDone), chareProxy);
      contribute(doneCb);
    }

    void recv_zerocopy(int *buffer, size_t size) {
      CkAssert(size == SIZE);
      if(buffer != destBuffer)
        CkAbort("nodegrp %d: regular entry method got buffer %p, not its posted buffer %p\n",
                (int)thisIndex, (void *)buffer, (void *)destBuffer);
      verifyValuesWithConstant(buffer, SIZE, CONSTANT);
      assignValuesToConstant(buffer, SIZE, marker(thisIndex, 0)); // modify in place

      CkCallback doneCb = CkCallback(CkReductionTarget(tester, bcastDone), chareProxy);
      contribute(doneCb);
    }

    void verifyOwnBuffers() {
      verifyValuesWithConstant(destBuffer, SIZE, marker(thisIndex, 0));
      delete [] destBuffer;
      CkCallback doneCb = CkCallback(CkReductionTarget(tester, verifyDone), chareProxy);
      contribute(doneCb);
    }
};

// Util methods
void assignValuesToIndex(int *arr, int size){
  for(int i=0; i<size; i++)
     arr[i] = i;
}

void assignValuesToConstant(int *arr, int size, int constantVal){
  for(int i=0; i<size; i++)
     arr[i] = constantVal;
}

void verifyValuesWithConstant(int *arr, int size, int constantVal){
  for(int i=0; i<size; i++)
     CkAssert(arr[i] == constantVal);
}

void verifyValuesWithIndex(int *arr, int size, int startIndex){
  for(int i=startIndex; i<size; i++)
     CkAssert(arr[i] == i);
}

#include "bcast_subset_async.def.h"
