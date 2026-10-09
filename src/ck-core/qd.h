#ifndef _QD_H
#define _QD_H

#include "ckcallback.h"
#include "envelope.h"
#include "init.h"

class QdMsg;
class QdCallback;

class QdState {
  private:
    int stage; // 0..2
    char cDirty;
    CmiInt8 oProcessed;
    CmiInt8 mCreated, mProcessed;
    CmiInt8 cCreated, cProcessed;
    int nReported;
    PtrQ *callbacks;
    int nChildren;
    int parent;
    std::vector<int> children;
  public:
    CmiInt8 oldCount;

    QdState():stage(0),mCreated(0),mProcessed(0),nReported(0) {
      cCreated = 0; cProcessed = 0; cDirty = 0;
      oProcessed = 0;
      oldCount = -1; // should not match the first time
      callbacks = new PtrQ();
      _MEMCHECK(callbacks);
      nChildren = CmiNumSpanTreeChildren(CmiMyPe());
      parent = CmiSpanTreeParent(CmiMyPe());
      if (nChildren != 0) {
	children.resize(nChildren);
	_MEMCHECK(children.data());
	CmiSpanTreeChildren(CmiMyPe(), children.data());
      }
      /* CmiPrintf("[%d] n:%d parent:%d - %d %d %d %d %d %d.\n", CmiMyPe(), nChildren, parent, nChildren?children[0]:-1, nChildren?children[1]:-1, nChildren?children[2]:-1, nChildren?children[3]:-1, nChildren?children[4]:-1, nChildren?children[5]:-1); */
    }
    void propagate(QdMsg *msg) {
      envelope *env = UsrToEnv((void *)msg);
      CmiSetHandler(env, _qdHandlerIdx);
      for(int i=0; i<nChildren; i++) {
        CmiSyncSend(children[i], env->getTotalsize(), (char *)env);
      }
    }
    int getParent(void) { return parent; }
    QdCallback *deq(void) { return (QdCallback*) callbacks->deq(); }
    void enq(QdCallback *c) { callbacks->enq((void *) c); }
    void create(int n=1) { 
        mCreated += n; 
#if CMK_IMMEDIATE_MSG
        sendCount(false, n);
#endif
    }
    void sendCount(bool isCreated, int count);     // send msg to rank 0 for counting
    void process(int n=1) { 
         mProcessed += n; 
#if CMK_IMMEDIATE_MSG
        sendCount(true, n);
#endif
    }
    CmiInt8 getCreated(void) { return mCreated; }
    CmiInt8 getProcessed(void) { return mProcessed; }
    CmiInt8 getCCreated(void) { return cCreated; }
    CmiInt8 getCProcessed(void) { return cProcessed; }
    void subtreeCreate(CmiInt8 c) { cCreated += c; }
    void subtreeProcess(CmiInt8 p) { cProcessed += p; }
    int getStage(void) { return stage; }
    void setStage(int p) { stage = p; }
    void reported(void) { nReported++; }
    int allReported(void) {return nReported==(nChildren+1);}
    void reset(void) { nReported=0; cCreated=0; cProcessed=0; cDirty=0; }
    void markProcessed(void) { oProcessed = mProcessed; }
    int isDirty(void) { return ((mProcessed > oProcessed) || cDirty); }
    void subtreeSetDirty(char d) { cDirty = cDirty || d; }
    void flushStates() {
      stage = mCreated = mProcessed = nReported = 0;
      cCreated = 0; cProcessed = 0; cDirty = 0;
      oProcessed = 0;
    }
    int numCallbacks(void) { return callbacks->length(); }

    // Shrink/expand. A pending QD request survives a rescale; a detection
    // round does not. When the collective gate closes, PE 0 stops starting
    // rounds (requests that arrive meanwhile are queued, not started). A
    // round already under way is not waited for -- it advances only as PEs go
    // idle, which in a busy application can take until the work runs out --
    // but cancelled: the restore resets every PE's protocol state, and PE 0
    // stamps each round with the membership generation, so a message of an
    // old round that turns up afterwards is dropped. After the restore the
    // gate reopens and one fresh round starts for whatever is queued. The
    // member is last so the layout of the fields above, which ck.h reaches
    // inline, does not move.
    bool rescaleGated = false;  // PE 0 only

    // Survivor restore. The object itself is kept: CkCoreState and handlers
    // registered with it hold this pointer, and its callback queue holds the
    // application's pending requests. Round state is discarded, the spanning
    // tree is rebuilt for the new numbering, and the counters restart from
    // the old world's outstanding count (created minus processed, summed over
    // every PE at the cut), which PE 0 carries alone -- QD only ever compares
    // sums.
    void resetForRescale(CmiInt8 outstanding) {
      stage = 0; nReported = 0;
      cCreated = 0; cProcessed = 0; cDirty = 0;
      mCreated = outstanding; mProcessed = 0; oProcessed = 0;
      oldCount = -1;
      nChildren = CmiNumSpanTreeChildren(CmiMyPe());
      parent = CmiSpanTreeParent(CmiMyPe());
      children.assign(nChildren, 0);
      if (nChildren != 0) CmiSpanTreeChildren(CmiMyPe(), children.data());
    }
};

extern void _qdHandler(envelope *);
extern void _qdCommHandler(envelope *);
CpvExtern(QdState*, _qd);

#endif
