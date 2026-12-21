#include <stdio.h>
#include "hello.decl.h"
#include "envelope.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Hello arr;
/*readonly*/ int nElements;
/*readonly*/ CProxy_DelegateMgr delMgr;
/*readonly*/ CProxy_Hello delArrRO;   // arr, delegated to delMgr
/*readonly*/ CProxy_Hello delExtraRO; // sparse array, delegated to delMgr
static CkDelegateMgr *localMgr(void);

/*mainchare*/
class Main : public CBase_Main
{
  int phases = 0, reports = 0, sums[3] = {0, 0, 0};
public:
  Main(CkArgMsg* m)
  {
    //Process command-line arguments
    nElements=5;
    if(m->argc >1 ) nElements=atoi(m->argv[1]);
    delete m;

    //Start the computation
    CkPrintf("Running Hello on %d processors for %d elements\n",
	     CkNumPes(),nElements);
    mainProxy = thishandle;
 
    delMgr = CProxy_DelegateMgr::ckNew();

    arr = CProxy_Hello::ckNew(CkArrayOptions(nElements));
    delArrRO = arr;
    delArrRO.ckDelegate(localMgr());
    delExtraRO = CProxy_Hello::ckNew();
    delExtraRO.ckDelegate(localMgr());

    arr[0].SayHi(17);
  };

  // Called by the Greet reduction and by the inserted element.
  void phaseDone(void)
  {
    if (++phases == 2) delMgr.report();
  }

  void counts(int nSend, int nBcast, int nCreate)
  {
    sums[0] += nSend; sums[1] += nBcast; sums[2] += nCreate;
    if (++reports < CkNumPes()) return;
    CkPrintf("DelegateMgr calls: ArraySend %d, ArrayBroadcast %d, ArrayCreate %d\n",
             sums[0], sums[1], sums[2]);
    if (sums[0] != nElements-1 || sums[1] != 1 || sums[2] != 1)
      CkAbort("DelegateMgr call counts differ from the expected %d, 1, 1\n", nElements-1);
    CkPrintf("All done\n");
    CkExit();
  }
};

/*group*/
class DelegateMgr : public CkDelegateMgr {
	int pe, nSend = 0, nBcast = 0, nCreate = 0;
	// Every call must reach the branch of the calling PE.
	void check(const char *what) {
		if (pe != CkMyPe())
			CkAbort("DelegateMgr::%s on PE %d ran the branch of PE %d\n", what, CkMyPe(), pe);
	}
public:
	DelegateMgr(void) : pe(CkMyPe()) {}
	virtual void ArraySend(CkDelegateData *pd,int ep,void *m,const CkArrayIndex &idx,CkArrayID a)
	{
		check("ArraySend"); nSend++;
		CkArray *arrMgr=CProxy_CkArray(a).ckLocalBranch();
		int onPE=arrMgr->lastKnown(idx);
		if (onPE==CkMyPe()) 
		{ //Send to local element
			arrMgr->sendMsg((CkArrayMessage *)m, idx, CkDeliver_queue);
		} else 
		{ //Forward to remote element
			ckout<<"DelegateMgr> Sending message for "<<idx.data()[0]<<" to "<<onPE<<endl;
			envelope *env=UsrToEnv(m);
			CkPackMessage(&env);
			forwardMsg(ep,idx,a,env->getTotalsize(),(char *)env);
			CkFreeMsg(m);
		}
	}
	virtual void ArrayBroadcast(CkDelegateData *pd,int ep,void *m,CkArrayID a)
	{
		check("ArrayBroadcast"); nBcast++;
		CkDelegateMgr::ArrayBroadcast(pd,ep,m,a);
	}
	virtual void ArrayCreate(CkDelegateData *pd,int ep,void *m,const CkArrayIndex &idx,int onPE,CkArrayID a)
	{
		check("ArrayCreate"); nCreate++;
		CkDelegateMgr::ArrayCreate(pd,ep,m,idx,onPE,a);
	}
	void report(void) { mainProxy.counts(nSend, nBcast, nCreate); }
	void forwardMsg(int ep,const CkArrayIndex &idx,
			const CkArrayID &a,
			int nBytes,char *env)
	{
		ckout<<"DelegateMgr> Recv message for "<<idx.data()[0]<<endl;
		//Have to allocate a new message because of Charm++'s 
		// weird allocate rules:
		envelope *msg=(envelope *)CmiAlloc(nBytes);
		memcpy(msg,env,nBytes);
		CkUnpackMessage(&msg);
		CProxy_CkArray ap(msg->getArrayMgr());
		ap.ckLocalBranch()->sendMsg((CkArrayMessage *)EnvToUsr(msg), idx, CkDeliver_inline);
	}
};

static CkDelegateMgr *localMgr(void) { return delMgr.ckLocalBranch(); }

/*array [1D]*/
class Hello : public CBase_Hello
{
public:
  Hello()
  {
    CkPrintf("Hello %d created\n",thisIndex);
  }

  // An element of the sparse array, inserted through delExtraRO.
  Hello(int fromPe)
  {
    CkPrintf("Hello %d inserted from PE %d\n",thisIndex,fromPe);
    mainProxy.phaseDone();
  }

  Hello(CkMigrateMessage *m) {}
  
  void SayHi(int hiNo)
  {
    CkPrintf("Hi[%d] from element %d\n",hiNo,thisIndex);
    if (thisIndex < nElements-1)
      //Pass the hello on:
      delArrRO[thisIndex+1].SayHi(hiNo+1);
    else 
      //We've been around once-- greet everyone.
      delArrRO.Greet();
  }

  void Greet(void)
  {
    if (thisIndex == nElements-1) {
      delExtraRO[0].insert(CkMyPe(), CkMyPe());
      delExtraRO.doneInserting();
    }
    contribute(CkCallback(CkReductionTarget(Main, phaseDone), mainProxy));
  }
};

#include "hello.def.h"
