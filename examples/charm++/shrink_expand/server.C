// A program that a CCS client can rescale (client.C). An array of Cells, more
// than one per PE and not evenly spread, balances load at a blocking AtSync
// step in every iteration, so a rescale request (CCS handler
// "CkRescaleRequest") is carried out at the next step. The CCS request "quit"
// ends it. With -hold S the Cells start only when request S is announced, so
// the requests before it are pending together (test.sh supersede).
//
//   ./server +pe 1 +rescalable +balancer GreedyRefineCentralLB ++server-port 0 [-hold S]
#include "server.decl.h"
#include "conv-ccs.h"

/*readonly*/ CProxy_Main mainProxy;

static void quitHandler(char* msg)
{
  // A reply with no data makes the client library exit, so send some.
  CcsSendReply(4, "bye");
  CmiFree(msg);
  mainProxy.quit();
}

class Main : public CBase_Main
{
  CProxy_Cell cells;
  int hold = 0;

public:
  Main(CkArgMsg* m)
  {
    for (int i = 1; i + 1 < m->argc; i++)
      if (strcmp(m->argv[i], "-hold") == 0) hold = atoi(m->argv[i + 1]);
    delete m;
    mainProxy = thisProxy;
    cells = CProxy_Cell::ckNew(2 * CkNumPes() + 1);
    CcsRegisterHandler("quit", (CmiHandler)quitHandler);
    // test.sh sends its first request after ready() has printed.
    thisProxy.ready();
  }

  void ready()
  {
    CkPrintf("server: ready, %d PEs, rescalable: %s\n", CkNumPes(),
             CkRescalable() ? "yes" : "no");
    fflush(stdout);  // test.sh waits for this line in a file
    if (hold > 0)
      CkRescaleOnRequest(CkCallback(CkIndex_Main::announced(nullptr), thisProxy.ckGetChareID()));
    else
      cells.step();
  }

  void announced(CkDataMsg* m)
  {
    const int seq = *(int*)m->getData();
    delete m;
    CkPrintf("server: announced %d\n", seq);
    fflush(stdout);  // test.sh waits for this line in a file
    if (seq == hold) cells.step();
  }

  void quit()
  {
    CkPrintf("server: quit after %d rescales\n", CmiRescalePass());
    CkExit();
  }
};

class Cell : public CBase_Cell
{
  double sum = 0;

public:
  Cell() { usesAtSync = true; }
  Cell(CkMigrateMessage*) {}
  void pup(PUP::er& p) { p | sum; }

  void step()
  {
    for (int i = 0; i < 1000 * (thisIndex + 1); i++) sum += 1.0 / (i + 1);
    AtSync();
  }

  void ResumeFromSync() { step(); }
};

#include "server.def.h"
