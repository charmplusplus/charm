// A program that a CCS client can rescale (client.C). An array of Cells, more
// than one per PE and not evenly spread, balances load at a blocking AtSync
// step in every iteration, so a rescale request (CCS handlers "set_bitmap" and
// "realloc") is carried out at the next step. The CCS request "quit" ends it.
//
//   ./server +pe 1 +rescalable +balancer GreedyRefineCentralLB ++server-port 0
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

public:
  Main(CkArgMsg* m)
  {
    delete m;
    mainProxy = thisProxy;
    cells = CProxy_Cell::ckNew(2 * CkNumPes() + 1);
    CcsRegisterHandler("quit", (CmiHandler)quitHandler);
    // Requests are taken once startup has finished, which the message
    // to ready() reaches PE 0 after.
    thisProxy.ready();
  }

  void ready()
  {
    CkPrintf("server: ready, %d PEs, rescalable: %s\n", CkNumPes(),
             CkRescalable() ? "yes" : "no");
    fflush(stdout);  // test.sh waits for this line in a file
    cells.step();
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
