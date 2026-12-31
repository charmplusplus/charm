// A program that a CCS client can rescale (client.C). An array of Cells, more
// than one per PE and not evenly spread, balances load at a blocking AtSync
// step in every iteration, so a rescale request (CCS handler
// "CkRescaleRequest") is carried out at the next step. The CCS request "quit"
// ends it. With -hold S the Cells start only when request S is announced, so
// the requests before it are pending together (test.sh supersede). With
// -ckpt DIR a request that expires (its give-up time has passed) makes the
// program write a disk checkpoint after the current iteration and exit;
// restarted with +restart DIR it goes on from there.
//
// With -regions each Cell puts data into a region of the next one in every
// iteration. A step that finds a region postpones a rescale request, so while
// a request is pending (CkRescaleArmed()) the Cells destroy their regions, and
// after it they create them again, on the PEs the rescale left them on.
//
//   ./server +pe 1 +rescalable +balancer GreedyRefineCentralLB ++server-port 0 [-hold S] [-ckpt DIR] [-regions]
#include "pup_stl.h"
#include "server.decl.h"
#include "conv-ccs.h"

/*readonly*/ CProxy_Main mainProxy;

static const int kLongs = 2048;  // in a region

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
  std::string ckpt;
  bool save = false, restarted = false, waiting = true;
  bool regions = false, live = false;  // -regions; the Cells have their regions

  void start()
  {
    waiting = false;
    stepped();
  }

public:
  Main(CkArgMsg* m)
  {
    for (int i = 1; i < m->argc; i++)
      if (strcmp(m->argv[i], "-regions") == 0) regions = true;
    for (int i = 1; i + 1 < m->argc; i++)
    {
      if (strcmp(m->argv[i], "-hold") == 0) hold = atoi(m->argv[i + 1]);
      if (strcmp(m->argv[i], "-ckpt") == 0) ckpt = m->argv[i + 1];
    }
    delete m;
    mainProxy = thisProxy;
    const int n = 2 * CkNumPes() + 1;
    cells = CProxy_Cell::ckNew(n, n);
    CcsRegisterHandler("quit", (CmiHandler)quitHandler);
    // test.sh sends its first request after ready() has printed.
    thisProxy.ready();
  }

  Main(CkMigrateMessage* m) : CBase_Main(m) {}

  void pup(PUP::er& p)
  {
    p | cells;
    p | ckpt;
    p | regions;
    if (p.isUnpacking()) restarted = true;
  }

  void ready()
  {
    CkPrintf("server: ready, %d PEs, rescalable: %s\n", CkNumPes(),
             CkRescalable() ? "yes" : "no");
    fflush(stdout);  // test.sh waits for this line in a file
    CkRescaleOnExpired(CkCallback(CkIndex_Main::expired(nullptr), thisProxy.ckGetChareID()));
    if (hold > 0)
      CkRescaleOnRequest(CkCallback(CkIndex_Main::announced(nullptr), thisProxy.ckGetChareID()));
    else
      start();
  }

  void announced(CkDataMsg* m)
  {
    const int seq = *(int*)m->getData();
    delete m;
    CkPrintf("server: announced %d\n", seq);
    fflush(stdout);  // test.sh waits for this line in a file
    if (seq == hold) start();
  }

  void expired(CkDataMsg* m)
  {
    CkPrintf("server: expired %d\n", *(int*)m->getData());
    fflush(stdout);
    delete m;
    if (ckpt.empty()) return;
    save = true;
    if (waiting) checkpoint();
  }

  // The end of an iteration: no Cell has a message to come.
  void stepped()
  {
    const bool want = regions && !save && CkRescaleArmed() == 0;
    if (want != live)
    {
      live = want;
      if (live)
        cells.makeRegion();  // regionsReady() follows
      else
        cells.dropRegion();
      return;
    }
    if (save)
      checkpoint();
    else
      cells.step();
  }

  void regionsReady()
  {
    CkPrintf("server: regions %s, %d PEs, after %d rescales\n", live ? "created" : "destroyed",
             CkNumPes(), CmiRescalePass());
    fflush(stdout);
    stepped();
  }

  void checkpoint()
  {
    CkStartCheckpoint(ckpt.c_str(), CkCallback(CkIndex_Main::written(), thisProxy));
  }

  // The checkpoint is on disk; or, in a restarted run, it has been read.
  void written()
  {
    if (!restarted)
    {
      CkPrintf("server: checkpoint written\n");
      CkExit();
      return;
    }
    CcsRegisterHandler("quit", (CmiHandler)quitHandler);
    ready();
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
  int numCells = 0;
  // -regions: the previous Cell writes into region, and counter counts its
  // puts; next is the next Cell's region.
  bool live = false;
  long iter = 0;
  int waiting = 0;  // for the data and step(), for two destroys, or for the counter and next
  std::vector<long> out;
  CkRegion region;
  CkCounter counter;
  CkTarget next;

  long value(int cell, int i) { return iter * 1000003 + 1009L * cell + i; }

public:
  Cell(int n) : numCells(n) { usesAtSync = true; }
  Cell(CkMigrateMessage*) {}
  void pup(PUP::er& p)
  {
    p | sum;
    p | numCells;
    p | live;
    p | iter;
    p | waiting;
    p | out;
    p | region;
    p | counter;
    p | next;
  }

  void makeRegion()
  {
    live = true;
    region = CkRegion::alloc(kLongs * sizeof(long));
    counter = CkCounter(1, CkCallback(CkIndex_Cell::arrived(), thisProxy[thisIndex]));
    auto previous = thisProxy[(thisIndex + numCells - 1) % numCells];
    previous.takeTarget(region.target(counter, previous));
    done(2);
  }

  void takeTarget(CkTarget t)
  {
    next = t;
    done(2);
  }

  void dropRegion()
  {
    live = false;
    CkCallback cb(CkIndex_Cell::dropped(), thisProxy[thisIndex]);
    region.destroy(cb);
    counter.destroy(cb);
  }

  void dropped() { done(2); }

  // Tells Main after the n-th call.
  void done(int n)
  {
    if (++waiting < n) return;
    waiting = 0;
    contribute(CkCallback(CkReductionTarget(Main, regionsReady), mainProxy));
  }

  // The previous Cell's data of this iteration, which may come before step().
  void arrived() { balance(); }

  void balance()
  {
    if (live && ++waiting < 2) return;
    waiting = 0;
    if (live)
    {
      const long* in = (const long*)region.data();
      for (int i = 0; i < kLongs; i++)
        if (in[i] != value((thisIndex + numCells - 1) % numCells, i))
          CkAbort("server: Cell %d got wrong data in iteration %ld\n", thisIndex, iter);
      counter.rearm(1);
    }
    AtSync();
  }

  void step()
  {
    for (int i = 0; i < 1000 * (thisIndex + 1); i++) sum += 1.0 / (i + 1);
    iter++;
    if (live)
    {
      out.resize(kLongs);
      for (int i = 0; i < kLongs; i++) out[i] = value(thisIndex, i);
      CkPut(next, out.data(), kLongs * sizeof(long));
    }
    balance();
  }

  void ResumeFromSync()
  {
    contribute(CkCallback(CkReductionTarget(Main, stepped), mainProxy));
  }
};

#include "server.def.h"
