/*
 * Rescales that remove PEs from a running job and add PEs to it
 * (CkRescaleRequest), one PE per process.
 *
 *   shrink <list> [<list> ...] +rescalable +balancer GreedyRefineCentralLB
 *
 * Each list names the PEs that leave in one rescale, in the numbering of that
 * moment ("3" or "1,3"), and may end in :<n>: n processes join (":2", "1:1");
 * expand.sh starts them. Main runs iterations. In each, every Cell of a 1D
 * array adds to its value, sends it to the next Cell and contributes the sum
 * of its own value and the one it received; every branch of a group and of a
 * nodegroup contributes 1. Main checks the sum against its own computation and
 * the counts against CkNumPes(). Every second iteration ends with a load
 * balancing step, after which Main counts the Cells on each PE. A request is
 * made at the start of an iteration when none is waiting; after its reply Main
 * checks CkNumPes(). Every PE that joined must hold Cells when the step that
 * took it in ends.
 *
 * At the start and after each rescale every PE creates a group (Late; PE 1 of
 * more than two creates three more) and inserts elements into an array whose
 * ids are not packed indices (Extra); the last PE creates a nodegroup
 * (LateNode), and Main an array (Fresh) into which every PE inserts one
 * element. The id of a Fresh made by a process of the start must come from that
 * process's own share, and no Late may get the id of another. Four iterations after the last rescale Main counts the
 * Extras and the branches of every Late whose creating PE is still there, waits
 * for quiescence and exits. Main also inserts two Slots without naming a PE at
 * the start and after each rescale; the default map
 * must place them for the new number of PEs. Every branch asks to hear
 * of each request (CkRescaleOnRequest) through a callback that names its PE.
 * When a balancing step ends, every Cell calls Demands with a [createhere]
 * entry; they all exist, so none may be created.
 *
 * -section: Main delegates a section of every second Cell to CkMulticastMgr.
 * In each iteration, before the balancing step, the last PE multicasts to it
 * through a readonly proxy, and Main checks the sum the members contribute.
 *
 * -again: the last PE multicasts only at the start and after a rescale that
 * removed PEs; in between the members contribute with the cookies they have.
 *
 * -once, with -section, -homed, -cross or -own: one multicast at the start;
 * after it the members only contribute, also after a rescale; without -cross
 * and -own also directly in ResumeFromSync. With PEs that
 * leave and join in one request, the step that follows it moves members before
 * they contribute.
 *
 * -copy, with -section or -homed: no multicast; every member takes a copy of the
 * proxy's cookie once and contributes with it, also after the rescales.
 *
 * -client=<pe>: the section's client is the group's branch there.
 *
 * -homed=<pe>: as -section, but that PE makes the section, which is therefore
 * homed there, and gives every PE the proxy.
 *
 * -own: every Cell makes a section of itself and the next two and keeps the
 * proxy when it migrates. In each iteration it multicasts to its section and
 * checks the sum of the members, whose client it is. The odd Cells make a new
 * section every third iteration, also on PEs that have a new number or joined.
 *
 * -groupsection: Main delegates a section of a group; -cclient, with -homed:
 * the section's client is a C function on its home. The first request must be
 * refused for a group section, and for such a client if the home leaves; then
 * no PE leaves.
 *
 * -cclient=fn: as -cclient, with the client that takes a function and a parameter.
 * -client=<pe> with a request that drops the PE must be refused too.
 *
 * -lateclient, with -homed: in the first step that carries a request, the home
 * sets another client before each message it takes, so after it has sent
 * the section to the PE that takes it over. The rescale point must be
 * postponed once, and the results must then go to that client.
 *
 * -refusedfirst, with -lateclient and +rescale_max_postponements 1: the first
 * request is refused after the home has sent its sections; the rest must work.
 *
 * -cross, with -section, -homed or -again: the section also has the elements
 * of a second array of Cells (twins), which take part in nothing else.
 *
 * -half, with -cross: in the first step that carries a request, the twins have
 * their multicast and have not contributed, and the result of the Cells waits
 * at the section's home. The rescale point must be postponed once; the twins
 * contribute after the step.
 *
 * -partclients, with -cross and -homed: the part of the section in each array
 * has a client of its own and the whole section none. Main adds the two results.
 *
 * -setclient: the last PE sets the client again before each multicast.
 *
 * -dyn: Main makes a CkDyn section when it makes the first request, which must
 * be refused if it drops PEs. If not, a section id made at the end on the last
 * PE, which joined, must be of the same run as one made on PE 0.
 *
 * -deadsection: before the first iteration every PE makes a section of an array,
 * with a client on that PE, and Main destroys the array. The sections must not
 * hinder a removal.
 *
 * -stale: as -section, and after the first rescale a member contributes with a
 * cookie of a section that has no member on its PE, which must abort.
 *
 * -wasasync: before the first iteration Main turns asynchronous load balancing
 * on and off again (CkLBSetAsync), which leaves the steps resumed on every PE
 * together. A PE that joins must do the same.
 *
 * -objloads: an answer to the CCS request LBObjLoads (LBManager::collectObjLoads)
 * begins on PE 1 before that PE has finished the rescale and on the others when
 * it is complete.
 *
 * -destroygroup: a group that is not [migratable] is destroyed on every PE
 * before the first request, which must not be refused for it.
 *
 * -livegroup: a group that is not [migratable] exists, so a request that adds
 * PEs must be refused.
 * -latehandler: PE 0 registers a Converse handler before the first request, which
 * adds a PE and must be refused.
 * -fixed: Main creates a group that refuses a change of the PEs
 * (ckRescaleRefusal); the first request must be refused with its reason.
 *
 * -chare=<pe>: Main creates a singleton chare there and calls it in every
 * iteration. A request that drops the PE or one below it must be refused; after
 * any other the chare must still answer.
 *
 * -latechare=<pe>: that PE creates a singleton chare there after the step that
 * is to carry the first request has counted them. The rescale point must be
 * postponed, and the next step must refuse the request.
 *
 * -ckpt=<dir>: after the last rescale Main writes a disk checkpoint, and the run
 * goes on. A run in as many processes with +restart <dir> goes on from the
 * checkpoint: every branch of the group and the nodegroup must have the value it
 * had, new Extras are inserted, and iterations and the counts at the end follow.
 *
 * -ckptstep=<dir>: Main starts a disk checkpoint and then the step that is to
 * carry the first request, without waiting for the checkpoint. The run must abort.
 * -ckptlate=<dir>: the same, with a checkpoint started after PE 0 has made its
 * counts for the step.
 *
 * -allgather: a group of the allGather library exists, which refuses a change
 * of the PEs.
 *
 * -iosession: a CkIO read session with a list of PEs is open, whose map
 * refuses a change of the PEs.
 *
 * -ckloop: every Cell runs loops with CkLoop, which must not make a rescale be refused.
 *
 * The Cells report equal loads (setObjTime) and everything else none, so the
 * placement in a step that takes PEs in depends on no measured time. When a
 * step that takes PEs in ends, no PE may hold more Cells than an even
 * distribution gives, plus the 10% that GreedyRefineCentralLB tolerates.
 *
 * -next: the reply's callback makes the next request, before the step that
 * follows a request that added PEs. That step must not empty the PEs that the
 * next request drops.
 *
 * -startup: in the first iteration every PE is busy for 200 ms in a group's
 * branch, more than all Cells' loads together. This background load must not
 * change the distribution after a step that takes PEs in.
 *
 * -run: the iterations go on while the next request waits for processes to
 * join, with at most one line of output per second.
 *
 * -stalemap, with a process that joins: CountMap does not compute the number of
 * PEs again on the PEs that stay. The PE that joins must abort, for an index of
 * an array of 400 without elements, whose first 80 homes are right.
 *
 * -resetgroup: CountMap creates a group in rescaleReset(), which must abort.
 *
 * -early: Main sends a message to an Extra that it inserts only after the
 * second load balancing step. The first request must be postponed until then,
 * and the message must arrive.
 *
 * -reuse: some Extras get a message from PE 0 and are destroyed before the first
 * request. After its rescale the last PE inserts them again, most with a new id
 * (it knows the old one only as a home). Each must get a message from every PE.
 *
 * -done: before the first request and after each rescale (with -early, also
 * once after the first postponed rescale point), Main makes one array element
 * (Holder) on every PE, which makes a region; the Branch on the next PE puts
 * into its first half and gets its second half, each with CkPutOpts::done. The
 * Holder checks the put's data in its region's action, the Branch the get's in
 * its done callback, and the Holders destroy their regions and are deleted
 * before the next request (combo M30). It checks that the .done callbacks of
 * a CkPut and a CkGet run before the request and after a rescale that
 * renumbers the process (message mode checks a counter's calls against the PE
 * number it was made under): a Branch whose PE a rescale renumbered prints
 * that its callbacks ran.
 *
 * In a GPU build every Cell also has device memory that moves with it and is
 * checked in every iteration and after every step.
 *
 * -channel (GPU build): before the first request and again after its rescale,
 * every PE opens a device channel, the next PE puts twice into it, and the
 * channels are destroyed. With -channel=late the first ones are destroyed only
 * after the step that carries the request, which must be postponed.
 *
 * -pending: PE 0 adds a created message to the counts of quiescence detection at
 * the end of the step that carries the first request, as a pending GPU callback
 * does (hapiAddCallback), and a processed one in the next iteration. The rescale
 * point must be postponed once.
 */
#include "ckmulticast.h"
#include "ckdyn.h"
#include "allGather.h"
#include "ckio.h"
#include "ckpersistent-impl.h"  // CkPersistentMessageMode
#include "CkLoopAPI.h"
#include "LBManager.h"
#include "shrink.decl.h"
#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <vector>
#if CMK_GPU
#include "hapi.h"
#endif

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Cell cells;
/* readonly */ CProxy_Cell twins;
/* readonly */ CProxy_Branch branches;
/* readonly */ CProxy_NodeBranch nodeBranches;
/* readonly */ CProxy_Extra extras;
/* readonly */ CProxy_Demand demands;
/* readonly */ CProxy_Slot slots;
/* readonly */ CProxy_Grid grid;
/* readonly */ int numCells;
/* readonly */ bool startup;
/* readonly */ bool loops;
/* readonly */ bool setClientOften;
/* readonly */ bool cross;
/* readonly */ bool copies;
/* readonly */ bool atResume;  // members contribute in ResumeFromSync, too
/* readonly */ bool half;
/* readonly */ bool staleMap;
/* readonly */ bool resetGroup;
/* readonly */ bool regionMessages;  // PE 0's +region_messages; every branch compares
/* readonly */ CkGroupID mcastId;
/* readonly */ CProxySection_Cell sectionProxy;

static const int EXTRAS = 4;  // per PE and round
static const int DEMANDS = 24;
static const int PROPS = 4;
static const int KEPTS = 16;
static const int REUSED = 8;   // -reuse
// The runtime's counts for quiescence detection (-pending)
void QdCreate(int n);
void QdProcess(int n);
#if CMK_GPU
static const bool GPU_BUILD = true;
#else
static const bool GPU_BUILD = false;
#endif
static const int MORE_LATES = 3;
static const int TWINS = 7;
static const int HALF_IT = 1;  // the iteration of -half
static const int SLOTS = 40;  // indices of Slots
static const int ROWS = 2, COLUMNS = 4;  // of the Grid
static const int WIDE = 400;             // -stalemap: bounds of the array it is about
static const int DONE_WORDS = 64;  // -done: the half of a Holder's region that one transfer covers

static const char *stepDir = nullptr;  // PE 0: -ckptstep, -ckptlate

static CmiInt8 valueAfter(int index, int it) {
  CmiInt8 v = index + 1;
  for (int k = 0; k <= it; k++) v = (3 * v + k + index) % 1000003;
  return v;
}

static void addRange(int first, int last, void *result, int, void *) {
  int s = 0;
  for (int i = first; i <= last; i++) s += i;
  *(int *)result = s;
}

static void checkLoops() {
  int sum = 0, hybrid = 0;
  CkLoop_Parallelize(addRange, 0, nullptr, 8, 0, 99, 1, &sum, CKLOOP_INT_SUM);
  CkLoop_ParallelizeHybrid(0.5, addRange, 0, nullptr, 8, 0, 99, 1, &hybrid, CKLOOP_INT_SUM);
  if (sum != 4950 || hybrid != 4950) CkAbort("shrink: CkLoop sums %d and %d, expected 4950\n", sum, hybrid);
}

// -done: word k of the halves of owner's region in a round, written by the
// put and read by the get.
static CmiInt8 donePut(int owner, int k, int round) { return 1000000LL * (round + 1) + 1000 * owner + k; }
static CmiInt8 doneGet(int owner, int k, int round) { return -donePut(owner, k, round); }

static int ceilLog2(int n) {
  int b = 0;
  while ((1 << b) < n) b++;
  return b;
}

// The Late groups that a PE makes in one round.
static int latesPerRound(int pe) { return pe == 1 && CkNumPes() > 2 ? 1 + MORE_LATES : 1; }

// The section of -section and -homed
static CProxySection_Cell cellSection() {
  if (!cross) return CProxySection_Cell::ckNew(cells, 0, numCells - 1, 2);
  std::vector<CkArrayID> arrays = {cells, twins};
  std::vector<std::vector<CkArrayIndex> > members(2);
  for (int i = 0; i < numCells; i += 2) members[0].push_back(CkArrayIndex1D(i));
  for (int i = 0; i < TWINS; i++) members[1].push_back(CkArrayIndex1D(i));
  return CProxySection_Cell(arrays, members);
}

static void directReply(void *main, void *m);
static void sectionSumHere(void *m);

// A section of a Slot that is never created, so that no element gets its messages.
static CkDynSectionID dynSection() {
  const int index = SLOTS / 2;
  CkDynSectionID sid;
  CkDynSectionCreateArray(((CkGroupID)slots.ckGetArrayID()).idx, 1, 1, &index, 2, nullptr, &sid);
  return sid;
}

class SectionMsg : public CkMcastBaseMsg, public CMessage_SectionMsg {
public:
  int it, owner;
  bool first;  // to a section just made
};

class Main : public CBase_Main {
  struct Change {
    std::vector<int> leave;
    int join;
    void pup(PUP::er &p) { p | leave; p | join; }
  };
  std::vector<Change> lists;
  std::vector<int> latesOf;  // the Late groups made on each PE
  std::vector<CkGroupID> lateNodes;
  CProxy_Fresh fresh;  // the newest
  bool joinedNow = false;    // PEs joined in a step that has not ended yet
  size_t requested = 0, carried = 0;
  int sumsIt = -1;  // the last iteration with a section sum
  int it = -1, waiting = 0, after = 0, expectPes;
  size_t made = 0;
  int numExtras = 0, latePings = 0, numLate = 0;
  int freshCounts = 0, lateNodePings = 0;
  int lastIt = 60;         // with no reply by then the test fails
  double printed = -1;     // when -run printed last
  int numProps = 0, numDemands = 0, heardFrom = 0, workerPe = -1, lateCharePe = -1;
  CProxy_Worker worker;
  CkGroupID keptMap, unusedMap, propMap;  // used only by the arrays made at the end
  bool quiet = false, chain = false, run = false, section = false, fixed = false, live = false, early = false, gotEarly = false, lateHandler = false;
  bool again = false, once = false, cookiesOld = true;
  int asyncCalls = 0;  // -wasasync: calls of CkLBSetAsync still to make
  bool objLoads = false;
  std::string ckptDir;  // -ckpt, until it is written
  bool restarted = false, ckptLate = false;
  bool deadSection = false;
  CProxy_Dead deadArray;
  bool stale = false, groupSection = false, own = false, lateClient = false;
  bool late = false, refusedFirst = false, dyn = false, partClients = false;
  int parts = 0;  // of partTotal
  CmiInt8 partTotal = 0;
  int cClient = 0;  // 1: a CkCallback of a C function, 2: function and parameter
  int homePe = -1, clientPe = -1;
  CProxySection_Branch branchSection;
  // -done: the rescales carried out at the last round; the round after the
  // postponed point (-early) has run; rounds run; answers awaited
  bool doneTest = false, donePostponed = false;
  int doneCarried = -1, doneRounds = 0, doneLeft = 0;
  CProxy_Holder holders;

  void part() {
    if (--waiting == 0) next();
  }

public:
  Main(CkArgMsg *m) {
    regionMessages = CkPersistentMessageMode();
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-latehandler")) {
        lateHandler = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-stalemap")) {
        staleMap = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-resetgroup")) {
        resetGroup = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-early")) {
        early = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-pending")) {
        pendingCount = true;
        continue;
      }
      if (!strncmp(m->argv[i], "-channel", 8)) {
        channel = 0;
        channelLate = !strcmp(m->argv[i] + 8, "=late");
        continue;
      }
      if (!strcmp(m->argv[i], "-done")) {
        doneTest = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-reuse")) {
        reuse = 0;
        continue;
      }
      if (!strcmp(m->argv[i], "-startup")) {
        startup = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-next")) {
        chain = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-run")) {
        run = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-wasasync")) {
        asyncCalls = 2;
        continue;
      }
      if (!strcmp(m->argv[i], "-destroygroup")) {
        CProxy_Gone(CProxy_Gone::ckNew()).leave();
        continue;
      }
      if (!strcmp(m->argv[i], "-objloads")) {
        objLoads = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-ckloop")) {
        loops = true;
        CkLoop_Init();
        continue;
      }
      if (!strcmp(m->argv[i], "-livegroup")) {
        live = true;
        CProxy_Gone::ckNew();
        continue;
      }
      if (!strcmp(m->argv[i], "-fixed")) {
        fixed = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-section")) {
        section = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-again")) {
        section = again = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-once")) {
        once = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-copy")) {
        copies = once = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-deadsection")) {
        deadSection = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-stale")) {
        section = stale = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-groupsection")) {
        groupSection = true;
        continue;
      }
      if (!strncmp(m->argv[i], "-client=", 8)) {
        clientPe = atoi(m->argv[i] + 8);
        continue;
      }
      if (!strncmp(m->argv[i], "-homed=", 7)) {
        homePe = atoi(m->argv[i] + 7);
        section = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-own")) {
        own = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-lateclient")) {
        lateClient = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-cclient")) {
        cClient = 1;
        continue;
      }
      if (!strcmp(m->argv[i], "-cclient=fn")) {
        cClient = 2;
        continue;
      }
      if (!strcmp(m->argv[i], "-refusedfirst")) {
        refusedFirst = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-cross")) {
        cross = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-partclients")) {
        partClients = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-half")) {
        half = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-setclient")) {
        setClientOften = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-dyn")) {
        dyn = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-iosession")) {
        Ck::IO::open("Makefile", CkCallback(CkIndex_Main::ioOpened(nullptr), thisProxy), Ck::IO::Options());
        continue;
      }
      if (!strcmp(m->argv[i], "-allgather")) {
        CProxy_AllGather::ckNew(1, (int)allGatherType::ALL_GATHER_RING, 0);
        continue;
      }
      if (!strncmp(m->argv[i], "-ckpt=", 6)) {
        ckptDir = m->argv[i] + 6;
        continue;
      }
      if (!strncmp(m->argv[i], "-ckptstep=", 10) || !strncmp(m->argv[i], "-ckptlate=", 10)) {
        ckptLate = m->argv[i][5] == 'l';
        stepDir = strdup(m->argv[i] + 10);
        continue;
      }
      if (!strncmp(m->argv[i], "-latechare=", 11)) {
        lateCharePe = atoi(m->argv[i] + 11);
        continue;
      }
      if (!strncmp(m->argv[i], "-chare=", 7)) {
        workerPe = atoi(m->argv[i] + 7);
        continue;
      }
      Change l = {{}, 0};
      if (char *colon = strchr(m->argv[i], ':')) {
        l.join = atoi(colon + 1);
        *colon = 0;
      }
      for (char *t = strtok(m->argv[i], ","); t != nullptr; t = strtok(nullptr, ","))
        l.leave.push_back(atoi(t));
      lists.push_back(l);
    }
    delete m;
    expectPes = CkNumPes();
    latesOf.assign(CkNumPes(), 0);
    mainProxy = thisProxy;
    atResume = once && section && !cross;
    numCells = 5 * CkNumPes() + 1;
    cells = CProxy_Cell::ckNew(false, numCells);
    if (cross) twins = CProxy_Cell::ckNew(true, TWINS);
    mcastId = CProxy_CkMulticastMgr::ckNew();
    branches = CProxy_Branch::ckNew();
    nodeBranches = CProxy_NodeBranch::ckNew();
    extras = CProxy_Extra::ckNew();
    CkArrayOptions opts;
    opts.setBounds(SLOTS).setStart(CkArrayIndex1D(SLOTS)).setEnd(CkArrayIndex1D(SLOTS));  // none is created yet
    slots = CProxy_Slot::ckNew(opts);
    demands = CProxy_Demand::ckNew(DEMANDS);
    // Arrays that stay empty, with no end, so that PE 0 asks for no home before a rescale.
    CkArrayOptions noEnd;
    noEnd.setBounds(ROWS, COLUMNS);
    CProxy_Counted(CProxy_Counted::ckNew(noEnd)).doneInserting();
    noEnd.setMap(CProxy_FastArrayMap::ckNew());
    CProxy_Counted(CProxy_Counted::ckNew(noEnd)).doneInserting();
    if (staleMap) {
      CkArrayOptions wide;
      wide.setBounds(WIDE).setMap(CProxy_CountMap::ckNew());
      CProxy_Slot(CProxy_Slot::ckNew(wide)).doneInserting();
    }
    CkArrayOptions counted(ROWS, COLUMNS);
    counted.setMap(CProxy_CountMap::ckNew());
    grid = CProxy_Grid::ckNew(counted);
    unusedMap = CProxy_CountMap::ckNew();
    propMap = CProxy_PropMap::ckNew();
    if (workerPe >= 0) worker = CProxy_Worker::ckNew(workerPe);
    if (lateCharePe >= 0) branches[lateCharePe].makeLateChare();
    if (pendingCount) branches[0].countPending();
    if (ckptLate) branches[0].checkpointLate();
    if (fixed) CProxy_Fixed::ckNew();
    keptMap = CProxy_KeptMap::ckNew();
    if (objLoads) {
      CkArrayOptions mapped(1);
      mapped.setMap(CProxy_LoadsMap::ckNew());
      CProxy_Mapped::ckNew(mapped);
    }
    if (dyn) CkDynCreateManagers();
    if (section && homePe < 0) {
      sectionProxy = cellSection();
      sectionProxy.ckSectionDelegate(CProxy_CkMulticastMgr(mcastId).ckLocalBranch());
      CkCallback cb(CkReductionTarget(Main, sectionSum), thisProxy);
      if (clientPe >= 0) cb = CkCallback(CkReductionTarget(Branch, sectionSum), branches[clientPe]);
      CProxy_CkMulticastMgr(mcastId).ckLocalBranch()->setReductionClient(sectionProxy, &cb);
    }
    if (homePe >= 0) branches[homePe].makeSection(cClient, lateClient, partClients);
    if (groupSection) {
      std::vector<int> pes(CkNumPes());
      for (int pe = 0; pe < CkNumPes(); pe++) pes[pe] = pe;
      branchSection = CProxySection_Branch(branches.ckGetGroupID(), pes.data(), CkNumPes());
      branchSection.ckSectionDelegate(CProxy_CkMulticastMgr(mcastId).ckLocalBranch());
    }
    if (deadSection) branches.makeDead(deadArray = CProxy_Dead::ckNew(8));
    CkStartQD(CkCallback(deadSection ? CkIndex_Main::destroyDead() : CkIndex_Main::next(), thisProxy));
  }
  void destroyDead() {
    CProxy_CkArray(deadArray.ckGetArrayID()).ckDestroy();
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  Main(CkMigrateMessage *) : restarted(true) {}
  // At -ckpt: no request is left, and no iteration is running.
  void pup(PUP::er &p) {
    p | lists; p | latesOf; p | lateNodes; p | fresh; p | requested; p | carried;
    p | it; p | expectPes; p | made; p | numExtras; p | keptMap; p | unusedMap; p | propMap; p | numDemands; p | freshCounts;
  }

  void writeCheckpoint() {
    CkStartCheckpoint(ckptDir.c_str(), CkCallback(CkIndex_Main::written(), thisProxy));
    ckptDir.clear();
  }

  // After the checkpoint, and at the restart
  void written() {
    if (!restarted) {
      after = 4;
      next();
      return;
    }
    if (CkNumPes() != expectPes) CkAbort("shrink: restarted on %d PEs, not %d\n", CkNumPes(), expectPes);
    lastIt = it + 60;
    waiting = 2;
    branches.checkMark();
    nodeBranches.checkMark();
  }
  void marksChecked() {
    if (--waiting > 0) return;
    extras.beginInserting();
    slots.beginInserting();
    for (int k = 0; k < EXTRAS * CkNumPes(); k++) extras(98, k % CkNumPes(), k, 1, 2, 3).insert();
    numExtras += EXTRAS * CkNumPes();
    CkStartQD(CkCallback(CkIndex_Main::inserted(), thisProxy));
  }

  void inserted() {
    extras.doneInserting();
    slots.doneInserting();
    fresh.doneInserting();
    next();
  }

  // -iosession
  void ioOpened(Ck::IO::FileReadyMsg *m) {
    Ck::IO::startReadSession(m->file, 100, 0, CkCallback(CkIndex_Main::ioReady(nullptr), thisProxy),
                             std::vector<int>{0, CkNumPes() - 1});
    delete m;
  }
  void ioReady(Ck::IO::SessionReadyMsg *m) { delete m; }

  void earlyArrived() { gotEarly = true; }

  // -channel: 0 open and put, 1 check and destroy, 2 drop; after the rescale 3 to 5.
  // Quiescence between any two.
  int channel = -1, channelPuts = 0;
  bool channelLate = false, pendingCount = false;
  void channelPut() { channelPuts++; }
  void channelStep() {
    const int stage = channel++ % 3;
    if (stage == 0) {
      channelPuts = 0;
      branches.openChannel();
    } else if (stage == 1) {
      if (channelPuts != 2 * CkNumPes())
        CkAbort("shrink: %d puts arrived, expected %d\n", channelPuts, 2 * CkNumPes());
      branches.destroyChannel();
    } else {
      branches.dropChannel();
    }
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  // -reuse: 0 insert, 1 send, 2 check and destroy; after the rescale 3 insert, 4
  // send, 5 check. Quiescence between any two.
  int reuse = -1, reusedPings = 0;
  void reusedArrived() { reusedPings++; }
  void reuseStep() {
    const int stage = reuse++;
    if (stage % 3 == 0) {
      extras.beginInserting();
      slots.beginInserting();
      branches[stage == 0 ? 0 : CkNumPes() - 1].insertReused();
      numExtras += REUSED;
      CkStartQD(CkCallback(CkIndex_Main::inserted(), thisProxy));
      return;
    }
    if (stage % 3 == 1) {
      reusedPings = 0;
      if (stage == 1) branches[0].pingReused();
      else branches.pingReused();
    } else {
      const int sent = REUSED * (stage == 2 ? 1 : CkNumPes());
      if (reusedPings != sent)
        CkAbort("shrink: %d messages reached the reused Extras, expected %d\n", reusedPings, sent);
      if (stage == 2) {
        for (int k = 0; k < REUSED; k++) extras(97, k, 0, 1, 2, 3).ckDestroy();
        numExtras -= REUSED;
      }
    }
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  void next() {
    if (asyncCalls > 0) {
      CkLBSetAsync(asyncCalls-- == 2);
      CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
      return;
    }
    if (quiet) {
      if (waiting != 0 || latePings != numLate)
        CkAbort("shrink: %d of %d Late groups answered\n", latePings, numLate);
      if (freshCounts != (int)made || lateNodePings != (int)made)
        CkAbort("shrink: %d Fresh arrays and %d LateNodes answered, expected %d\n", freshCounts,
                lateNodePings, (int)made);
      if (gridPings != ROWS * COLUMNS * CkNumPes())
        CkAbort("shrink: %d messages reached the Grid, expected %d\n", gridPings,
                ROWS * COLUMNS * CkNumPes());
      if (numProps != PROPS * CkNumPes() + 1)
        CkAbort("shrink: %d Props, expected %d\n", numProps, PROPS * CkNumPes() + 1);
      if (dyn) branches[CkNumPes() - 1].dynSection(dynSection().reserved);
      else passed();
      return;
    }
    if (made <= carried) {  // the first time before any rescale
      if (made > 0) {
        extras.beginInserting();
        slots.beginInserting();
      }
      slots[(int)made].insert();
      slots[SLOTS - 1 - (int)made].insert();
      fresh = CProxy_Fresh::ckNew();
      branches.make(made++, fresh);
      for (int pe = 0; pe < CkNumPes(); pe++) latesOf[pe] += latesPerRound(pe);
      numExtras += EXTRAS * CkNumPes();
      CkStartQD(CkCallback(CkIndex_Main::inserted(), thisProxy));
      return;
    }
    if (channel >= 0 && channel < (carried > 0 ? 6 : 3) &&
        !(channelLate && channel == 1 && it < 1)) {
      channelStep();
      return;
    }
    const bool donePending = doneCarried < (int)carried;
    if (doneTest && (donePending || (early && !donePostponed && it == 1 && requested > carried))) {
      if (donePending) doneCarried = (int)carried;
      else donePostponed = true;
      doneRound();
      return;
    }
    if (reuse >= 0 && reuse < (carried > 0 ? 6 : 3)) {
      reuseStep();
      return;
    }
    if (carried == lists.size() && after++ == 4) {
      if (!ckptDir.empty()) {
        branches.mark();
        nodeBranches.mark();
        CkStartQD(CkCallback(CkIndex_Main::writeCheckpoint(), thisProxy));
        return;
      }
      quiet = true;
      waiting = 5;
      slots.count();
      extras.count();
      grid.count();
      // Every PE has made one in each round it was there for.
      numLate = lateNow();
      branches.pingLate();
      branches.pingGrid();
      thisProxy.pingLateNodes();
      // Every PE has speed 1, so gets PROPS elements, and one of them one more.
      CkArrayOptions opts(PROPS * CkNumPes() + 1);
      opts.setMap(propMap);
      CProxy_Prop::ckNew(opts);
      CkArrayOptions kept(KEPTS);
      kept.setMap(keptMap);
      CProxy_Kept::ckNew(kept);
      CkArrayOptions counted(ROWS, COLUMNS);
      counted.setMap(unusedMap);
      CProxy_Counted::ckNew(counted);
      CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
      return;
    }
    if (early && it == 3 && numExtras % EXTRAS == 0) {
      extras.beginInserting();
      slots.beginInserting();
      extras(99, 0, 0, 1, 2, 3).insert();
      numExtras++;
      CkStartQD(CkCallback(CkIndex_Main::inserted(), thisProxy));
      return;
    }
    const bool tooFew = requested == carried && requested < lists.size() && it >= 0 &&
                        CkRescaleWaiting() < lists[requested].join;
    if (tooFew && !run) {
      thisProxy.next();
      return;
    }
    if (tooFew) lastIt++;
    it++;
    if (early && it == 0) extras(99, 0, 0, 1, 2, 3).early();
    if (it > lastIt) CkAbort("shrink: no reply after 60 iterations\n");
    if (!tooFew && requested == carried && requested < lists.size() && it > 0) request();
    const bool balance = it % 2 == 1;
    waiting = (balance ? 4 : 3) + (workerPe >= 0) + section + own +
              (balance && atResume);
    if (workerPe >= 0) worker.ping();
    cells.step(it, balance);
    branches.ping(it);
    nodeBranches.ping(it);
  }

  // -done: every PE's Holder and the Branch after it; then the regions are destroyed.
  void doneRound() {
    doneLeft = 2 * CkNumPes();
    holders = CProxy_Holder::ckNew();
    for (int pe = 0; pe < CkNumPes(); pe++) holders[pe].insert(doneRounds, pe);
    holders.doneInserting();
  }
  void donePart() {
    if (--doneLeft > 0) return;
    doneLeft = CkNumPes();
    holders.destroyRegion();
  }
  void doneDestroyed() {
    if (--doneLeft > 0) return;
    CkPrintf("shrink: -done round %d: a CkPut and a CkGet with .done on each of %d PEs, %d rescales "
             "carried out%s\n", doneRounds, CkNumPes(), (int)carried,
             requested > carried ? ", after a postponed rescale point" : "");
    doneRounds++;
    next();
  }

  void passed() {
    if (doneTest && early && !donePostponed) CkAbort("shrink: -done -early: no round after the postponed point\n");
    CkPrintf("shrink: PASSED, %d PEs at the end\n", CkNumPes());
    CkExit();
  }

  void request() {
    if (lateHandler) CmiRegisterHandler([](void *m) { CmiFree(m); });
    std::vector<char> keep(CkNumPes(), 1);
    const Change &c = lists[requested++];
    if (dyn && !c.leave.empty()) dynSection();
    for (int pe : c.leave) keep.at(pe) = 0;
    expectPes = CkNumPes() - c.leave.size() + c.join;
    CkRescaleRequest(expectPes, keep.data(),
                     chain ? CkCallback(directReply, this)
                                   : CkCallback(CkIndex_Main::replied(nullptr), thisProxy));
  }

  // -next: on PE 0, inside the reply and before the step that follows.
  void replyNow(CkDataMsg *m) {
    replied(m);
    if (requested < lists.size()) request();
  }

  void sum(CmiInt8 s) {
    CmiInt8 expected = 0;
    for (int i = 0; i < numCells; i++) expected += 2 * valueAfter(i, it);
    if (s != expected)
      CkAbort("shrink: iteration %d: sum %lld, expected %lld\n", it, (long long)s,
              (long long)expected);
    if (section && (stale ? carried > 0 : once ? it > 0 : again && !cookiesOld)) {
      cells.contributeAgain(stale);
      if (cross) twins.contributeAgain(false);
    }
    else if (section) {
      branches[CkNumPes() - 1].multicast(it);
      if (half && it == HALF_IT) CkStartQD(CkCallback(CkIndex_Main::halfDone(), thisProxy));
    }
    else if (own && once && it > 0) cells.contributeOwn();
    else if (own) cells.multicastOwn();
    else balanceNow();
    cookiesOld = false;
    part();
  }

  // -half: every contribution that was made has reached the section's home.
  void halfDone() {
    if (waiting != 2) CkAbort("shrink: %d results missing, expected the section's and the census\n", waiting);
    balanceNow();
  }

  // -partclients
  void partSum(CmiInt8 s) {
    partTotal += s;
    if (++parts < 2) return;
    s = partTotal;
    partTotal = parts = 0;
    sectionSum(s);
  }

  // -lateclient
  void lateSectionSum(CmiInt8 s) {
    late = true;
    sectionSum(s);
  }

  void sectionSum(CmiInt8 s) {
    if (lateClient && carried > 0 && !late) CkAbort("shrink: the section has its old client\n");
    CmiInt8 expected = 0;
    for (int i = 0; i < numCells; i += 2) expected += valueAfter(i, it);
    for (int i = 0; cross && i < TWINS; i++) expected += i + 1;
    if (s != expected)
      CkAbort("shrink: iteration %d: section sum %lld, expected %lld\n", it, (long long)s,
              (long long)expected);
    // The second sum of an iteration is the one from ResumeFromSync.
    if (sumsIt != it && (!half || it != HALF_IT)) balanceNow();
    sumsIt = it;
    part();
  }

  void ownDone() {
    balanceNow();
    part();
  }

  void balanceNow() {
    if (it % 2 == 0) return;
    if (stepDir != nullptr && !ckptLate && requested > carried)
      CkStartCheckpoint(stepDir, CkCallback(CkCallback::ckExit));
    cells.balance();
    extras.balance();
    grid.balance();
  }

  void census(int *n, int len) {
    std::string line;
    int total = 0;
    for (int pe = 0; pe < len; pe++) {
      line += " " + std::to_string(n[pe]);
      total += n[pe];
    }
    for (int pe = 0; joinedNow && pe < len; pe++) {
      if (n[pe] == 0) CkAbort("shrink: PE %d has no Cells after the step that added PEs\n", pe);
      if (n[pe] > 1.1 * ((numCells + len - 1) / len))
        CkAbort("shrink: PE %d has %d of %d Cells after the step that added PEs\n", pe, n[pe],
                numCells);
    }
    joinedNow = false;
    if (!run || CkWallTimer() - printed > 1) {
      printed = CkWallTimer();
      CkPrintf("shrink: iteration %d, %d PEs, Cells per PE:%s\n", it, CkNumPes(), line.c_str());
    }
    if (total != numCells || len != CkNumPes())
      CkAbort("shrink: %d Cells on %d PEs, expected %d on %d\n", total, len, numCells,
              CkNumPes());
    if (half && it == HALF_IT) twins.release();
    part();
  }

  void branchCount(int n) {
    if (n != CkNumPes()) CkAbort("shrink: %d branches contributed, expected %d\n", n, CkNumPes());
    part();
  }
  void nodeBranchCount(int n) {
    if (n != CkNumNodes())
      CkAbort("shrink: %d node branches contributed, expected %d\n", n, CkNumNodes());
    part();
  }

  int lateNow() const {
    int n = 0;
    for (int k : latesOf) n += k;
    return n;
  }

  void lateCount(int n) {
    if (n != CkNumPes()) CkAbort("shrink: a Late group counted %d, expected %d\n", n, CkNumPes());
    latePings++;
  }
  void freshCount(int n) {
    if (n != CkNumPes()) CkAbort("shrink: a Fresh array has %d elements, expected %d\n", n, CkNumPes());
    freshCounts++;
  }
  void lateNodeMade(CkGroupID g) { lateNodes.push_back(g); }
  void pingLateNodes() {
    for (CkGroupID g : lateNodes) CProxy_LateNode(g).ping();
  }
  void lateNodeCount(int n) {
    if (n != CkNumNodes())
      CkAbort("shrink: a LateNode counted %d, expected %d\n", n, CkNumNodes());
    lateNodePings++;
  }
  void extraCount(int n) {
    if (n != numExtras) CkAbort("shrink: %d Extras, expected %d\n", n, numExtras);
    waiting--;
  }

  void slotCount(int n) {
    if (n != 2 * (int)made) CkAbort("shrink: %d Slots, expected %d\n", n, 2 * (int)made);
    waiting--;
  }
  void gridCount(int n) {
    if (n != ROWS * COLUMNS) CkAbort("shrink: %d of the Grid, expected %d\n", n, ROWS * COLUMNS);
    waiting--;
  }
  int gridPings = 0;  // each element, from every PE
  void gridPinged() { gridPings++; }
  void demandMade() {
    if (++numDemands > DEMANDS) CkAbort("shrink: a Demand that exists was created again\n");
  }
  void propMade() { numProps++; }
  void keptCount(int n) {
    if (n != KEPTS) CkAbort("shrink: %d Kepts, expected %d\n", n, KEPTS);
    waiting--;
  }
  void countedCount(int n, int *made) {
    for (int i = 0; i < n; i++)
      if (made[i] != 1) CkAbort("shrink: Counted %d was created %d times\n", i, made[i]);
    waiting--;
  }
  void workerAnswered(int pe) {
    if (pe != workerPe) CkAbort("shrink: the Worker is on PE %d, expected %d\n", pe, workerPe);
    part();
  }
  void heard(int pe, int leaving) {
    if (pe >= CkNumPes() || leaving != (int)lists[requested - 1].leave.size())
      CkAbort("shrink: PE %d heard of a request that drops %d PEs\n", pe, leaving);
    heardFrom++;
  }

  void replied(CkDataMsg *m) {
    const CkRescaleReply r = *(CkRescaleReply *)m->getData();
    delete m;
    CkPrintf("shrink: request %d: %s\n", r.seq, r.text);
    if (refusedFirst) {
      if (r.outcome != CK_RESCALE_REFUSED) CkAbort("shrink: the first request was not refused\n");
      refusedFirst = lateClient = false;
      expectPes = CkNumPes();
      lists.erase(lists.begin());
      requested = heardFrom = 0;
      return;
    }
    if (lateHandler) {
      if (r.outcome != CK_RESCALE_REFUSED ||
          !strstr(r.text, "a Converse handler was registered after the start function"))
        CkAbort("shrink: the request was not refused for the handler\n");
      expectPes = CkNumPes();
      lists.clear();
      requested = 0;
      return;
    }
    const std::vector<int> &leave = lists.at(carried).leave;
    if (lateCharePe >= 0 && (r.outcome != CK_RESCALE_REFUSED || !strstr(r.text, "[combo P73]") ||
                             r.postponements != 1))
      CkAbort("shrink: the late chare: outcome %d, %d postponements\n", r.outcome, r.postponements);
    if (lateCharePe >= 0) {
      expectPes = CkNumPes();
      lists.clear();
      requested = 0;
      return;
    }
    if (workerPe >= 0 && !leave.empty() && workerPe >= *std::min_element(leave.begin(), leave.end())) {
      if (r.outcome != CK_RESCALE_REFUSED || !strstr(r.text, "[combo P73]"))
        CkAbort("shrink: the request was not refused for the chare\n");
      expectPes = CkNumPes();
      lists.clear();
      requested = 0;
      return;
    }
    const bool homeLeaves = std::find(leave.begin(), leave.end(), homePe) != leave.end();
    const bool clientLeaves = std::find(leave.begin(), leave.end(), clientPe) != leave.end();
    const bool dynRefused = dyn && !leave.empty();
    if ((cClient && homeLeaves) || clientLeaves || dynRefused || groupSection || fixed || live) {
      if (r.outcome != CK_RESCALE_REFUSED ||
          !strstr(r.text, live ? "Gone cannot be created there [combo P26]"
                            : !fixed ? "[combo P49]" : "Fixed does not support that: it is fixed"))
        CkAbort("shrink: the request was not refused for the section or the group\n");
      if (dynRefused) return passed();  // its section's member does not exist: never quiet
      expectPes = CkNumPes();
      lists.clear();
      requested = 0;
      return;
    }
    if (r.outcome != CK_RESCALE_CARRIED_OUT) CkAbort("shrink: the request was not carried out\n");
    // In a GPU build the acknowledgement of a Cell's device memory can postpone once more.
    if ((lateClient || half || pendingCount || channelLate) && carried == 0 &&
        (r.postponements < 1 || (r.postponements > 1 && !GPU_BUILD)))
      CkAbort("shrink: %d postponements, expected 1\n", r.postponements);
    if (CkNumPes() != expectPes || CkNumNodes() != expectPes)
      CkAbort("shrink: %d PEs, expected %d\n", CkNumPes(), expectPes);
    if (early && carried == 0 && (r.postponements == 0 || !gotEarly))
      CkAbort("shrink: %d postponements, early message %s\n", r.postponements,
              gotEarly ? "arrived" : "not arrived");
    const Change &c = lists[carried++];
    std::vector<int> now(CkNumPes(), 0);
    for (int pe = 0; pe < (int)latesOf.size(); pe++) {
      const int k = CmiRescaleNewNode(pe);
      if (k >= 0) now.at(k) = latesOf[pe];
    }
    if (heardFrom != (int)latesOf.size())
      CkAbort("shrink: %d of %d PEs heard of the request\n", heardFrom, (int)latesOf.size());
    heardFrom = 0;
    if (workerPe >= 0) workerPe = CmiRescaleNewNode(workerPe);
    latesOf = now;
    joinedNow = c.join > 0;
    if (!c.leave.empty()) cookiesOld = true;
    if (objLoads)
      for (int pe = 0; pe < CkNumPes(); pe++)
        if (pe != 1) CProxy_LBManager(_lbmgr)[pe].collectObjLoads();
  }
};

static void directReply(void *main, void *m) { ((Main *)main)->replyNow((CkDataMsg *)m); }

static void sectionSumFn(CkSectionInfo, void *, int, void *data) {
  mainProxy.sectionSum(*(CmiInt8 *)data);
}

static void sectionSumHere(void *m) {
  mainProxy.sectionSum(*(CmiInt8 *)((CkReductionMsg *)m)->getData());
  delete (CkReductionMsg *)m;
}

#if CMK_GPU
// Device memory that moves with its Cell through the device pup.
class DeviceCopy {
  static const int N = 4096;
  CmiInt8 *d = nullptr;
  void alloc() { if (d == nullptr) hapiCheck(hapiMalloc((void **)&d, N * sizeof(CmiInt8))); }

public:
  ~DeviceCopy() { if (d != nullptr) hapiCheck(hapiFree(d)); }
  void set(CmiInt8 v) {
    alloc();
    std::vector<CmiInt8> h(N);
    for (int i = 0; i < N; i++) h[i] = v + i;
    hapiCheck(hapiMemcpy(d, h.data(), N * sizeof(CmiInt8), hapiMemcpyHostToDevice));
  }
  void check(CmiInt8 v, int cell) const {
    std::vector<CmiInt8> h(N);
    hapiCheck(hapiMemcpy(h.data(), d, N * sizeof(CmiInt8), hapiMemcpyDeviceToHost));
    for (int i = 0; i < N; i++)
      if (h[i] != v + i)
        CkAbort("shrink: Cell %d on PE %d: device element %d is %lld, expected %lld\n", cell,
                CkMyPe(), i, (long long)h[i], (long long)(v + i));
  }
  void pup(PUP::er &p) {
    alloc();
    if (p.isUnpacking()) hapiCheck(hapiMemset(d, 0xA5, N * sizeof(CmiInt8)));
    p(d, N, PUP::PUPMode::DEVICE);
  }
};
#else
struct DeviceCopy {
  void set(CmiInt8) {}
  void check(CmiInt8, int) const {}
  void pup(PUP::er &) {}
};
#endif

class Cell : public CBase_Cell {
  DeviceCopy device;  // of v
  CmiInt8 v, got = 0;
  int it = -1, gotIt = -1;
  CkSectionInfo cookie;
  CProxySection_Cell own;  // -own: this Cell's section, once made
  bool ownMade = false;
  bool twin = false;
  CkSectionInfo ownCookies[3];  // ... and by distance those it is a member of

  CkMulticastMgr *arrayMcast() {
    return CProxy_CkMulticastMgr(thisProxy.ckLocalBranch()->getmCastMgr()).ckLocalBranch();
  }

  void done() {
    if (gotIt != it) return;
    CmiInt8 s = v + got;
    contribute(sizeof(s), &s, CkReduction::sum_long_long,
               CkCallback(CkReductionTarget(Main, sum), mainProxy));
  }

public:
  Cell(bool twin_) : v(thisIndex + 1), twin(twin_) {
    device.set(v);
    usesAtSync = !twin;
    usesAutoMeasure = false;
  }
  Cell(CkMigrateMessage *) { usesAutoMeasure = false; }
  void UserSetLBLoad() override { setObjTime(twin ? 0 : 1e-3); }
  void pup(PUP::er &p) { p | v; p | got; p | it; p | gotIt; p | cookie; p | own; p | ownMade; p | twin; PUParray(p, ownCookies, 3); device.pup(p);
    if (p.isUnpacking() && p.isCheckpoint()) device.set(v);  // a checkpoint has no device memory
  }

  void step(int i, bool) {
    if (loops) checkLoops();
    if (i != it + 1) CkAbort("shrink: Cell %d: step %d after %d\n", thisIndex, i, it);
    it = i;
    device.check(v, thisIndex);
    v = (3 * v + i + thisIndex) % 1000003;
    device.set(v);
    thisProxy[(thisIndex + 1) % numCells].recv(i, v);
    done();
  }
  void recv(int i, CmiInt8 x) {
    if (x != valueAfter((thisIndex + numCells - 1) % numCells, i))
      CkAbort("shrink: Cell %d received a wrong value in iteration %d\n", thisIndex, i);
    got = x;
    gotIt = i;
    done();
  }
  void balance() { AtSync(); }
  void section(SectionMsg *m) {
    if (twin) it = m->it;
    else if (thisIndex % 2 || m->it != it)
      CkAbort("shrink: Cell %d got the multicast of iteration %d in %d\n", thisIndex, m->it, it);
    CkGetSectionInfo(cookie, m);
    delete m;
    if (!twin || !half || it != HALF_IT) reduce();
  }
  void release() { reduce(); }
  void takeCopy(CProxySection_Cell s) {
    if (thisIndex % 2) return;
    cookie = s.ckGetSectionInfo();
    reduce();
  }
  void multicastOwn() {
    const bool first = !ownMade || (thisIndex % 2 && it % 3 == 2);
    if (first) {
      std::vector<CkArrayIndex1D> members;
      for (int k = 0; k < 3; k++) members.push_back(CkArrayIndex1D((thisIndex + k) % numCells));
      own = CProxySection_Cell::ckNew(thisProxy, members.data(), 3);
      CkCallback cb(CkReductionTarget(Cell, ownSum), thisProxy[thisIndex]);
      arrayMcast()->setReductionClient(own, &cb);
      ownMade = true;
    }
    SectionMsg *m = new SectionMsg;
    m->it = it;
    m->owner = thisIndex;
    m->first = first;
    own.ownSection(m);
  }
  void ownSection(SectionMsg *m) {
    if (m->it != it) CkAbort("shrink: Cell %d got Cell %d's multicast of iteration %d in %d\n", thisIndex, m->owner, m->it, it);
    CkSectionInfo &c = ownCookies[(thisIndex - m->owner + numCells) % numCells];
    if (m->first) c = CkSectionInfo();
    CkGetSectionInfo(c, m);
    delete m;
    arrayMcast()->contribute(sizeof(v), &v, CkReduction::sum_long_long, c);
  }
  void contributeOwn() {
    for (CkSectionInfo &c : ownCookies) arrayMcast()->contribute(sizeof(v), &v, CkReduction::sum_long_long, c);
  }
  void ownSum(CmiInt8 s) {
    CmiInt8 expected = 0;
    for (int k = 0; k < 3; k++) expected += valueAfter((thisIndex + k) % numCells, it);
    if (s != expected)
      CkAbort("shrink: iteration %d: Cell %d's section sum %lld, expected %lld\n", it, thisIndex,
              (long long)s, (long long)expected);
    contribute(CkCallback(CkReductionTarget(Main, ownDone), mainProxy));
  }
  void reduce() { CProxy_CkMulticastMgr(mcastId).ckLocalBranch()->contribute(sizeof(v), &v, CkReduction::sum_long_long, cookie); }
  void contributeAgain(bool wrong) {
    if (wrong) cookie.home = CkNumPes() + 100;
    if (twin || thisIndex % 2 == 0) reduce();
  }
  void ResumeFromSync() {
    device.check(v, thisIndex);
    if (atResume && thisIndex % 2 == 0)
      CProxy_CkMulticastMgr(mcastId).ckLocalBranch()->contribute(
          sizeof(v), &v, CkReduction::sum_long_long, cookie);
    std::vector<int> n(CkNumPes(), 0);
    n[CkMyPe()] = 1;
    for (int i = thisIndex % 2; i < DEMANDS; i += 2) demands[i].poke();
    contribute(n, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, census), mainProxy));
  }
};

class Grid : public CBase_Grid {
  int v;

public:
  Grid() : v(100 * thisIndex.x + thisIndex.y) {
    usesAtSync = true;
    usesAutoMeasure = false;
  }
  Grid(CkMigrateMessage *) { usesAutoMeasure = false; }
  void pup(PUP::er &p) { p | v; }
  void UserSetLBLoad() override { setObjTime(0); }
  void balance() { AtSync(); }
  void ResumeFromSync() {}
  void ping() { mainProxy.gridPinged(); }
  void count() {
    if (v != 100 * thisIndex.x + thisIndex.y)
      CkAbort("shrink: Grid(%d,%d) has %d\n", thisIndex.x, thisIndex.y, v);
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, gridCount), mainProxy));
  }
};

class Extra : public CBase_Extra {
public:
  Extra() {
    usesAtSync = true;
    usesAutoMeasure = false;
  }
  Extra(CkMigrateMessage *) { usesAutoMeasure = false; }
  void UserSetLBLoad() override { setObjTime(0); }
  void early() { mainProxy.earlyArrived(); }
  void reused() { mainProxy.reusedArrived(); }
  void balance() { AtSync(); }
  void ResumeFromSync() {}
  void count() {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, extraCount), mainProxy));
  }
};

// Blocks. Keeps the number of PEs in a member, and computes it again as the manual says.
class CountMap : public CBase_CountMap {
  int pes = CkNumPes();

public:
  CountMap() {}
  CountMap(CkMigrateMessage *m) : CBase_CountMap(m) {}
  int procNum(int, const CkArrayIndex &idx) override {
    if (idx.dimension == 1) return idx.data()[0] * pes / WIDE;
    return (idx.data()[0] * COLUMNS + idx.data()[1]) * pes / (ROWS * COLUMNS);
  }
  void rescaleReset() override {
    if (!staleMap) pes = CkNumPes();
    if (resetGroup) CProxy_KeptMap::ckNew();
  }
  void pup(PUP::er &p) override {
    CBase_CountMap::pup(p);
    if (p.isUnpacking()) pes = CkNumPes();
  }
};

// Runs at a rescale that changes the PEs (-objloads).
class LoadsMap : public CBase_LoadsMap {
public:
  LoadsMap() {}
  LoadsMap(CkMigrateMessage *m) : CBase_LoadsMap(m) {}
  int procNum(int, const CkArrayIndex &) override { return 0; }
  void rescaleReset() override {
    if (CkMyPe() == 1) LBManager::Object()->collectObjLoads();
  }
};

// Keeps the number of PEs at its creation, so it can name one that has left.
class KeptMap : public CBase_KeptMap {
  int pes = CkNumPes();
public:
  KeptMap() {}
  KeptMap(CkMigrateMessage *m) : CBase_KeptMap(m) {}
  int procNum(int, const CkArrayIndex &idx) override { return idx.data()[0] % pes; }
  void pup(PUP::er &p) override { p | pes; }
};

class Kept : public CBase_Kept {
public:
  Kept() {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, keptCount), mainProxy));
  }
  Kept(CkMigrateMessage *) {}
};

class Counted : public CBase_Counted {
public:
  Counted() {
    int made[ROWS * COLUMNS] = {};
    made[thisIndex.x * COLUMNS + thisIndex.y] = 1;
    contribute(sizeof(made), made, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, countedCount), mainProxy));
  }
  Counted(CkMigrateMessage *) {}
};

class Mapped : public CBase_Mapped {
public:
  Mapped() { usesAutoMeasure = false; }
  Mapped(CkMigrateMessage *) { usesAutoMeasure = false; }
};

class Worker : public CBase_Worker {
public:
  Worker() {}
  void ping() { mainProxy.workerAnswered(CkMyPe()); }
};

// -deadsection
class Dead : public CBase_Dead {
public:
  Dead() { usesAutoMeasure = false; }
  Dead(CkMigrateMessage *) {}
};

class Demand : public CBase_Demand {
public:
  Demand() {
    usesAutoMeasure = false;
    mainProxy.demandMade();
  }
  Demand(CkMigrateMessage *) { usesAutoMeasure = false; }
  void poke() {}
};

class Slot : public CBase_Slot {
public:
  Slot() {
    usesAutoMeasure = false;
    // The default map puts the last SLOTS / PEs indices on the last PE.
    if (thisIndex >= SLOTS - SLOTS / CkNumPes() && CkMyPe() != CkNumPes() - 1)
      CkAbort("shrink: Slot %d was created on PE %d of %d\n", thisIndex, CkMyPe(), CkNumPes());
  }
  Slot(CkMigrateMessage *) { usesAutoMeasure = false; }
  void count() {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, slotCount), mainProxy));
  }
};

class Prop : public CBase_Prop {
public:
  Prop() {
    const int at = thisIndex - PROPS * CkMyPe();
    if (at < 0 || at > PROPS)
      CkAbort("shrink: Prop %d was created on PE %d\n", thisIndex, CkMyPe());
    mainProxy.propMade();
  }
  Prop(CkMigrateMessage *) {}
};

class Fixed : public CBase_Fixed {
public:
  Fixed() {}
  Fixed(CkMigrateMessage *m) : CBase_Fixed(m) {}
  const char *ckRescaleRefusal() const override { return "it is fixed"; }
};

class Gone : public CBase_Gone {
public:
  Gone() {}
  void leave() { delete this; }
};

class Late : public CBase_Late {
public:
  Late() {
    static std::set<int> ids;  // one PE per process
    if (!ids.insert(thisgroup.idx).second)
      CkAbort("shrink: the id of Late group %d was used before\n", thisgroup.idx);
  }
  Late(CkMigrateMessage *m) : CBase_Late(m) {}
  void ping() {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, lateCount), mainProxy));
  }
};

class Fresh : public CBase_Fresh {
public:
  // start: the number at the start of the process that makes it, or -1 if it joined
  Fresh(int start) {
    usesAutoMeasure = false;
    const ck::objid::Layout &l = ck::objid::getLayout();
    const int bits = l.uniqueBits - 1 - ceilLog2(l.nodesAtLaunch);
    const CmiUInt8 unique = ckGetID().getElementID() & (((CmiUInt8)1 << l.uniqueBits) - 1);
    if (start >= 0 && (unique >> bits) != (CmiUInt8)start)
      CkAbort("shrink: a Fresh made by process %d of the start has unique part %llx\n", start,
              (unsigned long long)unique);
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, freshCount), mainProxy));
  }
  Fresh(CkMigrateMessage *) { usesAutoMeasure = false; }
};

class LateNode : public CBase_LateNode {
public:
  LateNode() {}
  LateNode(CkMigrateMessage *m) : CBase_LateNode(m) {}
  void ping() {
    if (thisIndex != CkMyNode()) CkAbort("shrink: LateNode %d on node %d\n", thisIndex, CkMyNode());
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, lateNodeCount), mainProxy));
  }
};

// -done: one round's owner of a region, on the PE of its index.
class Holder : public CBase_Holder {
  int round;
  std::vector<CmiInt8> buf;
  CkRegion reg;

public:
  Holder(int round_) : round(round_), buf(2 * DONE_WORDS, 0) {
    if (thisIndex != CkMyPe()) CkAbort("shrink: Holder %d on PE %d\n", thisIndex, CkMyPe());
    for (int k = 0; k < DONE_WORDS; k++) buf[DONE_WORDS + k] = doneGet(thisIndex, k, round);
    reg = CkRegion(buf.data(), buf.size() * sizeof(CmiInt8),
                   CkCallback(CkIndex_Holder::landed(), thisProxy[thisIndex]));
    const int origin = (thisIndex + 1) % CkNumPes();
    branches[origin].doneTarget(reg.target(CkOrigin(branches[origin])), thisIndex, round);
  }
  Holder(CkMigrateMessage *m) : CBase_Holder(m) {}
  // the region's action: the put has landed
  void landed() {
    for (int k = 0; k < DONE_WORDS; k++)
      if (buf[k] != donePut(thisIndex, k, round))
        CkAbort("shrink: Holder %d of round %d: word %d is %lld after the put, expected %lld\n", thisIndex,
                round, k, (long long)buf[k], (long long)donePut(thisIndex, k, round));
    mainProxy.donePart();
  }
  void destroyRegion() { reg.destroy(CkCallback(CkIndex_Holder::destroyed(), thisProxy[thisIndex])); }
  void destroyed() {
    mainProxy.doneDestroyed();
    ckDestroy();
  }
};

class Branch : public CBase_Branch {
  std::vector<CProxy_Late> late;
  int start = -1, marked = -1;
  // -done: the target of this round's Holder, the transfers' buffers, the
  // callbacks still to run
  CkTarget doneT;
  std::vector<CmiInt8> doneSrc, doneDst;
  int doneOwner = -1, doneRoundNo = -1, doneLeft = 0;

  void doneFinish() {
    if (--doneLeft > 0) return;
    doneT = CkTarget();
    if (start >= 0 && start != CkMyPe())
      CkPrintf("shrink: -done: PE %d, PE %d before the rescale, ran the .done callbacks of a CkPut and a "
               "CkGet\n", CkMyPe(), start);
    mainProxy.donePart();
  }

public:
  Branch() : start(CkMyPe()) { listen(); }
  Branch(CkMigrateMessage *m) : CBase_Branch(m) {}
  // On a PE that joins, the state is PE 0's: only the restart takes it.
  void pup(PUP::er &p) {
    int pe = CkMyPe();
    p | pe; p | late; p | start; p | marked;
    if (!p.isUnpacking()) return;
    if (pe != CkMyPe()) {
      late.clear();
      start = marked = -1;
    }
    listen();
  }
  void mark() { marked = 7 * CkMyPe() + 3; }
  void checkMark() {
    if (marked != 7 * CkMyPe() + 3) CkAbort("shrink: branch %d has the mark %d\n", CkMyPe(), marked);
    contribute(CkCallback(CkReductionTarget(Main, marksChecked), mainProxy));
  }
  // -ckptlate, on PE 0
  void checkpointLate() { LBManager::Object()->AddMigrationDoneFn(checkpointAfterCounts); }
  static void checkpointAfterCounts() {
    static bool made = false;
    if (made || LBManager::Object()->stepRescale() == 0) return;
    made = true;
    CcdCallOnCondition(CcdSCHEDLOOP, [](void *) {
      CkStartCheckpoint(stepDir, CkCallback(CkCallback::ckExit));
    }, nullptr);
  }
  void listen() {
    CkRescaleOnRequest(CkCallback(CkIndex_Branch::announced(nullptr), CkMyPe(), thisgroup));
  }
  // -deadsection
  void makeDead(CProxy_Dead dead) {
    CkMulticastMgr *mgr = CProxy_CkMulticastMgr(mcastId).ckLocalBranch();
    CProxySection_Dead s = CProxySection_Dead::ckNew(dead, 0, 7, 1);
    s.ckSectionDelegate(mgr);
    CkCallback cb(CkReductionTarget(Branch, sectionSum), thisProxy[CkMyPe()]);
    mgr->setReductionClient(s, &cb);
  }
  // -latechare
  void makeLateChare() { LBManager::Object()->AddMigrationDoneFn(chareAfterStep); }
  static void chareAfterStep() {
    static bool made = false;
    if (made || LBManager::Object()->stepRescale() == 0) return;
    made = true;
    CcdCallOnCondition(CcdSCHEDLOOP, [](void *) { CProxy_Worker::ckNew(CkMyPe()); }, nullptr);
  }
  // -pending
  static bool pending;
  void countPending() {
    LBManager::Object()->AddMigrationDoneFn([] {
      static bool made = false;
      if (made || LBManager::Object()->stepRescale() == 0) return;
      made = pending = true;
      QdCreate(1);
    });
  }
  // -channel: PE p's channel, into which PE p + 1 puts
#if CMK_GPU
  CkChannel mine, peer;
  CmiInt8 *in = nullptr, *out = nullptr;
  static const int N = 1024;
  static const size_t BYTES = N * sizeof(CmiInt8);
  void openChannel() {
    int dev;
    hapiCheck(hapiGetDevice(&dev));
    hapiCheck(hapiMalloc((void **)&in, BYTES));
    mine = CkChannel(in, BYTES, CkMem::Device, dev,
                     CkCallback(CkIndex_Branch::putArrived(nullptr), CkMyPe(), thisgroup));
    PUP::sizer size;
    size | mine;
    std::vector<char> packed(size.size());
    PUP::toMem p(packed.data());
    p | mine;
    thisProxy[(CkMyPe() + 1) % CkNumPes()].takeChannel(packed.size(), packed.data());
  }
  void takeChannel(int n, const char *packed) {
    PUP::fromMem p(packed);
    p | peer;
    std::vector<CmiInt8> h(N);
    for (int i = 0; i < N; i++) h[i] = 1000 * CkMyPe() + i;
    hapiCheck(hapiMalloc((void **)&out, BYTES));
    hapiCheck(hapiMemcpy(out, h.data(), BYTES, hapiMemcpyHostToDevice));
    CkPut(peer, out, BYTES, CkPutOpts().tag(0));
    CkPut(peer, out, BYTES, CkPutOpts().tag(1));  // waits for the first one's release
  }
  void putArrived(CkDataMsg *m) {
    if (mine.event(m) != nullptr) {
      const int from = (CkMyPe() + 1) % CkNumPes();
      std::vector<CmiInt8> h(N);
      hapiCheck(hapiMemcpy(h.data(), in, BYTES, hapiMemcpyDeviceToHost));
      hapiCheck(hapiMemset(in, 0, BYTES));
      for (int i = 0; i < N; i++)
        if (h[i] != 1000 * from + i) CkAbort("shrink: PE %d: wrong put from PE %d\n", CkMyPe(), from);
      mine.release();
      mainProxy.channelPut();
    }
    delete m;
  }
  void destroyChannel() { mine.destroy(); }
  void dropChannel() {
    mine = CkChannel();
    peer = CkChannel();
    hapiCheck(hapiFree(in));
    hapiCheck(hapiFree(out));
  }
#else
  void openChannel() { CkAbort("shrink: -channel needs a GPU build\n"); }
  void takeChannel(int, const char *) {}
  void putArrived(CkDataMsg *m) { delete m; }
  void destroyChannel() {}
  void dropChannel() {}
#endif
  void announced(CkDataMsg *m) {
    delete m;
    mainProxy.heard(CkMyPe(), (int)CkRescaleLeavingPes().size());
  }
  void make(int round, CProxy_Fresh fresh) {
    if (thisIndex != CkMyPe()) CkAbort("shrink: branch %d on PE %d\n", thisIndex, CkMyPe());
    if (CkPersistentMessageMode() != regionMessages)
      CkAbort("shrink: +region_messages is not PE 0's on PE %d\n", CkMyPe());
    for (int k = 0; k < latesPerRound(CkMyPe()); k++) late.push_back(CProxy_Late::ckNew());
    if (CkMyPe() == CkNumPes() - 1) mainProxy.lateNodeMade(CProxy_LateNode::ckNew());
    fresh(CkMyPe(), 0, 0, 1, 2, 3).insert(start, CkMyPe());
    for (int k = 0; k < EXTRAS; k++) extras(round, CkMyPe(), k, 1, 2, 3).insert();
  }
  void insertReused() {
    for (int k = 0; k < REUSED; k++) extras(97, k, 0, 1, 2, 3).insert(CkMyPe());
  }
  void pingGrid() {
    for (int i = 0; i < ROWS * COLUMNS; i++) grid(i / COLUMNS, i % COLUMNS).ping();
  }
  void pingReused() {
    for (int k = 0; k < REUSED; k++) extras(97, k, 0, 1, 2, 3).reused();
  }
  // -lateclient
  static void setClient(void *) {
    CkCallback cb(CkReductionTarget(Main, lateSectionSum), mainProxy);
    CProxy_CkMulticastMgr(mcastId).ckLocalBranch()->setReductionClient(sectionProxy, &cb);
  }
  static void stepDone() {
    static int steps = 0, handle;
    if (LBManager::Object()->stepRescale() == 0) return;
    if (++steps == 1) handle = CcdCallOnConditionKeep(CcdSCHEDLOOP, setClient, nullptr);
    if (steps == 2) CcdCancelCallOnConditionKeep(CcdSCHEDLOOP, handle);
  }
  void dynSection(int run) {
    if (::dynSection().reserved != run)
      CkAbort("shrink: PE %d makes CkDyn section ids of another run than PE 0\n", CkMyPe());
    mainProxy.passed();
  }
  void makeSection(int cClient, bool lateClient, bool partClients) {
    if (lateClient) LBManager::Object()->AddMigrationDoneFn(stepDone);
    CkMulticastMgr *mgr = CProxy_CkMulticastMgr(mcastId).ckLocalBranch();
    CProxySection_Cell s = cellSection();
    s.ckSectionDelegate(mgr);
    CkCallback cb(CkReductionTarget(Main, sectionSum), mainProxy);
    if (cClient == 1) cb = CkCallback(sectionSumHere);
    if (cClient == 2) mgr->setReductionClient(s, sectionSumFn);
    else if (!partClients) mgr->setReductionClient(s, &cb);
    for (int i = 0; partClients && i < 2; i++) {
      CProxySection_ArrayBase part(s.ckGetSectionID(i));  // the generated class would delegate it anew
      CkCallback partCb(CkReductionTarget(Main, partSum), mainProxy);
      mgr->setReductionClient(part, &partCb);
    }
    thisProxy.haveSection(s);
  }
  // A PE that joins gets PE 0's copy.
  void haveSection(CProxySection_Cell s) { sectionProxy = s; }
  void sectionSum(CmiInt8 s) { mainProxy.sectionSum(s); }
  void multicast(int it) {
    SectionMsg *m = new SectionMsg;
    m->it = it;
    if (setClientOften) {
      CkCallback cb(CkReductionTarget(Main, sectionSum), mainProxy);
      CProxy_CkMulticastMgr(mcastId).ckLocalBranch()->setReductionClient(sectionProxy, &cb);
    }
    if (copies) {
      delete m;
      cells.takeCopy(sectionProxy);
    }
    else sectionProxy.section(m);
  }
  void pingLate() {
    for (CProxy_Late &l : late) l.ping();
  }
  void doneTarget(CkTarget t, int owner, int round) {
    doneT = t;
    doneOwner = owner;
    doneRoundNo = round;
    doneLeft = 2;
    doneSrc.resize(DONE_WORDS);
    for (int k = 0; k < DONE_WORDS; k++) doneSrc[k] = donePut(owner, k, round);
    doneDst.assign(DONE_WORDS, 0);
    const size_t bytes = DONE_WORDS * sizeof(CmiInt8);
    CkPut(doneT, doneSrc.data(), bytes,
          CkPutOpts().done(CkCallback(CkIndex_Branch::putDone(), CkMyPe(), thisgroup)));
    CkGet(doneDst.data(), bytes, doneT,
          CkPutOpts().offset(bytes).done(CkCallback(CkIndex_Branch::getDone(), CkMyPe(), thisgroup)));
  }
  void putDone() { doneFinish(); }
  void getDone() {
    for (int k = 0; k < DONE_WORDS; k++)
      if (doneDst[k] != doneGet(doneOwner, k, doneRoundNo))
        CkAbort("shrink: branch %d: word %d of the get from Holder %d is %lld, expected %lld\n", CkMyPe(), k,
                doneOwner, (long long)doneDst[k], (long long)doneGet(doneOwner, k, doneRoundNo));
    doneFinish();
  }
  void ping(int it) {
    if (pending) QdProcess(1);
    pending = false;
    const double t = CkWallTimer();
    while (startup && it == 0 && CkWallTimer() - t < 0.2) {}
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, branchCount), mainProxy));
  }
};

bool Branch::pending = false;

class NodeBranch : public CBase_NodeBranch {
  int marked = -1;

public:
  NodeBranch() {}
  NodeBranch(CkMigrateMessage *m) : CBase_NodeBranch(m) {}
  void pup(PUP::er &p) { p | marked; }
  void mark() { marked = 5 * CkMyNode() + 2; }
  void checkMark() {
    if (marked != 5 * CkMyNode() + 2)
      CkAbort("shrink: node branch %d has the mark %d\n", CkMyNode(), marked);
    contribute(CkCallback(CkReductionTarget(Main, marksChecked), mainProxy));
  }
  void ping(int) {
    if (thisIndex != CkMyNode())
      CkAbort("shrink: NodeBranch %d on node %d\n", thisIndex, CkMyNode());
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, nodeBranchCount), mainProxy));
  }
};

#include "shrink.def.h"
