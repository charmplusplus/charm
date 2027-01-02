#include <atomic>
#include <cstring>
#include <vector>
#include "heldmsg.decl.h"

// Messages that reach a PE the location table names, where the element is not
// (doc/internals/process-location-cache.md, section 3.4). The spins and the order of
// messages between two PEs make each case certain. PEs 0 and 1 are in one process;
// PE 2 may be in another.
//
// reborn: the table names the old PE because of an update that arrived after the
//   element died there. The home PE is kept busy while the element is created and
//   deleted on another PE of its process; the creation update is expedited, so the
//   home handles it first, then sends, then handles the death notice. The element is
//   created again on a third PE. The message must reach it.
// late answer: a PE of the home's process asks the home by index (ids not packed) and
//   handles the answer after the element died at the home. The message must neither
//   circulate (quiescence would never come) nor be lost when the element is created
//   again.
//   Likewise for the answer that follows a [createhere] request, when the element died
//   on the PE that asked: the message must create the element again.
// landing: the table names the destination of a move whose element is still being
//   packed. A [createhere] message handled there must wait for the element, not
//   create a second one.
// bound arrays (sib is bound to lead): a message held for sib[i] on lead[i]'s PE must
//   follow when lead[i] leaves or dies before sib[i] is created; and a [createhere]
//   message to sib[i] during lead[i]'s landing must create it beside the landed element.
// With the argument "refusedlocal": sib[i] is inserted on the destination PE while lead[i]
//   is on its way there from a PE of the same process. The insertion must abort with the
//   message of combo M96.
// With the argument "refused" (needs PE 2 in another process): sib[i] is inserted on the
//   destination PE while lead[i] is on its way there from another process, whose table
//   that PE does not see. The landing must abort with the message of combo M95.

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Driver driver;
/*readonly*/ CProxy_Elem arr;   // bounded: packed ids
/*readonly*/ CProxy_Elem uarr;  // unbounded: ids from the allocator
/*readonly*/ CProxy_Elem lead;
/*readonly*/ CProxy_Sib sib;

static std::atomic<bool> releaseHome{false};
static std::atomic<bool> holdSeen{false};
static std::atomic<bool> killed{false};
static std::atomic<bool> noticeSeen{false};
static std::atomic<int> dieWithHome{-1};  // the next element made dies at once
// early deaths: elements [diesFirst, diesFirst + n) die the first time they are made on
// this PE: in their constructor, or after a move (diesMoving)
static thread_local int diesFirst = -1;
static thread_local std::vector<char> diesLeft;
static thread_local bool diesMoving = false;  // on arrival at the next PE instead
enum { DIE, MOVE, STAY };
static std::atomic<bool> packing{false};
static std::atomic<bool> releasePack{false};

// PE 0, which runs the watchdog, waits here too
static void waitFor(const std::atomic<bool>& flag, const char* name)
{
  const double start = CkWallTimer();
  while (!flag.load())
    if (CkWallTimer() - start > 60) CkAbort("objid_heldmsg: PE %d: no %s in 60 s\n", CkMyPe(), name);
}

enum { ALONE, SIB_CREATE, SIB_INSERT };  // Driver::place
enum { HOLD, CREATE, SIB, NKINDS };
static const int Seconds = 60;  // a message that circulates prevents quiescence

class Elem : public CBase_Elem
{
  bool waitInPack = false, dieOnArrival = false;

public:
  Elem();
  Elem(CkMigrateMessage*) {}
  void hold() { mainProxy.hit(HOLD, CkMyPe()); }
  void create() { mainProxy.hit(CREATE, CkMyPe()); }
  void moveTo(int pe, bool wait)
  {
    waitInPack = wait;
    migrateMe(pe);
  }
  void die() { ckDestroy(); }
  void ckJustMigrated()
  {
    CBase_Elem::ckJustMigrated();
    if (!dieOnArrival) return;
    mainProxy.movedAndDied();
    ckDestroy();
  }
  void pup(PUP::er& p)
  {
    if (waitInPack && p.isSizing())
    {
      packing = true;  // the table already names the destination
      waitFor(releasePack, "releasePack");
    }
    p | waitInPack;
    p | dieOnArrival;
    if (p.isUnpacking()) waitInPack = false;
  }
};

class Sib : public CBase_Sib
{
public:
  Sib() { mainProxy.sibConstructed(); }
  Sib(CkMigrateMessage*) {}
  void hold() { mainProxy.hit(SIB, CkMyPe()); }
  void create() { mainProxy.hit(SIB, CkMyPe()); }
};

class Driver : public CBase_Driver
{
public:
  Driver() {}

  void spinAsHome(int idx, int oldPe, int newPe)
  {
    thisProxy[oldPe].firstLife(idx, CkMyPe(), newPe);
    waitFor(releaseHome, "releaseHome");
  }
  void firstLife(int idx, int home, int newPe)
  {
    arr[idx].insert(CkMyPe());
    thisProxy[CkMyPe()].killFirst(idx, home, newPe);
  }
  void killFirst(int idx, int home, int newPe)
  {
    Elem* e = arr[idx].ckLocal();
    if (e == nullptr)
    {
      thisProxy[CkMyPe()].killFirst(idx, home, newPe);  // not constructed yet
      return;
    }
    thisProxy[home].sendAsHome(idx, CkMyPe(), newPe);  // ahead of the death notice
    e->ckDestroy();
    releaseHome = true;
  }
  void sendAsHome(int idx, int oldPe, int newPe)
  {
    arr[idx].hold();
    // The old PE must handle that message while the table still names it: the death
    // notice is next in this PE's queue and clears the entry.
    thisProxy[oldPe].afterHold();
    waitFor(holdSeen, "holdSeen");
    thisProxy[CkMyPe()].secondLife(idx, newPe);  // after the death notice
  }
  void afterHold() { holdSeen = true; }
  void secondLife(int idx, int newPe) { arr[idx].insert(newPe); }

  void askThenSpin(int idx, int home)
  {
    uarr[idx].hold();  // no id here: held by index, and the home is asked
    thisProxy[home].makeAndKill(idx);
    waitFor(killed, "killed");  // the home's answer waits in this PE's queue
  }
  void makeAndKill(int idx)
  {
    uarr[idx].insert(CkMyPe());
    thisProxy[CkMyPe()].killNow(idx);
  }
  void killNow(int idx)
  {
    Elem* e = uarr[idx].ckLocal();
    if (e == nullptr)
    {
      thisProxy[CkMyPe()].killNow(idx);
      return;
    }
    e->ckDestroy();
    killed = true;
  }

  void createTwice(int idx, int home)
  {
    dieWithHome = home;
    uarr[idx].create();  // the home approves; the element is created here
  }
  void noticeHandled() { noticeSeen = true; }

  void place(int idx, int to, int what)
  {
    packing = releasePack = false;
    CProxy_Elem& a = what == ALONE ? arr : lead;
    a[idx].insert(CkMyPe());
    thisProxy[to].sendWhileLanding(idx, what);
    a[idx].moveTo(to, true);
  }
  void sendWhileLanding(int idx, int what)
  {
    waitFor(packing, "packing");
    // queued here, handled next
    if (what == ALONE)
      arr[idx].create();
    else if (what == SIB_CREATE)
      sib[idx].create();
    else
      sib[idx].insert(CkMyPe());
    thisProxy[CkMyPe()].letItLand();  // then the element may leave
  }
  void letItLand() { releasePack = true; }
  void checkBoth(int idx)
  {
    mainProxy.bothThere(lead[idx].ckLocal() != nullptr && sib[idx].ckLocal() != nullptr,
                    CkMyPe());
  }

  void createMany(int first, int n, int how)
  {
    diesMoving = how == MOVE;
    diesLeft.assign(n, how != STAY);
    diesFirst = first;
    sendMany(first, n);
    // A second PE asks for the same elements: only one approval may stand at a time.
    if (how == MOVE) thisProxy[(CkMyPe() + 2) % CkNumPes()].sendMany(first, n);
  }
  void sendMany(int first, int n)
  {
    for (int i = 0; i < n; i++) uarr[first + i].create();
  }

  void sendToSib(int idx) { sib[idx].hold(); }

  void placeAcross(int idx, int to)
  {
    packing = releasePack = false;
    lead[idx].insert(CkMyPe());
    thisProxy[0].waitPacking(idx, to);
    lead[idx].moveTo(to, true);
  }
  void waitPacking(int idx, int to)
  {
    waitFor(packing, "packing");
    thisProxy[to].insertAhead(idx, CkMyPe());
  }
  void insertAhead(int idx, int from)
  {
    sib[idx].insert(CkMyPe());               // queued here, handled next
    thisProxy[CkMyPe()].aheadDone(from);     // then the sibling may leave
  }
  void aheadDone(int from) { thisProxy[from].letItLand(); }
};

Elem::Elem()
{
  const int k = thisIndex - diesFirst;
  if (thisProxy == uarr && diesFirst >= 0 && k >= 0 && k < (int)diesLeft.size() && diesLeft[k])
  {
    diesLeft[k] = false;
    if (diesMoving)
    {
      dieOnArrival = true;
      migrateMe((CkMyPe() + 1) % CkNumPes());
    }
    else
      ckDestroy();
    return;
  }
  mainProxy.constructed(CkMyPe());
  const int home = dieWithHome.exchange(-1);
  if (home == -1) return;
  // The home answers this PE's creation request when it hears of the creation. That
  // answer waits here until the home has handled the death notice too.
  ckDestroy();
  driver[home].noticeHandled();
  waitFor(noticeSeen, "noticeSeen");
}

class Main : public CBase_Main
{
  int hits[NKINDS], hitPe[NKINDS], made = 0, sibMade = 0, moved = 0, lateMade = 0, phase = 0, idx = 0, turn = 0;
  bool created = false, refused = false, refusedLocal = false, early = false;
  static const int PerPe = 200;  // early deaths: messages sent by each PE
  int third = 2;  // the PE that may be in another process
  const char* what = "";

  void next() { CkStartQD(CkCallback(CkIndex_Main::step(), thisProxy)); }
  void begin(const char* name, int i)
  {
    what = name;
    idx = i;
    made = sibMade = 0;
    for (int k = 0; k < NKINDS; k++)
    {
      hits[k] = 0;
      hitPe[k] = -1;
    }
    CkPrintf("objid_heldmsg: %s, index %d\n", what, idx);
  }
  void expect(int kind, int pe)
  {
    if (hits[kind] != 1 || hitPe[kind] != pe)
      CkAbort("objid_heldmsg: %s: message delivered %d times (last on PE %d), expected"
              " once on PE %d\n", what, hits[kind], hitPe[kind], pe);
  }
  void expectMade(int n)
  {
    if (made != n) CkAbort("objid_heldmsg: %s: %d elements made, not %d\n", what, made, n);
  }
  static int homedAt(CProxy_Elem& a, int pe, int skip = 0)
  {
    for (int i = 0; i < 4 * CkNumPes(); i++)
      if (a.ckLocMgr()->homePe(CkArrayIndex1D(i)) == pe && skip-- == 0) return i;
    CkAbort("objid_heldmsg: no index has its home on PE %d\n", pe);
    return -1;
  }

public:
  Main(CkArgMsg* m)
  {
    refused = m->argc > 1 && strcmp(m->argv[1], "refused") == 0;
    refusedLocal = m->argc > 1 && strcmp(m->argv[1], "refusedlocal") == 0;
    early = m->argc > 1 && strcmp(m->argv[1], "early") == 0;
    delete m;
    mainProxy = thisProxy;
    CkArrayOptions opts;
    opts.setBounds(4 * CkNumPes());
    arr = CProxy_Elem::ckNew(opts);
    uarr = CProxy_Elem::ckNew();
    lead = CProxy_Elem::ckNew(opts);
    CkArrayOptions bound;
    bound.setBounds(4 * CkNumPes());
    bound.bindTo(lead);
    sib = CProxy_Sib::ckNew(bound);
    driver = CProxy_Driver::ckNew();
    next();
  }

  void step()
  {
    switch (phase++)
    {
      case 0:
        if (CkNodeSize(0) < 2 || CkNumPes() < 3)
        {
          CkPrintf("objid_heldmsg: needs 3 PEs, two of them in process 0; skipped\n");
          break;
        }
        CcdCallFnAfter(
            [](void* self, double) {
              CkAbort("objid_heldmsg: %s: no quiescence in %d s\n", ((Main*)self)->what,
                      Seconds);
            },
            this, Seconds * 1000);
        if (refused)
        {
          if (CkNodeOf(third) == 0)
            CkAbort("objid_heldmsg: refused: PE %d must be in another process\n", third);
          begin("refused", homedAt(lead, 0));
          driver[1].placeAcross(idx, third);
          phase = 100;  // reached only if the landing does not abort
          next();
          return;
        }
        if (refusedLocal)
        {
          begin("refusedlocal", homedAt(lead, 0));
          driver[1].place(idx, 0, SIB_INSERT);
          phase = 100;  // reached only if the insertion does not abort
          next();
          return;
        }
        if (early)
        {
          begin("early deaths", 0);
          for (int p = 0; p < CkNumPes(); p++) driver[p].createMany(p * PerPe, PerPe, DIE);
          phase = 200;
          next();
          return;
        }
        begin("reborn", homedAt(arr, 1));
        driver[1].spinAsHome(idx, 0, third);
        next();
        return;
      case 1:
        expectMade(2);
        expect(HOLD, third);
        {
          int i = 0;
          while (i < 1000 && uarr.ckLocMgr()->homePe(CkArrayIndex1D(i)) != 1) i++;
          begin("late answer", i < 1000 ? i : -1);
        }
        if (idx < 0)
        {
          // ids not packed have their homes on some PEs only, here not on PE 1
          CkPrintf("objid_heldmsg: no index has its home on PE 1; case skipped\n");
          phase++;
          next();
          return;
        }
        driver[0].askThenSpin(idx, 1);
        next();
        return;
      case 2:
        expectMade(1);
        if (hits[HOLD]) CkAbort("objid_heldmsg: late answer: delivered to no element\n");
        uarr[idx].insert(third);
        next();
        return;
      case 3:
        if (idx >= 0 && !created)
        {
          expect(HOLD, third);
          created = true;
          int i = idx + 1;
          while (i < 1000 && uarr.ckLocMgr()->homePe(CkArrayIndex1D(i)) != 1) i++;
          if (i < 1000)
          {
            begin("late answer to a creation request", i);
            driver[0].createTwice(i, 1);
            phase--;
            next();
            return;
          }
        }
        else if (created)
        {
          expectMade(2);  // the message outlives the first element and makes another
          expect(CREATE, 0);
        }
        begin("landing", homedAt(arr, 2));
        driver[1].place(idx, 0, ALONE);
        next();
        return;
      case 4:
        expectMade(1);
        expect(CREATE, 0);
        // turn 0: the sibling moves to its home; turn 1: to a PE that is not its home,
        // where a message that has been forwarded before must wait too
        begin("sibling leaves", homedAt(lead, 2));
        lead[idx].insert(1);
        next();
        return;
      case 5:
        driver[1].sendToSib(idx);
        next();
        return;
      case 6:
        lead[idx].moveTo(third, false);
        next();
        return;
      case 7:
        sib[idx].insert(third);
        next();
        return;
      case 8:
        expect(SIB, third);
        if (turn++ == 0)
        {
          begin("sibling leaves", homedAt(lead, 0));
          lead[idx].insert(1);
          phase = 5;
          next();
          return;
        }
        turn = 0;
        begin("sibling dies", homedAt(lead, 2) + 1);
        lead[idx].insert(1);
        next();
        return;
      case 9:
        driver[1].sendToSib(idx);
        next();
        return;
      case 10:
        lead[idx].die();
        next();
        return;
      case 11:
        sib[idx].insert(third);
        next();
        return;
      case 12:
        expect(SIB, third);
        begin("creation during a sibling's landing", homedAt(lead, 1));
        driver[1].place(idx, 0, SIB_CREATE);
        next();
        return;
      case 13:
        driver[0].checkBoth(idx);
        return;  // bothThere() goes on
      case 14:
        lead[idx].moveTo(third, false);  // takes the sibling along
        next();
        return;
      case 15:
        driver[third].checkBoth(idx);
        return;
      case 16:
        expect(SIB, 0);
        if (sibMade != 1)
          CkAbort("objid_heldmsg: %s: %d bound elements made, not 1\n", what, sibMade);
        if (turn++ > 0) break;
        begin("creation during a sibling's landing on its home", homedAt(lead, 0, 1));
        driver[1].place(idx, 0, SIB_CREATE);
        phase = 13;
        next();
        return;
      case 200:
      {
        const int all = PerPe * CkNumPes();
        const int sent = idx == 2 ? 2 * all : all;
        if (hits[CREATE] != sent)
          CkAbort("objid_heldmsg: early deaths: %d of %d messages delivered\n", hits[CREATE],
                  sent);
        // Rounds: the first lives die in their constructor; more messages, which find
        // the elements; the first lives move and die there, with two senders for each
        // element; more messages. An approval given twice would make more elements than
        // these (the first lives do not report). A first life of the third round may take
        // the messages before it moves: the fourth round then makes the element.
        if (idx < 2) expectMade(idx == 0 ? all : 0);
        if (idx >= 2) lateMade += made;
        if (idx == 3)
        {
          CkPrintf("objid_heldmsg: early deaths: %d elements died after a move\n", moved);
          if (moved == 0) CkAbort("objid_heldmsg: early deaths: no element moved\n");
          made = lateMade;
          expectMade(all);
          break;
        }
        begin("early deaths", idx + 1);
        for (int p = 0; p < CkNumPes(); p++)
          driver[p].createMany((idx / 2 * CkNumPes() + p) * PerPe, PerPe,
                               idx == 2 ? MOVE : STAY);
        phase = 200;
        next();
        return;
      }
      default:
        break;
    }
    CkPrintf("All done\n");
    CkExit();
  }

  void constructed(int) { made++; }
  void movedAndDied() { moved++; }
  void sibConstructed() { sibMade++; }
  void hit(int kind, int pe)
  {
    hits[kind]++;
    hitPe[kind] = pe;
  }
  void bothThere(bool both, int pe)
  {
    if (!both)
      CkAbort("objid_heldmsg: %s: the bound elements are not both on PE %d\n", what, pe);
    step();
  }
};

#include "heldmsg.def.h"
