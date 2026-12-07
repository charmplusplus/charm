// Array elements that are asked to migrate while zerocopy Post API broadcasts
// and point-to-point transfers into them are under way (charm issue #4382),
// with several elements per PE and elements on every PE, so that a broadcast
// has a first element, other elements on that PE and elements on the other
// PEs of the process.
//
// Every regular entry method must run on the PE where its post entry method
// ran, with the address the element posted and the right bytes, once per
// element and round; and every requested move must still be made.
//
// Scenarios (first argument; the second is the number of iterations):
//
//  bcastmove  Two elements per PE. The post entry method of a broadcast
//             matches the buffer (CkMatchBuffer), asks for the move to the
//             next PE (ckMigrate, which moves at once unless the runtime
//             holds the move) and sends the element the message that posts
//             the buffer. Every element does this, on whichever PE the
//             broadcast reached first.
//  p2pheld    Two elements per PE. Each element matches a point-to-point
//             transfer and is then asked to move. A broadcast whose post
//             entry method posts inline follows: its regular entry method
//             must not let the move go while the point-to-point transfer is
//             outstanding. Then the point-to-point buffers are posted.
//  two        X, F and G on one PE, one element on every other PE. X matches a
//             point-to-point transfer and is asked to move; two broadcasts
//             follow, the second after the first is done; then X posts.
//  arrive-xz  X and Z (created in that order) on one PE, Y on another. X
//  arrive-zx  matches a point-to-point transfer and is asked to move to Y's
//             PE. A broadcast follows in which the first element of each
//             process only matches its buffer. Y's is posted first; Y's
//             regular entry method moves Y to X's PE, where the broadcast is
//             still waiting for its first element's buffer. Once Y has
//             arrived, already having the broadcast, the other buffers are
//             posted: Y must not receive it again. Then X posts its
//             point-to-point buffer. arrive-zx creates Z before X.
//  insert     Two elements per PE. The first element of each process matches
//             its buffer for a broadcast and then inserts a new element on
//             its PE, which is not to receive that broadcast. Then the
//             matched buffers are posted.
//  keep       One element per PE. The post entry method of a point-to-point
//             transfer posts inline, asks for the move (held) and sends the
//             element a message through an inline callback. The message must
//             be kept: it runs after the regular entry method, on the PE the
//             element moved to. The step ends at quiescence.
//  relay      Two elements per PE. The first element of each process posts
//             inline and asks to move (held); the elements on the other PEs
//             of its process match. The message that makes them post goes
//             through the held element, which must receive it.
//  two-overlap  As "two", with the second broadcast sent right after the
//             first. Not part of "make test": overlapping Post API broadcasts
//             fail without any migration (charm #4383).
//
// "The first element of a process" to run a broadcast's post entry method is
// found with a flag shared by the PEs of the process (firstOfProcess): the
// others run theirs only after its buffer is posted.
//
// After the iterations every element is moved twice more with nothing
// outstanding: a transfer left counted would hold that move for ever.
//
// A step that makes no progress for the watchdog time (third argument,
// seconds, default 60) aborts the run and names what it was waiting for.
#include "zc_post_migrate_bcast.decl.h"
#include "pup_stl.h"
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

CProxy_Main mainProxy;
CProxy_Elem elems;

static const int bufSize = 4 * 1024;
static const int slots = 8;
// Each copy of an element places its slots at a different offset in its
// allocation: the copy made by a migration can be given the block the old
// copy just freed, and a stale address would then look like its own.
static const int padStep = 64, padSteps = 8;

enum Mode { mInline, mAsyncMove, mFirstMatches, mRelay };
enum P2PMode { pMatch, pKeep };
enum Scenario { sBcastMove, sP2PHeld, sTwo, sTwoOverlap, sArriveXZ, sArriveZX,
                sInsert, sKeep, sRelay };
// kind() reports
enum { kFirstMatched, kFirstInline, kInline, kMatched };
// got() results
enum { rOK, rAddress, rData, rPe, rNoPost };

static char pattern(int round, int i) { return (char)(round * 131 + i * 7); }

// (round, PE) of the first post entry method of the latest broadcast in this
// process.
static std::atomic<long long> firstPost(-1);

// True for the first caller in this process for the round; firstPe is that
// caller's PE.
static bool firstOfProcess(int round, int &firstPe) {
  long long cur = firstPost.load();
  while ((int)(cur >> 32) != round) {
    const long long mine = ((long long)round << 32) | (unsigned int)CkMyPe();
    if (firstPost.compare_exchange_weak(cur, mine)) {
      firstPe = CkMyPe();
      return true;
    }
  }
  firstPe = (int)(cur & 0xffffffff);
  return false;
}

class Main : public CBase_Main {
  std::string scenName;
  Scenario scen;
  int iters, iter = 0;
  double watchdogSeconds = 60;

  std::vector<int> layout;  // PE of each element, in creation order
  std::vector<int> home;    // PE of each element as last reported
  std::vector<int> dest;    // where its requested move goes; -1: none
  int n = 0, numCreated = 0;
  int xIdx = -1, yIdx = -1, yDest = -1;
  bool yLate = false;

  int step = -1;            // -1: creating the elements
  bool settling = false;
  int settleMoves = 0;
  const char *stepName = "create the elements";
  int serial = 0;           // changes at every step: the watchdog's mark

  int needMatched = 0, needAsked = 0, needArrivals = 0;
  int needKinds = 0, needCreated = 0, needPings = 0, needQuiet = 0;
  std::vector<int> firsts, firstPe;   // this broadcast's first elements and their PEs
  std::vector<int> matchedElems;      // relay: the elements that matched
  std::vector<int> pingDest;          // keep: where each element's ping must run
  std::set<int> arrivedEarly;         // relay: arrivals reported before the kind
  std::set<std::pair<int, int>> outstanding;  // (element, round) sent, not reported
  std::set<std::pair<int, int>> awaited;      // the ones this step waits for
  int round = 0;
  std::vector<int> p2pRound;                  // each element's point-to-point round
  int bcastRound = -1;
  std::deque<std::vector<char>> sources;      // kept until the program ends

  static Main *self;

  static void watchdog(void *arg, double) {
    if (self->serial != (int)(intptr_t)arg) return;
    int e = -1, r = -1;
    if (!self->awaited.empty()) { e = self->awaited.begin()->first; r = self->awaited.begin()->second; }
    CkAbort("zc_post_migrate_bcast %s: no progress for %g s in iteration %d, step \"%s\": "
            "waiting for %d match reports, %d move requests, %d regular entry methods "
            "(first: element %d round %d), %d arrivals, %d post reports, %d creations, "
            "%d kept messages, %d quiescence\n",
            self->scenName.c_str(), self->watchdogSeconds, self->iter, self->stepName,
            self->needMatched, self->needAsked, (int)self->awaited.size(), e, r,
            self->needArrivals, self->needKinds, self->needCreated, self->needPings,
            self->needQuiet);
  }

  void beginStep(const char *name) {
    stepName = name;
    serial++;
    CcdCallFnAfter(watchdog, (void *)(intptr_t)serial, watchdogSeconds * 1000);
  }

  char *newSource(int r) {
    sources.emplace_back(bufSize);
    std::vector<char> &src = sources.back();
    for (int i = 0; i < bufSize; i++) src[i] = pattern(r, i);
    return src.data();
  }

  void sendP2P(int idx, P2PMode mode = pMatch, int toPe = -1) {
    const int r = round++;
    p2pRound[idx] = r;
    outstanding.insert({idx, r});
    if (mode == pMatch) needMatched++;
    else awaited.insert({idx, r});
    elems[idx].ppost(CkSendBuffer(newSource(r)), bufSize, r, (int)mode, toPe);
  }

  void askMove(int idx, int to, bool now) {
    dest[idx] = to;
    needAsked++;
    elems[idx].moveTo(to, now);
  }

  // A broadcast every element must report. kinds: post reports to wait for
  // first; the regular entry methods are then awaited with awaitBcast.
  void sendBcast(Mode mode, int mover = -1, int moverDest = -1, int kinds = 0) {
    const int r = round++;
    bcastRound = r;
    needKinds = kinds;
    firsts.clear();
    firstPe.clear();
    matchedElems.clear();
    for (int i = 0; i < n; i++) {
      outstanding.insert({i, r});
      if (kinds == 0) awaited.insert({i, r});
    }
    elems.bpost(CkSendBuffer(newSource(r)), bufSize, r, (int)mode, mover, moverDest);
  }

  void awaitBcast() {
    for (const std::pair<int, int> &o : outstanding)
      if (o.second == bcastRound) awaited.insert(o);
  }

  void postP2P(int idx) {
    awaited.insert({idx, p2pRound[idx]});
    needArrivals++;
    elems[idx].postNow(p2pRound[idx]);
  }

  int nextPe(int pe) const { return (pe + 1) % CkNumPes(); }

  void maybeAdvance() {
    if (needMatched > 0 || needAsked > 0 || needArrivals > 0 || !awaited.empty()) return;
    if (needKinds > 0 || needCreated > 0 || needPings > 0 || needQuiet > 0) return;
    step++;
    if (settling) settle(); else runStep();
  }

  void endIteration() {
    CkPrintf("zc_post_migrate_bcast %s: iteration %d done\n", scenName.c_str(), iter);
    step = 0;
    if (++iter == iters) {
      settling = true;
      settle();
    } else {
      runStep();
    }
  }

  // Moves with nothing outstanding: each must be made.
  void settle() {
    if (!outstanding.empty())
      CkAbort("zc_post_migrate_bcast %s: %d regular entry methods never ran\n",
              scenName.c_str(), (int)outstanding.size());
    if (settleMoves == 2) {
      CkPrintf("zc_post_migrate_bcast %s: PASS (%d iterations)\n", scenName.c_str(), iters);
      CkExit();
      return;
    }
    settleMoves++;
    beginStep("move every element with nothing outstanding");
    for (int i = 0; i < n; i++) {
      needArrivals++;
      askMove(i, nextPe(home[i]), false);
    }
  }

  void runStep() {
    switch (scen) {
      case sBcastMove:
        if (step == 0) {
          beginStep("broadcast; every post entry method matches and asks to move");
          for (int i = 0; i < n; i++) dest[i] = nextPe(home[i]);
          needArrivals = n;
          sendBcast(mAsyncMove);
        } else {
          endIteration();
        }
        break;

      case sP2PHeld:
        if (step == 0) {
          beginStep("point-to-point transfer to every element, matched");
          for (int i = 0; i < n; i++) sendP2P(i);
        } else if (step == 1) {
          beginStep("ask every element to move");
          for (int i = 0; i < n; i++) askMove(i, nextPe(home[i]), true);
        } else if (step == 2) {
          beginStep("broadcast posted inline while the moves are held");
          sendBcast(mInline);
        } else if (step == 3) {
          beginStep("post the point-to-point buffers; the elements move");
          for (int i = 0; i < n; i++) postP2P(i);
        } else {
          endIteration();
        }
        break;

      case sTwo:
      case sTwoOverlap:
        if (step == 0) {
          beginStep("point-to-point transfer to X, matched");
          sendP2P(xIdx);
        } else if (step == 1) {
          beginStep("ask X to move");
          askMove(xIdx, nextPe(home[xIdx]), true);
        } else if (step == 2) {
          beginStep("first broadcast while X's move is held");
          sendBcast(mInline);
          if (scen == sTwoOverlap) sendBcast(mInline);
        } else if (step == 3) {
          beginStep("second broadcast while X's move is held");
          if (scen == sTwo) sendBcast(mInline);
          else maybeAdvance();
        } else if (step == 4) {
          beginStep("post X's point-to-point buffer; X moves");
          postP2P(xIdx);
        } else {
          endIteration();
        }
        break;

      case sArriveXZ:
      case sArriveZX:
        if (step == 0) {
          beginStep("point-to-point transfer to X, matched");
          sendP2P(xIdx);
        } else if (step == 1) {
          beginStep("ask X to move to Y's PE");
          askMove(xIdx, home[yIdx], true);
        } else if (step == 2) {
          beginStep("broadcast; the first element of each process matches");
          yDest = home[xIdx];
          sendBcast(mFirstMatches, yIdx, yDest, CkNumNodes());
        } else if (step == 3) {
          beginStep("post Y's buffer if it matched; Y moves to X's PE");
          bool yFirst = false;
          for (int f : firsts) yFirst = yFirst || f == yIdx;
          dest[yIdx] = yDest;
          needArrivals = 1;
          if (yFirst) {
            awaited.insert({yIdx, bcastRound});
            elems[yIdx].postNow(bcastRound);
          } else {
            // One process, and Y is on a PE other than the first element's:
            // Y posts inline after that element, in the next step.
            needArrivals = 0;
            yLate = true;
            maybeAdvance();
          }
        } else if (step == 4) {
          beginStep("post the other matched buffers; Y has the broadcast already");
          if (yLate) needArrivals = 1;
          yLate = false;
          awaitBcast();
          for (int f : firsts)
            if (f != yIdx) elems[f].postNow(bcastRound);
          maybeAdvance();
        } else if (step == 5) {
          beginStep("post X's point-to-point buffer; X moves");
          postP2P(xIdx);
        } else {
          endIteration();
        }
        break;

      case sInsert:
        if (step == 0) {
          beginStep("broadcast; the first element of each process matches");
          sendBcast(mFirstMatches, -1, -1, CkNumNodes());
        } else if (step == 1) {
          beginStep("each first element inserts a new element on its PE");
          for (size_t f = 0; f < firsts.size(); f++) {
            const int idx = n++;
            layout.push_back(firstPe[f]);
            home.push_back(-1);
            dest.push_back(-1);
            p2pRound.push_back(-1);
            pingDest.push_back(-1);
            needCreated++;
            elems[firsts[f]].insertPeer(idx);
          }
        } else if (step == 2) {
          beginStep("post the matched buffers; the new elements must not get the broadcast");
          awaitBcast();
          for (int f : firsts) elems[f].postNow(bcastRound);
        } else {
          endIteration();
        }
        break;

      case sKeep:
        if (step == 0) {
          beginStep("point-to-point transfer; the post entry method asks to move and "
                    "sends the element an inline message");
          for (int i = 0; i < n; i++) {
            dest[i] = pingDest[i] = nextPe(home[i]);
            needArrivals++;
            needPings++;
            sendP2P(i, pKeep, dest[i]);
          }
        } else if (step == 1) {
          beginStep("quiescence");
          needQuiet = 1;
          CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
        } else {
          endIteration();
        }
        break;

      case sRelay:
        if (step == 0) {
          beginStep("broadcast; the first element of each process posts and asks to "
                    "move, the other PEs' elements match");
          arrivedEarly.clear();
          sendBcast(mRelay, -1, -1, n);
        } else if (step == 1) {
          beginStep("the held elements pass on the message that makes the others post");
          awaitBcast();
          for (size_t f = 0; f < firsts.size(); f++) {
            // The first element asked to move to the next PE. With one PE per
            // process nothing holds it for long, and it may be there already.
            const int idx = firsts[f], to = nextPe(firstPe[f]);
            if (arrivedEarly.count(idx)) {
              if (home[idx] != to)
                CkAbort("zc_post_migrate_bcast relay: element %d arrived on PE %d, expected "
                        "%d\n", idx, home[idx], to);
            } else {
              dest[idx] = to;
              needArrivals++;
            }
            std::vector<int> targets;
            for (int m : matchedElems)
              if (CkNodeOf(home[m]) == CkNodeOf(firstPe[f])) targets.push_back(m);
            elems[firsts[f]].relay(bcastRound, targets);
          }
          maybeAdvance();
        } else if (step == 2) {
          beginStep("move the first elements back");
          for (size_t f = 0; f < firsts.size(); f++) {
            needArrivals++;
            askMove(firsts[f], firstPe[f], false);
          }
        } else {
          endIteration();
        }
        break;
    }
  }

  void insertNext() { elems[numCreated].insert(layout[numCreated]); }

public:
  Main(CkArgMsg *m) {
    scenName = m->argc > 1 ? m->argv[1] : "bcastmove";
    iters = m->argc > 2 ? atoi(m->argv[2]) : 2;
    if (m->argc > 3) watchdogSeconds = atof(m->argv[3]);
    delete m;
    self = this;
    mainProxy = thisProxy;
    const int P = CkNumPes();
    if (P < 2) {
      CkPrintf("zc_post_migrate_bcast: needs at least 2 PEs; skipped\n");
      CkExit();
      return;
    }
    // Every PE gets an element: a Post API broadcast starts on a process only
    // if the PE it reaches first has one.
    if (scenName == "bcastmove" || scenName == "p2pheld") {
      scen = scenName == "bcastmove" ? sBcastMove : sP2PHeld;
      for (int pe = 0; pe < P; pe++) { layout.push_back(pe); layout.push_back(pe); }
    } else if (scenName == "two" || scenName == "two-overlap") {
      scen = scenName == "two" ? sTwo : sTwoOverlap;
      xIdx = 0;
      layout = {0, 0, 0};
      for (int pe = 1; pe < P; pe++) layout.push_back(pe);
    } else if (scenName == "arrive-xz" || scenName == "arrive-zx") {
      scen = scenName == "arrive-xz" ? sArriveXZ : sArriveZX;
      xIdx = scen == sArriveXZ ? 0 : 1;
      yIdx = 2;
      layout = {1, 1, 0};
      for (int pe = 2; pe < P; pe++) layout.push_back(pe);
    } else if (scenName == "insert" || scenName == "relay") {
      scen = scenName == "insert" ? sInsert : sRelay;
      for (int pe = 0; pe < P; pe++) { layout.push_back(pe); layout.push_back(pe); }
    } else if (scenName == "keep") {
      scen = sKeep;
      for (int pe = 0; pe < P; pe++) layout.push_back(pe);
    } else {
      CkAbort("zc_post_migrate_bcast: unknown scenario %s\n", scenName.c_str());
    }
    n = (int)layout.size();
    pingDest.assign(n, -1);
    home.assign(n, -1);
    dest.assign(n, -1);
    p2pRound.assign(n, -1);
    elems = CProxy_Elem::ckNew();
    beginStep("create the elements");
    // One at a time: the creation order on a PE is the order of its elements.
    insertNext();
  }

  void created(int idx, int pe) {
    if (step >= 0) {  // inserted by a first element (insert scenario)
      if (needCreated <= 0 || idx >= n || home[idx] != -1 || pe != layout[idx])
        CkAbort("zc_post_migrate_bcast: unexpected creation of element %d on PE %d\n", idx, pe);
      home[idx] = pe;
      needCreated--;
      maybeAdvance();
      return;
    }
    if (idx != numCreated || pe != layout[idx])
      CkAbort("zc_post_migrate_bcast: element %d created on PE %d out of turn\n", idx, pe);
    home[idx] = pe;
    if (++numCreated < n) {
      insertNext();
      return;
    }
    elems.doneInserting();
    step = 0;
    runStep();
  }

  void matched(int idx, int r) {
    if (needMatched <= 0 || p2pRound[idx] != r)
      CkAbort("zc_post_migrate_bcast %s: unexpected match report from element %d round %d\n",
              scenName.c_str(), idx, r);
    needMatched--;
    maybeAdvance();
  }

  void moveAsked(int idx) {
    if (needAsked <= 0)
      CkAbort("zc_post_migrate_bcast %s: unexpected move report from element %d\n",
              scenName.c_str(), idx);
    needAsked--;
    maybeAdvance();
  }

  void got(int idx, int r, int pe, int postPe, int result) {
    const char *what = NULL;
    switch (result) {
      case rAddress: what = "received an address other than the element's posted buffer"; break;
      case rData: what = "found wrong data in the posted buffer"; break;
      case rPe: what = "ran on a PE other than the one its post entry method ran on (the element moved in between)"; break;
      case rNoPost: what = "ran without its post entry method, or a second time"; break;
    }
    if (what == NULL && outstanding.count({idx, r}) == 0)
      what = "ran a second time, or for a round that was not sent";
    if (what != NULL)
      CkAbort("zc_post_migrate_bcast %s: iteration %d, step \"%s\": the regular entry method "
              "of element %d round %d on PE %d (post entry method on PE %d) %s\n",
              scenName.c_str(), iter, stepName, idx, r, pe, postPe, what);
    outstanding.erase({idx, r});
    awaited.erase({idx, r});
    maybeAdvance();
  }

  // Post entry method reports of a broadcast
  void kind(int idx, int r, int pe, int k) {
    if (needKinds <= 0 || r != bcastRound)
      CkAbort("zc_post_migrate_bcast %s: unexpected post report from element %d round %d\n",
              scenName.c_str(), idx, r);
    if (k == kFirstMatched || k == kFirstInline) {
      firsts.push_back(idx);
      firstPe.push_back(pe);
    } else if (k == kMatched) {
      matchedElems.push_back(idx);
    }
    needKinds--;
    maybeAdvance();
  }

  void pinged(int idx, int pe, bool afterRegular) {
    if (needPings <= 0 || pingDest[idx] == -1)
      CkAbort("zc_post_migrate_bcast keep: unexpected kept-message report from element %d\n", idx);
    if (!afterRegular || pe != pingDest[idx])
      CkAbort("zc_post_migrate_bcast keep: iteration %d: the message sent to element %d while "
              "its move was held ran on PE %d %s the regular entry method; it must be kept "
              "and run on PE %d after it\n", iter, idx, pe,
              afterRegular ? "after" : "before", pingDest[idx]);
    pingDest[idx] = -1;
    needPings--;
    maybeAdvance();
  }

  void quiet() {
    needQuiet = 0;
    maybeAdvance();
  }

  void arrived(int idx, int pe) {
    if (scen == sRelay && needKinds > 0 && dest[idx] == -1) {
      // The report from the PE it moved to came before the one from the PE it left
      home[idx] = pe;
      arrivedEarly.insert(idx);
      return;
    }
    if (needArrivals <= 0 || dest[idx] != pe)
      CkAbort("zc_post_migrate_bcast %s: iteration %d, step \"%s\": element %d arrived on "
              "PE %d, expected PE %d\n", scenName.c_str(), iter, stepName, idx, pe, dest[idx]);
    home[idx] = pe;
    dest[idx] = -1;
    needArrivals--;
    maybeAdvance();
  }
};

Main *Main::self = NULL;

class Elem : public CBase_Elem {
  std::vector<char> bufs;  // slots of bufSize, after a pad
  int copy = 0;            // migrations so far: selects the pad
  // Rounds whose post entry method has run and whose regular entry method
  // has not: round -> (tag, PE of the post entry method)
  std::map<int, std::pair<int, int>> rounds;

  char *slot(int round) {
    return bufs.data() + (copy % padSteps) * padStep + (size_t)(round % slots) * bufSize;
  }

  void report(char *data, int n, int round) {
    int result = rOK, postPe = -1;
    auto it = rounds.find(round);
    if (it == rounds.end()) {
      result = rNoPost;
    } else {
      postPe = it->second.second;
      if (postPe != CkMyPe())
        result = rPe;
      else if (data != slot(round) || n != bufSize)
        result = rAddress;
      else  // read only this element's own buffer: a stale address may point at freed memory
        for (int i = 0; i < bufSize; i++)
          if (data[i] != pattern(round, i)) { result = rData; break; }
      rounds.erase(it);
    }
    mainProxy.got(thisIndex, round, CkMyPe(), postPe, result);
  }

public:
  Elem() : bufs((size_t)slots * bufSize + padSteps * padStep, 0) {
    mainProxy.created(thisIndex, CkMyPe());
  }
  Elem(CkMigrateMessage *m) {}

  void pup(PUP::er &p) {
    p | bufs;
    p | copy;
    p | rounds;
    if (p.isUnpacking()) copy++;
  }

  void ckJustMigrated() {
    CBase_Elem::ckJustMigrated();
    mainProxy.arrived(thisIndex, CkMyPe());
  }

  // Point-to-point: post entry method
  void ppost(char *&data, int n, int round, int mode, int toPe, CkNcpyBufferPost *ncpyPost) {
    if (mode == pKeep) {
      rounds[round] = {-1, CkMyPe()};
      data = slot(round);
      CkCallback cb(CkIndex_Elem::ping(NULL), thisProxy[thisIndex], true);
      // The move is held; a runtime that does not hold it destroys this copy here.
      ckMigrate(toPe);
      cb.send(CkDataMsg::buildNew(sizeof(int), &round));
      return;
    }
    const int tag = CkNewPostTag();
    rounds[round] = {tag, CkMyPe()};
    CkMatchBuffer(ncpyPost, 0, tag);
    mainProxy.matched(thisIndex, round);
  }

  // Point-to-point: regular entry method
  void ppost(char *data, int n, int round, int mode, int toPe) { report(data, n, round); }

  // Sent inline from the post entry method while the move was held.
  void ping(CkDataMsg *m) {
    const int round = *(int *)m->getData();
    delete m;
    mainProxy.pinged(thisIndex, CkMyPe(), rounds.count(round) == 0);
  }

  // Broadcast: post entry method
  void bpost(char *&data, int n, int round, int mode, int mover, int moverDest,
             CkNcpyBufferPost *ncpyPost) {
    int firstPe = -1;
    const bool first = (mode == mFirstMatches || mode == mRelay) && firstOfProcess(round, firstPe);
    const bool match = mode == mAsyncMove || (mode == mFirstMatches && first) ||
                       (mode == mRelay && firstPe != CkMyPe());
    if (match) {
      const int tag = CkNewPostTag();
      rounds[round] = {tag, CkMyPe()};
      CkMatchBuffer(ncpyPost, 0, tag);
    } else {
      rounds[round] = {-1, CkMyPe()};
      data = slot(round);
    }
    if (mode == mFirstMatches && first)
      mainProxy.kind(thisIndex, round, CkMyPe(), kFirstMatched);
    if (mode == mRelay)
      mainProxy.kind(thisIndex, round, CkMyPe(), first ? kFirstInline : match ? kMatched : kInline);
    if (mode == mAsyncMove) thisProxy[thisIndex].postNow(round);
    // Last: a runtime that does not hold the move destroys this copy here.
    if (mode == mAsyncMove || (mode == mRelay && first))
      ckMigrate((CkMyPe() + 1) % CkNumPes());
  }

  // Broadcast: regular entry method
  void bpost(char *data, int n, int round, int mode, int mover, int moverDest) {
    report(data, n, round);
    if (thisIndex == mover) migrateMe(moverDest);
  }

  // relay: this element's move is held for a broadcast that waits for the
  // targets, on the other PEs of its process, to post.
  void relay(int round, const std::vector<int> &targets) {
    if (!targets.empty() && !ckLocRec()->postMoveHeld())
      CkAbort("zc_post_migrate_bcast relay: element %d on PE %d is not holding its move while "
              "%d elements of its process have not posted\n", thisIndex, CkMyPe(),
              (int)targets.size());
    for (int t : targets) thisProxy[t].postNow(round);
  }

  void insertPeer(int idx) { thisProxy[idx].insert(CkMyPe()); }

  void postNow(int round) {
    auto it = rounds.find(round);
    if (it == rounds.end())
      CkAbort("zc_post_migrate_bcast: element %d on PE %d asked to post round %d, which it "
              "has not matched\n", thisIndex, CkMyPe(), round);
    if (it->second.second != CkMyPe())
      CkAbort("zc_post_migrate_bcast: element %d moved from PE %d to PE %d with the transfer "
              "of round %d outstanding (matched, not yet posted)\n",
              thisIndex, it->second.second, CkMyPe(), round);
    CkPostBuffer(slot(round), (size_t)bufSize, it->second.first);
  }

  // now: decide the move in this entry method (ckMigrate), as a balancer's
  // order does; otherwise through a message (migrateMe).
  void moveTo(int pe, bool now) {
    mainProxy.moveAsked(thisIndex);
    if (now) ckMigrate(pe);  // last: without a hold this copy is destroyed here
    else migrateMe(pe);
  }
};

#include "zc_post_migrate_bcast.def.h"
