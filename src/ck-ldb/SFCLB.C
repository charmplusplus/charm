// SFCLB: the balancer's messages and phases; doc/internals/sfc-lb.md
// describes the protocol. Builds on the SFC strategies of the load-balancing
// simulator (tests/charm++/load_balancing/lbsim), to whose development
// Kavitha Chandrasekar, Maya Taylor, Advait Tahilyani, Sowmya and Aditya
// Bhosale contributed, and on histogram sort with sampling (Harsh, Kale and
// Solomonik, SPAA 2019).

#include "SFCLB.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

#include "LBDatabase.h"
#include "LBObj.h"
#include "SFCKey.h"
#include "ck.h"

namespace {

// The collectives of a step, in the order they run.
enum
{
  kBox = 0,     // bounding box, total load and object count, key kinds, sync bit
  kProbes = 1,  // probes of a histogram round
  kHist = 2,    // the load and count below each probe
  kPairs = 3    // (process, chunk, objects) overlaps, for the relabel
};

struct BoxPart
{
  double lo[3], hi[3];
  double load, objs;
  double keyObjs, posObjs, idxObjs;
  int sync;
};

struct StartInfo
{
  BoxPart box;
  std::vector<char> avail;  // empty: every PE available
  void pup(PUP::er& p)
  {
    p((char*)&box, sizeof(box));
    p | avail;
  }
};

struct SfcPair
{
  int proc, chunk;
  double count;
};

struct RoundState
{
  int round;
  int done;
  double lambda;  // load between two probes of the next round
  std::vector<SFCLB::Target> targets;
  void pup(PUP::er& p)
  {
    p | round;
    p | done;
    p | lambda;
    p | targets;
  }
};

struct Labels
{
  std::vector<int> label;   // the process of each chunk
  std::vector<int> expect;  // per process: the token messages it receives
  void pup(PUP::er& p)
  {
    p | label;
    p | expect;
  }
};

template <class T>
std::vector<char> packBlob(T& t)
{
  PUP::sizer s;
  s | t;
  std::vector<char> b(s.size());
  PUP::toMem m(b.data());
  m | t;
  return b;
}

template <class T>
void unpackBlob(const std::vector<char>& b, T& t)
{
  PUP::fromMem m(b.data());
  m | t;
}

bool lessObj(const SfcPoint& a, const SfcPoint& b) { return a < b; }

// A part (a chunk of the curve, or a PE range of a chunk) and an owner (a
// process, or a PE of the process): the part's objects the owner holds.
struct Overlap
{
  int owner, part;
  double count;
};

// Gives each part an owner, as lbsimRelabel does: heaviest overlap first (then
// lower owner, then lower part), a part goes to a free owner of its default
// owner's class; a part left over keeps its default owner if that one is
// free, else takes the lowest free owner of the class. Only default owners
// own a part, each is the default of one part, and sameClass is an
// equivalence, so every class has as many owners as parts.
std::vector<int> relabelGreedy(const std::vector<int>& defaultOwner, int numOwners,
                               std::vector<Overlap> overlaps,
                               const std::function<bool(int, int)>& sameClass)
{
  const int n = (int)defaultOwner.size();
  std::vector<char> canOwn(numOwners, 0), taken(numOwners, 0);
  for (int o : defaultOwner) canOwn[o] = 1;
  std::sort(overlaps.begin(), overlaps.end(), [](const Overlap& a, const Overlap& b) {
    if (a.count != b.count) return a.count > b.count;
    if (a.owner != b.owner) return a.owner < b.owner;
    return a.part < b.part;
  });
  std::vector<int> owner(n, -1);
  for (const Overlap& v : overlaps)
    if (owner[v.part] < 0 && canOwn[v.owner] && !taken[v.owner] &&
        sameClass(v.owner, defaultOwner[v.part]))
    {
      owner[v.part] = v.owner;
      taken[v.owner] = 1;
    }
  for (int p = 0; p < n; p++)
  {
    if (owner[p] >= 0) continue;
    int pick = taken[defaultOwner[p]] ? -1 : defaultOwner[p];
    for (int o = 0; o < numOwners && pick < 0; o++)
      if (canOwn[o] && !taken[o] && sameClass(o, defaultOwner[p])) pick = o;
    CkAssert(pick >= 0);
    owner[p] = pick;
    taken[pick] = 1;
  }
  return owner;
}

}  // namespace

PUPbytes(BoxPart)
PUPbytes(SfcPair)
PUPbytes(SFCLB::Target)

// The options, read once per process in lbinit (an initnode call, which runs
// before the runtime checks argv for options nothing parsed).
static int sfcSamples = 4;           // +LBSFCSamples: round-1 probes per process
static double sfcTolerance = 0.005;  // +LBSFCTolerance: a share of the mean process load
static int sfcRounds = 4;            // +LBSFCRounds: most histogram rounds per step

static void lbinit()
{
  LBRegisterBalancer<SFCLB>("SFCLB",
                            "Cuts the space-filling-curve order of the objects into one range "
                            "per process, then per PE");
  char** argv = CkGetArgv();
  CmiGetArgIntDesc(argv, "+LBSFCSamples", &sfcSamples,
                   "SFCLB: initial probes each process contributes (default 4)");
  CmiGetArgDoubleDesc(argv, "+LBSFCTolerance", &sfcTolerance,
                      "SFCLB: a splitter is accepted within this share of the mean process "
                      "load of its target (default 0.005)");
  CmiGetArgIntDesc(argv, "+LBSFCRounds", &sfcRounds,
                   "SFCLB: the most histogram rounds of a step (default 4)");
  if (sfcSamples < 1 || sfcRounds < 1 || !(sfcTolerance >= 0.0))
    CmiAbort("SFCLB: +LBSFCSamples and +LBSFCRounds take 1 or more, +LBSFCTolerance 0 or more\n");
}

// The place on the curve of a migratable object: the key its element gave
// (lbSfcKey), else the position it gave (lbPosition), both read from its
// record in the statistics; else its array index, when it has 1 to 3 integer
// dimensions. -1 when the array index is needed and the object has left this
// PE since its statistics were read.
static int sfcSourceOf(LBManager* lbmgr, const LDObjData& od, uint64_t& key, double pos[3])
{
  key = 0;
  pos[0] = pos[1] = pos[2] = 0.0;
  if (od.getSfcKey(key)) return kSfcKey;
  float p[3];
  if (od.getPosition(p))
  {
    for (int a = 0; a < 3; a++) pos[a] = p[a];
    return kSfcPosition;
  }
  LDObjHandle h = od.handle;
  LBObj* obj = lbmgr->getLBDB()->LbObj(h);
  if (obj == nullptr || obj->GetLDObjHandle().id != h.id) return -1;
  CkLocRec* rec = (CkLocRec*)obj->getLocalUserData();
  if (rec == nullptr) return kSfcNone;
  const CkArrayIndex& idx = rec->getIndex();
  if (idx.dimension < 1 || idx.dimension > 3 || idx.nInts != idx.dimension) return kSfcNone;
  for (int a = 0; a < idx.dimension; a++) pos[a] = idx.data()[a];
  return kSfcIndex;
}

SFCLB::SFCLB(const CkLBOptions& opt) : CBase_SFCLB(opt) { initState(); }

// Sets nothing: seqno, lbmgr, the start handle and lbname come from the base
// classes' pups, which run after it, so initState runs from pup.
SFCLB::SFCLB(CkMigrateMessage* m) : CBase_SFCLB(m) {}

// The unpack at a restart sets what the constructor sets: no step is in
// flight at a checkpoint.
void SFCLB::pup(PUP::er& p)
{
  if (p.isUnpacking()) initState();
}

// The name, the layout and the counters, at construction and restart. The
// position and key slots are claimed here too, on every PE before its first
// statistics collection; a restart starts with no claims. The claims are
// idempotent.
void SFCLB::initState()
{
  LBRegisterObjPosition();
  LBRegisterObjSfcKey();
  lbname = "SFCLB";
  myProc = CkMyNode();
  numProcs = CkNumNodes();
  procRoot = CkNodeFirst(myProc);
  procSize = CkNodeSize(myProc);
  t0 = 0.0;
  stepNo = -1;
  statsReceived = 0;
  rootSync = stepSync = 0;
  unitLoads = false;
  totalLoad = totalObjs = 0.0;
  round = 0;
  seqNo = 0;
  tokenMsgs = tokenMsgsExpected = placementMsgs = placementMsgsExpected = 0;
  labelsKnown = cutDone = false;
  crossOut = crossIn = withinMoves = subRelabels = 0;
  collectives = probesTotal = chunkRelabels = tokenMsgsTotal = 0;
  downBytes = crossObjs = maxBoundErr = 0.0;
}

// ---- every PE: its objects to its root ----------------------------------------

void SFCLB::Strategy(const DistBaseLB::LDStats* const stats)
{
  t0 = CkWallTimer();
  double fixed = 0.0;
  int fixedN = 0;
  std::vector<SfcObj> mine;
  mine.reserve(stats->objData.size());
  for (const LDObjData& od : stats->objData)
  {
    if (!od.migratable)
    {
      fixed += od.wallTime;
      fixedN++;
      continue;
    }
    SfcObj o;
    o.handle = od.handle;
    o.load = od.wallTime;
    o.source = sfcSourceOf(lbmgr, od, o.key, o.pos);
    if (o.source < 0) continue;
    if (o.source == kSfcNone)
      CkAbort("SFCLB: migratable object %llu of collection %d on PE %d has no place on the "
              "space-filling curve. Give its class lbSfcKey (an application key) or lbPosition "
              "(a position), or use an array index of 1 to 3 integer dimensions [combo M115]\n",
              (unsigned long long)od.objID(), od.omID().id.idx, CkMyPe());
    mine.push_back(o);
  }
  thisProxy[procRoot].ReceiveStats(step(), CkMyPe(), LBManager::stepSyncBit() ? 1 : 0, fixed,
                                   fixedN, mine);
}

void SFCLB::ReceiveStats(int stp, int pe, int syncBit, double fl, int fc,
                         std::vector<SfcObj> objsIn)
{
  if (statsReceived == 0)
  {
    statsByRank.assign(procSize, std::vector<SfcObj>());
    fixedLoad.assign(procSize, 0.0);
    fixedCount.assign(procSize, 0);
    rootSync = 0;
    stepNo = stp;
  }
  CkAssert(stp == stepNo);
  const int r = pe - procRoot;
  CkAssert(r >= 0 && r < procSize);
  statsByRank[r] = std::move(objsIn);
  fixedLoad[r] = fl;
  fixedCount[r] = fc;
  rootSync |= syncBit;
  if (++statsReceived < procSize) return;
  statsReceived = 0;
  startStep();
}

// ---- root: the collectives over the tree of roots ------------------------------
// Process k's root is the parent of the roots of processes 2k+1 and 2k+2. A
// collective goes up the tree, combined at each root, and its result comes
// back down from PE 0.

int SFCLB::numChildren() const
{
  return (2 * myProc + 1 < numProcs ? 1 : 0) + (2 * myProc + 2 < numProcs ? 1 : 0);
}

void SFCLB::contributeUp(int kind, std::vector<char> data)
{
  const int seq = seqNo++;
  Pending& p = pending[std::make_pair(stepNo, seq)];
  p.kind = kind;
  p.parts.push_back(std::move(data));
  p.got++;
  tryUp(stepNo, seq);
}

void SFCLB::treeUp(int stp, int seq, int kind, std::vector<char> data)
{
  Pending& p = pending[std::make_pair(stp, seq)];
  p.kind = kind;
  p.parts.push_back(std::move(data));
  p.got++;
  tryUp(stp, seq);
}

static std::vector<char> combineParts(int kind, const std::vector<std::vector<char>>& parts)
{
  if (parts.size() == 1) return parts[0];
  switch (kind)
  {
    case kBox:
    {
      BoxPart acc;
      unpackBlob(parts[0], acc);
      for (size_t i = 1; i < parts.size(); i++)
      {
        BoxPart b;
        unpackBlob(parts[i], b);
        for (int a = 0; a < 3; a++)
        {
          acc.lo[a] = std::min(acc.lo[a], b.lo[a]);
          acc.hi[a] = std::max(acc.hi[a], b.hi[a]);
        }
        acc.load += b.load;
        acc.objs += b.objs;
        acc.keyObjs += b.keyObjs;
        acc.posObjs += b.posObjs;
        acc.idxObjs += b.idxObjs;
        acc.sync |= b.sync;
      }
      return packBlob(acc);
    }
    case kProbes:
    {
      std::vector<SfcPoint> acc;
      for (const std::vector<char>& b : parts)
      {
        std::vector<SfcPoint> v;
        unpackBlob(b, v);
        acc.insert(acc.end(), v.begin(), v.end());
      }
      return packBlob(acc);
    }
    case kHist:
    {
      std::vector<double> acc;
      unpackBlob(parts[0], acc);
      for (size_t i = 1; i < parts.size(); i++)
      {
        std::vector<double> v;
        unpackBlob(parts[i], v);
        CkAssert(v.size() == acc.size());
        for (size_t j = 0; j < v.size(); j++) acc[j] += v[j];
      }
      return packBlob(acc);
    }
    case kPairs:
    {
      std::vector<SfcPair> acc;
      for (const std::vector<char>& b : parts)
      {
        std::vector<SfcPair> v;
        unpackBlob(b, v);
        acc.insert(acc.end(), v.begin(), v.end());
      }
      return packBlob(acc);
    }
  }
  CkAbort("SFCLB: unknown collective %d\n", kind);
  return std::vector<char>();
}

void SFCLB::tryUp(int stp, int seq)
{
  auto it = pending.find(std::make_pair(stp, seq));
  if (it->second.got < numChildren() + 1) return;
  Pending p = std::move(it->second);
  pending.erase(it);
  if (myProc == 0)
  {
    complete(seq, p.kind, p.parts);
    return;
  }
  thisProxy[rootOf((myProc - 1) / 2)].treeUp(stp, seq, p.kind, combineParts(p.kind, p.parts));
}

void SFCLB::treeDown(int stp, int seq, int kind, std::vector<char> data)
{
  CkAssert(stp == stepNo);
  for (int c = 2 * myProc + 1; c <= 2 * myProc + 2 && c < numProcs; c++)
    thisProxy[rootOf(c)].treeDown(stp, seq, kind, data);
  onDown(seq, kind, data);
}

// PE 0: a collective is complete; its result goes down the tree.
void SFCLB::complete(int seq, int kind, const std::vector<std::vector<char>>& parts)
{
  std::vector<char> all = combineParts(kind, parts);
  std::vector<char> down;
  switch (kind)
  {
    case kBox:
    {
      StartInfo s;
      unpackBlob(all, s.box);
      if (s.box.keyObjs > 0 && s.box.posObjs + s.box.idxObjs > 0)
        CkAbort("SFCLB: %.0f migratable object(s) give an application key (lbSfcKey) and %.0f "
                "a position (lbPosition or an array index), and the two cannot be ordered on one "
                "curve. Give every migratable object lbSfcKey, or none of them [combo M115]\n",
                s.box.keyObjs, s.box.posObjs + s.box.idxObjs);
      lbmgr->get_avail_vector(s.avail);
      s.avail.resize(CkNumPes());
      if (std::count(s.avail.begin(), s.avail.end(), 0) == 0) s.avail.clear();
      down = packBlob(s);
      break;
    }
    case kProbes:
    {
      std::vector<SfcPoint> v;
      unpackBlob(all, v);
      std::sort(v.begin(), v.end(), lessObj);
      std::vector<SfcPoint> fresh;
      for (const SfcPoint& p : v)
      {
        if (!fresh.empty() && fresh.back() == p)
        {
          fresh.back().flags |= p.flags;
          continue;
        }
        auto k = std::lower_bound(known.begin(), known.end(), p,
                                  [](const Known& a, const SfcPoint& b) { return a.p < b; });
        if (k != known.end() && k->p == p) continue;
        fresh.push_back(p);
      }
      probesTotal += (int)fresh.size();
      down = packBlob(fresh);
      break;
    }
    case kHist:
    {
      // The round's probes are the last probes collective's result, kept by
      // every root in roundProbes.
      std::vector<double> h;
      unpackBlob(all, h);
      CkAssert(h.size() == 2 * roundProbes.size());
      std::vector<Known> fresh(roundProbes.size());
      for (size_t i = 0; i < roundProbes.size(); i++)
        fresh[i] = Known{roundProbes[i], h[2 * i], h[2 * i + 1]};
      std::vector<Known> merged;
      merged.reserve(known.size() + fresh.size());
      std::merge(known.begin(), known.end(), fresh.begin(), fresh.end(), std::back_inserter(merged),
                 [](const Known& a, const Known& b) { return a.p < b.p; });
      known.swap(merged);
      round++;
      RoundState rs;
      rs.round = round;
      computeTargets(round >= sfcRounds, rs.lambda);
      rs.done = 1;
      for (const Target& t : tstate)
        if (!t.resolved) rs.done = 0;
      if (rs.done)
      {
        // Bounds in curve order; one accepted within the tolerance can fall
        // before the previous target's.
        for (size_t k = 1; k < tstate.size(); k++)
          if (sfcBoundLess(tstate[k].bound, tstate[k - 1].bound))
          {
            tstate[k].bound = tstate[k - 1].bound;
            tstate[k].boundPre = tstate[k - 1].boundPre;
          }
        const double mean = totalLoad / eligible.size();
        maxBoundErr = 0.0;
        for (const Target& t : tstate)
          if (mean > 0) maxBoundErr = std::max(maxBoundErr, std::fabs(t.boundPre - t.t) / mean);
      }
      rs.targets = tstate;
      down = packBlob(rs);
      break;
    }
    case kPairs:
    {
      std::vector<SfcPair> pairs;
      unpackBlob(all, pairs);
      const int C = (int)eligible.size();
      // Chunks to processes, between processes of equal shares.
      Labels lb;
      std::vector<Overlap> ovs;
      for (const SfcPair& p : pairs) ovs.push_back(Overlap{p.proc, p.chunk, p.count});
      lb.label = relabelGreedy(eligible, numProcs, ovs,
                               [&](int a, int b) { return share[a] == share[b]; });
      chunkRelabels = 0;
      for (int c = 0; c < C; c++)
        if (lb.label[c] != eligible[c]) chunkRelabels++;
      // Token messages: one from each process to each other process that
      // takes some of its objects.
      lb.expect.assign(numProcs, 0);
      std::vector<std::pair<int, int>> links;
      crossObjs = 0;
      for (const SfcPair& p : pairs)
      {
        const int q = lb.label[p.chunk];
        if (q == p.proc) continue;
        links.push_back(std::make_pair(q, p.proc));
        crossObjs += p.count;
      }
      std::sort(links.begin(), links.end());
      links.erase(std::unique(links.begin(), links.end()), links.end());
      for (const auto& l : links) lb.expect[l.first]++;
      tokenMsgsTotal = (int)links.size();
      down = packBlob(lb);
      break;
    }
  }
  collectives++;
  downBytes += (double)down.size() * (numProcs - 1);
  treeDown(stepNo, seq, kind, down);
}

// ---- root: the step ------------------------------------------------------------

// Every PE's objects are in: this process's part of the bounding box.
void SFCLB::startStep()
{
  seqNo = 0;
  round = 0;
  objs.clear();
  prefix.clear();
  tokensIn.clear();
  tokenMsgs = tokenMsgsExpected = placementMsgs = placementMsgsExpected = 0;
  labelsKnown = cutDone = false;
  ordersByRank.assign(procSize, std::vector<SfcMove>());
  arrivalsByRank.assign(procSize, 0);
  crossOut = crossIn = withinMoves = subRelabels = 0;
  if (myProc == 0)
  {
    known.clear();
    tstate.clear();
    collectives = probesTotal = chunkRelabels = tokenMsgsTotal = 0;
    downBytes = crossObjs = maxBoundErr = 0.0;
  }
  BoxPart b;
  for (int a = 0; a < 3; a++)
  {
    b.lo[a] = std::numeric_limits<double>::infinity();
    b.hi[a] = -std::numeric_limits<double>::infinity();
  }
  b.load = b.objs = b.keyObjs = b.posObjs = b.idxObjs = 0.0;
  b.sync = rootSync;
  for (const std::vector<SfcObj>& v : statsByRank)
    for (const SfcObj& o : v)
    {
      b.load += o.load;
      b.objs += 1;
      if (o.source == kSfcKey)
      {
        b.keyObjs += 1;
        continue;
      }
      (o.source == kSfcPosition ? b.posObjs : b.idxObjs) += 1;
      for (int a = 0; a < 3; a++)
      {
        b.lo[a] = std::min(b.lo[a], o.pos[a]);
        b.hi[a] = std::max(b.hi[a], o.pos[a]);
      }
    }
  contributeUp(kBox, packBlob(b));
}

void SFCLB::onDown(int seq, int kind, std::vector<char>& data)
{
  switch (kind)
  {
    case kBox:
    {
      StartInfo s;
      unpackBlob(data, s);
      stepSync = s.box.sync;
      avail = s.avail;
      totalObjs = s.box.objs;
      totalLoad = s.box.load;
      sourceCount[0] = s.box.keyObjs;
      sourceCount[1] = s.box.posObjs;
      sourceCount[2] = s.box.idxObjs;
      unitLoads = !(totalLoad > 0.0);
      if (unitLoads) totalLoad = totalObjs;
      // The keys, from the global bounding box of the positions.
      sfckey::Frame frame;
      if (s.box.posObjs + s.box.idxObjs > 0) frame = sfckey::Frame(s.box.lo, s.box.hi);
      for (int r = 0; r < procSize; r++)
        for (const SfcObj& o : statsByRank[r])
        {
          LocalObj lo;
          lo.pt.key = o.source == kSfcKey ? o.key : frame.key(o.pos);
          lo.pt.id = o.handle.objID();
          lo.pt.om = o.handle.omID().id.idx;
          lo.pt.flags = 0;
          lo.pt.load = unitLoads ? 1.0 : o.load;
          lo.handle = o.handle;
          lo.pe = procRoot + r;
          lo.chunk = -1;
          objs.push_back(lo);
        }
      statsByRank.clear();
      std::sort(objs.begin(), objs.end(),
                [](const LocalObj& a, const LocalObj& b) { return a.pt < b.pt; });
      prefix.assign(objs.size() + 1, 0.0);
      for (size_t i = 0; i < objs.size(); i++) prefix[i + 1] = prefix[i] + objs[i].pt.load;
      // One chunk per process with an available PE, its share the number of
      // its available PEs, in process order.
      share.assign(numProcs, 0);
      if (avail.empty())
        for (int q = 0; q < numProcs; q++) share[q] = CkNodeSize(q);
      else
        for (int pe = 0; pe < CkNumPes(); pe++)
          if (avail[pe]) share[CkNodeOf(pe)]++;
      eligible.clear();
      int S = 0;
      for (int q = 0; q < numProcs; q++)
        if (share[q] > 0)
        {
          eligible.push_back(q);
          S += share[q];
        }
      const int C = (int)eligible.size();
      targets.clear();
      int before = 0;
      for (int c = 1; c < C; c++)
      {
        before += share[eligible[c - 1]];
        targets.push_back(totalLoad * before / S);
      }
      if (myProc == 0)
      {
        tstate.assign(targets.size(), Target());
        for (size_t k = 0; k < targets.size(); k++)
        {
          tstate[k].t = targets[k];
          tstate[k].resolved = 0;
        }
      }
      if (C <= 1 || totalObjs == 0)
      {
        SfcBound end;
        end.p = sfcEndPoint();
        end.after = 1;
        bounds.assign(targets.size(), end);
        sendPairs();
      }
      else
        sendInitialProbes();
      break;
    }
    case kProbes:
    {
      unpackBlob(data, roundProbes);
      std::vector<double> h(2 * roundProbes.size());
      for (size_t i = 0; i < roundProbes.size(); i++)
      {
        const size_t idx =
            std::lower_bound(objs.begin(), objs.end(), roundProbes[i],
                             [](const LocalObj& a, const SfcPoint& b) { return a.pt < b; }) -
            objs.begin();
        h[2 * i] = prefix[idx];
        h[2 * i + 1] = (double)idx;
      }
      contributeUp(kHist, packBlob(h));
      break;
    }
    case kHist:
    {
      RoundState rs;
      unpackBlob(data, rs);
      round = rs.round;
      if (rs.done)
      {
        bounds.resize(rs.targets.size());
        for (size_t k = 0; k < rs.targets.size(); k++) bounds[k] = rs.targets[k].bound;
        sendPairs();
      }
      else
        sendRoundProbes(rs.targets, rs.lambda);
      break;
    }
    case kPairs:
    {
      Labels lb;
      unpackBlob(data, lb);
      label = lb.label;
      afterLabels(lb.expect);
      break;
    }
  }
}

// Where this root's samples fall within each sampling interval, as a fraction
// of it: (myProc + 1/2) / numProcs, a different place on every root. The same
// place on every root would put the probes of roots whose objects interleave
// along the curve into s clusters (doc/internals/sfc-lb.md, "New probes").
static double samplePhase(int myProc, int numProcs) { return (myProc + 0.5) / numProcs; }

// Round 1: the first object of this process's order, which is where its range
// starts if the objects already lie along the curve, and s objects at this
// process's load quantiles, (i + phase) / s.
void SFCLB::sendInitialProbes()
{
  std::vector<SfcPoint> pts;
  const size_t n = objs.size();
  if (n > 0)
  {
    SfcPoint f = objs[0].pt;
    f.flags = kSfcBoundaryProbe;
    pts.push_back(f);
    const int s = sfcSamples;
    const double L = prefix[n];
    const double phase = samplePhase(myProc, numProcs);
    size_t k = 0;
    for (int i = 0; i < s; i++)
    {
      if (L > 0)
      {
        const double t = (i + phase) / s * L;
        while (k + 1 < n && prefix[k + 1] < t) k++;
      }
      else
        k = std::min(n - 1, (size_t)((i + phase) / s * n));
      pts.push_back(objs[k].pt);
    }
  }
  contributeUp(kProbes, packBlob(pts));
}

// Later rounds. A bracket whose objects are all on this process: its exact
// splitter and the object before it. Other brackets: one probe every lambda of
// load, over this process's objects in them (sampling in proportion to the
// bracket's load, as in the paper), the first at phase x lambda.
void SFCLB::sendRoundProbes(const std::vector<Target>& ts, double lambda)
{
  std::vector<SfcPoint> pts;
  std::vector<std::pair<size_t, size_t>> sampled;
  auto cmpLo = [](const SfcPoint& a, const LocalObj& b) { return a < b.pt; };
  auto cmpHi = [](const LocalObj& a, const SfcPoint& b) { return a.pt < b; };
  for (const Target& t : ts)
  {
    if (t.resolved) continue;
    const size_t b =
        t.hasLo ? std::upper_bound(objs.begin(), objs.end(), t.lo, cmpLo) - objs.begin() : 0;
    const size_t e = t.hasHi ? std::lower_bound(objs.begin(), objs.end(), t.hi, cmpHi) - objs.begin()
                             : objs.size();
    if (b >= e) continue;
    if ((double)(e - b) == t.cntHi - t.cntLoEnd)
    {
      // Every object of the bracket is here: global prefix = loEnd + local.
      size_t pick = e - 1;
      for (size_t i = b; i < e; i++)
        if (t.loEnd + (prefix[i] - prefix[b]) + 0.5 * objs[i].pt.load >= t.t)
        {
          pick = i;
          break;
        }
      pts.push_back(objs[pick].pt);
      if (pick > b) pts.push_back(objs[pick - 1].pt);
    }
    else
      sampled.push_back(std::make_pair(b, e));
  }
  std::sort(sampled.begin(), sampled.end());
  sampled.erase(std::unique(sampled.begin(), sampled.end()), sampled.end());
  if (lambda > 0)
  {
    double cum = 0.0, next = samplePhase(myProc, numProcs) * lambda;
    for (const auto& r : sampled)
      for (size_t i = r.first; i < r.second; i++)
      {
        const double end = cum + objs[i].pt.load;
        if (next < end)
        {
          pts.push_back(objs[i].pt);
          while (next < end) next += lambda;
        }
        cum = end;
      }
  }
  contributeUp(kProbes, packBlob(pts));
}

// PE 0: the state of every target after a histogram round. A target is
// settled by, in order: a probe that starts a process's range now, within
// the tolerance; an empty bracket (the exact split); any probe within the
// tolerance; at the last round, the closer side of its bracket.
void SFCLB::computeTargets(bool final, double& lambda)
{
  const double mean = totalLoad / eligible.size();
  const double tolAbs = sfcTolerance * mean;
  lambda = 0.0;
  const Target* prev = nullptr;
  auto settle = [](Target& t, const SfcPoint& p, int after, double pre) {
    t.resolved = 1;
    t.bound.p = p;
    t.bound.after = after;
    t.boundPre = pre;
  };
  for (Target& t : tstate)
  {
    if (t.resolved) continue;
    const double T = t.t;
    auto it = std::partition_point(known.begin(), known.end(), [&](const Known& k) {
      return k.pre + 0.5 * k.p.load < T;
    });
    t.hasLo = it != known.begin();
    t.hasHi = it != known.end();
    // known holds every root's first object from round 1 on.
    CkAssert(t.hasLo || t.hasHi);
    if (t.hasLo)
    {
      const Known& lo = *(it - 1);
      t.lo = lo.p;
      t.loEnd = lo.pre + lo.p.load;
      t.cntLoEnd = lo.cnt + 1;
    }
    else
      t.loEnd = t.cntLoEnd = 0.0;
    if (t.hasHi)
    {
      t.hi = it->p;
      t.hiPre = it->pre;
      t.cntHi = it->cnt;
    }
    else
    {
      t.hiPre = totalLoad;
      t.cntHi = totalObjs;
    }
    // Probes whose own start is within the tolerance (a bound before them).
    auto b1 = std::lower_bound(known.begin(), known.end(), T - tolAbs,
                               [](const Known& k, double v) { return k.pre < v; });
    auto e1 = std::upper_bound(known.begin(), known.end(), T + tolAbs,
                               [](double v, const Known& k) { return v < k.pre; });
    const Known* best = nullptr;
    for (auto k = b1; k != e1; ++k)
      if ((k->p.flags & kSfcBoundaryProbe) &&
          (best == nullptr || std::fabs(k->pre - T) < std::fabs(best->pre - T)))
        best = &*k;
    if (best)
    {
      settle(t, best->p, 0, best->pre);
      continue;
    }
    if (t.cntHi - t.cntLoEnd <= 0 || !(t.hiPre - t.loEnd > 0))
    {
      if (t.hasHi)
        settle(t, t.hi, 0, t.hiPre);
      else
        settle(t, t.lo, 1, t.loEnd);
      continue;
    }
    // Any probe within the tolerance: a bound before it, or after it.
    double bestErr = std::numeric_limits<double>::infinity();
    SfcPoint bp;
    int bAfter = 0;
    double bPre = 0.0;
    for (auto k = b1; k != e1; ++k)
      if (std::fabs(k->pre - T) < bestErr)
      {
        bestErr = std::fabs(k->pre - T);
        bp = k->p;
        bAfter = 0;
        bPre = k->pre;
      }
    auto b2 = std::partition_point(known.begin(), known.end(), [&](const Known& k) {
      return k.pre + k.p.load < T - tolAbs;
    });
    for (auto k = b2; k != known.end() && k->pre + k->p.load <= T + tolAbs; ++k)
      if (std::fabs(k->pre + k->p.load - T) < bestErr)
      {
        bestErr = std::fabs(k->pre + k->p.load - T);
        bp = k->p;
        bAfter = 1;
        bPre = k->pre + k->p.load;
      }
    if (bestErr <= tolAbs)
    {
      settle(t, bp, bAfter, bPre);
      continue;
    }
    if (final)
    {
      if (t.hasHi && (!t.hasLo || std::fabs(t.hiPre - T) <= std::fabs(t.loEnd - T)))
        settle(t, t.hi, 0, t.hiPre);
      else
        settle(t, t.lo, 1, t.loEnd);
      continue;
    }
    // Still open; brackets of neighbouring targets can be the same one.
    const bool same = prev != nullptr && prev->hasLo == t.hasLo && prev->hasHi == t.hasHi &&
                      (!t.hasLo || prev->lo == t.lo) && (!t.hasHi || prev->hi == t.hi);
    if (!same) lambda += t.hiPre - t.loEnd;
    prev = &t;
  }
  lambda /= (double)sfcSamples * numProcs;
}

// The splitters are known: each object's chunk, and this process's overlap
// with each chunk.
void SFCLB::sendPairs()
{
  std::vector<int> count(bounds.size() + 1, 0);
  for (LocalObj& o : objs)
  {
    o.chunk = (int)(std::partition_point(bounds.begin(), bounds.end(),
                                         [&](const SfcBound& b) { return sfcAtOrAbove(o.pt, b); }) -
                    bounds.begin());
    count[o.chunk]++;
  }
  std::vector<SfcPair> pairs;
  for (size_t c = 0; c < count.size(); c++)
    if (count[c] > 0) pairs.push_back(SfcPair{myProc, (int)c, (double)count[c]});
  contributeUp(kPairs, packBlob(pairs));
}

// The chunks' processes are known: the objects that leave this process go to
// the root of the process that takes them.
void SFCLB::afterLabels(const std::vector<int>& expect)
{
  labelsKnown = true;
  tokenMsgsExpected = expect[myProc];
  std::map<int, std::vector<SfcToken>> out;
  for (const LocalObj& o : objs)
  {
    const int q = label[o.chunk];
    if (q == myProc) continue;
    out[q].push_back(SfcToken{o.pt, o.handle, o.pe});
  }
  placementMsgsExpected = (int)out.size();
  for (auto& kv : out)
  {
    crossOut += (int)kv.second.size();
    thisProxy[rootOf(kv.first)].ReceiveTokens(stepNo, myProc, kv.second);
  }
  maybeCut();
}

void SFCLB::ReceiveTokens(int stp, int fromProc, std::vector<SfcToken> tokens)
{
  CkAssert(stp == stepNo);
  tokensIn.insert(tokensIn.end(), tokens.begin(), tokens.end());
  tokenMsgs++;
  maybeCut();
}

void SFCLB::maybeCut()
{
  if (labelsKnown && !cutDone && tokenMsgs == tokenMsgsExpected) cut();
}

// Every object of this process's chunk is known here: cut it along the curve
// into one range per available PE, of equal load with each PE's fixed load,
// and give each range to the PE that holds most of it among the PEs of the
// same share.
void SFCLB::cut()
{
  struct Item
  {
    SfcPoint pt;
    LDObjHandle handle;
    int pe;
  };
  std::vector<Item> items;
  for (const LocalObj& o : objs)
    if (label[o.chunk] == myProc) items.push_back(Item{o.pt, o.handle, o.pe});
  for (const SfcToken& t : tokensIn) items.push_back(Item{t.pt, t.handle, t.pe});
  std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.pt < b.pt; });
  crossIn = (int)tokensIn.size();

  std::vector<int> ranks;  // the available PEs of this process
  for (int r = 0; r < procSize; r++)
    if (avail.empty() || avail[procRoot + r]) ranks.push_back(r);
  const int m = (int)ranks.size();
  CkAssert(m > 0 || items.empty());

  std::map<int, std::vector<SfcMove>> placements;  // by the process an object comes from
  if (m > 0)
  {
    // The level L that the PEs reach with their fixed load f and a share
    // max(0, L - f) of the chunk's load each.
    double M = 0.0;
    for (const Item& it : items) M += it.pt.load;
    std::vector<double> f(procSize, 0.0);
    for (int r = 0; r < procSize; r++) f[r] = unitLoads ? fixedCount[r] : fixedLoad[r];
    std::vector<double> fs;
    for (int r : ranks) fs.push_back(f[r]);
    std::sort(fs.begin(), fs.end());
    double level = 0.0, sumF = 0.0;
    for (int k = 1; k <= m; k++)
    {
      sumF += fs[k - 1];
      level = (M + sumF) / k;
      if (k == m || level <= fs[k]) break;
    }
    std::vector<double> want(procSize, 0.0);
    for (int r : ranks) want[r] = std::max(0.0, level - f[r]);
    // Range j starts with PE ranks[j]'s share; an object goes to the range that
    // holds the midpoint of its load.
    std::vector<double> start(m + 1, 0.0);
    for (int j = 0; j < m; j++) start[j + 1] = start[j] + want[ranks[j]];
    std::vector<int> sub(items.size());
    double cum = 0.0;
    int j = 0;
    for (size_t i = 0; i < items.size(); i++)
    {
      const double x = cum + 0.5 * items[i].pt.load;
      while (j + 1 < m && x >= start[j + 1]) j++;
      sub[i] = j;
      cum += items[i].pt.load;
    }
    // Ranges to PEs, by the overlap with this process's own objects, between
    // PEs of equal shares (PEs of equal fixed load get equal shares).
    std::map<std::pair<int, int>, int> overlap;  // (rank, range) -> objects
    for (size_t i = 0; i < items.size(); i++)
      if (CkNodeOf(items[i].pe) == myProc) overlap[std::make_pair(items[i].pe - procRoot, sub[i])]++;
    std::vector<Overlap> ovs;
    for (const auto& kv : overlap)
      ovs.push_back(Overlap{kv.first.first, kv.first.second, (double)kv.second});
    const std::vector<int> rankOf =
        relabelGreedy(ranks, procSize, ovs, [&](int a, int b) { return want[a] == want[b]; });
    for (int jj = 0; jj < m; jj++)
      if (rankOf[jj] != ranks[jj]) subRelabels++;
    for (size_t i = 0; i < items.size(); i++)
    {
      const int dest = procRoot + rankOf[sub[i]];
      if (dest == items[i].pe) continue;
      arrivalsByRank[dest - procRoot]++;
      const SfcMove mv{items[i].handle, items[i].pe, dest};
      const int from = CkNodeOf(items[i].pe);
      if (from == myProc)
      {
        ordersByRank[items[i].pe - procRoot].push_back(mv);
        withinMoves++;
      }
      else
        placements[from].push_back(mv);
    }
  }
  for (auto& kv : placements)
    thisProxy[rootOf(kv.first)].ReceivePlacements(stepNo, myProc, kv.second);
  cutDone = true;
  maybeSendOrders();
}

void SFCLB::ReceivePlacements(int stp, int fromProc, std::vector<SfcMove> moves)
{
  CkAssert(stp == stepNo);
  for (const SfcMove& m : moves) ordersByRank[m.fromPe - procRoot].push_back(m);
  placementMsgs++;
  maybeSendOrders();
}

void SFCLB::maybeSendOrders()
{
  if (!cutDone || placementMsgs < placementMsgsExpected) return;
  if (_lb_args.debug() >= 2)
    CkPrintf("[SFCLB] step %d process %d: %d object(s) out, %d in, %d moved within the process, "
             "%d PE range(s) relabelled\n",
             stepNo, myProc, crossOut, crossIn, withinMoves, subRelabels);
  if (myProc == 0 && _lb_args.debug() >= 1)
  {
    const int C = (int)eligible.size();
    const double treeMsgs = 2.0 * (numProcs - 1) * collectives;
    CkPrintf("[SFCLB] step %d: %.0f object(s) (%.0f application key(s), %.0f position(s), %.0f "
             "array index(es)) on %d process(es) in %d chunk(s), load %.6g%s; %d histogram "
             "round(s), %d probe(s), largest boundary error %.3g of the mean; %d chunk(s) "
             "relabelled\n",
             stepNo, totalObjs, sourceCount[0], sourceCount[1], sourceCount[2], numProcs, C,
             unitLoads ? totalObjs : totalLoad, unitLoads ? " (all loads 0: counted as 1 each)" : "",
             round, probesTotal, maxBoundErr, chunkRelabels);
    CkPrintf("[SFCLB] step %d exchanges: %d statistics message(s) to the roots; %d collective(s) "
             "over the roots' tree, %.0f message(s), %.0f byte(s) down; %d token and %d "
             "placement message(s), %.0f object(s) between processes; %d order message(s); "
             "decision %.3f ms on PE 0\n",
             stepNo, CkNumPes(), collectives, treeMsgs, downBytes, tokenMsgsTotal,
             tokenMsgsTotal, crossObjs, CkNumPes(), 1e3 * (CkWallTimer() - t0));
  }
  std::vector<char> av = avail;
  for (int r = 0; r < procSize; r++)
    thisProxy[procRoot + r].ReceiveOrders(ordersByRank[r], arrivalsByRank[r], stepSync, av);
  endRootStep();
}

void SFCLB::endRootStep()
{
  objs.clear();
  prefix.clear();
  tokensIn.clear();
  ordersByRank.clear();
  arrivalsByRank.clear();
  labelsKnown = cutDone = false;
}

// ---- every PE: its moves -------------------------------------------------------

void SFCLB::ReceiveOrders(std::vector<SfcMove> moves, int arrivals, int syncBit,
                          std::vector<char> availIn)
{
  if (availIn.empty()) availIn.assign(CkNumPes(), 1);
  lbmgr->setDecidedAvail(availIn.data());
  if (syncBit) lbmgr->setStepSyncResume();
  LBMigrateMsg* msg = new ((int)moves.size(), 0, 0, 0) LBMigrateMsg;
  msg->n_moves = (int)moves.size();
  for (size_t k = 0; k < moves.size(); k++)
  {
    CkAssert(moves[k].fromPe == CkMyPe());
    MigrateInfo& m = msg->moves[k];
    m.index = -1;
    m.obj = moves[k].handle;
    m.from_pe = moves[k].fromPe;
    m.to_pe = moves[k].toPe;
  }
  migrates_expected = arrivals;
  ProcessMigrationDecision(msg);
}

#include "SFCLB.def.h"
