// lbsim_nbr.C -- the node graph of multi-pass diffusion by spatial hashing,
// in per-node form: a node knows its own objects and what messages bring it, and every
// message is counted. The protocol is described in README.md ("Node graph by
// spatial hashing").
#include "lbsim_nbr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <unordered_map>

namespace {

// Bytes in the message model.
const double kOwnRec = 16;    // (sub)cell key, node, count
const double kAdjRec = 24;    // target cell key + an own record
const double kCellHdr = 8;    // cell key heading a home-to-home list
const double kAnsEntry = 8;   // node, weight
const double kKeep = 8;       // node, weight
const double kNotice = 8;     // cell key
const double kKey = 8;        // cell key (home-split count, lookup query)
const double kSegment = 12;   // (first key, home) of one home's run in an owner's range

inline uint64_t packSub(int r, uint32_t x, uint32_t y, uint32_t z)
{
  return ((uint64_t)r << 60) | ((uint64_t)x << 40) | ((uint64_t)y << 20) | z;
}
inline int subLevel(uint64_t s) { return (int)(s >> 60); }
inline uint32_t subX(uint64_t s) { return (uint32_t)((s >> 40) & 0xFFFFF); }
inline uint32_t subY(uint64_t s) { return (uint32_t)((s >> 20) & 0xFFFFF); }
inline uint32_t subZ(uint64_t s) { return (uint32_t)(s & 0xFFFFF); }

// Per destination: one message, summed bytes.
struct Dests
{
  std::vector<std::pair<int, double>> v;
  void add(int d, double b)
  {
    for (auto& x : v)
      if (x.first == d) { x.second += b; return; }
    v.push_back({d, b});
  }
};

}  // namespace

HashGraph::HashGraph(const SimModel& model, int nodes, const HashOptions& opt) : m(model), P(nodes), o(opt)
{
  o.refineLevels = std::max(0, std::min(2, o.refineLevels));
  if (o.adjCells != 6) o.adjCells = 26;
  L = o.level >= 0 ? o.level : (int)std::lround(std::log2(std::max(1.0, o.cellsPerNode * P)) / 3.0);
  L = std::max(1, std::min(7, L));
  Lmax = L + o.refineLevels;
  G = 1 << L;
  C = G * G * G;
  const int d = m.posDim;
  if (d <= 0)
  {
    fprintf(stderr, "lbsim: the hash node graph needs object positions\n");
    exit(1);
  }
  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0}, span = 0;
  for (int a = 0; a < d && a < 3; a++) lo[a] = hi[a] = m.pos[a];
  for (int i = 0; i < m.n; i++)
    for (int a = 0; a < d && a < 3; a++)
    {
      lo[a] = std::min(lo[a], m.pos[(size_t)i * d + a]);
      hi[a] = std::max(hi[a], m.pos[(size_t)i * d + a]);
    }
  for (int a = 0; a < d && a < 3; a++) span = std::max(span, hi[a] - lo[a]);
  if (span <= 0) span = 1;
  const double GL = (double)(1u << Lmax);
  ox.assign(m.n, 0);
  oy.assign(m.n, 0);
  oz.assign(m.n, 0);
  ocell.assign(m.n, 0);
  for (int i = 0; i < m.n; i++)
  {
    uint32_t X[3] = {0, 0, 0};
    for (int a = 0; a < d && a < 3; a++)
      X[a] = (uint32_t)std::min(GL - 1, std::max(0.0, std::floor((m.pos[(size_t)i * d + a] - lo[a]) / span * GL)));
    ox[i] = X[0];
    oy[i] = X[1];
    oz[i] = X[2];
    const int r = Lmax - L;
    ocell[i] = ((int)(X[0] >> r) * G + (int)(X[1] >> r)) * G + (int)(X[2] >> r);
  }
  ckey.assign(C, 0);
  cellOfKey.assign(C, 0);
  owner.assign(C, 0);
  home.assign(C, 0);
  nbrCell.assign(C, {});
  nbrType.assign(C, {});
  for (int cx = 0; cx < G; cx++)
    for (int cy = 0; cy < G; cy++)
      for (int cz = 0; cz < G; cz++)
      {
        const int c = (cx * G + cy) * G + cz;
        const uint32_t X[3] = {(uint32_t)cx, (uint32_t)cy, (uint32_t)cz};
        ckey[c] = lbsimHilbertIndex(X, L, 3);
        for (int dx = -1; dx <= 1; dx++)
          for (int dy = -1; dy <= 1; dy++)
            for (int dz = -1; dz <= 1; dz++)
            {
              const int t = (dx != 0) + (dy != 0) + (dz != 0);
              if (t == 0 || (o.adjCells == 6 && t != 1)) continue;
              const int x = cx + dx, y = cy + dy, z = cz + dz;
              if (x < 0 || y < 0 || z < 0 || x >= G || y >= G || z >= G) continue;
              nbrCell[c].push_back((x * G + y) * G + z);
              nbrType[c].push_back((uint8_t)t);
            }
      }
  for (int c = 0; c < C; c++)
  {
    cellOfKey[ckey[c]] = c;
    owner[c] = (int)((uint64_t)ckey[c] * (uint64_t)P / (uint64_t)C);
  }
  p23.resize(4097);
  p13.resize(4097);
  for (int x = 0; x <= 4096; x++)
  {
    p23[x] = std::pow((double)x, 2.0 / 3.0);
    p13[x] = std::cbrt((double)x);
  }
}

double HashGraph::pw23(int x) const { return x <= 4096 ? p23[x] : std::pow((double)x, 2.0 / 3.0); }
double HashGraph::pw13(int x) const { return x <= 4096 ? p13[x] : std::cbrt((double)x); }

uint64_t HashGraph::subOf(int obj) const
{
  const int c = ocell[obj];
  const int r0 = Lmax - L;
  if (!cellRef[c]) return packSub(0, ox[obj] >> r0, oy[obj] >> r0, oz[obj] >> r0);
  const int r1 = r0 - 1;
  const uint32_t x = ox[obj] >> r1, y = oy[obj] >> r1, z = oz[obj] >> r1;
  const int ch = (int)(((x & 1) << 2) | ((y & 1) << 1) | (z & 1));
  if (!((childRef[c] >> ch) & 1)) return packSub(1, x, y, z);
  const int r2 = r1 - 1;
  return packSub(2, ox[obj] >> r2, oy[obj] >> r2, oz[obj] >> r2);
}

int HashGraph::cellOfSub(uint64_t s) const
{
  const int r = subLevel(s);
  return ((int)(subX(s) >> r) * G + (int)(subY(s) >> r)) * G + (int)(subZ(s) >> r);
}

void HashGraph::box(uint64_t s, int lo[3], int hi[3]) const
{
  const int sh = Lmax - (L + subLevel(s));
  const uint32_t c[3] = {subX(s), subY(s), subZ(s)};
  for (int a = 0; a < 3; a++)
  {
    lo[a] = (int)(c[a] << sh);
    hi[a] = (int)((c[a] + 1) << sh);
  }
}

// Whether (sub)cell s touches level-L cell c (by a face only, with 6 adjacent cells).
bool HashGraph::touches(uint64_t s, int c) const
{
  if (subLevel(s) == 0) return true;  // a whole cell touches every adjacent cell
  int a0[3], a1[3];
  box(s, a0, a1);
  const int sh = Lmax - L;
  const int cc[3] = {c / (G * G), (c / G) % G, c % G};
  int t = 0;
  for (int a = 0; a < 3; a++)
  {
    const int b0 = cc[a] << sh, b1 = (cc[a] + 1) << sh;
    const int ov = std::min(a1[a], b1) - std::max(a0[a], b0);
    if (ov < 0) return false;
    if (ov == 0) t++;
  }
  return o.adjCells == 26 ? t >= 1 : t == 1;
}

// Estimated shared boundary of two (sub)cells holding a and b objects of two
// nodes, m = min(a, b): m^(2/3) in the same cell; across a face, m^(2/3) times
// the contact area over the smaller face; across an edge, m^(1/3) times the
// contact length over the smaller side; 1 at a corner.
double HashGraph::contact(uint64_t s1, uint64_t s2, int a, int b) const
{
  const int mn = std::min(a, b);
  if (s1 == s2) return pw23(mn);
  int a0[3], a1[3], b0[3], b1[3];
  box(s1, a0, a1);
  box(s2, b0, b1);
  int ov[3], t = 0;
  for (int k = 0; k < 3; k++)
  {
    ov[k] = std::min(a1[k], b1[k]) - std::max(a0[k], b0[k]);
    if (ov[k] < 0) return 0.0;
    if (ov[k] == 0) t++;
  }
  if (t == 0) return pw23(mn);
  const double smin = std::min(a1[0] - a0[0], b1[0] - b0[0]);
  if (t == 1)
  {
    double area = 1.0;
    for (int k = 0; k < 3; k++)
      if (ov[k] > 0) area *= ov[k];
    return area / (smin * smin) * pw23(mn);
  }
  if (o.adjCells == 6) return 0.0;
  if (t == 2)
  {
    double len = 0.0;
    for (int k = 0; k < 3; k++)
      if (ov[k] > 0) len = ov[k];
    return len / smin * pw13(mn);
  }
  return 1.0;
}

void HashGraph::ownMapOf(int node, OwnMap& out) const
{
  std::vector<uint64_t> s;
  s.reserve(objStart[node + 1] - objStart[node]);
  for (int x = objStart[node]; x < objStart[node + 1]; x++) s.push_back(subOf(objList[x]));
  std::sort(s.begin(), s.end());
  out.clear();
  for (uint64_t v : s)
  {
    if (!out.empty() && out.back().first == v) out.back().second++;
    else out.push_back({v, 1});
  }
}

void HashGraph::computeContrib(int c)
{
  std::vector<Entry>& E = contrib[c];
  E.clear();
  const std::vector<Rec>& R = recs[c];
  if (R.empty()) return;
  if ((int)accW.size() != P)
  {
    accW.assign(P, 0.0);
    accStamp.assign(P, -1);
  }
  const bool whole = !cellRef[c];
  std::vector<int> order(R.size());
  for (size_t k = 0; k < R.size(); k++) order[k] = (int)k;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return R[x].node < R[y].node; });
  std::vector<int> js;
  for (size_t a = 0; a < order.size();)
  {
    const int i = R[order[a]].node;
    js.clear();
    auto add = [&](int j, double w) {
      if (w <= 0) return;
      if (accStamp[j] != stampTag) { accStamp[j] = stampTag; accW[j] = 0.0; js.push_back(j); }
      accW[j] += w;
    };
    for (; a < order.size() && R[order[a]].node == i; a++)
    {
      const Rec& r1 = R[order[a]];
      for (const Rec& r2 : R)
        if (r2.node != i)
          add(r2.node, r1.sub == r2.sub ? pw23(std::min(r1.count, r2.count)) : contact(r1.sub, r2.sub, r1.count, r2.count));
      for (size_t k = 0; k < nbrCell[c].size(); k++)
      {
        const int c2 = nbrCell[c][k];
        const bool fast = whole && !cellRef[c2];
        const int type = nbrType[c][k];
        for (const Rec& r2 : recs[c2])
        {
          if (r2.node == i) continue;
          if (fast)
          {
            const int mn = std::min(r1.count, r2.count);
            add(r2.node, type == 1 ? pw23(mn) : type == 2 ? pw13(mn) : 1.0);
          }
          else add(r2.node, contact(r1.sub, r2.sub, r1.count, r2.count));
        }
      }
    }
    std::sort(js.begin(), js.end());
    for (int j : js) E.push_back({i, j, accW[j]});
    stampTag++;
  }
}

// Whether the home split of owner range q is known; it is afterwards.
bool HashGraph::knows(std::vector<int>& known, int q)
{
  auto it = std::lower_bound(known.begin(), known.end(), q);
  if (it != known.end() && *it == q) return true;
  known.insert(it, q);
  return false;
}

void HashGraph::update(const std::vector<int>& vmap, bool first, std::vector<std::vector<int>>& nb, GlobalOps& g,
                       HashTraffic& t)
{
  // Message helpers: both modes, or one; per-home tallies for the home's role.
  auto both = [&](double msgs, double bytes) { t.a.add(msgs, bytes); t.b.add(msgs, bytes); };
  auto homeBoth = [&](int h, double msgs, double bytes) {
    t.homeMsgsA[h] += msgs;
    t.homeBytesA[h] += bytes;
    t.homeMsgsB[h] += msgs;
    t.homeBytesB[h] += bytes;
  };

  objStart.assign(P + 1, 0);
  for (int i = 0; i < m.n; i++) objStart[vmap[i] + 1]++;
  for (int q = 0; q < P; q++) objStart[q + 1] += objStart[q];
  objList.assign(m.n, 0);
  {
    std::vector<int> fill(objStart.begin(), objStart.end() - 1);
    for (int i = 0; i < m.n; i++) objList[fill[vmap[i]]++] = i;
  }
  if (first)
  {
    cellRef.assign(C, 0);
    childRef.assign(C, 0);
    own.assign(P, OwnMap());
    recs.assign(C, std::vector<Rec>());
    prevRecs.assign(C, std::vector<Rec>());
    contrib.assign(C, std::vector<Entry>());
    answer.clear();
    ansHomes.assign(P, std::vector<int>());
    wtot.assign(P, std::vector<std::pair<int, double>>());
    keep.assign(P, std::vector<int>());
    knownNode.assign(P, std::vector<int>());
    knownHome.assign(P, std::vector<int>());
    refinedCells = refinedChildren = 0;
    g.allreduces++;  // bounding box
  }

  // 1. Each node's records under the refinement it knows of.
  std::vector<OwnMap> nw(P);
  for (int i = 0; i < P; i++) ownMapOf(i, nw[i]);

  if (first)
  {
    segOf.assign(P, 1);
    if (o.homesScan)
    {
      // Home split: nodes send their cells' keys to the owners of the uniform
      // key ranges; owners count registrations per cell; an exclusive scan
      // over the owners (key order) and an allreduce of the total place each
      // cell's count; each owner replies with the home split of its range.
      std::vector<int> cnt(C, 0);
      for (int i = 0; i < P; i++)
      {
        Dests ds;
        for (const auto& r : nw[i])
        {
          const int c = cellOfSub(r.first);
          cnt[c]++;
          ds.add(owner[c], kKey);
        }
        knownNode[i].push_back(i);
        for (const auto& x : ds.v)
        {
          both(1, x.second);
          homeBoth(x.first, 1, x.second);
          if (x.first != i) knownNode[i].push_back(x.first);
        }
        std::sort(knownNode[i].begin(), knownNode[i].end());
        knownHome[i].push_back(i);
      }
      g.scans++;
      g.allreduces++;
      double R = 0.0;
      for (int c = 0; c < C; c++) R += cnt[c];
      double pre = 0.0;
      std::vector<int> lastHome(P, -1);
      segOf.assign(P, 0);
      for (int k = 0; k < C; k++)
      {
        const int c = cellOfKey[k];
        home[c] = R > 0 ? std::min(P - 1, (int)std::floor((pre + 0.5 * cnt[c]) * P / R)) : owner[c];
        pre += cnt[c];
        if (home[c] != lastHome[owner[c]])
        {
          segOf[owner[c]]++;
          lastHome[owner[c]] = home[c];
        }
      }
      for (int i = 0; i < P; i++)
        for (int q : knownNode[i])
        {
          if (q == i) continue;
          both(1, kSegment * segOf[q]);
          homeBoth(q, 1, kSegment * segOf[q]);
        }
    }
    else
      home = owner;
  }
  auto lookup = [&](std::vector<int>& known, int q, bool a, bool b) {
    if (!o.homesScan || knows(known, q)) return;
    t.lookups++;
    const double bytes = kKey + kSegment * segOf[q];
    if (a) { t.a.add(2, bytes); t.homeMsgsA[q] += 2; t.homeBytesA[q] += bytes; }
    if (b) { t.b.add(2, bytes); t.homeMsgsB[q] += 2; t.homeBytesB[q] += bytes; }
  };

  // Records at the homes, changed in place.
  std::vector<char> touched(C, 0);
  std::vector<int> touchedList;
  auto apply = [&](int c, uint64_t sub, int node, int count) {
    std::vector<Rec>& R = recs[c];
    auto it = std::lower_bound(R.begin(), R.end(), Rec{sub, node, 0}, [](const Rec& x, const Rec& y) {
      return x.sub != y.sub ? x.sub < y.sub : x.node < y.node;
    });
    const bool found = it != R.end() && it->sub == sub && it->node == node;
    if (count == 0) { if (found) R.erase(it); }
    else if (found) it->count = count;
    else R.insert(it, Rec{sub, node, count});
    if (!touched[c]) { touched[c] = 1; touchedList.push_back(c); }
  };
  // Changes from map a to map b: (sub, new count), 0 for a removed sub.
  auto diff = [](const OwnMap& a, const OwnMap& b, std::vector<std::pair<uint64_t, int>>& out) {
    out.clear();
    size_t x = 0, y = 0;
    while (x < a.size() || y < b.size())
    {
      if (y >= b.size() || (x < a.size() && a[x].first < b[y].first)) { out.push_back({a[x].first, 0}); x++; }
      else if (x >= a.size() || b[y].first < a[x].first) { out.push_back(b[y]); y++; }
      else
      {
        if (a[x].second != b[y].second) out.push_back(b[y]);
        x++;
        y++;
      }
    }
  };

  // 2. Registration: each node sends its changed records to their homes.
  std::vector<std::pair<uint64_t, int>> chg;
  for (int i = 0; i < P; i++)
  {
    diff(own[i], nw[i], chg);
    if (chg.empty()) continue;
    Dests ds;
    std::vector<int> oldCells, newcomer;
    for (const auto& r : own[i]) oldCells.push_back(cellOfSub(r.first));
    std::sort(oldCells.begin(), oldCells.end());
    for (const auto& x : chg)
    {
      const int c = cellOfSub(x.first);
      ds.add(home[c], kOwnRec);
      lookup(knownNode[i], owner[c], true, true);
      // A node entering a split cell registers the whole cell first; the home tells it to register the children.
      if (x.second > 0 && subLevel(x.first) > 0 && !std::binary_search(oldCells.begin(), oldCells.end(), c) &&
          std::find(newcomer.begin(), newcomer.end(), c) == newcomer.end())
        newcomer.push_back(c);
      apply(c, x.first, i, x.second);
    }
    for (int c : newcomer) ds.add(home[c], kOwnRec);
    for (const auto& x : ds.v)
    {
      both(1, x.second);
      homeBoth(x.first, 1, x.second);
    }
    Dests nt;
    for (int c : newcomer) nt.add(home[c], kNotice);
    for (const auto& x : nt.v)
    {
      both(2, x.second);  // the notice, and the registration of the children
      homeBoth(x.first, 2, x.second);
    }
  }

  // 3. Splitting: a cell (then a child) with more than refineAbove occupant
  // nodes is split; its occupants register in the children.
  for (int r = 0; r < o.refineLevels; r++)
  {
    std::vector<std::pair<int, int>> split;  // (cell, child; -1 for the cell)
    for (int c : touchedList)
    {
      if (r == 0)
      {
        if (!cellRef[c] && (int)recs[c].size() > o.refineAbove) split.push_back({c, -1});
        continue;
      }
      if (!cellRef[c]) continue;
      int nodesIn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (const Rec& x : recs[c])
        if (subLevel(x.sub) == 1)
          nodesIn[((subX(x.sub) & 1) << 2) | ((subY(x.sub) & 1) << 1) | (subZ(x.sub) & 1)]++;
      for (int ch = 0; ch < 8; ch++)
        if (nodesIn[ch] > o.refineAbove && !((childRef[c] >> ch) & 1)) split.push_back({c, ch});
    }
    if (split.empty()) continue;
    std::unordered_map<uint64_t, double> notices;  // (home, node) -> bytes
    std::vector<int> affected;
    for (const auto& s : split)
    {
      const int c = s.first;
      if (s.second < 0) { cellRef[c] = 1; refinedCells++; }
      else { childRef[c] |= (uint8_t)(1u << s.second); refinedChildren++; }
      for (const Rec& x : recs[c])
      {
        if (s.second >= 0 &&
            (subLevel(x.sub) != 1 ||
             (int)(((subX(x.sub) & 1) << 2) | ((subY(x.sub) & 1) << 1) | (subZ(x.sub) & 1)) != s.second))
          continue;
        notices[(uint64_t)home[c] * P + x.node] += kNotice;
        affected.push_back(x.node);
      }
    }
    for (const auto& x : notices)
    {
      both(1, x.second);
      homeBoth((int)(x.first / P), 1, x.second);
    }
    std::sort(affected.begin(), affected.end());
    affected.erase(std::unique(affected.begin(), affected.end()), affected.end());
    OwnMap fresh;
    for (int i : affected)
    {
      ownMapOf(i, fresh);
      diff(nw[i], fresh, chg);
      Dests ds;
      for (const auto& x : chg)
      {
        const int c = cellOfSub(x.first);
        apply(c, x.first, i, x.second);
        if (x.second > 0) ds.add(home[c], kOwnRec);
      }
      for (const auto& x : ds.v)
      {
        both(1, x.second);
        homeBoth(x.first, 1, x.second);
      }
      nw[i].swap(fresh);
    }
  }

  // 4. Occupants of adjacent cells: (A) the owner of each changed record
  // registers it at the homes of the adjacent cells it touches; (B) each home
  // sends the changed records of its cells to the homes of the adjacent
  // cells they touch. Cells with the same home need no message.
  std::vector<char> changed(C, 0);
  std::vector<int> changedList;
  std::unordered_map<uint64_t, double> pairA, pairB;  // (node, home) / (home, home) -> bytes
  std::vector<Rec> dr;
  for (int c : touchedList)
  {
    const std::vector<Rec>& a = prevRecs[c];
    const std::vector<Rec>& b = recs[c];
    dr.clear();
    size_t x = 0, y = 0;
    auto less = [](const Rec& p, const Rec& q) { return p.sub != q.sub ? p.sub < q.sub : p.node < q.node; };
    while (x < a.size() || y < b.size())
    {
      if (y >= b.size() || (x < a.size() && less(a[x], b[y]))) { dr.push_back(Rec{a[x].sub, a[x].node, 0}); x++; }
      else if (x >= a.size() || less(b[y], a[x])) { dr.push_back(b[y]); y++; }
      else
      {
        if (a[x].count != b[y].count) dr.push_back(b[y]);
        x++;
        y++;
      }
    }
    if (dr.empty()) continue;
    changed[c] = 1;
    changedList.push_back(c);
    for (int c2 : nbrCell[c])
    {
      if (home[c2] == home[c]) continue;
      int n = 0;
      for (const Rec& rr : dr)
        if (touches(rr.sub, c2))
        {
          n++;
          pairA[(uint64_t)rr.node * P + home[c2]] += kAdjRec;
          lookup(knownNode[rr.node], owner[c2], true, false);
        }
      if (n == 0) continue;
      pairB[(uint64_t)home[c] * P + home[c2]] += kCellHdr + kOwnRec * n;
      lookup(knownHome[home[c]], owner[c2], false, true);
    }
  }
  for (const auto& x : pairA)
  {
    t.a.add(1, x.second);
    const int h = (int)(x.first % P);
    t.homeMsgsA[h] += 1;
    t.homeBytesA[h] += x.second;
  }
  for (const auto& x : pairB)
  {
    t.b.add(1, x.second);
    const int h1 = (int)(x.first / P), h2 = (int)(x.first % P);
    t.homeMsgsB[h1] += 1;
    t.homeBytesB[h1] += x.second;
    t.homeMsgsB[h2] += 1;
    t.homeBytesB[h2] += x.second;
  }

  // 5. Weights of the cells whose records, or whose adjacent cells' records, changed.
  std::vector<char> dirty(C, 0);
  std::vector<int> dirtyList;
  for (int c : changedList)
  {
    if (!dirty[c]) { dirty[c] = 1; dirtyList.push_back(c); }
    for (int c2 : nbrCell[c])
      if (!dirty[c2]) { dirty[c2] = 1; dirtyList.push_back(c2); }
  }
  std::vector<uint64_t> pairs;  // (home, node) whose answer may change
  std::vector<Entry> old;
  for (int c : dirtyList)
  {
    old.swap(contrib[c]);
    computeContrib(c);
    const std::vector<Entry>& E = contrib[c];
    bool same = old.size() == E.size();
    for (size_t k = 0; same && k < E.size(); k++)
      same = old[k].i == E[k].i && old[k].j == E[k].j && std::fabs(old[k].w - E[k].w) <= 1e-12 * std::max(1.0, E[k].w);
    if (same) continue;
    for (const Entry& e : old) pairs.push_back((uint64_t)home[c] * P + e.i);
    for (const Entry& e : E) pairs.push_back((uint64_t)home[c] * P + e.i);
  }
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());

  // 6. Answers: each home sends each occupant the changed entries of its answer.
  std::vector<int> nodesAffected;
  std::vector<std::pair<int, double>> acc;
  std::vector<int> cellsHere, js;
  // Sum (j, w) pairs per j into acc, sorted by j.
  auto addW = [&](int j, double w) {
    if (accStamp[j] != stampTag) { accStamp[j] = stampTag; accW[j] = 0.0; js.push_back(j); }
    accW[j] += w;
  };
  auto finish = [&]() {
    std::sort(js.begin(), js.end());
    acc.clear();
    for (int j : js) acc.push_back({j, accW[j]});
    js.clear();
    stampTag++;
  };
  if ((int)accW.size() != P)
  {
    accW.assign(P, 0.0);
    accStamp.assign(P, -1);
  }
  for (uint64_t key : pairs)
  {
    const int h = (int)(key / P), i = (int)(key % P);
    cellsHere.clear();
    for (const auto& r : nw[i])
    {
      const int c = cellOfSub(r.first);
      if (home[c] == h) cellsHere.push_back(c);
    }
    std::sort(cellsHere.begin(), cellsHere.end());
    cellsHere.erase(std::unique(cellsHere.begin(), cellsHere.end()), cellsHere.end());
    for (int c : cellsHere)
    {
      const std::vector<Entry>& E = contrib[c];
      auto it = std::lower_bound(E.begin(), E.end(), i, [](const Entry& e, int v) { return e.i < v; });
      for (; it != E.end() && it->i == i; ++it) addW(it->j, it->w);
    }
    finish();
    auto found = answer.find(key);
    static const std::vector<std::pair<int, double>> none;
    const std::vector<std::pair<int, double>>& old = found == answer.end() ? none : found->second;
    int changes = 0;
    size_t x = 0, y = 0;
    while (x < old.size() || y < acc.size())
    {
      if (y >= acc.size() || (x < old.size() && old[x].first < acc[y].first)) { changes++; x++; }
      else if (x >= old.size() || acc[y].first < old[x].first) { changes++; y++; }
      else
      {
        if (std::fabs(old[x].second - acc[y].second) > 1e-9 * std::max(1.0, std::fabs(acc[y].second))) changes++;
        x++;
        y++;
      }
    }
    if (changes == 0) continue;
    both(1, kAnsEntry * changes);
    homeBoth(h, 1, kAnsEntry * changes);
    std::vector<int>& ah = ansHomes[i];
    auto pos = std::lower_bound(ah.begin(), ah.end(), h);
    if (acc.empty())
    {
      if (found != answer.end()) answer.erase(found);
      if (pos != ah.end() && *pos == h) ah.erase(pos);
    }
    else
    {
      answer[key] = acc;
      if (pos == ah.end() || *pos != h) ah.insert(pos, h);
    }
    nodesAffected.push_back(i);
  }

  // 7. Each affected node sums its answers, applies the keep rule and tells
  // the nodes it starts or stops keeping.
  std::sort(nodesAffected.begin(), nodesAffected.end());
  nodesAffected.erase(std::unique(nodesAffected.begin(), nodesAffected.end()), nodesAffected.end());
  std::vector<int> nk;
  for (int i : nodesAffected)
  {
    for (int h : ansHomes[i])
      for (const auto& x : answer[(uint64_t)h * P + i]) addW(x.first, x.second);
    finish();
    wtot[i] = acc;
    nk.clear();
    if (o.keepTop)
    {
      std::vector<std::pair<double, int>> byW;
      for (const auto& x : acc) byW.push_back({-x.second, x.first});
      std::sort(byW.begin(), byW.end());
      for (int k = 0; k < (int)byW.size() && k < o.top; k++) nk.push_back(byW[k].second);
    }
    else
    {
      double wmax = 0.0;
      for (const auto& x : acc) wmax = std::max(wmax, x.second);
      for (const auto& x : acc)
        if (x.second >= o.thresh * wmax) nk.push_back(x.first);
    }
    std::sort(nk.begin(), nk.end());
    std::vector<int> d;
    std::set_symmetric_difference(keep[i].begin(), keep[i].end(), nk.begin(), nk.end(), std::back_inserter(d));
    both((double)d.size(), kKeep * d.size());
    keep[i] = nk;
  }

  // 8. Neighbour lists: the nodes a node keeps and the nodes that keep it.
  nb.assign(P, std::vector<int>());
  for (int i = 0; i < P; i++)
    for (int j : keep[i])
    {
      nb[i].push_back(j);
      nb[j].push_back(i);
    }
  for (auto& v : nb)
  {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }

  for (int c : touchedList) prevRecs[c] = recs[c];
  if (first)
  {
    double cells = 0, withObjs = 0, occ = 0, occupied = 0;
    for (int i = 0; i < P; i++)
    {
      if (nw[i].empty()) continue;
      std::vector<int> cs;
      for (const auto& r : nw[i]) cs.push_back(cellOfSub(r.first));
      std::sort(cs.begin(), cs.end());
      cells += std::unique(cs.begin(), cs.end()) - cs.begin();
      withObjs++;
    }
    for (int c = 0; c < C; c++)
    {
      if (recs[c].empty()) continue;
      std::vector<int> ns;
      for (const Rec& x : recs[c]) ns.push_back(x.node);
      std::sort(ns.begin(), ns.end());
      occ += std::unique(ns.begin(), ns.end()) - ns.begin();
      occupied++;
    }
    cellsPerNode = withObjs > 0 ? cells / withObjs : 0;
    occupantsPerCell = occupied > 0 ? occ / occupied : 0;
  }
  own.swap(nw);
  // Phase ends: registration, each split round, adjacent occupants, answers, keeps.
  g.barriers += 4 + o.refineLevels;
}
