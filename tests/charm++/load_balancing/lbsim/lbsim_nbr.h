// lbsim_nbr.h -- the node graph of multi-pass diffusion by spatial hashing
// (lbsim_nbr.C).
#ifndef LBSIM_NBR_H
#define LBSIM_NBR_H

#include "lbsim_model.h"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

struct Traffic
{
  double msgs = 0, bytes = 0;
  void add(double m, double b) { msgs += m; bytes += b; }
};

// Messages of the protocol in its two modes, which differ only in how a home
// learns the occupants of adjacent cells: A, nodes also register in the
// adjacent cells; B, homes send their cells' occupant lists to the homes of
// adjacent cells. Per home: messages and bytes the node sends or receives in
// its role as home (and owner of a uniform key range).
struct HashTraffic
{
  Traffic a, b;
  std::vector<double> homeMsgsA, homeMsgsB, homeBytesA, homeBytesB;
  int lookups = 0;  // home-split queries to owners (homes from a scan)
  void reset(int nodes)
  {
    *this = HashTraffic();
    homeMsgsA.assign(nodes, 0.0);
    homeMsgsB.assign(nodes, 0.0);
    homeBytesA.assign(nodes, 0.0);
    homeBytesB.assign(nodes, 0.0);
  }
};

class HashGraph
{
public:
  HashGraph(const SimModel& m, int nodes, const HashOptions& o);
  // Discovery for the virtual assignment vmap: from nothing when first (a
  // step's first pass), else only what changed since the last call. nb gets
  // the symmetrised neighbour lists; global operations go to g, messages to t.
  void update(const std::vector<int>& vmap, bool first, std::vector<std::vector<int>>& nb, GlobalOps& g,
              HashTraffic& t);
  // The nodes with a positive weight for node i after the last update (before the keep rule).
  const std::vector<std::pair<int, double>>& weights(int i) const { return wtot[i]; }
  int level() const { return L; }
  // Of the last first-pass update: mean level-L cells per node, mean occupant
  // nodes per occupied cell; cells and children split in this step so far.
  double cellsPerNode = 0, occupantsPerCell = 0;
  int refinedCells = 0, refinedChildren = 0;

private:
  struct Rec
  {
    uint64_t sub;  // (sub)cell: relative level and coordinates at that level
    int node, count;
  };
  struct Entry
  {
    int i, j;
    double w;
  };
  typedef std::vector<std::pair<uint64_t, int>> OwnMap;  // (sub, count), sorted

  const SimModel& m;
  int P;
  HashOptions o;
  int L = 0, Lmax = 0, G = 0;
  int C = 0;                          // G^3 level-L cells
  std::vector<uint32_t> ox, oy, oz;   // object coordinates at level Lmax
  std::vector<int> ocell;             // object's level-L cell
  std::vector<uint64_t> ckey;         // Hilbert key of each cell
  std::vector<int> cellOfKey;         // the inverse
  std::vector<int> owner, home;       // per cell
  std::vector<int> segOf;             // per owner: runs of one home in its key range
  std::vector<std::vector<int>> nbrCell;   // per cell: adjacent cells (26 or 6)
  std::vector<std::vector<uint8_t>> nbrType;  // 1 face, 2 edge, 3 corner
  std::vector<uint8_t> cellRef, childRef;  // cell split; bit c: child c split
  std::vector<OwnMap> own;            // per node, after the last update
  std::vector<std::vector<Rec>> recs, prevRecs;  // per cell: the home's records
  std::vector<std::vector<Entry>> contrib;       // per cell: weights it gives its occupants, sorted (i, j)
  std::unordered_map<uint64_t, std::vector<std::pair<int, double>>> answer;  // (home x P + node) -> (j, w)
  std::vector<std::vector<int>> ansHomes;        // per node: homes that answered it
  std::vector<std::vector<std::pair<int, double>>> wtot;  // per node: summed answers
  std::vector<std::vector<int>> keep;            // per node, sorted
  std::vector<std::vector<int>> knownNode, knownHome;  // owner ranges whose home split a node (as registrant) or a home knows
  std::vector<int> objStart, objList;            // objects grouped by node
  std::vector<double> p23, p13;                  // m^(2/3), m^(1/3) for small m
  std::vector<double> accW;                      // scratch for computeContrib
  std::vector<int> accStamp;
  int stampTag = 0;

  uint64_t subOf(int obj) const;
  int cellOfSub(uint64_t s) const;
  void box(uint64_t s, int lo[3], int hi[3]) const;
  bool touches(uint64_t s, int cell) const;
  double pw23(int x) const;
  double pw13(int x) const;
  double contact(uint64_t s1, uint64_t s2, int a, int b) const;
  void ownMapOf(int node, OwnMap& out) const;
  void computeContrib(int c);
  bool knows(std::vector<int>& known, int ownerRange);
};

#endif
