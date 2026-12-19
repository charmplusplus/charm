// lbsim_model.h -- the simulator's object model, measures and strategy hook.
#ifndef LBSIM_MODEL_H
#define LBSIM_MODEL_H

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// One recorded send from object s to object r (indices into the model).
struct SimComm
{
  int s, r;
  int msgs;
  double bytes;
};

struct SimModel
{
  std::string source;        // where objects and loads came from, for the report
  int n = 0;
  std::vector<int> om;       // array/group id of each object
  std::vector<uint64_t> oid; // object id within it
  std::vector<char> migratable;
  std::vector<double> size;  // bytes the object migrates
  std::string sizeSource;
  int posDim = 0;
  std::vector<double> pos;   // n * posDim
  std::string posSource;
  std::vector<SimComm> comm; // directed sends; empty when the input has none
  // Undirected weighted graph over objects, for METIS, the cut and the piece
  // count: comm records summed per pair, or each object's k nearest centroids.
  std::vector<int> xadj, adj;
  std::vector<double> adjw;
  std::string graphKind;
  std::vector<std::vector<double>> loads;  // one vector per input step
  std::vector<std::vector<double>> decideLoads;  // --decide-loads: what the strategies see, per input step
  std::vector<std::string> loadSource;
  int inputNodes = 0;         // PEs of the dump, or nodes of the synthetic map
  std::vector<int> inputMap;  // the dump's from_proc, or the synthetic map
  double unit = 1.0;          // seconds per load unit, for the cost model
};

struct Measures
{
  double maxLoad = 0, avgLoad = 0, maxAvg = 0;
  double boundAvg = 0;   // max(avg, heaviest object) / avg: no mapping does better
  double cutWeight = 0;  // graph weight across nodes (bytes for a comm graph)
  long cutEdges = 0;     // undirected graph edges across nodes
  double cutBytes = 0;   // bytes of the directed comm records whose ends are on different nodes
  double spread = 0;     // mean distance of an object from its node's centroid
  int pieces = 0;        // connected pieces beyond one per non-empty node
  int maxPieces = 0;     // most connected pieces on one node
  double maxNodeCut = 0; // most bytes one node sends to other nodes
  double svMean = 0, svMax = 0;  // per non-empty node: graph edges to other nodes / objects; mean, max
  std::vector<double> nodeLoad, nodeCut;  // per node: load, bytes sent to other nodes
  std::vector<double> nodeObjs;           // per node: objects
};

// Period time of one node under the overlap model: compute c and communication m
// in seconds, k objects. Communication and computation form a two-stage pipeline
// over the k objects, so max(c, m) + (1 - ov) min(c, m), ov = min(cap, 1 - 1/k).
inline double lbsimOverlapTime(double c, double m, double k, double cap)
{
  const double ov = k >= 1 ? std::min(cap, 1.0 - 1.0 / k) : 0.0;
  return std::max(c, m) + (1.0 - std::max(0.0, ov)) * std::min(c, m);
}
Measures lbsimMeasure(const SimModel& m, const std::vector<double>& load,
                      const std::vector<int>& map, int nodes);

struct MoveStats
{
  int count = 0;
  double bytes = 0;
  double maxNodeBytes = 0;  // max over nodes of bytes sent plus received
  // Hop distance of each move: the shortest path from the old node to the new
  // one in the node graph of the old mapping (two nodes adjacent when an edge
  // of the object graph joins them). Only with an object graph.
  double hopMean = 0;
  int hopMax = 0;
  int hopUnreached = 0;     // moves to a node the old node graph does not reach
};
MoveStats lbsimMoves(const SimModel& m, const std::vector<int>& from,
                     const std::vector<int>& to, int nodes);

void lbsimBuildCommGraph(SimModel& m);
void lbsimBuildKnnGraph(SimModel& m, int k);
// The k nearest points of each of n points (d-D, d <= 3), as undirected edges
// (a < b, each once): an edge when either end lists the other.
std::vector<std::pair<int, int>> lbsimKnnEdges(const std::vector<double>& pos, int n, int d, int k);

// METIS on the model's graph with these vertex loads, as MetisLB weighs them
// (loads scaled to 1..256, edge weights the graph's).
std::vector<int> lbsimMetis(const SimModel& m, const std::vector<double>& load, int nodes,
                            bool kway, double ubvec);
// Relabel the parts of `fresh` to the current owners they overlap most, in
// migration bytes, greedily from the largest overlap.
std::vector<int> lbsimRelabel(const SimModel& m, const std::vector<int>& current,
                              const std::vector<int>& fresh, int nodes);

// The node graph of multi-pass diffusion by spatial hashing (lbsim_nbr.C).
struct HashOptions
{
  int level = -1;              // octree level L of the cells; -1: from cellsPerNode
  double cellsPerNode = 1;     // L = round(log2(cellsPerNode x nodes) / 3)
  int refineAbove = 8;         // a cell whose home sees more occupant nodes is split into its 8 children
  int refineLevels = 2;        // at most this many splits below L (0, 1 or 2)
  bool homesScan = true;       // home ranges from a scan over registration counts; false: uniform key ranges
  int adjCells = 26;           // adjacent cells: 26 (faces, edges, corners) or 6 (faces)
  bool keepTop = false;        // keep the top k by weight; false: weight >= thresh x the node's largest
  double thresh = 0.1;
  int top = 6;
  bool regAdjacent = false;    // which mode's messages go in the p2p columns: A (register in adjacent cells) or B
};

struct SimOptions
{
  int k = 6;                  // diffusion neighbours (+LBDiffusionNumNbors, whose default is 1: the ring)
  std::string metric = "comm";  // diffusion: comm only (the port has no centroid metric)
  double minImbalance = 0.10;   // +LBDiffusionMinImbalance
  double beta = 1.0;            // +LBDiffusionBeta
  double maxMoveFrac = 1.0;     // +LBDiffusionMaxMoveFrac
  bool rebuildGraph = false;    // rebuild the neighbour graph every step
  std::string costConfig;       // +LBCostConfig
  bool metisKway = false;
  double ubvec = 1.1;
  int debug = 0;
  // diffusion-mp (multi-pass diffusion, lbsim_multipass.C)
  int passes = 1;               // pass limit
  double target = -1;           // stop once max/avg is at or below this; -1: 1.05 with cutStop, else 1.01
  double capFrac = 0.5;         // one pass's outflow from a node, at most this fraction of its load
  bool capUniform = false;      // enforce the cap by scaling every flow by one factor
  double progress = 1e-3;       // stop when a pass lowers max/avg by less than this fraction
  std::string graph = "knn";    // node graph: knn (centroids, all-gather), hash (spatial hashing), true (central)
  std::string solve = "cg";     // flow solve: cg (to cgTol) or jacobi (jacobiIters damped Jacobi iterations)
  double cgTol = 1e-10;         // relative residual
  int jacobiIters = 30;
  double jacobiOmega = 0.8;
  bool diag = true;             // compare the node graph with true adjacency every pass (time not in decide_cpu_s)
  bool lapWeights = false;      // Laplacian edge weights: shared boundary (hash: estimate; true: face edges); knn: unit
  // diffusion-mp: cut-aware stopping. The cut is the object graph's weight across nodes, tracked per move.
  bool cutStop = false;         // stop when cutPasses consecutive passes raise the cut and gain less than cutEps
  double cutEps = 0.005;        // a pass gains enough when it lowers max/avg by at least this fraction of it
  int cutPasses = 1;            // consecutive low-gain passes that stop the step (they are undone)
  double cutAlpha = 0;          // > 0: stop before the cut exceeds (1 + cutAlpha) x the cut at the step's start
  bool cutCheck = false;        // recount the cut after every pass and exit 2 when the tracked value differs
  // diffusion-mp: object selection. bytes: per edge, most bytes toward the destination first; topo: one heap per
  // node over all its destinations, by cut increase per unit load and regret (TopoLB, Agarwal et al. 2006)
  std::string select = "bytes";
  int selOrder = 1;             // topo: 1, partners at their current placement; 2, also expected moves
  double regretW = 1.0;         // topo: score = best cost - regretW x (mean cost - best cost)
  bool selFrontier = false;     // topo: candidates for j only among objects with a partner at j; re-seed when none
  HashOptions hash;
  // sfc, sfcinc (lbsim_sfc.C)
  bool sfcHilbert = true;       // Hilbert order; false: Morton
  bool sfcRelabel = false;      // sfc: chunks to the current owners they overlap most
  double sfcTol = 0.02;         // sfcinc: a boundary moves when the load before it is off by more than tol/2 x mean
  int sfcSamples = 32;          // sfc: samples per node in the sample sort
  std::string start;            // this strategy's initial map (metis, input, sfc, sfc-morton); empty: --start
  std::string label;            // name in reports; empty: derived from the options
  // hybrid (lbsim_hybrid.C): diffusion-mp every step, METIS + relabel every hybEvery steps or by the cut rule
  int hybEvery = 0;             // re-partition at the steps divisible by this (0: never by period)
  bool hybRule = false;         // re-partition when the accumulated cost of cut growth exceeds the migration estimate
  double hybRatio = 0;          // computation-to-communication ratio the rule values the cut at
  double migPrior = 0.5;        // before the first re-partition: it moves this share of each node's objects out and in
  // set by the driver
  double commCoefRef = 0;       // seconds per cross-node byte per period at ratio 1
  double overlapCap = 0.9;      // cap of the overlap fraction
  double bw = 1e9;              // migration bandwidth per node, bytes/s
};

// What a strategy sees at one LB step.
struct StepInput
{
  const SimModel& model;
  const std::vector<double>& load;  // this step's object loads
  int nodes;
  int step;
  int loadIndex;                    // which of model.loads `load` is (METIS results are cached by it)
};

// The global operations one step of a strategy needs on distributed memory,
// where a node sees only its own objects. Neighbour exchanges are not counted.
// Object migration is not counted here (MoveStats has it).
struct GlobalOps
{
  int scans = 0, allreduces = 0, allgathers = 0, alltoalls = 0, gathers = 0, bcasts = 0;
  double allgatherBytes = 0;  // bytes every node receives from the all-gathers
  double alltoallBytes = 0;   // bytes sent by all nodes together in all-to-all exchanges
  double gatherBytes = 0;     // bytes gathered to one process
  double bcastBytes = 0;      // bytes one process broadcasts or scatters, counted once
  int barriers = 0;           // ends of protocol phases (a barrier or quiescence detection)
  double p2pMsgs = 0, p2pBytes = 0;  // point-to-point messages and their bytes (strategies that count them)
  std::string what;           // the operations in words, ';'-separated
};

// What a strategy reports about its own step beyond the mapping; -1: not applicable.
struct StratInfo
{
  int passes = -1;           // diffusion-mp: passes executed
  double planHopsMean = -1;  // diffusion-mp: passes that moved each migrating object, mean
  int planHopsMax = -1;
  double granErr = -1;       // diffusion-mp: sum over nodes of |load selected - planned outflow| / sum of outflows
  double chunkHopMean = -1;  // sfcinc: chunks along the curve each migrating object moves, mean
  int chunkHopMax = -1;
  GlobalOps g;
  double diagCpu = 0, diagWall = 0;  // time of diagnostics inside decide(), left out of decide_s and decide_cpu_s
  std::string extra;         // key=value pairs, ';'-separated, for the CSV
};

// A balancing strategy: from the current mapping and this step's loads,
// choose the mapping after the step. `note` is a one-line diagnostic.
class SimStrategy
{
public:
  virtual ~SimStrategy() {}
  virtual const char* name() const = 0;
  virtual void decide(const StepInput& in, const std::vector<int>& map,
                      std::vector<int>& newMap, std::string& note) = 0;
  StratInfo info;  // set by decide() for the step it decided
};

std::unique_ptr<SimStrategy> lbsimMakeDiffusion(const SimOptions& opt);
std::unique_ptr<SimStrategy> lbsimMakeMultipass(const SimOptions& opt);
std::unique_ptr<SimStrategy> lbsimMakeRemap(const SimOptions& opt);
std::unique_ptr<SimStrategy> lbsimMakeNone();
std::unique_ptr<SimStrategy> lbsimMakeSfc(const SimOptions& opt);
std::unique_ptr<SimStrategy> lbsimMakeSfcInc(const SimOptions& opt);
std::unique_ptr<SimStrategy> lbsimMakeHybrid(const SimOptions& opt);

// Hilbert index of the cell X[0..n-1] (b bits per coordinate), n x b bits.
uint64_t lbsimHilbertIndex(const uint32_t* X, int b, int n);

// Objects in the order of the Hilbert (or Morton) key of their position.
std::vector<int> lbsimSfcOrder(const SimModel& m, bool hilbert);
// The equal-load split of the curve order, chunk j on node j: an object goes
// to the chunk holding the midpoint of its load interval along the curve.
std::vector<int> lbsimSfcPartition(const SimModel& m, const std::vector<double>& load, int nodes, bool hilbert);

#endif
