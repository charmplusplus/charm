// lbsim_model.h -- the simulator's object model, measures and strategy hook.
#ifndef LBSIM_MODEL_H
#define LBSIM_MODEL_H

#include <cstdint>
#include <memory>
#include <string>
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
  double spread = 0;     // mean distance of an object from its node's centroid
  int pieces = 0;        // connected pieces beyond one per non-empty node
};
Measures lbsimMeasure(const SimModel& m, const std::vector<double>& load,
                      const std::vector<int>& map, int nodes);

struct MoveStats
{
  int count = 0;
  double bytes = 0;
  double maxNodeBytes = 0;  // max over nodes of bytes sent plus received
};
MoveStats lbsimMoves(const SimModel& m, const std::vector<int>& from,
                     const std::vector<int>& to, int nodes);

void lbsimBuildCommGraph(SimModel& m);
void lbsimBuildKnnGraph(SimModel& m, int k);

// METIS on the model's graph with these vertex loads, as MetisLB weighs them
// (loads scaled to 1..256, edge weights the graph's).
std::vector<int> lbsimMetis(const SimModel& m, const std::vector<double>& load, int nodes,
                            bool kway, double ubvec);
// Relabel the parts of `fresh` to the current owners they overlap most, in
// migration bytes, greedily from the largest overlap.
std::vector<int> lbsimRelabel(const SimModel& m, const std::vector<int>& current,
                              const std::vector<int>& fresh, int nodes);

struct SimOptions
{
  int k = 6;                  // diffusion neighbours (+LBDiffusionNumNbors)
  bool ring = false;          // ring backbone by node index (the chare's default)
  std::string metric = "auto";  // comm, centroid, or auto (centroid with positions)
  double minImbalance = 0.10;   // +LBDiffusionMinImbalance
  double beta = 1.0;            // +LBDiffusionBeta
  double maxMoveFrac = 1.0;     // +LBDiffusionMaxMoveFrac
  bool rebuildGraph = false;    // rebuild the neighbour graph every step
  std::string costConfig;       // +LBCostConfig
  bool metisKway = false;
  double ubvec = 1.1;
  int debug = 0;
};

// What a strategy sees at one LB step.
struct StepInput
{
  const SimModel& model;
  const std::vector<double>& load;  // this step's object loads
  int nodes;
  int step;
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
};

std::unique_ptr<SimStrategy> lbsimMakeDiffusion(const SimOptions& opt);
std::unique_ptr<SimStrategy> lbsimMakeRemap(const SimOptions& opt);
std::unique_ptr<SimStrategy> lbsimMakeNone();

#endif
