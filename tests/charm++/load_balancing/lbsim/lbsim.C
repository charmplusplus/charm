// lbsim -- load-balancing simulator on N virtual nodes in one process.
//
// Reads +LBDump files (or generates a stencil in the program), places the
// objects with METIS, then runs a balancing strategy step by step, taking
// each step's object loads from the next dump of a +LBDumpSteps series. Every
// step it reports the strategy's result and, beside it, a scratch remap
// (METIS on the current loads, relabelled to the current owners) from the
// same state. See README.md for the options and the cost model.
#include "lbsim_dump.h"
#include "lbsim_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <time.h>
#include <vector>

namespace {

double now()
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

struct Options
{
  // synthetic input
  int nx = 0, ny = 0;
  std::string gridMap = "block";   // chain or block
  std::string gridLoad = "disc";   // uniform, step, disc, ramp
  double factor = 3.0;
  double ghostBytes = 4096;
  int iters = 6;
  // dump input
  std::vector<std::string> dumps;
  std::string centroidSpec;        // userdata:OFF:DIM:float|double, or none
  // both
  double objBytes = -1;            // migration size when the input has none
  int nodes = 0;
  std::string graph = "auto";      // comm, knn, auto
  int knn = 6;
  std::string start = "metis";     // metis, input
  std::string startLoads;          // uniform or first (default: uniform for a grid, first for dumps)
  int steps = -1;
  std::string strategy = "diffusion";
  bool compareRemap = true;
  double bw = 1e9;                 // migration bandwidth, bytes per second per node
  double unit = -1;                // seconds per load unit (grid default 1e-3, dumps 1)
  std::string csv;
  double checkFinalBelow = 0;      // exit 2 if the strategy's final max/avg is above
  int expectObjects = -1;          // exit 2 if the input does not have this many objects
  SimOptions sim;
};

void usage()
{
  printf(
      "usage: lbsim [input] [options]\n"
      " input, one of:\n"
      "  --grid NX NY            stencil generated in the program (objects i*NY+j, 4-point comm)\n"
      "    --map chain|block     its initial map (chain: strips along j)\n"
      "    --load uniform|step|disc|ramp, --factor F   load pattern (step: j < NY/2 is F)\n"
      "    --ghost-bytes B, --iters I                  bytes per comm record = B*I\n"
      "  --dump F [F ...]        +LBDump files (formats 3, 4, pos, pos-nnodes); several = a series\n"
      "    --centroid userdata:OFF:DIM:float|double | none   object centroids from LB user data\n"
      " placement and steps:\n"
      "  --nodes P               virtual nodes (default: the dump's PEs)\n"
      "  --graph comm|knn|auto   object graph for METIS and the cut (auto: comm if recorded)\n"
      "  --knn K                 neighbours per object for the centroid graph (6)\n"
      "  --start metis|input     initial map: METIS, or the input's own map\n"
      "  --start-loads uniform|first   loads METIS partitions at the start\n"
      "  --steps S               LB steps (default: series length, or 4)\n"
      "  --strategy diffusion|remap|none\n"
      "  --no-compare-remap      skip the scratch-remap comparison\n"
      " diffusion (lb-strategies decision code):\n"
      "  --k K (6) --ring --metric comm|centroid|auto --min-imbalance X (0.10) --beta B (1.0)\n"
      "  --max-move-frac F (1.0) --rebuild-graph --cost-config FILE --metis-kway --debug N\n"
      " cost model and output:\n"
      "  --obj-bytes B           migration size when the input has none\n"
      "  --bw B                  migration bandwidth per node, bytes/s (1e9)\n"
      "  --unit S                seconds per load unit (grid 1e-3, dumps 1)\n"
      "  --csv FILE              one row per step and strategy\n"
      "  --check-final-below X, --expect-objects N   exit 2 when not met\n");
}

bool parse(int argc, char** argv, Options& o)
{
  for (int i = 1; i < argc; i++)
  {
    const std::string a = argv[i];
    auto need = [&](int k) {
      if (i + k >= argc)
      {
        fprintf(stderr, "lbsim: %s needs %d argument(s)\n", a.c_str(), k);
        exit(1);
      }
    };
    if (a == "--grid") { need(2); o.nx = atoi(argv[++i]); o.ny = atoi(argv[++i]); }
    else if (a == "--map") { need(1); o.gridMap = argv[++i]; }
    else if (a == "--load") { need(1); o.gridLoad = argv[++i]; }
    else if (a == "--factor") { need(1); o.factor = atof(argv[++i]); }
    else if (a == "--ghost-bytes") { need(1); o.ghostBytes = atof(argv[++i]); }
    else if (a == "--iters") { need(1); o.iters = atoi(argv[++i]); }
    else if (a == "--dump")
    {
      while (i + 1 < argc && argv[i + 1][0] != '-') o.dumps.push_back(argv[++i]);
    }
    else if (a == "--centroid") { need(1); o.centroidSpec = argv[++i]; }
    else if (a == "--obj-bytes") { need(1); o.objBytes = atof(argv[++i]); }
    else if (a == "--nodes") { need(1); o.nodes = atoi(argv[++i]); }
    else if (a == "--graph") { need(1); o.graph = argv[++i]; }
    else if (a == "--knn") { need(1); o.knn = atoi(argv[++i]); }
    else if (a == "--start") { need(1); o.start = argv[++i]; }
    else if (a == "--start-loads") { need(1); o.startLoads = argv[++i]; }
    else if (a == "--steps") { need(1); o.steps = atoi(argv[++i]); }
    else if (a == "--strategy") { need(1); o.strategy = argv[++i]; }
    else if (a == "--no-compare-remap") o.compareRemap = false;
    else if (a == "--bw") { need(1); o.bw = atof(argv[++i]); }
    else if (a == "--unit") { need(1); o.unit = atof(argv[++i]); }
    else if (a == "--csv") { need(1); o.csv = argv[++i]; }
    else if (a == "--check-final-below") { need(1); o.checkFinalBelow = atof(argv[++i]); }
    else if (a == "--expect-objects") { need(1); o.expectObjects = atoi(argv[++i]); }
    else if (a == "--k") { need(1); o.sim.k = atoi(argv[++i]); }
    else if (a == "--ring") o.sim.ring = true;
    else if (a == "--metric") { need(1); o.sim.metric = argv[++i]; }
    else if (a == "--min-imbalance") { need(1); o.sim.minImbalance = atof(argv[++i]); }
    else if (a == "--beta") { need(1); o.sim.beta = atof(argv[++i]); }
    else if (a == "--max-move-frac") { need(1); o.sim.maxMoveFrac = atof(argv[++i]); }
    else if (a == "--rebuild-graph") o.sim.rebuildGraph = true;
    else if (a == "--cost-config") { need(1); o.sim.costConfig = argv[++i]; }
    else if (a == "--metis-kway") o.sim.metisKway = true;
    else if (a == "--debug") { need(1); o.sim.debug = atoi(argv[++i]); }
    else if (a == "-h" || a == "--help") { usage(); exit(0); }
    else
    {
      fprintf(stderr, "lbsim: unknown argument %s (--help lists them)\n", a.c_str());
      return false;
    }
  }
  if ((o.nx > 0) == !o.dumps.empty())
  {
    fprintf(stderr, "lbsim: give either --grid or --dump\n");
    return false;
  }
  return true;
}

// The lbdriver stencil (lb-strategies lbsim.C): partners in the order lbdriver
// sends to them, comm records of iters messages and iters*ghostBytes bytes.
void buildGrid(const Options& o, SimModel& m)
{
  const int nx = o.nx, ny = o.ny, P = o.nodes;
  m.n = nx * ny;
  m.om.assign(m.n, 1);
  m.oid.resize(m.n);
  m.migratable.assign(m.n, 1);
  m.size.assign(m.n, o.objBytes > 0 ? o.objBytes : o.ghostBytes + 16);
  m.sizeSource = "parameter";
  m.posDim = 2;
  m.pos.resize(2 * m.n);
  m.posSource = "grid cell (i, j)";
  m.inputMap.resize(m.n);
  int px = (int)std::sqrt((double)P);
  while (px > 1 && P % px != 0) px--;
  if (o.gridMap == "chain") px = 1;
  const int py = P / px;
  std::vector<double> w(m.n, 1.0);
  const double cx = nx * 0.30, cy = ny * 0.30, radius = 0.22 * std::min(nx, ny);
  for (int i = 0; i < nx; i++)
    for (int j = 0; j < ny; j++)
    {
      const int k = i * ny + j;
      m.oid[k] = k;
      m.pos[2 * k] = i;
      m.pos[2 * k + 1] = j;
      m.inputMap[k] = (i * px / nx) * py + (j * py / ny);
      if (o.gridLoad == "step") w[k] = (j < ny / 2) ? o.factor : 1.0;
      else if (o.gridLoad == "disc")
        w[k] = (std::sqrt((i - cx) * (i - cx) + (j - cy) * (j - cy)) <= radius) ? o.factor : 1.0;
      else if (o.gridLoad == "ramp") w[k] = 1.0 + (o.factor - 1.0) * i / std::max(1, nx - 1);
      const int di[4] = {-1, 1, 0, 0}, dj[4] = {0, 0, -1, 1};
      for (int q = 0; q < 4; q++)
      {
        const int ii = i + di[q], jj = j + dj[q];
        if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
        m.comm.push_back(SimComm{k, ii * ny + jj, o.iters, (double)o.iters * o.ghostBytes});
      }
    }
  m.loads.push_back(w);
  char buf[256];
  snprintf(buf, sizeof(buf), "generated in program: %dx%d stencil, %s map, %s load%s", nx, ny,
           o.gridMap.c_str(), o.gridLoad.c_str(),
           o.gridLoad == "uniform" ? "" : (" x" + std::to_string(o.factor).substr(0, 4)).c_str());
  m.source = buf;
  m.loadSource.push_back("generated in program");
  m.inputNodes = P;
  m.unit = o.unit > 0 ? o.unit : 1e-3;
}

struct CentroidSpec
{
  bool on = false;
  int off = 0, dim = 3;
  bool isFloat = true;
};

CentroidSpec parseCentroid(const std::string& s)
{
  CentroidSpec c;
  if (s.empty() || s == "none") return c;
  int off = 0, dim = 0;
  char type[16] = "";
  if (sscanf(s.c_str(), "userdata:%d:%d:%15s", &off, &dim, type) != 3 || dim < 1 || dim > 3 ||
      (strcmp(type, "float") != 0 && strcmp(type, "double") != 0))
  {
    fprintf(stderr, "lbsim: --centroid must be userdata:OFF:DIM:float|double or none\n");
    exit(1);
  }
  c.on = true;
  c.off = off;
  c.dim = dim;
  c.isFloat = strcmp(type, "float") == 0;
  return c;
}

void buildFromDumps(const Options& o, SimModel& m)
{
  std::map<std::pair<int, uint64_t>, int> index;
  CentroidSpec cs = parseCentroid(o.centroidSpec);
  for (size_t f = 0; f < o.dumps.size(); f++)
  {
    DumpData D;
    std::string err;
    if (!lbsimReadDump(o.dumps[f], D, err))
    {
      fprintf(stderr, "lbsim: %s", err.c_str());
      exit(1);
    }
    printf("lbsim> read %s: %s, %zu objects on %zu PEs, %zu comm records\n", o.dumps[f].c_str(),
           D.layout.c_str(), D.objs.size(), D.procs.size(), D.comm.size());
    std::vector<double> load;
    if (f == 0)
    {
      m.n = (int)D.objs.size();
      m.om.resize(m.n);
      m.oid.resize(m.n);
      m.migratable.resize(m.n);
      m.size.resize(m.n);
      // pupSize is 0 for an object that never packed, and stale in some
      // older dumps; those objects take the --obj-bytes size (default 1 KB).
      const double fallback = o.objBytes > 0 ? o.objBytes : 1024.0;
      int fromDump = 0;
      for (int i = 0; i < m.n; i++)
      {
        const DumpObj& d = D.objs[i];
        m.om[i] = d.omId;
        m.oid[i] = d.objId;
        m.migratable[i] = d.migratable;
        const double z = (double)lbsimDecodeSize(d.pupSize);
        m.size[i] = (z > 0 && z <= 1e9) ? z : fallback;
        if (z > 0 && z <= 1e9) fromDump++;
        index[{d.omId, d.objId}] = i;
      }
      char sbuf[128];
      if (2 * fromDump < m.n)
      {
        // Mostly unset: the few nonzero values are not trusted either.
        m.size.assign(m.n, fallback);
        snprintf(sbuf, sizeof(sbuf), "%.0f B each (dump pupSize set for only %d objects)", fallback, fromDump);
      }
      else
        snprintf(sbuf, sizeof(sbuf), "dump pupSize for %d objects, %.0f B for %d", fromDump, fallback,
                 m.n - fromDump);
      m.sizeSource = sbuf;
      // Positions: the "pos" layouts carry them; otherwise LB user data.
      const bool hasPos = !D.objs.empty() && !D.objs[0].position.empty();
      const bool hasUser = !D.objs.empty() && !D.objs[0].userData.empty();
      if (!cs.on && o.centroidSpec.empty() && hasUser && !hasPos && D.objs[0].userData.size() >= 12)
      {
        cs.on = true;
        printf("lbsim> centroids: LB user data bytes 0-11 read as 3 floats (ChaNGa's TaggedVector3D;"
               " --centroid overrides)\n");
      }
      if (hasPos && o.centroidSpec != "none")
      {
        m.posDim = (int)D.objs[0].position.size();
        m.pos.resize((size_t)m.n * m.posDim);
        for (int i = 0; i < m.n; i++)
          for (int a = 0; a < m.posDim; a++)
            m.pos[(size_t)i * m.posDim + a] = a < (int)D.objs[i].position.size() ? D.objs[i].position[a] : 0;
        m.posSource = "dump position field";
      }
      else if (cs.on)
      {
        m.posDim = cs.dim;
        m.pos.resize((size_t)m.n * m.posDim);
        const int w = cs.isFloat ? 4 : 8;
        for (int i = 0; i < m.n; i++)
        {
          const std::vector<unsigned char>& u = D.objs[i].userData;
          if ((int)u.size() < cs.off + w * cs.dim)
          {
            fprintf(stderr, "lbsim: object %d has %zu bytes of user data; --centroid needs %d\n", i,
                    u.size(), cs.off + w * cs.dim);
            exit(1);
          }
          for (int a = 0; a < cs.dim; a++)
          {
            double v;
            if (cs.isFloat) { float x; memcpy(&x, u.data() + cs.off + 4 * a, 4); v = x; }
            else memcpy(&v, u.data() + cs.off + 8 * a, 8);
            m.pos[(size_t)i * m.posDim + a] = v;
          }
        }
        m.posSource = "LB user data at offset " + std::to_string(cs.off);
      }
      // Object-to-object sends of the first dump.
      long other = 0;
      for (const DumpComm& c : D.comm)
      {
        if (c.srcProc != -1 || c.type != 2) { other++; continue; }
        auto a = index.find({c.senderOm, c.senderId}), b = index.find({c.destOm, c.destId});
        if (a == index.end() || b == index.end()) { other++; continue; }
        m.comm.push_back(SimComm{a->second, b->second, c.messages, (double)c.bytes});
      }
      if (other > 0)
        printf("lbsim>   %ld comm records not object-to-object within the dump (PE senders, PE or"
               " list receivers) are not used\n", other);
      m.inputMap = D.fromProc;
      m.inputNodes = 0;
      for (int p : D.fromProc) m.inputNodes = std::max(m.inputNodes, p + 1);
      m.inputNodes = std::max(m.inputNodes, (int)D.procs.size());
      load.resize(m.n);
      for (int i = 0; i < m.n; i++) load[i] = D.objs[i].wallTime;
    }
    else
    {
      load.assign(m.n, 0.0);
      int extra = 0, seen = 0;
      for (const DumpObj& d : D.objs)
      {
        auto it = index.find({d.omId, d.objId});
        if (it == index.end()) { extra++; continue; }
        load[it->second] = d.wallTime;
        seen++;
      }
      if (extra || seen != m.n)
        printf("lbsim>   %d objects of the first dump are missing here (load 0), %d new ones ignored\n",
               m.n - seen, extra);
    }
    m.loads.push_back(load);
    m.loadSource.push_back("dump file " + o.dumps[f]);
  }
  m.source = "read from dump file" + std::string(o.dumps.size() > 1 ? "s " : " ") + o.dumps[0] +
             (o.dumps.size() > 1 ? " .. " + o.dumps.back() : "");
  m.unit = o.unit > 0 ? o.unit : 1.0;
}

struct Row
{
  Measures ms;
  MoveStats mv;
  double tStep = 0, migTime = 0;
};

Row evaluate(const SimModel& m, const std::vector<double>& load, const std::vector<int>& from,
             const std::vector<int>& to, int nodes, double bw)
{
  Row r;
  r.ms = lbsimMeasure(m, load, to, nodes);
  r.mv = lbsimMoves(m, from, to, nodes);
  r.migTime = bw > 0 ? r.mv.maxNodeBytes / bw : 0;
  r.tStep = r.ms.maxLoad * m.unit + r.migTime;
  return r;
}

std::string fmtBytes(double b)
{
  char buf[32];
  if (b >= 1e9) snprintf(buf, sizeof(buf), "%.2f GB", b / 1e9);
  else if (b >= 1e6) snprintf(buf, sizeof(buf), "%.2f MB", b / 1e6);
  else if (b >= 1e3) snprintf(buf, sizeof(buf), "%.1f KB", b / 1e3);
  else snprintf(buf, sizeof(buf), "%.0f B", b);
  return buf;
}

void printRow(const char* label, const SimModel& m, const Row& r, bool moves)
{
  printf("  %-20s max/avg %6.3f", label, r.ms.maxAvg);
  if (moves)
    printf("  moved %7d (%s, max node %s)", r.mv.count, fmtBytes(r.mv.bytes).c_str(),
           fmtBytes(r.mv.maxNodeBytes).c_str());
  if (!m.xadj.empty()) printf("  cut %ld", r.ms.cutEdges);
  if (m.posDim > 0) printf("  spread %.3f", r.ms.spread);
  if (!m.xadj.empty()) printf("  pieces %d", r.ms.pieces);
  printf("  T %.4g s", r.tStep);
  if (moves) printf(" (load %.4g + mig %.4g)", r.ms.maxLoad * m.unit, r.migTime);
  printf("\n");
}

}  // namespace

int main(int argc, char** argv)
{
  Options o;
  if (!parse(argc, argv, o)) return 1;
  SimModel m;
  const double t0 = now();
  if (o.nx > 0)
  {
    if (o.nodes < 2)
    {
      fprintf(stderr, "lbsim: --grid needs --nodes (at least 2)\n");
      return 1;
    }
    buildGrid(o, m);
  }
  else buildFromDumps(o, m);
  const int nodes = o.nodes > 0 ? o.nodes : m.inputNodes;
  if (nodes < 2)
  {
    fprintf(stderr, "lbsim: need at least 2 nodes\n");
    return 1;
  }
  if (o.expectObjects >= 0 && m.n != o.expectObjects)
  {
    fprintf(stderr, "lbsim: CHECK FAILED: %d objects, expected %d\n", m.n, o.expectObjects);
    return 2;
  }

  if (o.graph == "comm" || (o.graph == "auto" && !m.comm.empty()))
  {
    if (m.comm.empty())
    {
      fprintf(stderr, "lbsim: --graph comm, but the input records no object-to-object sends\n");
      return 1;
    }
    lbsimBuildCommGraph(m);
  }
  else if (m.posDim > 0) lbsimBuildKnnGraph(m, o.knn);
  printf("lbsim> input %s\n", m.source.c_str());
  printf("lbsim>   %d objects, %d virtual nodes (input had %d), sizes: %s, positions: %s,"
         " comm records: %zu, object graph: %s (%zu edges)\n",
         m.n, nodes, m.inputNodes, m.sizeSource.c_str(),
         m.posDim ? (std::to_string(m.posDim) + "-D " + m.posSource).c_str() : "none", m.comm.size(),
         m.graphKind.empty() ? "none" : m.graphKind.c_str(), m.adj.size() / 2);

  // Which loads each step sees.
  const bool grid = o.nx > 0;
  const std::string startLoads = !o.startLoads.empty() ? o.startLoads : (grid ? "uniform" : "first");
  const int K = (int)m.loads.size();
  const int offset = (startLoads == "first" && K > 1) ? 1 : 0;
  const int steps = o.steps > 0 ? o.steps : (K > 1 ? K - offset : 4);
  auto loadsAt = [&](int s) -> int { return std::min(s - 1 + offset, K - 1); };  // s = 1..steps

  // Initial map.
  std::vector<int> map;
  if (o.start == "input")
  {
    if (nodes != m.inputNodes)
    {
      fprintf(stderr, "lbsim: --start input needs --nodes %d (the input's)\n", m.inputNodes);
      return 1;
    }
    map = m.inputMap;
  }
  else if (o.start == "metis")
  {
    if (m.xadj.empty())
    {
      fprintf(stderr, "lbsim: no object graph (no comm, no positions); use --start input\n");
      return 1;
    }
    const std::vector<double> w = (startLoads == "uniform") ? std::vector<double>(m.n, 1.0) : m.loads[0];
    map = lbsimMetis(m, w, nodes, o.sim.metisKway, o.sim.ubvec);
  }
  else
  {
    fprintf(stderr, "lbsim: --start must be metis or input\n");
    return 1;
  }
  {
    const Measures s0 = lbsimMeasure(m, startLoads == "uniform" ? std::vector<double>(m.n, 1.0) : m.loads[0], map, nodes);
    printf("lbsim> start: %s on %s loads: max/avg %.3f", o.start == "metis" ? "METIS" : "input map",
           startLoads == "uniform" ? "uniform" : "the first input step's", s0.maxAvg);
    if (!m.xadj.empty()) printf(", cut %ld, pieces %d", s0.cutEdges, s0.pieces);
    if (m.posDim) printf(", spread %.3f", s0.spread);
    printf("  [%.2f s to read and place]\n", now() - t0);
  }

  std::unique_ptr<SimStrategy> strat = o.strategy == "diffusion" ? lbsimMakeDiffusion(o.sim)
                                       : o.strategy == "remap"   ? lbsimMakeRemap(o.sim)
                                       : o.strategy == "none"    ? lbsimMakeNone()
                                                                 : nullptr;
  if (!strat)
  {
    fprintf(stderr, "lbsim: --strategy must be diffusion, remap or none\n");
    return 1;
  }
  std::unique_ptr<SimStrategy> remap = lbsimMakeRemap(o.sim);
  FILE* csv = NULL;
  if (!o.csv.empty())
  {
    csv = fopen(o.csv.c_str(), "w");
    if (csv)
      fprintf(csv, "step,loads,strategy,max_avg_before,max_avg,bound,moved,moved_bytes,max_node_bytes,"
                   "cut_edges,cut_weight,spread,pieces,t_step,t_load,t_mig,next_max_avg,decide_s\n");
  }
  printf("lbsim> cost model: T = max node load x %.3g s/unit + max over nodes of migrated bytes"
         " (in + out) / %.3g B/s\n", m.unit, o.bw);

  double totMain = 0, totMainNext = 0, totRemap = 0, finalMaxAvg = 0;
  for (int s = 1; s <= steps; s++)
  {
    const int li = loadsAt(s);
    const std::vector<double>& load = m.loads[li];
    const Measures before = lbsimMeasure(m, load, map, nodes);
    printf("step %d  loads: %s\n", s, m.loadSource[li].c_str());
    Row b;
    b.ms = before;
    b.tStep = before.maxLoad * m.unit;
    printRow("before", m, b, false);
    if (before.boundAvg > 1.0 + 1e-9)
      printf("  %-20s heaviest object bounds max/avg at %.3f\n", "", before.boundAvg);

    StepInput in{m, load, nodes, s};
    std::vector<int> newMap;
    std::string note;
    double td = now();
    strat->decide(in, map, newMap, note);
    td = now() - td;
    Row r = evaluate(m, load, map, newMap, nodes, o.bw);
    char label[64];
    snprintf(label, sizeof(label), "%s", strat->name());
    printRow(label, m, r, true);
    printf("  %-20s %s [%.3f s]\n", "", note.c_str(), td);
    double nextMaxAvg = -1;
    if (li + 1 < K && s < steps)
    {
      const Measures nx = lbsimMeasure(m, m.loads[li + 1], newMap, nodes);
      nextMaxAvg = nx.maxAvg;
      totMainNext += nx.maxLoad * m.unit + r.migTime;
      printf("  %-20s with the next step's loads: max/avg %.3f\n", "", nx.maxAvg);
    }
    totMain += r.tStep;
    finalMaxAvg = r.ms.maxAvg;
    if (csv)
      fprintf(csv, "%d,%s,%s,%.6f,%.6f,%.6f,%d,%.0f,%.0f,%ld,%.0f,%.6f,%d,%.6g,%.6g,%.6g,%.6f,%.4f\n", s,
              m.loadSource[li].c_str(), strat->name(), before.maxAvg, r.ms.maxAvg, before.boundAvg,
              r.mv.count, r.mv.bytes, r.mv.maxNodeBytes, r.ms.cutEdges, r.ms.cutWeight, r.ms.spread,
              r.ms.pieces, r.tStep, r.ms.maxLoad * m.unit, r.migTime, nextMaxAvg, td);

    if (o.compareRemap && o.strategy != "remap")
    {
      std::vector<int> rmap;
      std::string rnote;
      double tr = now();
      remap->decide(in, map, rmap, rnote);
      tr = now() - tr;
      Row rr = evaluate(m, load, map, rmap, nodes, o.bw);
      printRow("remap (same state)", m, rr, true);
      printf("  %-20s T(%s) - T(remap) = %+.4g s [%.3f s]\n", "", strat->name(), r.tStep - rr.tStep, tr);
      totRemap += rr.tStep;
      if (csv)
        fprintf(csv, "%d,%s,remap-compare,%.6f,%.6f,%.6f,%d,%.0f,%.0f,%ld,%.0f,%.6f,%d,%.6g,%.6g,%.6g,,%.4f\n",
                s, m.loadSource[li].c_str(), before.maxAvg, rr.ms.maxAvg, before.boundAvg, rr.mv.count,
                rr.mv.bytes, rr.mv.maxNodeBytes, rr.ms.cutEdges, rr.ms.cutWeight, rr.ms.spread,
                rr.ms.pieces, rr.tStep, rr.ms.maxLoad * m.unit, rr.migTime, tr);
    }
    map = newMap;
  }
  printf("lbsim> %s: final max/avg %.3f, sum of T over %d step(s) %.4g s", strat->name(), finalMaxAvg,
         steps, totMain);
  if (totMainNext > 0) printf(" (with each next step's loads: %.4g s)", totMainNext);
  printf("\n");
  if (csv) fclose(csv);
  printf("lbsim> done in %.2f s\n", now() - t0);
  if (o.checkFinalBelow > 0 && finalMaxAvg > o.checkFinalBelow)
  {
    fprintf(stderr, "lbsim: CHECK FAILED: final max/avg %.3f above %.3f\n", finalMaxAvg, o.checkFinalBelow);
    return 2;
  }
  return 0;
}
