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

double cpuNow()
{
  struct timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

struct Options
{
  // synthetic input
  int nx = 0, ny = 0;
  int gx = 0, gy = 0, gz = 0;      // 3-D stencil (--grid3)
  double faceBytes = 8192;         // bytes per face message per iteration (3-D)
  bool periodic = false;           // 3-D stencil wraps at the domain faces
  std::vector<std::string> patterns;  // 3-D load pattern terms, multiplied
  std::string gridMap = "block";   // chain or block
  std::string gridLoad = "disc";   // uniform, step, disc, ramp
  double factor = 3.0;
  double ghostBytes = 4096;
  int iters = 6;
  // dump input
  std::vector<std::string> dumps;
  std::string decideFile;          // --decide-loads: loads the strategies decide on
  std::string positionsFile;       // --positions: object positions for dumps without them
  std::string centroidSpec;        // userdata:OFF:DIM:float|double, or none
  // both
  double objBytes = -1;            // migration size when the input has none
  int nodes = 0;
  std::string graph = "auto";      // comm, knn, auto
  int knn = 6;
  std::string start = "metis";     // metis, input, sfc, sfc-morton
  std::string startLoads;          // uniform or first (default: uniform for a grid, first for dumps)
  int steps = -1;
  std::vector<std::string> strategies;  // specs NAME[:key=val,...]; default diffusion
  bool compareRemap = true;
  double bw = 1e9;                 // migration bandwidth, bytes per second per node
  double unit = -1;                // seconds per load unit (grid default 1e-3, dumps 1)
  double commIters = 0;            // comm records' bytes counted this many times per LB period
  double commBw = 0;               // bandwidth for that communication (default --bw)
  std::vector<double> ratios;      // computation-to-communication ratios for the ratio_t columns
  std::vector<double> overlapCaps{0.9};  // caps of the overlap fraction; the first is the strategies'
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
      "  --grid3 X Y Z           3-D stencil generated in the program (6 face neighbours)\n"
      "    --map block           its block map (--start input); --face-bytes B per face message (8192)\n"
      "    --periodic            wrap at the domain faces (default: no neighbour beyond a face)\n"
      "    --pattern TERM        load pattern term, repeatable; the terms multiply:\n"
      "        uniform | half:AXIS:F | grad:AXIS:F | sphere:CX,CY,CZ:R:F\n"
      "        | move:CX,CY,CZ:R:F:VX,VY,VZ | noise:A:SEED | noisestep:A:SEED\n"
      "        | blobs:N:A:SIGMA:SPEED:SEED   N Gaussian blobs, 1 + A sum exp(-d^2 / 2 SIGMA^2), moving\n"
      "          SPEED per step in random directions, reflected at the domain faces\n"
      "        | walk:S:SEED   per-object random walk: the load times exp(S u) each step, u in [-1, 1)\n"
      "        | amr:EVERY:FIRST:R:FMIN:FMAX:KEEP:SEED   from load step FIRST, every EVERY steps a sphere\n"
      "          of radius R objects at a random centre is multiplied by F in [FMIN, FMAX]; with KEEP > 0\n"
      "          the oldest region returns to 1 when more than KEEP are refined\n"
      "        (AXIS x|y|z; centres and velocities as fractions of each extent, R and SIGMA of the\n"
      "        smallest; amr R in objects)\n"
      "  --dump F [F ...]        +LBDump files (formats 3, 4, pos, pos-nnodes); several = a series\n"
      "    --decide-loads FILE   lines \"K omId objId load\": the strategies decide on these loads at\n"
      "                          input step K; the measures use the dumps' loads\n"
      "    --positions FILE      lines \"omId objId x y [z]\": object positions (replace the dump's)\n"
      "    --centroid userdata:OFF:DIM:float|double | none   object centroids from LB user data\n"
      " placement and steps:\n"
      "  --nodes P               virtual nodes (default: the dump's PEs)\n"
      "  --graph comm|knn|auto   object graph for METIS and the cut (auto: comm if recorded)\n"
      "  --knn K                 neighbours per object for the centroid graph (6)\n"
      "  --start metis|input|sfc|sfc-morton   initial map: METIS, the input's own map, or the equal-load\n"
      "                          split of the Hilbert (Morton) order; a strategy's start= overrides it\n"
      "  --start-loads uniform|first   loads METIS partitions at the start\n"
      "  --steps S               LB steps (default: series length, or 4)\n"
      "  --strategy SPEC         repeatable; each strategy runs from the same start:\n"
      "        diffusion[:floor=X,k=K,rebuild=1,beta=B,label=L]\n"
      "        diffusion-mp[:passes=N,target=X,cap=F,scale=node|uniform,k=K,progress=X,label=L,\n"
      "             graph=knn|hash|true,solve=cg|jacobi,tol=X,iters=T,omega=W,diag=0|1,lapw=0|1,\n"
      "             cutstop=0|1,eps=X,cutpasses=N,alpha=X,cutcheck=0|1,select=bytes|topo,order=1|2,regret=X,\n"
      "             frontier=0|1,\n"
      "             hash keys: cpn=X,level=L,refine=T,rlevels=R,homes=scan|uniform,adj=26|6,\n"
      "             keep=thresh|top,thresh=X,top=K,reg=adj|xchg] | remap | none\n"
      "        sfc[:curve=hilbert|morton,relabel=1,samples=S,label=L] | sfcinc[:curve=hilbert|morton,tol=X,label=L]\n"
      "        (diffusion-mp: multi-pass diffusion; plan, its name until 2026-12-19, is accepted)\n"
      "        hybrid[:every=K | rule=cut,ratio=R,mig0=F, ovcap=C, and every diffusion-mp key]: diffusion-mp\n"
      "             every step, with METIS + relabel before it every K steps, or when the valued cut growth\n"
      "             since the last re-partition reaches the migration estimate (lbsim_hybrid.C)\n"
      "        every strategy also takes start=metis|input|sfc|sfc-morton\n"
      "  --no-compare-remap      skip the scratch-remap comparison\n"
      " diffusion (DiffusionLB's decision code, src/ck-ldb):\n"
      "  --k K (6; ring + edges by bytes up to K; 2 or less: the ring) --min-imbalance X (0.10) --beta B (1.0)\n"
      "  --max-move-frac F (1.0) --rebuild-graph --cost-config FILE --metis-kway --debug N\n"
      " cost model and output:\n"
      "  --obj-bytes B           migration size when the input has none\n"
      "  --bw B                  migration bandwidth per node, bytes/s (1e9)\n"
      "  --unit S                seconds per load unit (grid 1e-3, dumps 1)\n"
      "  --comm-iters N          also report max over nodes of (load x unit + N x bytes the node sends\n"
      "                          to other nodes / --comm-bw), N comm-record volumes per LB period (0: off)\n"
      "  --comm-bw B             bandwidth for that term (default --bw)\n"
      "  --ratios R,R,...        also report each period's time at these computation-to-communication\n"
      "                          ratios (mean compute / mean communication of the start map on step 1's\n"
      "                          loads): additive max(c + m), and overlap max(max(c,m) + (1-ov) min(c,m)),\n"
      "                          ov = min(cap, 1 - 1/objects of the node); CSV columns ratio_t, ratio_t_next\n"
      "  --overlap-caps C,C,...  caps of ov (0.9); the first is the one hybrid rule=cut uses\n"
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
    else if (a == "--grid3")
    {
      need(3);
      o.gx = atoi(argv[++i]);
      o.gy = atoi(argv[++i]);
      o.gz = atoi(argv[++i]);
    }
    else if (a == "--face-bytes") { need(1); o.faceBytes = atof(argv[++i]); }
    else if (a == "--periodic") o.periodic = true;
    else if (a == "--pattern") { need(1); o.patterns.push_back(argv[++i]); }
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
    else if (a == "--strategy") { need(1); o.strategies.push_back(argv[++i]); }
    else if (a == "--no-compare-remap") o.compareRemap = false;
    else if (a == "--bw") { need(1); o.bw = atof(argv[++i]); }
    else if (a == "--unit") { need(1); o.unit = atof(argv[++i]); }
    else if (a == "--comm-iters") { need(1); o.commIters = atof(argv[++i]); }
    else if (a == "--comm-bw") { need(1); o.commBw = atof(argv[++i]); }
    else if (a == "--ratios" || a == "--overlap-caps")
    {
      need(1);
      std::vector<double>& v = a == "--ratios" ? o.ratios : o.overlapCaps;
      v.clear();
      for (const char* p = argv[++i]; *p;)
      {
        char* e;
        const double x = strtod(p, &e);
        if (e == p || x <= 0)
        {
          fprintf(stderr, "lbsim: %s takes positive numbers, comma-separated\n", a.c_str());
          exit(1);
        }
        v.push_back(x);
        p = *e == ',' ? e + 1 : e;
      }
    }
    else if (a == "--csv") { need(1); o.csv = argv[++i]; }
    else if (a == "--decide-loads") { need(1); o.decideFile = argv[++i]; }
    else if (a == "--positions") { need(1); o.positionsFile = argv[++i]; }
    else if (a == "--check-final-below") { need(1); o.checkFinalBelow = atof(argv[++i]); }
    else if (a == "--expect-objects") { need(1); o.expectObjects = atoi(argv[++i]); }
    else if (a == "--k") { need(1); o.sim.k = atoi(argv[++i]); }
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
  if ((o.nx > 0) + (o.gx > 0) + (!o.dumps.empty()) != 1)
  {
    fprintf(stderr, "lbsim: give one of --grid, --grid3 or --dump\n");
    return false;
  }
  if (o.strategies.empty()) o.strategies.push_back("diffusion");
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

// splitmix64: a reproducible uniform draw in [-1, 1) from (seed, a, b).
double noiseDraw(uint64_t seed, uint64_t a, uint64_t b)
{
  uint64_t z = seed * 0x9E3779B97F4A7C15ULL + a * 0xBF58476D1CE4E5B9ULL + b * 0x94D049BB133111EBULL + 1;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  return (double)(z >> 11) / (double)(1ULL << 52) - 1.0;
}

struct PatternTerm
{
  std::string kind;
  int axis = 0;
  double f = 1, r = 0, amp = 0;
  double c[3] = {0, 0, 0}, v[3] = {0, 0, 0};
  uint64_t seed = 0;
  // blobs: count, width, speed; centres and unit directions (fractions of the extents)
  int nblobs = 0;
  double sigma = 0, speed = 0;
  std::vector<double> bc, bv;
  // amr: schedule and the refined regions (object coordinates); active for load steps t <= s < until
  int every = 0, first = 0, keep = 0;
  double fmin = 1, fmax = 1;
  struct Region
  {
    int t, until;
    double c[3], f;
  };
  std::vector<Region> regions;
};

// x folded onto [0, 1] by reflection at 0 and 1.
double reflect01(double x)
{
  x = std::fmod(std::fabs(x), 2.0);
  return x > 1.0 ? 2.0 - x : x;
}

bool parseTriple(const std::string& t, double* out)
{
  return sscanf(t.c_str(), "%lf,%lf,%lf", &out[0], &out[1], &out[2]) == 3;
}

PatternTerm parsePattern(const std::string& spec)
{
  std::vector<std::string> f;
  size_t a = 0;
  for (size_t b; (b = spec.find(':', a)) != std::string::npos; a = b + 1) f.push_back(spec.substr(a, b - a));
  f.push_back(spec.substr(a));
  PatternTerm p;
  p.kind = f[0];
  auto axisOf = [&](const std::string& x) {
    if (x == "x") return 0;
    if (x == "y") return 1;
    if (x == "z") return 2;
    fprintf(stderr, "lbsim: pattern %s: axis must be x, y or z\n", spec.c_str());
    exit(1);
  };
  bool ok = true;
  if (p.kind == "uniform") ok = f.size() == 1;
  else if (p.kind == "half" || p.kind == "grad")
  {
    ok = f.size() == 3;
    if (ok) { p.axis = axisOf(f[1]); p.f = atof(f[2].c_str()); }
  }
  else if (p.kind == "sphere")
  {
    ok = f.size() == 4 && parseTriple(f[1], p.c);
    if (ok) { p.r = atof(f[2].c_str()); p.f = atof(f[3].c_str()); }
  }
  else if (p.kind == "move")
  {
    ok = f.size() == 5 && parseTriple(f[1], p.c) && parseTriple(f[4], p.v);
    if (ok) { p.r = atof(f[2].c_str()); p.f = atof(f[3].c_str()); }
  }
  else if (p.kind == "noise" || p.kind == "noisestep")
  {
    ok = f.size() == 3;
    if (ok) { p.amp = atof(f[1].c_str()); p.seed = strtoull(f[2].c_str(), NULL, 10); }
    ok = ok && p.amp >= 0 && p.amp < 1;
  }
  else if (p.kind == "blobs")
  {
    ok = f.size() == 6;
    if (ok)
    {
      p.nblobs = atoi(f[1].c_str());
      p.amp = atof(f[2].c_str());
      p.sigma = atof(f[3].c_str());
      p.speed = atof(f[4].c_str());
      p.seed = strtoull(f[5].c_str(), NULL, 10);
      ok = p.nblobs > 0 && p.sigma > 0 && p.amp >= 0 && p.speed >= 0;
      for (int b = 0; ok && b < p.nblobs; b++)
      {
        // Centres in [0.15, 0.85]; directions uniform on the sphere.
        double dir[3], len = 0;
        for (int a = 0; a < 3; a++) p.bc.push_back(0.5 + 0.35 * noiseDraw(p.seed, b, a));
        const double z = noiseDraw(p.seed, b, 3), phi = M_PI * noiseDraw(p.seed, b, 4);
        dir[0] = std::sqrt(1 - z * z) * std::cos(phi);
        dir[1] = std::sqrt(1 - z * z) * std::sin(phi);
        dir[2] = z;
        for (int a = 0; a < 3; a++) len += dir[a] * dir[a];
        for (int a = 0; a < 3; a++) p.bv.push_back(dir[a] / std::sqrt(len));
      }
    }
  }
  else if (p.kind == "walk")
  {
    ok = f.size() == 3;
    if (ok) { p.amp = atof(f[1].c_str()); p.seed = strtoull(f[2].c_str(), NULL, 10); }
    ok = ok && p.amp >= 0;
  }
  else if (p.kind == "amr")
  {
    ok = f.size() == 8;
    if (ok)
    {
      p.every = atoi(f[1].c_str());
      p.first = atoi(f[2].c_str());
      p.r = atof(f[3].c_str());
      p.fmin = atof(f[4].c_str());
      p.fmax = atof(f[5].c_str());
      p.keep = atoi(f[6].c_str());
      p.seed = strtoull(f[7].c_str(), NULL, 10);
      ok = p.every > 0 && p.first >= 0 && p.r > 0 && p.fmin > 0 && p.fmax >= p.fmin && p.keep >= 0;
    }
  }
  else ok = false;
  if (!ok)
  {
    fprintf(stderr, "lbsim: bad --pattern %s (--help lists the forms)\n", spec.c_str());
    exit(1);
  }
  return p;
}

// Block decomposition of an X x Y x Z grid onto P nodes: px*py*pz = P with
// the least block surface.
void blockShape(int X, int Y, int Z, int P, int& px, int& py, int& pz)
{
  double best = -1;
  px = P; py = pz = 1;
  for (int a = 1; a <= P; a++)
  {
    if (P % a) continue;
    for (int b = 1; b <= P / a; b++)
    {
      if ((P / a) % b) continue;
      const int c = P / a / b;
      const double bx = (double)X / a, by = (double)Y / b, bz = (double)Z / c;
      const double surf = bx * by + by * bz + bx * bz;
      if (best < 0 || surf < best - 1e-9) { best = surf; px = a; py = b; pz = c; }
    }
  }
}

// The 3-D stencil: object (i, j, l) is index (i*Y + j)*Z + l, at position
// (i, j, l); it sends one face message of faceBytes to each of its 6 face
// neighbours per iteration (fewer at the domain faces unless periodic).
// Loads: the product of the pattern terms, one vector per step when a term
// changes with the step.
void buildGrid3(const Options& o, SimModel& m, int steps)
{
  const int X = o.gx, Y = o.gy, Z = o.gz, P = o.nodes;
  m.n = X * Y * Z;
  m.om.assign(m.n, 1);
  m.oid.resize(m.n);
  m.migratable.assign(m.n, 1);
  m.size.assign(m.n, o.objBytes > 0 ? o.objBytes : 262144.0);
  m.sizeSource = "parameter";
  m.posDim = 3;
  m.pos.resize(3 * (size_t)m.n);
  m.posSource = "grid cell (i, j, l)";
  m.inputMap.resize(m.n);
  int px, py, pz;
  blockShape(X, Y, Z, P, px, py, pz);
  m.comm.reserve((size_t)m.n * 6);
  for (int i = 0; i < X; i++)
    for (int j = 0; j < Y; j++)
      for (int l = 0; l < Z; l++)
      {
        const int k = (i * Y + j) * Z + l;
        m.oid[k] = k;
        m.pos[3 * (size_t)k] = i;
        m.pos[3 * (size_t)k + 1] = j;
        m.pos[3 * (size_t)k + 2] = l;
        m.inputMap[k] = ((long)i * px / X * py + (long)j * py / Y) * pz + (long)l * pz / Z;
        const int d[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
        for (int q = 0; q < 6; q++)
        {
          int ii = i + d[q][0], jj = j + d[q][1], ll = l + d[q][2];
          if (o.periodic)
          {
            ii = (ii + X) % X;
            jj = (jj + Y) % Y;
            ll = (ll + Z) % Z;
          }
          if (ii < 0 || jj < 0 || ll < 0 || ii >= X || jj >= Y || ll >= Z) continue;
          const int r = (ii * Y + jj) * Z + ll;
          if (r != k) m.comm.push_back(SimComm{k, r, 1, o.faceBytes});
        }
      }
  std::vector<PatternTerm> terms;
  bool timeDependent = false;
  for (const std::string& t : o.patterns)
  {
    terms.push_back(parsePattern(t));
    const PatternTerm& p = terms.back();
    if (p.kind == "move" || p.kind == "noisestep" || p.kind == "walk" || p.kind == "amr" ||
        (p.kind == "blobs" && p.speed > 0))
      timeDependent = true;
  }
  const int ext[3] = {X, Y, Z};
  const double minExt = std::min({X, Y, Z});
  // One more load step than LB steps, so that with --start-loads first step s sees load step s.
  const int K = timeDependent ? std::max(1, steps) + 1 : 1;
  // AMR schedules: a region per event; with KEEP > 0 the oldest refined region
  // returns to 1 at the event that would leave more than KEEP refined.
  for (size_t ti = 0; ti < terms.size(); ti++)
  {
    PatternTerm& p = terms[ti];
    if (p.kind != "amr") continue;
    for (int j = 0, t = p.first; t < K; j++, t += p.every)
    {
      PatternTerm::Region g;
      g.t = t;
      g.until = 1 << 30;
      for (int a = 0; a < 3; a++)
      {
        const double u = 0.5 * (noiseDraw(p.seed, j, a) + 1.0);
        const double lo = std::min(p.r, 0.5 * ext[a]), hi = std::max(lo, ext[a] - p.r);
        g.c[a] = lo + u * (hi - lo);
      }
      g.f = p.fmin + (p.fmax - p.fmin) * 0.5 * (noiseDraw(p.seed, j, 3) + 1.0);
      p.regions.push_back(g);
      int active = 0;
      for (const auto& q : p.regions) active += q.until > t;
      int coarsened = -1;
      if (p.keep > 0 && active > p.keep)
        for (size_t q = 0; q < p.regions.size(); q++)
          if (p.regions[q].until > t) { p.regions[q].until = t; coarsened = (int)q; break; }
      long inside = 0;
      for (int k = 0; k < m.n; k++)
      {
        double r2 = 0.0;
        for (int a = 0; a < 3; a++)
        {
          const double dd = m.pos[3 * (size_t)k + a] + 0.5 - g.c[a];
          r2 += dd * dd;
        }
        inside += r2 <= p.r * p.r;
      }
      printf("lbsim> amr event %d at load step %d: refine the sphere at (%.1f, %.1f, %.1f) radius %.1f objects"
             " (%ld objects) x %.2f", j + 1, t + 1, g.c[0], g.c[1], g.c[2], p.r, inside, g.f);
      if (coarsened >= 0) printf("; coarsen region %d (refined at load step %d)", coarsened + 1, p.regions[coarsened].t + 1);
      printf("\n");
    }
  }
  std::vector<std::vector<double>> walkLog(terms.size());
  for (size_t ti = 0; ti < terms.size(); ti++)
    if (terms[ti].kind == "walk") walkLog[ti].assign(m.n, 0.0);
  for (int s = 0; s < K; s++)
  {
    std::vector<double> w(m.n, 1.0);
    for (size_t ti = 0; ti < terms.size(); ti++)
      if (terms[ti].kind == "walk" && s > 0)
        for (int k = 0; k < m.n; k++) walkLog[ti][k] += terms[ti].amp * noiseDraw(terms[ti].seed, k, s);
    for (int k = 0; k < m.n; k++)
    {
      const double x[3] = {m.pos[3 * (size_t)k], m.pos[3 * (size_t)k + 1], m.pos[3 * (size_t)k + 2]};
      double f = 1.0;
      for (size_t ti = 0; ti < terms.size(); ti++)
      {
        const PatternTerm& p = terms[ti];
        if (p.kind == "half") f *= (x[p.axis] < ext[p.axis] / 2) ? p.f : 1.0;
        else if (p.kind == "grad") f *= 1.0 + (p.f - 1.0) * x[p.axis] / std::max(1, ext[p.axis] - 1);
        else if (p.kind == "sphere" || p.kind == "move")
        {
          const double t = p.kind == "move" ? s : 0.0;
          double r2 = 0.0;
          for (int a = 0; a < 3; a++)
          {
            const double c = (p.c[a] + t * p.v[a]) * ext[a];
            r2 += (x[a] + 0.5 - c) * (x[a] + 0.5 - c);
          }
          const double R = p.r * minExt;
          f *= (r2 <= R * R) ? p.f : 1.0;
        }
        else if (p.kind == "noise") f *= 1.0 + p.amp * noiseDraw(p.seed, k, 0);
        else if (p.kind == "noisestep") f *= 1.0 + p.amp * noiseDraw(p.seed, k, s + 1);
        else if (p.kind == "blobs")
        {
          const double sg = p.sigma * minExt;
          double sum = 0.0;
          for (int b = 0; b < p.nblobs; b++)
          {
            double r2 = 0.0;
            for (int a = 0; a < 3; a++)
            {
              const double c = reflect01(p.bc[3 * b + a] + s * p.speed * p.bv[3 * b + a]) * ext[a];
              r2 += (x[a] + 0.5 - c) * (x[a] + 0.5 - c);
            }
            sum += std::exp(-r2 / (2 * sg * sg));
          }
          f *= 1.0 + p.amp * sum;
        }
        else if (p.kind == "walk") f *= std::exp(walkLog[ti][k]);
        else if (p.kind == "amr")
          for (const auto& g : p.regions)
          {
            if (s < g.t || s >= g.until) continue;
            double r2 = 0.0;
            for (int a = 0; a < 3; a++) r2 += (x[a] + 0.5 - g.c[a]) * (x[a] + 0.5 - g.c[a]);
            if (r2 <= p.r * p.r) f *= g.f;
          }
      }
      w[k] = f;
    }
    m.loads.push_back(w);
    m.loadSource.push_back(timeDependent ? "generated in program, step " + std::to_string(s + 1)
                                         : "generated in program");
  }
  std::string pat;
  for (const std::string& t : o.patterns) pat += (pat.empty() ? "" : " * ") + t;
  if (pat.empty()) pat = "uniform";
  char buf[512];
  snprintf(buf, sizeof(buf),
           "generated in program: %dx%dx%d %sstencil, 6 faces x %.0f B per iteration, objects %.0f B,"
           " block map %dx%dx%d, load pattern %s%s",
           X, Y, Z, o.periodic ? "periodic " : "", o.faceBytes, m.size[0], px, py, pz, pat.c_str(),
           timeDependent ? (" (" + std::to_string(K) + " load steps)").c_str() : " (static)");
  m.source = buf;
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
      if (!o.positionsFile.empty())
      {
        // Lines "omId objId x y [z]", every object once; the first line sets the dimension.
        FILE* pf = fopen(o.positionsFile.c_str(), "r");
        if (pf == NULL) { fprintf(stderr, "lbsim: cannot open %s\n", o.positionsFile.c_str()); exit(1); }
        std::vector<double> pos;
        std::vector<char> seen(m.n, 0);
        int dim = 0, set = 0;
        char line[512];
        while (fgets(line, sizeof(line), pf))
        {
          int om;
          unsigned long long id;
          double v[3];
          const int got = sscanf(line, "%d %llu %lf %lf %lf", &om, &id, &v[0], &v[1], &v[2]);
          if (got < 4) continue;
          if (dim == 0) { dim = got - 2; pos.assign((size_t)m.n * dim, 0.0); }
          auto it = index.find({om, (uint64_t)id});
          if (it == index.end() || got - 2 != dim) continue;
          for (int a = 0; a < dim; a++) pos[(size_t)it->second * dim + a] = v[a];
          set += !seen[it->second];
          seen[it->second] = 1;
        }
        fclose(pf);
        if (set != m.n)
        {
          fprintf(stderr, "lbsim: %s gives positions for %d of %d objects\n", o.positionsFile.c_str(), set, m.n);
          exit(1);
        }
        m.posDim = dim;
        m.pos = pos;
        m.posSource = "file " + o.positionsFile;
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
  if (!o.decideFile.empty())
  {
    // Lines "K omId objId load": the load the strategies decide on at input step K (1-based);
    // objects not listed keep the measured load.
    m.decideLoads = m.loads;
    FILE* f = fopen(o.decideFile.c_str(), "r");
    if (f == NULL) { fprintf(stderr, "lbsim: cannot open %s\n", o.decideFile.c_str()); exit(1); }
    int k, om, set = 0, missing = 0;
    unsigned long long id;
    double v;
    while (fscanf(f, "%d %d %llu %lf", &k, &om, &id, &v) == 4)
    {
      auto it = index.find({om, (uint64_t)id});
      if (k < 1 || k > (int)m.decideLoads.size() || it == index.end()) { missing++; continue; }
      m.decideLoads[k - 1][it->second] = v;
      set++;
    }
    fclose(f);
    printf("lbsim> strategies decide on the loads in %s (%d values, %d not matched); measures use the dumps\n",
           o.decideFile.c_str(), set, missing);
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
  double tLoadComm = 0;  // max over nodes of load x unit + comm time per LB period
};

// The period's time with communication: max over nodes of compute plus the
// time to send its cross-node bytes commIters times.
double loadCommTime(const SimModel& m, const Measures& ms, double commIters, double commBw)
{
  double t = 0.0;
  for (size_t q = 0; q < ms.nodeLoad.size(); q++)
    t = std::max(t, ms.nodeLoad[q] * m.unit + (commBw > 0 ? commIters * ms.nodeCut[q] / commBw : 0.0));
  return t;
}

Row evaluate(const SimModel& m, const std::vector<double>& load, const std::vector<int>& from,
             const std::vector<int>& to, int nodes, double bw, double commIters, double commBw)
{
  Row r;
  r.ms = lbsimMeasure(m, load, to, nodes);
  r.mv = lbsimMoves(m, from, to, nodes);
  r.migTime = bw > 0 ? r.mv.maxNodeBytes / bw : 0;
  r.tStep = r.ms.maxLoad * m.unit + r.migTime;
  r.tLoadComm = loadCommTime(m, r.ms, commIters, commBw);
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
  {
    printf("  moved %7d (%s, max node %s)", r.mv.count, fmtBytes(r.mv.bytes).c_str(),
           fmtBytes(r.mv.maxNodeBytes).c_str());
    if (r.mv.count && !m.xadj.empty())
      printf("  hops %.2f/%d%s", r.mv.hopMean, r.mv.hopMax,
             r.mv.hopUnreached ? (" (" + std::to_string(r.mv.hopUnreached) + " unreached)").c_str() : "");
  }
  if (!m.comm.empty()) printf("  cut %s", fmtBytes(r.ms.cutBytes).c_str());
  else if (!m.xadj.empty()) printf("  cut %ld", r.ms.cutEdges);
  if (m.posDim > 0) printf("  spread %.3f", r.ms.spread);
  if (!m.xadj.empty()) printf("  pieces %d (max %d)  s/v %.3f (max %.3f)", r.ms.pieces, r.ms.maxPieces, r.ms.svMean,
                              r.ms.svMax);
  printf("  T %.4g s", r.tStep);
  if (moves) printf(" (load %.4g + mig %.4g)", r.ms.maxLoad * m.unit, r.migTime);
  printf("\n");
}

// A strategy spec: NAME[:key=val,key=val...], options on top of the global ones.
std::unique_ptr<SimStrategy> makeStrategy(const std::string& spec, const SimOptions& base, std::string& kind,
                                          std::string& start)
{
  SimOptions o = base;
  const size_t colon = spec.find(':');
  kind = spec.substr(0, colon);
  if (colon != std::string::npos)
  {
    std::string rest = spec.substr(colon + 1);
    size_t a = 0;
    while (a <= rest.size())
    {
      size_t b = rest.find(',', a);
      if (b == std::string::npos) b = rest.size();
      const std::string kv = rest.substr(a, b - a);
      const size_t eq = kv.find('=');
      if (eq == std::string::npos)
      {
        fprintf(stderr, "lbsim: strategy %s: %s is not key=val\n", spec.c_str(), kv.c_str());
        exit(1);
      }
      const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
      if (k == "metric") o.metric = v;
      else if (k == "floor") o.minImbalance = atof(v.c_str());
      else if (k == "k") o.k = atoi(v.c_str());
      else if (k == "rebuild") o.rebuildGraph = atoi(v.c_str()) != 0;
      else if (k == "beta") o.beta = atof(v.c_str());
      else if (k == "passes") o.passes = atoi(v.c_str());
      else if (k == "target") o.target = atof(v.c_str());
      else if (k == "cap") o.capFrac = atof(v.c_str());
      else if (k == "scale")
      {
        if (v != "node" && v != "uniform")
        {
          fprintf(stderr, "lbsim: strategy %s: scale must be node or uniform\n", spec.c_str());
          exit(1);
        }
        o.capUniform = v == "uniform";
      }
      else if (k == "progress") o.progress = atof(v.c_str());
      else if (k == "graph") o.graph = v;
      else if (k == "solve")
      {
        if (v != "cg" && v != "jacobi")
        {
          fprintf(stderr, "lbsim: strategy %s: solve must be cg or jacobi\n", spec.c_str());
          exit(1);
        }
        o.solve = v;
      }
      else if (k == "tol") { o.cgTol = atof(v.c_str()); o.sfcTol = o.cgTol; }
      else if (k == "iters") o.jacobiIters = std::max(1, atoi(v.c_str()));
      else if (k == "omega") o.jacobiOmega = atof(v.c_str());
      else if (k == "diag") o.diag = atoi(v.c_str()) != 0;
      else if (k == "lapw") o.lapWeights = atoi(v.c_str()) != 0;
      else if (k == "cutstop") o.cutStop = atoi(v.c_str()) != 0;
      else if (k == "eps") o.cutEps = atof(v.c_str());
      else if (k == "cutpasses") o.cutPasses = std::max(1, atoi(v.c_str()));
      else if (k == "alpha") o.cutAlpha = atof(v.c_str());
      else if (k == "cutcheck") o.cutCheck = atoi(v.c_str()) != 0;
      else if (k == "select")
      {
        if (v != "bytes" && v != "topo")
        {
          fprintf(stderr, "lbsim: strategy %s: select must be bytes or topo\n", spec.c_str());
          exit(1);
        }
        o.select = v;
      }
      else if (k == "order")
      {
        o.selOrder = atoi(v.c_str());
        if (o.selOrder != 1 && o.selOrder != 2)
        {
          fprintf(stderr, "lbsim: strategy %s: order must be 1 or 2\n", spec.c_str());
          exit(1);
        }
      }
      else if (k == "regret") o.regretW = atof(v.c_str());
      else if (k == "frontier") o.selFrontier = atoi(v.c_str()) != 0;
      else if (k == "level") o.hash.level = atoi(v.c_str());
      else if (k == "cpn") o.hash.cellsPerNode = atof(v.c_str());
      else if (k == "refine") o.hash.refineAbove = atoi(v.c_str());
      else if (k == "rlevels") o.hash.refineLevels = atoi(v.c_str());
      else if (k == "homes")
      {
        if (v != "scan" && v != "uniform")
        {
          fprintf(stderr, "lbsim: strategy %s: homes must be scan or uniform\n", spec.c_str());
          exit(1);
        }
        o.hash.homesScan = v == "scan";
      }
      else if (k == "adj") o.hash.adjCells = atoi(v.c_str());
      else if (k == "keep")
      {
        if (v != "thresh" && v != "top")
        {
          fprintf(stderr, "lbsim: strategy %s: keep must be thresh or top\n", spec.c_str());
          exit(1);
        }
        o.hash.keepTop = v == "top";
      }
      else if (k == "thresh") o.hash.thresh = atof(v.c_str());
      else if (k == "top") o.hash.top = std::max(1, atoi(v.c_str()));
      else if (k == "reg")
      {
        if (v != "adj" && v != "xchg")
        {
          fprintf(stderr, "lbsim: strategy %s: reg must be adj or xchg\n", spec.c_str());
          exit(1);
        }
        o.hash.regAdjacent = v == "adj";
      }
      else if (k == "curve")
      {
        if (v != "hilbert" && v != "morton")
        {
          fprintf(stderr, "lbsim: strategy %s: curve must be hilbert or morton\n", spec.c_str());
          exit(1);
        }
        o.sfcHilbert = v == "hilbert";
      }
      else if (k == "relabel") o.sfcRelabel = atoi(v.c_str()) != 0;
      else if (k == "samples") o.sfcSamples = std::max(1, atoi(v.c_str()));
      else if (k == "start") o.start = v;
      else if (k == "label") o.label = v;
      else if (k == "every") o.hybEvery = atoi(v.c_str());
      else if (k == "rule")
      {
        if (v != "cut")
        {
          fprintf(stderr, "lbsim: strategy %s: rule must be cut\n", spec.c_str());
          exit(1);
        }
        o.hybRule = true;
      }
      else if (k == "ratio") o.hybRatio = atof(v.c_str());
      else if (k == "mig0") o.migPrior = atof(v.c_str());
      else if (k == "ovcap") o.overlapCap = atof(v.c_str());
      else
      {
        fprintf(stderr, "lbsim: strategy %s: unknown key %s\n", spec.c_str(), k.c_str());
        exit(1);
      }
      a = b + 1;
    }
  }
  start = o.start;
  if (kind == "diffusion") return lbsimMakeDiffusion(o);
  if (kind == "diffusion-mp" || kind == "plan") return lbsimMakeMultipass(o);  // plan: name until 2026-12-19
  if (kind == "remap") return lbsimMakeRemap(o);
  if (kind == "none") return lbsimMakeNone();
  if (kind == "sfc") return lbsimMakeSfc(o);
  if (kind == "sfcinc") return lbsimMakeSfcInc(o);
  if (kind == "hybrid") return lbsimMakeHybrid(o);
  fprintf(stderr, "lbsim: unknown strategy %s (diffusion, diffusion-mp, remap, none, sfc, sfcinc, hybrid)\n", kind.c_str());
  exit(1);
}

struct Totals
{
  std::string name;
  double finalMaxAvg = 0, sumT = 0, sumLoadT = 0, sumMaxNodeBytes = 0, sumNext = 0;
  long moved = 0;
  double movedBytes = 0;
  double finalCut = 0;
  int finalPieces = 0;
};

}  // namespace

void lbsimInitUserDataLayout();

int main(int argc, char** argv)
{
  lbsimInitUserDataLayout();
  Options o;
  if (!parse(argc, argv, o)) return 1;
  SimModel m;
  const double t0 = now();
  if (o.nx > 0 || o.gx > 0)
  {
    if (o.nodes < 2)
    {
      fprintf(stderr, "lbsim: --grid and --grid3 need --nodes (at least 2)\n");
      return 1;
    }
    if (o.nx > 0) buildGrid(o, m);
    else buildGrid3(o, m, o.steps > 0 ? o.steps : 4);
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
  const bool grid = o.nx > 0 || o.gx > 0;
  const std::string startLoads = !o.startLoads.empty() ? o.startLoads : (grid ? "uniform" : "first");
  const int K = (int)m.loads.size();
  const int offset = (startLoads == "first" && K > 1) ? 1 : 0;
  const int steps = o.steps > 0 ? o.steps : (K > 1 ? K - offset : 4);
  auto loadsAt = [&](int s) -> int { return std::min(s - 1 + offset, K - 1); };  // s = 1..steps

  // Initial maps: --start for every strategy without its own start=.
  const std::vector<double> startW =
      (startLoads == "uniform") ? std::vector<double>(m.n, 1.0) : m.loads[0];
  std::map<std::string, std::vector<int>> startMaps;
  auto startMapFor = [&](const std::string& kind) -> const std::vector<int>& {
    auto it = startMaps.find(kind);
    if (it != startMaps.end()) return it->second;
    const double ts = now();
    std::vector<int> sm;
    if (kind == "input")
    {
      if (nodes != m.inputNodes)
      {
        fprintf(stderr, "lbsim: --start input needs --nodes %d (the input's)\n", m.inputNodes);
        exit(1);
      }
      sm = m.inputMap;
    }
    else if (kind == "metis")
    {
      if (m.xadj.empty())
      {
        fprintf(stderr, "lbsim: no object graph (no comm, no positions); use --start input\n");
        exit(1);
      }
      sm = lbsimMetis(m, startW, nodes, o.sim.metisKway, o.sim.ubvec);
    }
    else if (kind == "sfc" || kind == "sfc-morton")
    {
      if (m.posDim == 0)
      {
        fprintf(stderr, "lbsim: --start %s needs object positions\n", kind.c_str());
        exit(1);
      }
      sm = lbsimSfcPartition(m, startW, nodes, kind == "sfc");
    }
    else
    {
      fprintf(stderr, "lbsim: start must be metis, input, sfc or sfc-morton (got %s)\n", kind.c_str());
      exit(1);
    }
    const Measures s0 = lbsimMeasure(m, startW, sm, nodes);
    printf("lbsim> start %s: %s on %s loads: max/avg %.3f", kind.c_str(),
           kind == "metis" ? "METIS" : kind == "input" ? "input map" : kind == "sfc" ? "Hilbert split" : "Morton split",
           startLoads == "uniform" ? "uniform" : "the first input step's", s0.maxAvg);
    if (!m.comm.empty()) printf(", cut %s", fmtBytes(s0.cutBytes).c_str());
    if (!m.xadj.empty()) printf(", cut edges %ld, pieces %d, surface/volume %.3f (max %.3f)", s0.cutEdges, s0.pieces,
                                s0.svMean, s0.svMax);
    if (m.posDim) printf(", spread %.3f", s0.spread);
    printf("  [%.2f s; %.2f s since start]\n", now() - ts, now() - t0);
    return startMaps.emplace(kind, sm).first->second;
  };
  startMapFor(o.start);

  // Communication coefficient (seconds per cross-node byte per period) at
  // computation-to-communication ratio 1: mean node compute over mean node
  // communication of the start map on step 1's loads.
  double commCoefRef = 0.0;
  if (!m.comm.empty())
  {
    const std::vector<double>& l1 = m.loads[loadsAt(1)];
    const Measures r0 = lbsimMeasure(m, l1, startMapFor(o.start), nodes);
    double tot = 0.0;
    for (double x : l1) tot += x;
    if (r0.cutBytes > 0) commCoefRef = tot * m.unit / r0.cutBytes;
    for (double R : o.ratios)
      printf("lbsim> ratio %g: communication %.4g s per cross-node byte per period (mean compute %.4g s, mean"
             " communication %.4g s per node on the start map)\n", R, commCoefRef / R, tot * m.unit / nodes,
             commCoefRef / R * r0.cutBytes / nodes);
  }
  o.sim.commCoefRef = commCoefRef;
  o.sim.bw = o.bw;
  o.sim.overlapCap = o.overlapCaps[0];
  // Each period's time at every ratio: additive (a<R>) and overlap with each cap (o<R>c<cap>).
  auto ratioTimes = [&](const Measures& ms) -> std::string {
    std::string out;
    if (o.ratios.empty() || commCoefRef <= 0) return out;
    char b[64];
    std::vector<double> tOv(o.overlapCaps.size());
    for (double R : o.ratios)
    {
      const double coef = commCoefRef / R;
      double tAdd = 0.0;
      std::fill(tOv.begin(), tOv.end(), 0.0);
      for (size_t q = 0; q < ms.nodeLoad.size(); q++)
      {
        const double c = ms.nodeLoad[q] * m.unit, mm = coef * ms.nodeCut[q];
        tAdd = std::max(tAdd, c + mm);
        for (size_t j = 0; j < tOv.size(); j++)
          tOv[j] = std::max(tOv[j], lbsimOverlapTime(c, mm, ms.nodeObjs[q], o.overlapCaps[j]));
      }
      snprintf(b, sizeof(b), "a%g=%.6g;", R, tAdd);
      out += b;
      for (size_t j = 0; j < tOv.size(); j++)
      {
        snprintf(b, sizeof(b), "o%gc%g=%.6g;", R, o.overlapCaps[j], tOv[j]);
        out += b;
      }
    }
    return out;
  };

  FILE* csv = NULL;
  if (!o.csv.empty())
  {
    csv = fopen(o.csv.c_str(), "w");
    if (csv)
      fprintf(csv, "step,loads,strategy,max_avg_before,max_avg,bound,moved,moved_bytes,max_node_bytes,"
                   "hop_mean,hop_max,cut_edges,cut_weight,cut_bytes,spread,pieces,max_pieces,"
                   "plan_passes,plan_hops_mean,plan_hops_max,gran_err,t_step,t_load,t_mig,next_max_avg,"
                   "t_load_next,max_node_cut,t_load_comm,t_load_comm_next,decide_s,sv_mean,sv_max,start,decide_cpu_s,"
                   "chunk_hop_mean,chunk_hop_max,g_scans,g_allreduces,g_allgathers,g_alltoalls,g_gathers,g_bcasts,"
                   "g_allgather_bytes,g_alltoall_bytes,g_gather_bytes,g_bcast_bytes,g_ops,g_barriers,p2p_msgs,p2p_bytes,"
                   "extra,ratio_t,ratio_t_next\n");
  }
  auto csvRow = [&](int s, int li, const char* name, const Measures& before, const Row& r, const StratInfo& si,
                    double nextMaxAvg, double tNext, double tCommNext, double td, const std::string& startKind,
                    double tdCpu, const std::string& rt, const std::string& rtNext) {
    if (!csv) return;
    fprintf(csv,
            "%d,\"%s\",%s,%.6f,%.6f,%.6f,%d,%.0f,%.0f,%.4f,%d,%ld,%.0f,%.0f,%.6f,%d,%d,%d,%.4f,%d,%.5f,%.6g,%.6g,"
            "%.6g,%.6f,%.6g,%.0f,%.6g,%.6g,%.6f,%.5f,%.5f,%s,%.6f,%.4f,%d,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%.0f,%.0f,\"%s\","
            "%d,%.0f,%.0f,\"%s\",\"%s\",\"%s\"\n",
            s, m.loadSource[li].c_str(), name, before.maxAvg, r.ms.maxAvg, before.boundAvg, r.mv.count,
            r.mv.bytes, r.mv.maxNodeBytes, r.mv.hopMean, r.mv.hopMax, r.ms.cutEdges, r.ms.cutWeight,
            r.ms.cutBytes, r.ms.spread, r.ms.pieces, r.ms.maxPieces, si.passes, si.planHopsMean, si.planHopsMax,
            si.granErr, r.tStep, r.ms.maxLoad * m.unit, r.migTime, nextMaxAvg, tNext, r.ms.maxNodeCut,
            r.tLoadComm, tCommNext, td, r.ms.svMean, r.ms.svMax, startKind.c_str(), tdCpu, si.chunkHopMean,
            si.chunkHopMax, si.g.scans, si.g.allreduces, si.g.allgathers, si.g.alltoalls, si.g.gathers, si.g.bcasts,
            si.g.allgatherBytes, si.g.alltoallBytes, si.g.gatherBytes, si.g.bcastBytes, si.g.what.c_str(),
            si.g.barriers, si.g.p2pMsgs, si.g.p2pBytes, si.extra.c_str(), rt.c_str(), rtNext.c_str());
  };
  printf("lbsim> cost model: T = max node load x %.3g s/unit + max over nodes of migrated bytes"
         " (in + out) / %.3g B/s\n", m.unit, o.bw);
  const double commBw = o.commBw > 0 ? o.commBw : o.bw;
  if (o.commIters > 0)
    printf("lbsim> with communication: max over nodes of (load x %.3g + %.3g x bytes sent to other nodes /"
           " %.3g B/s), in the CSV as t_load_comm\n", m.unit, o.commIters, commBw);

  std::vector<Totals> totals;
  std::unique_ptr<SimStrategy> remap = lbsimMakeRemap(o.sim);
  for (const std::string& spec : o.strategies)
  {
    std::string kind, startKind;
    std::unique_ptr<SimStrategy> strat = makeStrategy(spec, o.sim, kind, startKind);
    if (startKind.empty()) startKind = o.start;
    std::vector<int> map = startMapFor(startKind);
    Totals tot;
    printf("lbsim> strategy %s (%s), start %s\n", strat->name(), spec.c_str(), startKind.c_str());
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

      const std::vector<double>& dload = m.decideLoads.empty() ? load : m.decideLoads[li];
      StepInput in{m, dload, nodes, s, li};
      std::vector<int> newMap;
      std::string note;
      strat->info = StratInfo();
      double td = now(), tdCpu = cpuNow();
      strat->decide(in, map, newMap, note);
      td = now() - td - strat->info.diagWall;
      tdCpu = cpuNow() - tdCpu - strat->info.diagCpu;
      Row r = evaluate(m, load, map, newMap, nodes, o.bw, o.commIters, commBw);
      printRow(strat->name(), m, r, true);
      printf("  %-20s %s [%.3f s, cpu %.3f s]\n", "", note.c_str(), td, tdCpu);
      double nextMaxAvg = -1, tNext = -1, tCommNext = -1;
      std::string rtNext;
      if (li + 1 < K && s < steps)
      {
        const Measures nx = lbsimMeasure(m, m.loads[li + 1], newMap, nodes);
        rtNext = ratioTimes(nx);
        nextMaxAvg = nx.maxAvg;
        tNext = nx.maxLoad * m.unit;
        tCommNext = loadCommTime(m, nx, o.commIters, commBw);
        tot.sumNext += nx.maxLoad * m.unit + r.migTime;
        printf("  %-20s with the next step's loads: max/avg %.3f\n", "", nx.maxAvg);
      }
      tot.sumT += r.tStep;
      tot.sumLoadT += r.ms.maxLoad * m.unit;
      tot.sumMaxNodeBytes += r.mv.maxNodeBytes;
      tot.moved += r.mv.count;
      tot.movedBytes += r.mv.bytes;
      tot.finalMaxAvg = r.ms.maxAvg;
      tot.finalCut = r.ms.cutBytes;
      tot.finalPieces = r.ms.pieces;
      csvRow(s, li, strat->name(), before, r, strat->info, nextMaxAvg, tNext, tCommNext, td, startKind, tdCpu,
             ratioTimes(r.ms), rtNext);

      if (o.compareRemap && kind != "remap")
      {
        std::vector<int> rmap;
        std::string rnote;
        double tr = now(), trCpu = cpuNow();
        remap->decide(in, map, rmap, rnote);
        tr = now() - tr;
        trCpu = cpuNow() - trCpu;
        Row rr = evaluate(m, load, map, rmap, nodes, o.bw, o.commIters, commBw);
        printRow("remap (same state)", m, rr, true);
        printf("  %-20s T(%s) - T(remap) = %+.4g s [%.3f s]\n", "", strat->name(), r.tStep - rr.tStep, tr);
        csvRow(s, li, (std::string(strat->name()) + "/remap-compare").c_str(), before, rr, StratInfo(), -1, -1, -1, tr,
               startKind, trCpu, ratioTimes(rr.ms), "");
      }
      map = newMap;
    }
    tot.name = strat->name();
    printf("lbsim> %s: final max/avg %.3f, sum of T over %d step(s) %.4g s", strat->name(), tot.finalMaxAvg,
           steps, tot.sumT);
    if (tot.sumNext > 0) printf(" (with each next step's loads: %.4g s)", tot.sumNext);
    printf("\n");
    totals.push_back(tot);
  }
  if (totals.size() > 1)
  {
    printf("lbsim> summary over %d step(s): strategy, final max/avg, sum T (s), sum load term (s),"
           " sum max-node migrated bytes, objects moved, final cut, final pieces\n", steps);
    for (const Totals& t : totals)
      printf("  %-22s %6.3f  %9.4g  %9.4g  %10s  %8ld  %10s  %6d\n", t.name.c_str(), t.finalMaxAvg, t.sumT,
             t.sumLoadT, fmtBytes(t.sumMaxNodeBytes).c_str(), t.moved, fmtBytes(t.finalCut).c_str(),
             t.finalPieces);
  }
  if (csv) fclose(csv);
  printf("lbsim> done in %.2f s\n", now() - t0);
  if (o.checkFinalBelow > 0)
    for (const Totals& t : totals)
      if (t.finalMaxAvg > o.checkFinalBelow)
      {
        fprintf(stderr, "lbsim: CHECK FAILED: %s final max/avg %.3f above %.3f\n", t.name.c_str(), t.finalMaxAvg,
                o.checkFinalBelow);
        return 2;
      }
  return 0;
}
