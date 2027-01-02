// Seed-balancer benchmark: search of the whole tree of a random 3-SAT formula
// (Davis-Putnam-Logemann-Loveland: assign a variable, propagate the clauses
// with one literal left, go back at a conflict). Unlike fib's, the tree is
// irregular, and nothing but the search tells how large a subtree is.
//
//   ./seedSat +pe <PEs> [variables] [budget] [instance] [lifo] [shed] [clauses]
//
// A chare, created on CK_PE_ANY, searches depth first and counts the assignments
// it tries. With shed = 0 it ends after `budget` of them, and each branch still
// open becomes a new chare. With shed > 0 it goes on until its subtree is done,
// but after every `budget` assignments it gives the `shed` open branches nearest
// the root, usually the largest, to new chares. Small subtrees then mostly end
// where they began. (Kale, Richards and Allen, Efficient Parallel Graph Coloring
// with Prioritization, 1995, section 3.4.) Either way the tree of chares is the
// same on any number of PEs and with any balancer. Every PE generates the same formula from the number `instance`; a
// seed carries only the decisions that lead to it.
//
// With 4.26 clauses per variable (the default) the formula is near the point
// where random formulas stop having solutions, and the tree is large: it grows
// about 2 times with every 15 to 20 variables. The search does not stop at a
// solution, so the work is the same for every kind of formula.
//
// Prints the time, the assignments tried, the solutions (leaves of the tree
// that satisfy the formula), the part of the PEs' time spent in the search,
// and how many chares ran on each PE (least, mean, most). For lifo see
// seedFib.C.
#include "seedSat.decl.h"
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <vector>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Solver solverProxy;
/* readonly */ int numVars;
/* readonly */ int numClauses;
/* readonly */ int instance;
/* readonly */ int budget;
/* readonly */ int lifo;
/* readonly */ int shed;

// A literal is 2v for variable v, 2v+1 for its negation.
class Solver : public CBase_Solver {
  struct Clause { int lit[3]; };
  std::vector<Clause> clauses_;
  std::vector<std::vector<int>> in_;    // clauses of each literal
  std::vector<signed char> value_;      // of a literal: 1 true, 0 false, -1 open
  std::vector<unsigned char> numTrue_, numFalse_;  // literals of each clause
  std::vector<int> trail_;              // true literals, in the order assigned
  std::vector<double> score_;
  int satisfied_ = 0;

public:
  long chares = 0;
  double busy = 0;
  // Of the search going on:
  long tried = 0, solutions = 0, left = 0;
  std::vector<short> decisions;
  std::vector<std::vector<short>> open;  // branches for new chares

  Solver() : in_(2 * numVars), value_(2 * numVars, -1), numTrue_(numClauses, 0),
             numFalse_(numClauses, 0), score_(2 * numVars) {
    uint64_t s = instance;
    for (int c = 0; c < numClauses; ++c) {
      Clause cl;
      for (int i = 0; i < 3; ++i) {
        bool again;
        do {
          cl.lit[i] = random(s) % (2 * numVars);
          again = false;
          for (int j = 0; j < i; ++j) again |= cl.lit[j] / 2 == cl.lit[i] / 2;
        } while (again);
        in_[cl.lit[i]].push_back(c);
      }
      clauses_.push_back(cl);
    }
    contribute(CkCallback(CkReductionTarget(Main, start), mainProxy));
  }

  // Makes the literal true, and every literal that follows. Returns false at a
  // conflict. undo() takes the trail back to a length it had before.
  bool assign(int lit) {
    size_t next = trail_.size();
    set(lit);
    bool conflict = false;
    for (; next < trail_.size(); ++next) {
      int l = trail_[next];
      for (int c : in_[l]) satisfied_ += numTrue_[c]++ == 0;
      for (int c : in_[l ^ 1]) {
        ++numFalse_[c];
        if (numTrue_[c] || numFalse_[c] < 2 || conflict) continue;
        int unit = -1;
        for (int x : clauses_[c].lit)
          if (value_[x] != 0) unit = x;
        if (unit < 0) conflict = true;
        else if (value_[unit] < 0) set(unit);
      }
      // After a conflict the rest of the trail is still counted, so that undo()
      // can treat all of it alike.
    }
    return !conflict;
  }
  void undo(size_t length) {
    while (trail_.size() > length) {
      int l = trail_.back();
      trail_.pop_back();
      for (int c : in_[l]) satisfied_ -= --numTrue_[c] == 0;
      for (int c : in_[l ^ 1]) --numFalse_[c];
      value_[l] = value_[l ^ 1] = -1;
    }
  }
  size_t assigned() const { return trail_.size(); }

  // Searches below the present assignment, which has no conflict.
  void search() {
    if (satisfied_ == numClauses) {
      if (!check()) CkAbort("seedSat: a solution does not satisfy the formula");
      ++solutions;
      return;
    }
    int lit = choose();
    for (int l : {lit, lit ^ 1}) {
      size_t length = trail_.size();
      decisions.push_back(l);
      ++tried;
      --left;
      if (assign(l)) {
        if (left > 0) search();
        else open.push_back(decisions);
      }
      undo(length);
      decisions.pop_back();
    }
  }

  // Searches below the present assignment, which has no conflict, to the end,
  // and calls give(decisions) for the branches it gives away. Those are not
  // tried here: the new chare does that.
  template <class F> void searchAll(F give) {
    struct Branch { size_t depth, length; int lit; };  // decisions and trail before it
    std::deque<Branch> stack;
    auto expand = [&] {
      if (satisfied_ == numClauses) {
        if (!check()) CkAbort("seedSat: a solution does not satisfy the formula");
        ++solutions;
        return;
      }
      int lit = choose();
      stack.push_back({decisions.size(), trail_.size(), lit ^ 1});
      stack.push_back({decisions.size(), trail_.size(), lit});
    };
    expand();
    while (!stack.empty()) {
      Branch b = stack.back();
      stack.pop_back();
      undo(b.length);
      decisions.resize(b.depth);
      decisions.push_back(b.lit);
      ++tried;
      if (assign(b.lit)) expand();
      if (--left > 0) continue;
      left = budget;
      for (int i = 0; i < shed && !stack.empty(); ++i) {
        // An open branch leaves from a node on the path to the present one.
        Branch low = stack.front();
        stack.pop_front();
        std::vector<short> d(decisions.begin(), decisions.begin() + low.depth);
        d.push_back(low.lit);
        give(d);
      }
    }
  }

  void report() {
    double v[2] = {(double)chares, busy};
    contribute(sizeof(v), v, CkReduction::sum_double,
               CkCallback(CkReductionTarget(Main, sums), mainProxy));
    contribute(sizeof(v), v, CkReduction::min_double,
               CkCallback(CkReductionTarget(Main, leasts), mainProxy));
    contribute(sizeof(v), v, CkReduction::max_double,
               CkCallback(CkReductionTarget(Main, mosts), mainProxy));
  }

private:
  // splitmix64: the same formula on every machine
  static uint64_t random(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  void set(int lit) {
    value_[lit] = 1;
    value_[lit ^ 1] = 0;
    trail_.push_back(lit);
  }
  bool check() const {
    for (const Clause& c : clauses_)
      if (value_[c.lit[0]] != 1 && value_[c.lit[1]] != 1 && value_[c.lit[2]] != 1)
        return false;
    return true;
  }
  // The open variable that shortens the most clauses in both branches; clauses
  // with two literals left count more, since they then propagate.
  int choose() {
    score_.assign(2 * numVars, 1);
    for (int c = 0; c < numClauses; ++c) {
      if (numTrue_[c]) continue;
      double w = numFalse_[c] ? 5 : 1;
      for (int x : clauses_[c].lit)
        if (value_[x] < 0) score_[x] += w;
    }
    int best = -1;
    double most = 0;
    for (int v = 0; v < numVars; ++v) {
      if (value_[2 * v] >= 0) continue;
      double s = score_[2 * v] * score_[2 * v + 1];
      if (s > most) { most = s; best = v; }
    }
    return 2 * best + (score_[2 * best + 1] > score_[2 * best]);
  }
};

class Main : public CBase_Main {
  double startTime_, time_;
  double sum_[2], least_[2], most_[2];
  int pending_ = 3;

public:
  Main(CkArgMsg* m) {
    numVars = m->argc > 1 ? std::atoi(m->argv[1]) : 200;
    budget = m->argc > 2 ? std::atoi(m->argv[2]) : 20;
    instance = m->argc > 3 ? std::atoi(m->argv[3]) : 1;
    lifo = m->argc > 4 ? std::atoi(m->argv[4]) : 0;
    shed = m->argc > 5 ? std::atoi(m->argv[5]) : 0;
    numClauses = m->argc > 6 ? std::atoi(m->argv[6]) : (int)(4.26 * numVars);
    delete m;
    if (numVars < 3 || numVars > 16000 || budget < 1 || shed < 0 || numClauses < 1)
      CkAbort("seedSat: bad arguments");
    mainProxy = thisProxy;
    solverProxy = CProxy_Solver::ckNew();
  }

  // Every branch of Solver exists, so a Search can run on any PE.
  void start() {
    startTime_ = CkWallTimer();
    CProxy_Search::ckNew(true, CProxy_Search(), 0, nullptr);
  }

  void done(long tried, long solutions) {
    time_ = CkWallTimer() - startTime_;
    CkPrintf("seedSat: %s variables %d clauses %d instance %d budget %d shed %d%s PEs %d time %.6f s\n",
             CldGetStrategy(), numVars, numClauses, instance, budget, shed,
             lifo ? " lifo" : "", CkNumPes(), time_);
    CkPrintf("seedSat: assignments tried %ld solutions %ld\n", tried, solutions);
    solverProxy.report();
  }

  void sums(int n, double* v) { save(sum_, v); }
  void leasts(int n, double* v) { save(least_, v); }
  void mosts(int n, double* v) { save(most_, v); }

private:
  void save(double* to, double* v) {
    to[0] = v[0];
    to[1] = v[1];
    if (--pending_) return;
    int p = CkNumPes();
    CkPrintf("seedSat: chares %.0f, per PE least %.0f mean %.1f most %.0f\n",
             sum_[0], least_[0], sum_[0] / p, most_[0]);
    CkPrintf("seedSat: search %.6f s in all, %.1f us per chare, efficiency %.3f, "
             "per PE least %.3f most %.3f\n", sum_[1], sum_[1] / sum_[0] * 1e6,
             sum_[1] / (p * time_), least_[1] / time_, most_[1] / time_);
    CkExit();
  }
};

class Search : public CBase_Search {
  CProxy_Search parent_;
  bool isRoot_;
  long tried_, solutions_;
  int pending_ = 0;

public:
  Search(bool isRoot, CProxy_Search parent, int n, short* decisions)
      : parent_(parent), isRoot_(isRoot) {
    Solver& s = *solverProxy.ckLocalBranch();
    double start = CkWallTimer();
    s.tried = s.solutions = 0;
    s.left = budget;
    s.decisions.assign(decisions, decisions + n);
    bool open = true;
    for (int i = 0; i < n; ++i) open = s.assign(decisions[i]);
    if (shed > 0) {
      // The last decision has not been tried yet.
      if (n > 0) ++s.tried;
      if (open) s.searchAll([this](const std::vector<short>& d) { create(d); });
    } else {
      if (!open) CkAbort("seedSat: conflict in a seed");
      s.search();
      for (const std::vector<short>& d : s.open) create(d);
      s.open.clear();
    }
    s.undo(0);
    tried_ = s.tried;
    solutions_ = s.solutions;
    ++s.chares;
    s.busy += CkWallTimer() - start;
    if (pending_ == 0) respond();
  }

  void response(long tried, long solutions) {
    tried_ += tried;
    solutions_ += solutions;
    if (--pending_ == 0) respond();
  }

private:
  void create(const std::vector<short>& decisions) {
    CkEntryOptions opts;
    if (lifo) opts.setQueueing(CK_QUEUEING_LIFO);
    // No chare ids, for the memory; see seedFib.C.
    CProxy_Search::ckNew(false, thisProxy, decisions.size(), decisions.data(),
                         (CkChareID*)nullptr, CK_PE_ANY, &opts);
    ++pending_;
  }
  void respond() {
    if (isRoot_) mainProxy.done(tried_, solutions_);
    else         parent_.response(tried_, solutions_);
    delete this;
  }
};

#include "seedSat.def.h"
