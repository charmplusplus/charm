// Seed-balancer benchmark: peg solitaire on the board with 33 holes, from the
// full board without its center peg to a single peg in the center. Search from
// both ends, with distributed hash tables.
//
//   ./seedPegs +pe <PEs> [goal levels] [grain] [all] [buffer]
//
// First a backward search from the goal, `goal levels` moves deep (default 12),
// fills the goal layer: the boards with 1 + goal levels pegs that lead to the
// goal. Then the forward search starts. Each board it reaches goes to its place
// in the forward hash table, and only if it is new there is a chare created, on
// CK_PE_ANY, to explore it. A board with as many pegs as the goal layer is
// looked up there instead. Both searches use the same code.
//
// The program searches for all solutions, and prints how many boards of the goal
// layer it reached: the same work on any number of PEs. Afterwards it counts the
// solutions, layer by layer in the tables: the ways from the start to each of
// those boards, times the ways from there to the goal. That part creates no
// chares and has its own time. For any number of goal levels there are
// 40861647040079968 solutions (sequences of moves); the number of boards reached
// is 902056 for 12 goal levels and 1841556 for 16.
//
// With all = 0 it stops at the first board found in the goal layer, and prints
// the moves of that solution. The time then depends on the order of the search
// more than on anything else, milliseconds or minutes: no way to compare
// balancers.
//
// A chare makes `grain` moves deep (default 1) before it sends the boards to
// the hash tables, dropping duplicates only among its own. So a larger grain
// means fewer messages and chares, but work done more than once.
//
// With buffer = 1 a chare sends its boards at once, one message for each PE that
// gets some: mostly one board or two each. With a larger buffer (default 256)
// each PE collects the boards of its chares, and sends them to a PE when there
// are that many for it, or when it has nothing else to do.
//
// A key has 32 bits, for the holes except the center, and there are two tables
// for each direction: for boards with the center empty and with it full.
// A board and the number of ways to it.
struct Way { unsigned long long board, ways; };
#include "pup.h"
PUPbytes(Way)
#include "seedPegs.decl.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Tables tablesProxy;
/* readonly */ int goalLevels;
/* readonly */ int grain;
/* readonly */ int all;
/* readonly */ int buffer;

// Count for quiescence detection (ck.C).
void QdCreate(int n);
void QdProcess(int n);

// Bits 0..31: the holes row by row without the center. Bit 32: the center.
typedef unsigned long long Board;
typedef unsigned int Key;
static const Board center = 1ull << 32;
static const Board startBoard = center - 1;
static const Board goalBoard = center;
enum { FORWARD, BACKWARD };

static int pegs(Board b) { return __builtin_popcountll(b); }

// How many moves from this board to the next ones that go to the tables.
static int layerStep(Board b) {
  return std::min(grain, std::abs(pegs(b) - (1 + goalLevels)));
}

struct Moves {
  struct Move { Board from, all; };  // the two holes with pegs before; all three
  std::vector<Move> list;
  int hole[7][7];

  Moves() {
    int next = 0;
    for (int r = 0; r < 7; ++r)
      for (int c = 0; c < 7; ++c)
        hole[r][c] = (r < 2 || r > 4) && (c < 2 || c > 4) ? -1
                     : r == 3 && c == 3 ? 32 : next++;
    const int dr[] = {0, 0, 1, -1}, dc[] = {1, -1, 0, 0};
    for (int r = 0; r < 7; ++r)
      for (int c = 0; c < 7; ++c)
        for (int d = 0; d < 4; ++d) {
          int r2 = r + 2 * dr[d], c2 = c + 2 * dc[d];
          if (hole[r][c] < 0 || r2 < 0 || r2 > 6 || c2 < 0 || c2 > 6 || hole[r2][c2] < 0)
            continue;
          Board from = 1ull << hole[r][c] | 1ull << hole[r + dr[d]][c + dc[d]];
          list.push_back({from, from | 1ull << hole[r2][c2]});
        }
  }
  // Calls f with each board one move after b, or one move before it.
  template <class F> void each(int dir, Board b, F f) const {
    for (const Move& m : list)
      if ((b & m.all) == (dir == FORWARD ? m.from : m.all ^ m.from)) f(b ^ m.all);
  }
};
static const Moves moves;

// Mixes the bits of a key. The PE and the slot use different parts.
static uint64_t mix(Key k) {
  uint64_t z = k + 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
static int homePe(Key k) { return (mix(k) >> 32) % CkNumPes(); }

// Open addressing. Key 0 marks a free slot: only the goal has it, and the goal
// is never stored. The value is the key of the board from which this one was
// reached; 0 for the start.
class Table {
  struct Entry { Key key, parent; unsigned long long ways; };
  std::vector<Entry> slots_;
  size_t size_ = 0;

  Entry& slot(Key k) {
    size_t i = (uint32_t)mix(k) & (slots_.size() - 1);
    while (slots_[i].key != 0 && slots_[i].key != k) i = (i + 1) & (slots_.size() - 1);
    return slots_[i];
  }

public:
  Table() : slots_(64, Entry{0, 0, 0}) {}
  size_t size() const { return size_; }
  bool insert(Key k, Key parent) {
    Entry* e = &slot(k);
    if (e->key == k) return false;
    if (++size_ * 3 > slots_.size() * 2) {
      std::vector<Entry> old(slots_.size() * 2, Entry{0, 0, 0});
      old.swap(slots_);
      for (const Entry& o : old)
        if (o.key) slot(o.key) = o;
      e = &slot(k);
    }
    *e = {k, parent, 0};
    return true;
  }
  const Key* find(Key k) {
    Entry& e = slot(k);
    return e.key == k ? &e.parent : nullptr;
  }
  // For the count of solutions. ways(k) needs a key that is in the table.
  unsigned long long& ways(Key k) { return slot(k).ways; }
  size_t slots() const { return slots_.size(); }
  Key keyAt(size_t i) const { return slots_[i].key; }
  unsigned long long waysAt(size_t i) const { return slots_[i].ways; }
};

class Tables : public CBase_Tables {
  Table table_[2][2];  // direction, center full
  bool stopped_ = false;
  long hits_ = 0;
  // Count of solutions: ways to send to each PE, and the scan's position.
  std::vector<std::vector<Way>> ways_;
  size_t next_ = 0;
  int full_ = 0;

  // Boards to send to each PE, and the boards they come from.
  struct Out { std::vector<Board> boards; std::vector<Key> parents; };
  std::vector<Out> out_;
  std::vector<int> waiting_;  // PEs with something in out_, perhaps repeated
  int outDir_ = BACKWARD;     // only one search at a time

  void sendBoards(int pe) {
    Out& o = out_[pe];
    if (o.boards.empty()) return;
    tablesProxy[pe].insert(outDir_, o.boards.size(), o.boards.data(), o.parents.data());
    o.boards.clear();
    o.parents.clear();
  }

public:
  long chares = 0, generated = 0;

  void put(int dir, Key parent, const std::vector<Board>& boards) {
    outDir_ = dir;
    // Boards that wait here count as one message, or quiescence would be found
    // without them.
    if (waiting_.empty() && !boards.empty()) QdCreate(1);
    for (Board b : boards) {
      int pe = homePe((Key)b);
      Out& o = out_[pe];
      if (o.boards.empty()) waiting_.push_back(pe);
      o.boards.push_back(b);
      o.parents.push_back(parent);
      if (buffer > 1 && o.boards.size() >= (size_t)buffer) sendBoards(pe);
    }
    if (buffer == 1 || waiting_.size() > 64 * out_.size()) sendAll();
  }
  void sendAll() {
    if (waiting_.empty()) return;
    for (int pe : waiting_) sendBoards(pe);
    waiting_.clear();
    QdProcess(1);
  }
  static void idle(void* tables) { ((Tables*)tables)->sendAll(); }

  Tables() : ways_(CkNumPes()), out_(CkNumPes()) {
    CcdCallOnConditionKeep(CcdPROCESSOR_BEGIN_IDLE, (CcdCondFn)idle, this);
    CcdCallOnConditionKeep(CcdPROCESSOR_STILL_IDLE, (CcdCondFn)idle, this);
    contribute(CkCallback(CkReductionTarget(Main, start), mainProxy));
  }

  void insert(int dir, int n, Board* boards, Key* parents) {
    if (stopped_) return;
    for (int i = 0; i < n; ++i) {
      Key k = (Key)boards[i];
      bool full = boards[i] & center, last = pegs(boards[i]) == 1 + goalLevels;
      if (!table_[dir][full].insert(k, parents[i])) continue;
      if (!last) {
        // The newest first, and no chare ids: otherwise a large part of the
        // boards would wait as chares at the same time.
        CkEntryOptions opts;
        opts.setQueueing(CK_QUEUEING_LIFO);
        CProxy_Explore::ckNew(dir, boards[i], (CkChareID*)nullptr, CK_PE_ANY, &opts);
      } else if (dir == FORWARD && table_[BACKWARD][full].find(k)) {
        if (hits_++ == 0 && !all) mainProxy.meeting(k);
      }
    }
  }

  // Tells Main the whole board of a key and its parent. The key is in one of
  // the two tables: the 32 bits determine the center. (Number the diagonals
  // 0, 1, 2, 0, ... Each move changes the parity of the pegs on all three kinds;
  // so the parity of a kind without the center gives the number of moves made,
  // thus the number of pegs, even or odd.)
  void find(int dir, Key k) {
    for (int full = 0; full < 2; ++full)
      if (const Key* parent = table_[dir][full].find(k)) {
        mainProxy.ancestor(dir, k | (full ? center : 0), *parent);
        return;
      }
    CkAbort("seedPegs: a board of the solution is not in the table");
  }

  // Counts the ways on from each board with `p` pegs, whose own ways are known,
  // to the next layer in the tables. A part at a time, so that the messages
  // `add` of other PEs are handled in between.
  void count(int dir, int p) {
    int left = 20000;
    for (; full_ < 2; ++full_, next_ = 0) {
      Table& t = table_[dir][full_];
      for (; next_ < t.slots() && left > 0; ++next_) {
        Key k = t.keyAt(next_);
        Board b = k | (full_ ? center : 0);
        if (k == 0 || pegs(b) != p) continue;
        --left;
        spread(dir, b, t.waysAt(next_));
      }
      if (left == 0) break;
    }
    if (full_ < 2) {
      thisProxy[CkMyPe()].count(dir, p);
      return;
    }
    full_ = 0;
    next_ = 0;
    flush(dir);
  }
  // The start of the count: one way to have the start, and the goal.
  void countEnds() {
    Way start = {startBoard, 1};
    tablesProxy[homePe((Key)startBoard)].add(FORWARD, 1, &start);
    spread(BACKWARD, goalBoard, 1);
    flush(BACKWARD);
  }
  void add(int dir, int n, Way* w) {
    for (int i = 0; i < n; ++i)
      table_[dir][(w[i].board & center) != 0].ways((Key)w[i].board) += w[i].ways;
  }
  void total() {
    long sum = 0;
    for (int full = 0; full < 2; ++full) {
      Table& t = table_[FORWARD][full];
      for (size_t i = 0; i < t.slots(); ++i) {
        Key k = t.keyAt(i);
        if (k && pegs(k) + full == 1 + goalLevels && table_[BACKWARD][full].find(k))
          sum += t.waysAt(i) * table_[BACKWARD][full].ways(k);
      }
    }
    contribute(sizeof(sum), &sum, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, solutions), mainProxy));
  }

  void stop() { stopped_ = true; }
  bool stopped() const { return stopped_; }

  void report() {
    long v[5] = {(long)(table_[FORWARD][0].size() + table_[FORWARD][1].size()),
                 (long)(table_[BACKWARD][0].size() + table_[BACKWARD][1].size()),
                 hits_, chares, generated};
    contribute(sizeof(v), v, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, sums), mainProxy));
    contribute(sizeof(long), &chares, CkReduction::min_long,
               CkCallback(CkReductionTarget(Main, leasts), mainProxy));
    contribute(sizeof(long), &chares, CkReduction::max_long,
               CkCallback(CkReductionTarget(Main, mosts), mainProxy));
  }

private:
  void spread(int dir, Board board, unsigned long long ways) {
    std::vector<Way> layer(1, Way{board, ways}), next;
    for (int i = layerStep(board); i > 0; --i) {
      next.clear();
      for (const Way& w : layer)
        moves.each(dir, w.board, [&](Board c) { next.push_back({c, w.ways}); });
      std::sort(next.begin(), next.end(),
                [](const Way& a, const Way& b) { return a.board < b.board; });
      size_t n = 0;
      for (const Way& w : next)
        if (n > 0 && next[n - 1].board == w.board) next[n - 1].ways += w.ways;
        else next[n++] = w;
      next.resize(n);
      layer.swap(next);
    }
    for (const Way& w : layer) {
      int pe = homePe((Key)w.board);
      ways_[pe].push_back(w);
      if (ways_[pe].size() == 256) send(dir, pe);
    }
  }
  void send(int dir, int pe) {
    tablesProxy[pe].add(dir, ways_[pe].size(), ways_[pe].data());
    ways_[pe].clear();
  }
  void flush(int dir) {
    for (int pe = 0; pe < CkNumPes(); ++pe)
      if (!ways_[pe].empty()) send(dir, pe);
  }
};

class Explore : public CBase_Explore {
public:
  Explore(int dir, Board board) {
    Tables& t = *tablesProxy.ckLocalBranch();
    if (!t.stopped()) {
      ++t.chares;
      int levels = layerStep(board);
      std::vector<Board> layer(1, board), next;
      for (int i = 0; i < levels; ++i) {
        next.clear();
        for (Board b : layer) moves.each(dir, b, [&](Board c) { next.push_back(c); });
        t.generated += next.size();
        if (i > 0) {
          std::sort(next.begin(), next.end());
          next.erase(std::unique(next.begin(), next.end()), next.end());
        }
        layer.swap(next);
      }
      t.put(dir, (Key)board, layer);
    }
    delete this;
  }
};

class Main : public CBase_Main {
  double startTime_, layerTime_, time_;
  bool found_ = false;
  int pathsLeft_ = 2, pending_ = 3;
  std::vector<Board> path_[2];  // from the meeting board to either end
  long sum_[5], least_, most_;
  int dir_ = BACKWARD, layer_ = 1;  // of the count

public:
  Main(CkArgMsg* m) {
    goalLevels = m->argc > 1 ? std::atoi(m->argv[1]) : 12;
    grain = m->argc > 2 ? std::atoi(m->argv[2]) : 1;
    all = m->argc > 3 ? std::atoi(m->argv[3]) : 1;
    buffer = m->argc > 4 ? std::atoi(m->argv[4]) : 256;
    delete m;
    if (goalLevels < 1 || goalLevels > 30 || grain < 1 || buffer < 1) CkAbort("seedPegs: bad arguments");
    mainProxy = thisProxy;
    tablesProxy = CProxy_Tables::ckNew();
  }

  // Every branch of Tables exists, so an Explore chare can run on any PE.
  void start() {
    startTime_ = CkWallTimer();
    CProxy_Explore::ckNew(BACKWARD, goalBoard);
    CkStartQD(CkCallback(CkIndex_Main::layerDone(), thisProxy));
  }
  void layerDone() {
    layerTime_ = CkWallTimer() - startTime_;
    startTime_ = CkWallTimer();
    Board s = startBoard;
    Key none = 0;
    tablesProxy[homePe((Key)s)].insert(FORWARD, 1, &s, &none);
    CkStartQD(CkCallback(CkIndex_Main::searchDone(), thisProxy));
  }

  // The first board found in the goal layer: follow its parents to both ends.
  void meeting(Key key) {
    if (found_) return;
    found_ = true;
    tablesProxy.stop();
    for (int dir : {FORWARD, BACKWARD}) tablesProxy[homePe(key)].find(dir, key);
  }
  void ancestor(int dir, Board board, Key parent) {
    path_[dir].push_back(board);
    // A parent 0 is the goal backward, and none (this is the start) forward.
    if (parent) tablesProxy[homePe(parent)].find(dir, parent);
    else {
      if (dir == BACKWARD) path_[dir].push_back(goalBoard);
      if (--pathsLeft_ == 0) time_ = CkWallTimer() - startTime_;
    }
  }

  void searchDone() {
    if (!found_) time_ = CkWallTimer() - startTime_;
    CkPrintf("seedPegs: %s goal levels %d grain %d buffer %d%s PEs %d goal layer %.6f s search %.6f s\n",
             CldGetStrategy(), goalLevels, grain, buffer, all ? "" : " first solution", CkNumPes(),
             layerTime_, time_);
    if (found_) printSolution();
    if (!all) {
      tablesProxy.report();
      return;
    }
    startTime_ = CkWallTimer();
    tablesProxy[0].countEnds();
    CkStartQD(CkCallback(CkIndex_Main::layerCounted(), thisProxy));
  }
  // layer_ has given its ways to the next one; go on with that, from the goal
  // to the goal layer, then from the start to it.
  void layerCounted() {
    const int last = 1 + goalLevels;
    if (dir_ == BACKWARD) {
      layer_ += std::min(grain, last - layer_);
      if (layer_ == last) {
        dir_ = FORWARD;
        layer_ = 32;
      }
    } else {
      layer_ -= std::min(grain, layer_ - last);
      if (layer_ == last) {
        tablesProxy.total();
        return;
      }
    }
    tablesProxy.count(dir_, layer_);
    CkStartQD(CkCallback(CkIndex_Main::layerCounted(), thisProxy));
  }
  void solutions(long n) {
    CkPrintf("seedPegs: solutions %ld, counted in %.6f s\n", n, CkWallTimer() - startTime_);
    if (n != 40861647040079968) CkAbort("seedPegs: that is not the number of solutions");
    tablesProxy.report();
  }

  void sums(int n, long* v) { std::copy(v, v + 5, sum_); finish(); }
  void leasts(long v) { least_ = v; finish(); }
  void mosts(long v) { most_ = v; finish(); }

private:
  void finish() {
    if (--pending_) return;
    CkPrintf("seedPegs: boards forward %ld backward %ld, generated %ld", sum_[0], sum_[1], sum_[4]);
    if (all) CkPrintf(", goal layer boards reached %ld", sum_[2]);
    CkPrintf("\nseedPegs: chares %ld, per PE least %ld mean %.1f most %ld\n",
             sum_[3], least_, (double)sum_[3] / CkNumPes(), most_);
    if (!all && !found_) CkPrintf("seedPegs: no solution\n");
    CkExit();
  }

  // Adds the boards after `b` up to `end`. They are at most `grain` moves apart.
  static bool fill(Board b, Board end, std::vector<Board>& boards) {
    if (b == end) return true;
    if (pegs(b) <= pegs(end)) return false;
    bool done = false;
    moves.each(FORWARD, b, [&](Board c) {
      if (done) return;
      boards.push_back(c);
      done = fill(c, end, boards);
      if (!done) boards.pop_back();
    });
    return done;
  }

  void printSolution() {
    std::vector<Board> stops(path_[FORWARD].rbegin(), path_[FORWARD].rend());
    stops.insert(stops.end(), path_[BACKWARD].begin() + 1, path_[BACKWARD].end());
    std::vector<Board> boards(1, startBoard);
    for (Board s : stops)
      if (!fill(boards.back(), s, boards)) CkAbort("seedPegs: the solution has a gap");
    if (boards.size() != 32 || boards.back() != goalBoard)
      CkAbort("seedPegs: the solution has %d boards", (int)boards.size());
    CkPrintf("seedPegs: solution (row, column, both from 1, of each jump):");
    for (size_t i = 1; i < boards.size(); ++i) {
      Board from = boards[i - 1] & ~boards[i], to = boards[i] & ~boards[i - 1];
      // `from` has the jumping peg and the one it removes, next to `to`.
      int r2 = 0, c2 = 0, r = 0, c = 0;
      for (int a = 0; a < 49; ++a)
        if (holeBit(a) & to) { r2 = a / 7; c2 = a % 7; }
      for (int a = 0; a < 49; ++a)
        if ((holeBit(a) & from) && std::abs(a / 7 - r2) + std::abs(a % 7 - c2) == 2) {
          r = a / 7; c = a % 7;
        }
      CkPrintf(" %d%d-%d%d", r + 1, c + 1, r2 + 1, c2 + 1);
    }
    CkPrintf("\n");
  }
  static Board holeBit(int a) {
    int h = moves.hole[a / 7][a % 7];
    return h < 0 ? 0 : 1ull << h;
  }
};

#include "seedPegs.def.h"
