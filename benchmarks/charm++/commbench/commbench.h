// Shared declarations of commbench: the case vocabulary, one end of a running
// case (Side), the method-family interface (Case) and the entity interface
// (Link). See README.md for the measurement rules.
#ifndef COMMBENCH_H
#define COMMBENCH_H

#include <set>
#include <string>
#include <vector>

#include "commbench.decl.h"

extern int g_maxSize;  // largest size of the run; buffers are this big
// --deliver user: the received payload must end in the receiver's recvBuf.
// --source user: the payload starts in the sender's sendBuf.
extern int g_deliverUser, g_sourceUser;

enum Entity { E_HANDLER, E_CHARE, E_GROUP, E_NODEGROUP, E_ARRAY, E_COUNT };

// Method families; a method is a family plus its registration modes.
enum Family {
  F_MARSHAL,
  F_MSG,
  F_NOCOPY,
  F_POST,
  F_GET,
  F_PUT,
  F_REGION,  // CkPut through a CkTarget into the peer's CkRegion, a CkCounter of 1
  F_SYNC,  // the Converse families start here
  F_NODE,
  F_RGET,
  F_RPUT,
  F_PERSIST_SEND,
  F_PERSIST_RECV
};

struct MethodInfo {
  const char *name;
  int family;
  unsigned short regMode;    // CK_BUFFER_REG / UNREG / PREREG (zerocopy families)
  unsigned short deregMode;  // CK_BUFFER_DEREG / NODEREG (get, put)
  bool regionAlloc;          // region.alloc: the region's memory from CkRegion::alloc
};

extern const char *const kEntityName[E_COUNT];
extern const MethodInfo kMethods[];
extern const int kNumMethods;

inline int familyOf(int m) { return kMethods[m].family; }
inline bool isConverseMethod(int m) { return familyOf(m) >= F_SYNC; }
inline bool isPreregMethod(int m) { return kMethods[m].regMode == CK_BUFFER_PREREG; }
// The protocol string written into each sample record.
const char *protocolOf(int m, bool sameNode);
// Payload memcpys this program does per one-way message, on the sending and
// on the receiving side, under the current --source and --deliver.
void programCopies(int m, int *sender, int *receiver);

// Roles: A starts each round trip and times it, B answers.
enum { ROLE_A = 0, ROLE_B = 1 };

class CommMsg : public CMessage_CommMsg {
 public:
  CmiInt8 n;
  char *data;
};

// Reply from an endpoint to the driver's future.
class ResultMsg : public CMessage_ResultMsg {
 public:
  double elapsed = 0;
  int ok = 1;            // 0: this side saw a payload mismatch
  CmiInt8 checked = 0;   // bytes checked by this side
  CmiInt8 mismatches = 0;
  int npes = 0;          // PEs that ran this side's receives (node-level cases)
  int pes[32];
  CkChareID cid;         // ChareEP creation only
  char error[256] = {0};
  char aux[512] = {0};   // Side::auxNote
};

// Payload pattern: depends on the byte offset, the sending role and the size,
// so a stale buffer from another size or the other direction fails the check.
inline unsigned char patternByte(size_t i, int role, size_t size) {
  CmiUInt4 h = (CmiUInt4)(i + 1) * 0x9E3779B1u ^ (CmiUInt4)size * 0x85EBCA77u ^
               (CmiUInt4)(role + 1) * 0xC2B2AE3Du;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  return (unsigned char)h;
}
void fillPattern(char *buf, size_t n, int role, size_t size);
// Fills with the complement of the pattern, so every byte must be rewritten.
void fillInverse(char *buf, size_t n, int role, size_t size);

// Send and receive buffers of one PE, g_maxSize bytes each, allocated and
// every page written on first use, and kept for the whole run. They are the
// application's own buffers of --source user and --deliver user. Plain ones
// come from posix_memalign; the PREREG ones from CkRdmaAlloc.
void peBuffers(int pe, bool prereg, char **send, char **recv);
void sideInitNode();
// aux note naming the transfer path between this PE and peerPe for the
// zerocopy families: "local" (same process), "message" (copy-based
// fallback) or "rma" (one-sided network operation).
std::string rdmaPathNote(int peerPe);

class Case;

// What a method family needs from the entity it runs on.
struct Link {
  virtual ~Link() {}
  virtual void sendMarshal(int n, const char *d) = 0;
  virtual void sendMsg(CommMsg *m) = 0;
  virtual void sendNocopy(int n, const CkNcpyBuffer &b) = 0;
  virtual void sendPost(int n, const CkNcpyBuffer &b) = 0;
  virtual void sendNotify(CmiInt8 seq, CmiInt8 n) = 0;
  // A notify that carries a fresh handle (get.*.dereg), or the handle alone
  // (put.*.dereg).
  virtual void sendNotifyHandle(CmiInt8 seq, CmiInt8 n, const CkNcpyBuffer &h) = 0;
  virtual void sendHandles(const CkNcpyBuffer &s, const CkNcpyBuffer &r) = 0;
  // To this endpoint, for a receive handle: the runtime runs it when a get or
  // put into the handle's buffer has completed.
  virtual CkCallback destDoneCallback() = 0;
  // region: a target of the whole region r, counted by c, for the peer as origin.
  virtual CkTarget peerTarget(const CkRegion &r, const CkCounter &c) = 0;
  virtual void sendTarget(const CkTarget &t) = 0;
  // To this endpoint: the counter's action (an entry method, run inline on
  // this PE when a round completes) and the destroy callback.
  virtual CkCallback regionActionCallback() = 0;
  virtual CkCallback destroyedCallback() = 0;
  // An array element: under +region_messages its regions' targets go by messages.
  virtual bool arrayOwner() const { return false; }
};

// One end of the running case. An endpoint takes part in one case at a time.
struct Side {
  int method = -1, size = 0, role = ROLE_A, myPe = -1, peerPe = -1;
  bool validate = false, trackPes = false;
  Link *link = nullptr;
  Case *c = nullptr;
  char *sendBuf = nullptr, *recvBuf = nullptr;

  CkNcpyBuffer peerSend, peerRecv;  // the peer's handles (get, put, rget, rput)
  CkTarget peerTarget;              // region: the target of the peer's region
  bool haveHandles = false, setupDone = false, readySent = false;
  CkFuture ready;

  int iters = 0, warmup = 0, done = 0;
  double t0 = 0;
  CkFuture runDone;

  // Payload memcpys this program does: into a message from sendBuf
  // (fillOutgoing), and out of a message into recvBuf (halfArrived).
  CmiInt8 pings = 0, arrivals = 0, sendCopies = 0, recvCopies = 0;
  // Bytes of the message that carries the payload, for the runtime copy
  // estimate; -1 when the payload does not travel in a message.
  CmiInt8 msgBytes = -1;
  const char *persistentPath = nullptr;  // persistent.*: local_forward, rma_put, inline_message
  const char *regionPath = nullptr;      // region.*: memcpy, ipc_arena, xpmem, put_signal, message, charm_message

  CmiInt8 checked = 0, mismatches = 0, firstBad = -1;
  int badExpected = 0, badGot = 0;
  std::string error;
  std::set<int> recvPes;

  void begin(int method, int size, int role, int myPe, int peerPe, bool validate,
             Link *link, CkFuture ready);
  void gotHandles(const CkNcpyBuffer &s, const CkNcpyBuffer &r);
  void gotTarget(const CkTarget &t);
  // The peer's setup data has arrived by another route (persistent.recv).
  void peerReady();
  // Extra fields for the sample's aux object, e.g. "\"persistent_path\":\"rma_put\"".
  std::string auxNote;
  void startRun(int iters, int warmup, CkFuture f);
  // Writes the outgoing payload into a message: a memcpy from sendBuf under
  // --source user, else the validation pattern when validating.
  void fillOutgoing(char *dst);
  // A half round trip has delivered n bytes at d on this side. Under
  // --deliver user, d outside recvBuf is copied into recvBuf first, and the
  // check and the reply come after the copy.
  void halfArrived(const char *d, CmiInt8 n);
  void end(CkFuture f);
  // The case's asynchronous teardown has completed (Case::teardownPending).
  void finishEnd();

 private:
  CkFuture endF;
  void maybeReady();
  void ping();
  void check(const char *d, CmiInt8 n);
  std::string copiesNote() const;
};

// A method family. The driver reaches it only through Side: setup, the run
// loop (ping on each half), teardown.
class Case {
 public:
  explicit Case(Side &s) : s(s) {}
  virtual ~Case() {}
  virtual bool needsHandles() const { return false; }
  virtual void setup() {}
  // Send one half round trip from this side.
  virtual void ping() = 0;
  virtual void teardown() {}
  // true: teardown started work that completes later; the case then calls
  // s.finishEnd() (region: the destroys of the region and the counter).
  virtual bool teardownPending() const { return false; }

  virtual void onMarshal(int, char *) { unexpected("marshal"); }
  virtual void onMsg(CommMsg *) { unexpected("msg"); }
  virtual void onNocopy(int, char *) { unexpected("nocopy"); }
  virtual void onPostMatch(int, CkNcpyBufferPost *) { unexpected("post"); }
  virtual void onPost(int, char *) { unexpected("post"); }
  virtual void onNotify(CmiInt8, CmiInt8) { unexpected("notify"); }
  virtual void onNotifyHandle(CmiInt8, CmiInt8, CkNcpyBuffer &) { unexpected("notifyHandle"); }
  virtual void onDestDone() { unexpected("destDone"); }
  virtual void onRegionAction() { unexpected("regionAction"); }
  virtual void onDestroyed() { unexpected("regionDestroyed"); }

 protected:
  Side &s;
  void unexpected(const char *what);
};

Case *makePlainCase(Side &s);     // cases/plain.C: marshal, msg
Case *makeZerocopyCase(Side &s);  // cases/zerocopy.C: nocopy.*, post.*
Case *makeDirectCase(Side &s);    // cases/direct.C: get, put
Case *makeRegionCase(Side &s);    // cases/region.C: region, region.alloc
Case *makeConverseCase(Side &s);  // converse_cases.C: sync, node, rget, rput, persistent.*

// Converse handler indices and the HandlerEP sides, per PE (converse_cases.C).
void converseInitProc();
void converseInitNode();
void registerHandlerSide(Side *s);

// How a put from this PE reaches a region on peerPe (cases/region.C):
// memcpy (same process), ipc_arena (CkRegion::alloc memory, +ipc),
// xpmem (the owner's memory, +ipcmode xpmem), put_signal (the network),
// message (+nordma), charm_message (an array element's region under
// +region_messages: a Charm++ message to the element).
enum RegionPath { RP_MEMCPY, RP_IPC_ARENA, RP_XPMEM, RP_PUT_SIGNAL, RP_MESSAGE, RP_CHARM_MESSAGE, RP_COUNT };
extern const char *const kRegionPathName[RP_COUNT];
int regionPathIndex(int peerPe, bool alloc, bool arrayOwner);
const char *regionPathTo(int peerPe, bool alloc, bool arrayOwner);

// Collective patterns (--pattern halo3d|transpose, patterns.C): one PatBlock
// array element per PE, each exchanging one piece of `size` bytes with each
// of its K partners per round. halo3d: a periodic 3D grid of the elements,
// 6 contiguous faces; transpose: every element sends a piece to every
// element, itself included.
enum Pattern { P_LAT, P_HALO3D, P_TRANSPOSE };
// Pattern methods: marshal (an entry method per piece, counted by hand,
// copied into the ghost buffer), region (CkPut into the owner's CkRegion over
// the element's own buffer, a CkCounter per round) and region.alloc (the same
// with the region's memory from CkRegion::alloc, which host peers reach
// through the shared region arena under +ipc).
enum PatMethod { PM_MARSHAL, PM_REGION, PM_REGION_ALLOC, PM_COUNT };
inline bool isRegionMethod(int m) { return m == PM_REGION || m == PM_REGION_ALLOC; }
extern const char *const kPatternName[3];
extern const char *const kPatMethodName[PM_COUNT];

// The process grid of halo3d: px >= py >= pz, px*py*pz = n, the most cubic.
void haloGrid(int n, int g[3]);
// The partners of element i, in slot order: halo3d +x,-x,+y,-y,+z,-z; transpose 0..n-1.
// Slot s of element i sends to dest[s]; the piece it fills there is pieceAt(s).
std::vector<int> patPartners(int pattern, int i, int n, const int g[3]);
inline int patPieceAt(int pattern, int i, int slot) { return pattern == P_HALO3D ? (slot ^ 1) : i; }
// The origin's slot that fills piece `piece` of element i: halo3d's slot
// s fills the neighbor's piece s^1 (and the reverse), transpose's origin j
// fills piece j of every element through its slot i.
inline int patOriginSlot(int pattern, int i, int piece) { return pattern == P_HALO3D ? (piece ^ 1) : i; }
// Validation byte k of what element `origin` sends from its slot `slot` in
// round `round`. The sender and its slot, not the receiver, name the bytes,
// so a piece that reaches the wrong element or the wrong piece fails.
inline unsigned char patByte(int origin, int slot, int round, size_t k) {
  CmiUInt4 h = (CmiUInt4)(k + 1) * 0x9E3779B1u ^ (CmiUInt4)(origin + 1) * 0x85EBCA77u ^
               (CmiUInt4)(slot + 1) * 0xC2B2AE3Du ^ (CmiUInt4)(round + 1) * 0x27D4EB2Fu;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  return (unsigned char)h;
}

#endif
