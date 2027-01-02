// region and region.alloc: the persistent family's one-sided puts
// (doc/charm++/manual.rst, "Persistent Communication").
//
// Each side owns a CkRegion of `size` bytes and a CkCounter of 1 that counts
// puts into it, and gives the peer one target of the whole region, counted by
// the counter, at setup. One half round trip is a CkPut from the sender's
// sendBuf through the peer's target; when it has landed the peer's counter
// fires and its action, an entry method of the peer's endpoint, runs inline
// on the peer's PE and puts back.
//   region        the region is over the side's recvBuf (its own memory).
//   region.alloc  the region's memory comes from CkRegion::alloc.
//
// Readiness needs no extra message and one buffer per side: a side puts
// round i+1 into the peer's region only after the peer's reply to round i
// has landed, and the peer sends that reply from the action of round i,
// after its last read of round i's data. So the counter re-arms itself
// (CkCounter::AutoRearm, re-armed when it fires, before the action), and the
// source buffer is free again by the same argument: the reply comes after
// the put out of it has landed.
#include <cstring>

#include "../commbench.h"
#include "ckpersistent-impl.h"  // CkPersistentMessageMode, CkPersistentMigrationCountsHere

const char *const kRegionPathName[RP_COUNT] = {"memcpy",     "ipc_arena", "xpmem",
                                               "put_signal", "message",   "charm_message"};

// How a put from this PE reaches a region on peerPe; see
// contrib/reconverse/src/conv-region-shm.cpp (attachSameHost) and
// +region_verbose. Under +region_messages an array element's region is
// reached by a Charm++ message to the element (ckpersistent.C, msgKind).
int regionPathIndex(int peerPe, bool alloc, bool arrayOwner) {
  if (arrayOwner && CkPersistentMessageMode()) return RP_CHARM_MESSAGE;
  int node = CmiNodeOf(peerPe);
  if (node == CmiMyNode()) return RP_MEMCPY;
  if (CmiIpcReaches(node)) {
    if (alloc) return RP_IPC_ARENA;
    if (!strcmp(CmiIpcImplName(), "xpmem")) return RP_XPMEM;
  }
  return CmiUseCopyBasedRDMA ? RP_MESSAGE : RP_PUT_SIGNAL;
}

const char *regionPathTo(int peerPe, bool alloc, bool arrayOwner) {
  return kRegionPathName[regionPathIndex(peerPe, alloc, arrayOwner)];
}

namespace {

class RegionCase : public Case {
  CkRegion reg;
  CkCounter ctr;
  char *land = nullptr;  // where the peer's puts land
  int destroysPending = 0;
  uint64_t msgSent0 = 0;  // this PE's puts sent as messages before the case

  bool alloc() const { return kMethods[s.method].regionAlloc; }


 public:
  using Case::Case;
  bool needsHandles() const override { return true; }  // the peer's target

  void setup() override {
    if (alloc()) {
      reg = CkRegion::alloc((size_t)s.size);
      land = (char *)reg.data();
      if (s.validate)
        fillInverse(land, s.size, 1 - s.role, s.size);
      else
        memset(land, 0, (size_t)s.size);
    } else {
      reg = CkRegion(s.recvBuf, (size_t)s.size);
      land = s.recvBuf;
    }
    ctr = CkCounter(1, s.link->regionActionCallback(), CkCounter::AutoRearm);
    s.link->sendTarget(s.link->peerTarget(reg, ctr));
    s.regionPath = regionPathTo(s.peerPe, alloc(), s.link->arrayOwner());
    msgSent0 = CkPersistentMigrationCountsHere().msgSent;
    s.auxNote = std::string("\"region_path\":\"") + s.regionPath + '"';
  }

  void ping() override { CkPut(s.peerTarget, s.sendBuf, (size_t)s.size); }

  void onRegionAction() override { s.halfArrived(land, s.size); }

  void teardown() override {
    CkCallback cb = s.link->destroyedCallback();
    destroysPending = 2;
    reg.destroy(cb);
    ctr.destroy(cb);
  }
  bool teardownPending() const override { return destroysPending > 0; }

  void onDestroyed() override {
    if (--destroysPending > 0) return;
    // the path taken: every put by message under +region_messages, none otherwise
    const uint64_t byMsg = CkPersistentMigrationCountsHere().msgSent - msgSent0;
    s.auxNote += ",\"region_msgs_sent\":" + std::to_string(byMsg);
    const uint64_t want = !strcmp(s.regionPath, "charm_message") ? (uint64_t)s.pings : 0;
    if (byMsg != want)
      s.error += std::string(s.error.empty() ? "" : "; ") + std::to_string(byMsg) + " of " +
                 std::to_string(s.pings) + " puts went as messages on path " + s.regionPath;
    reg = CkRegion();
    ctr = CkCounter();
    s.finishEnd();  // deletes this case: nothing may follow
  }
};

}  // namespace

Case *makeRegionCase(Side &s) { return new RegionCase(s); }
