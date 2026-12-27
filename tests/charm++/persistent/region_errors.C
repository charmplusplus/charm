/* region_errors: misuse that must abort (Details 7). Each mode is run alone,
 * with 2 PEs in one process, and must exit nonzero with its message (see the
 * Makefile). Element 0 owns a region of two pieces and a counter of 1;
 * element 1 is its origin unless the mode says otherwise. Elements 0 and 1 are
 * on PE 0. In a CUDA or HIP build, device, stream_host_remote,
 * device_no_device, device_noreg and device_inflight print "skipped:" and
 * exit 0 (the Makefile does not run them).
 *
 *   past_piece      a put larger than its piece
 *   past_offset     a put that fits but not at its offset
 *   get_past        a get past its piece
 *   no_region       a put through a counter-only target
 *   no_counter      a signal through a target without a counter
 *   two_objects     a target of element 1's region counted by element 0's
 *                   counter
 *   after_destroy   a put through a target after its owner's destroy completed
 *   rearm_early     a re-arm before the round's action started
 *   rearm_auto      a re-arm of an AutoRearm counter
 *   destroyed_use   addPiece on a destroyed region
 *   destroy_twice   a second destroy
 *   device          a region of device memory, in a build without CUDA or HIP
 *                   and without the mock device operations
 *   stream_host_remote  (two processes, mock device operations) element 1, in
 *                   the other process, puts with a stream into element 0's
 *                   region of host memory, which no path carries
 *   local_and_done  a put with both .local and .done
 *   not_simple      r.target(origin) on a region made without a callback
 *   bad_action      a counter whose action takes marshalled parameters
 *   wrong_object    element 1 calls addPiece on element 0's region (checked in
 *                   error-checking builds; elsewhere the mode says it skips,
 *                   with the expected message)
 *   value_destroyed value() on a counter after its destroy
 *   after_owner_array  the origin is O[0], of another array; after the owner's
 *                   destroy completes, the owner's array is destroyed (the
 *                   array manager), then the origin puts again
 *   helper_pe       element 1 puts once through an uncounted target, then hands
 *                   a pointer to it to a group branch on PE 1, standing in for a
 *                   CkLoop or OpenMP helper, which puts through it (checked in
 *                   error-checking builds; elsewhere the mode says it skips,
 *                   with the expected message)
 *   msg_too_big     under +region_messages: element 1 puts 2 GiB (malloc'd, never
 *                   touched) through a target of a 2 GiB region of element 0;
 *                   aborts before any copy (M121)
 *   msg_too_big_get the same with a get, which aborts as it is issued (M121)
 *   msg_device_src  under +region_messages, mock device operations: element 1
 *                   puts from device memory through its target of element
 *                   0's host region, which a message carries with memcpy:
 *                   aborts (checked in error-checking builds, as direct mode
 *                   checks it in reconverse; elsewhere the mode says it
 *                   skips, with the expected message)
 *   msg_device_dst  the same with a get into device memory
 *
 * The owner's migration at a load-balancing step (run with +balancer RotateLB
 * +LBSyncResume, which moves both elements to PE 1): element 0 calls AtSync
 * with its region (of its own memory) and counter live, element 1 holding a
 * target, which it never uses, and calling AtSync too:
 *   not_pupped      its pup leaves the CkRegion out: aborts at the new PE
 *   not_reopened    its pup does not call reopen: aborts at the new PE
 *   reopen_twice    its pup calls reopen twice
 *   destroy_about   it destroys the region in ckAboutToMigrate, which cannot
 *                   complete before the pack (element 1 must reply)
 *   partly_filled   a second counter, of 2 without an action, gets one put
 *                   (element 0 through a target made for itself) before AtSync:
 *                   the round travels with element 0 (Kale's decision Q62;
 *                   checked in ckJustMigrated: 1 contribution still expected),
 *                   and the second put, from ResumeFromSync, completes it at
 *                   the new PE. Does not abort
 *   ready_migrate_off  element 0 calls ReadyMigrate(false) right after its
 *                   AtSync: aborts, naming element 0 (Kale's decision Q63)
 *   not_ready_put   the origin is Helper's branch on PE 0 (element 1 holds an
 *                   empty target); it puts as it answers element 0's count
 *                   request (CkPersistentCountReplyHookForTest), before the
 *                   access update: aborts (checked in error-checking builds;
 *                   elsewhere the mode says it skips, with the expected
 *                   message)
 *   action_pending  in ckAboutToMigrate element 0 puts through a target of its
 *                   own counter, made for itself: the round fires (in the
 *                   process, at once) after the step's hold was checked, and
 *                   its action has not started at the pack (without the
 *                   check, CmiCounterMove aborts instead). Under
 *                   +region_messages the put is a message that follows the
 *                   owner; it names the same counter in .local, whose
 *                   contribution, made inside CkPut, fires the round
 *   no_sync_resume  as not_reopened, with its pup correct, run without
 *                   +LBSyncResume: element 1 holds a target. Does not abort:
 *                   the step is resumed on every PE together (checked on
 *                   PE 0), and the run exits normally. After the step PE 0
 *                   checks that the step's bit was cleared by the resume and
 *                   that takeSyncResume only reads it (a migration deferred
 *                   by device-channel migration holds reads it later)
 * An owner that migrated at a step destroys nothing before its ResumeFromSync
 * (Kale's decision Q36); the same setup, run with +balancer RotateLB:
 *   destroy_justmigrated  element 0 calls reg.destroy() in ckJustMigrated:
 *                   aborts
 *   release_justmigrated  element 0 assigns an empty CkCounter over its
 *                   counter in ckJustMigrated (a destroy by release): aborts
 *   destroy_in_pup  element 0 calls ctr.destroy() in its pup, at the unpack on
 *                   the new PE (before CkPersistentArrived): aborts
 *   release_in_pup  element 0 assigns an empty CkCounter over its counter in
 *                   its pup, at the unpack on the new PE: aborts
 *   destroy_in_pup_migrateme  under +region_messages, without a step:
 *                   element 1 holds the target and does nothing; element 0
 *                   calls migrateMe(1) and calls ctr.destroy() in its pup at
 *                   PE 1: aborts with message mode's Q36 text ([combo P3])
 *   destroy_resumed element 0 destroys both in ResumeFromSync: the destroys
 *                   complete and the run exits normally
 *   delete_justmigrated  element 1 is not migratable (it stays on PE 0). In
 *                   ckAboutToMigrate element 0 asks Main to keep PE 0 busy
 *                   for 1 s, so element 1's acknowledgement of the access
 *                   update waits; element 0 deletes itself (a message to
 *                   its ckDestroy sent from ckJustMigrated) with its region
 *                   and counter live: aborts, naming element 0 (Kale's
 *                   decision Q41)
 *   delete_array_justmigrated  (3 PEs) as delete_justmigrated, with O[0]
 *                   (not migratable, on PE 2) as the origin instead of
 *                   element 1, which holds an empty target. Once O[0] has
 *                   answered element 0's count request, a test hook keeps
 *                   PE 2 busy for 1 s, so O[0]'s acknowledgement waits; once element 0 has
 *                   arrived Main destroys E's whole array: allowed. The two
 *                   destroys element 0's destructor starts send their
 *                   detaches only once O[0] has acknowledged, and the
 *                   arrival is reported then, not at the deletion (both
 *                   counted on PE 1, checked). Exits normally after
 *                   quiescence
 *   deferred_never_acked  as held_owner_gone, with the target made for O[5],
 *                   never inserted: once element 0 has arrived Main destroys
 *                   E's array; the destroys element 0's destructor starts
 *                   wait for O[5], and PE 1 warns after 5 s naming element 0
 *                   and O[5]; a 20 s watchdog then aborts
 * Migrations outside such a step (with RotateLB +LBSyncResume where a step
 * is taken):
 *   migrate_owner   element 0, with its region live, calls migrateMe(1)
 *   migrate_origin  element 1 puts through element 0's target, then calls
 *                   migrateMe(1)
 *   atsync_async    element 0, with its region live, joins with
 *                   AtSyncStart(0) and AtSyncWait(), element 1 with AtSync()
 *   migrate_owner_device  (run with +region_messages, mock device
 *                   operations) as migrate_owner under the option, with
 *                   element 0's region of device memory (CkRegion::alloc):
 *                   element 0 migrates with migrateMe(1), then element 1 puts
 *                   into the region at its new PE, and the action checks the
 *                   bytes there. Does not abort (cell P3 under the option;
 *                   without it, migrate_owner's abort)
 *   migrate_origin_group  (for +region_messages) element 0 puts through a
 *                   target of a region Helper's branch on PE 0 owns (direct,
 *                   an attachment), then calls migrateMe(1): the refusal says
 *                   the option does not cover direct attachments
 *   migrate_origin_group_device  (for +region_messages, mock device
 *                   operations) the same with a region of device memory
 *                   (CkRegion::alloc): a group branch's device region stays
 *                   direct under the option, and the refusal is the direct
 *                   attachment's
 * partly_filled under +region_messages: the owner's puts to itself are
 * messages, so it calls AtSync once the first has been handled, and checks
 * the round once the second has.
 * Under +region_messages (make test-messages) migrate_owner and
 * migrate_origin pass (cell P3): the migration is made, then element 1 puts
 * once more through its target (migrate_owner: given after element 0's
 * arrival) and element 0's action checks the bytes at its new PE;
 * migrate_origin checks its first put too. atsync_async is not run there:
 * TreeLB refuses the arrival of an element that joined with AtSyncStart(0).
 * A target made for another object after the balancer read the PE's request
 * to resume the step together (run with +balancer RotateLB, without
 * +LBSyncResume): element 0 owns a region with a target only for itself (so
 * its PE asks for no such resume), element 1 holds an empty target, both call
 * AtSync:
 *   about_target    element 0 makes a target for element 1 in ckAboutToMigrate:
 *                   aborts in CkPersistentPack
 *   late_target     half a second after its AtSync, element 1 asks element 0
 *                   (after its AtSync too, so PE 0 has built its statistics)
 *                   to make a target for element 1; element 0 then tells
 *                   element 2, on PE 1, to call AtSync, and the decision
 *                   follows: aborts at the migration (CkPersistentBeforeMigrate)
 * A held arrival that never ends (run with +balancer RotateLB):
 *   never_inserted  element 0 makes a target for element 5, never inserted,
 *                   and AtSync: its count request waits at element 5's
 *                   home, the step never ends, and PE 0 warns after 5 s
 *                   naming the owner and element 5; a 20 s watchdog then
 *                   aborts. Run again with +persistent_test_no_count_hold
 *                   (no count request), the owner migrates and its access
 *                   update waits there instead: PE 1 warns, naming both
 * held_origin_gone, held_owner_gone and deferred_never_acked run with
 * +persistent_test_no_count_hold, so that the owner migrates although the
 * origin never answers a count request.
 * A held arrival ended by an array's destruction (run with +balancer RotateLB):
 *   held_origin_gone  as never_inserted, with the target made for O[5], never
 *                   inserted; once element 0 has arrived (its ckJustMigrated
 *                   tells Main) Main destroys O's array: the arrival is
 *                   reported, the step ends, and the run reaches quiescence
 *                   and exits normally
 *   held_owner_gone as never_inserted; once element 0 has arrived Main
 *                   destroys E's array (the owner's and the origin's): the
 *                   run reaches quiescence and exits normally
 *   device_no_device  (mock device operations; Kale's decision Q103) the last
 *                   PE's process sees no device (CkPersistentSetPeDeviceForTest);
 *                   element 0 also owns a device region from CkRegion::alloc,
 *                   written by itself (contents live), and the step migrates
 *                   it to the last PE: its unpack there aborts
 *   device_noreg    (two processes; the mock device operations with
 *                   allocationId failing outside process 0, as reconverse's
 *                   region_device_mixed noreg does; refusal P37) element 0
 *                   owns a device region from CkRegion::alloc; element 1, on
 *                   the last PE in the other process, puts into it through
 *                   the network from device memory that cannot be registered:
 *                   reconverse prints its notice and CmiPut refuses, and
 *                   CkPut aborts
 *   device_inflight (mock device operations, run with +balancer RotateLB)
 *                   element 0 owns a device region from CkRegion::alloc, with
 *                   two targets for itself, and calls AtSync; in
 *                   ckAboutToMigrate, after the step's hold was checked, it
 *                   puts through both from mock device memory on two streams:
 *                   the second put closes the first one's batch of device
 *                   copies. Aborts in CkPersistentPack with both in flight,
 *                   checked before the copy of the region's contents, whose
 *                   wait polls the device operations and would complete the
 *                   closed batch (the abort would then count 1)
 * An origin's transfer in flight at its pack (two processes: make test with
 * TESTRUN_PROCS=2, or make test-inflight):
 *   inflight        element 1, on the last PE, holds an uncounted target of
 *                   element 0's region and calls AtSync; element 0 does not
 *                   migrate (a migrating owner's count request could make the
 *                   target not ready before element 1 gets); in ckAboutToMigrate,
 *                   after the step's hold was checked, it gets 1 MB through
 *                   it, from the other process, which is still in flight when
 *                   the pack follows (one in flight at the step holds the
 *                   migration instead: region_holds inflight). (In one process a
 *                   get completes in CkGet, and the completion-delay knob of
 *                   error-checking builds spins in the PE's own progress, so
 *                   neither reaches the pack with a transfer in flight.)
 *
 * Deleting an origin element that holds a target of a live region or counter
 * (element 1 on the last PE, in the other process when there are two):
 *   deleted_used    element 1 puts once; after the round element 0 deletes it:
 *                   aborts at the deletion
 *   deleted_kept    element 0 inserts element 1 with a target as its
 *                   constructor parameter (registered there), which it never
 *                   uses; it deletes itself: aborts at the deletion
 *   deleted_unused  element 0 makes a target for element 1 and never sends it;
 *                   element 1 is deleted, then (after quiescence) element 0
 *                   destroys: the detach aborts at element 1's home, which
 *                   knows it was deleted; E has bounds (packed ids)
 *   deleted_unused_hashed  the same with E unbounded (hashed ids, a retired id
 *                   at the home)
 *
 * A target used by another object than its origin, chare and nodegroup
 * origins, a region made in ckAboutToMigrate: region_basic, region_teardown
 * and region_sdag.
 */
#include "region_errors.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int mode;
/*readonly*/ CProxy_O oProxy;
/*readonly*/ CProxy_Helper helperProxy;

enum Mode { PAST_PIECE, PAST_OFFSET, GET_PAST, NO_REGION, NO_COUNTER, TWO_OBJECTS, AFTER_DESTROY, REARM_EARLY,
            REARM_AUTO, DESTROYED_USE, DESTROY_TWICE, DEVICE, STREAM_HOST_REMOTE, LOCAL_AND_DONE, NOT_SIMPLE,
            BAD_ACTION, WRONG_OBJECT,
            VALUE_DESTROYED, AFTER_OWNER_ARRAY, HELPER_PE, NOT_PUPPED, NOT_REOPENED, REOPEN_TWICE, DESTROY_ABOUT,
            PARTLY_FILLED, ACTION_PENDING, NO_SYNC_RESUME, MIGRATE_OWNER, MIGRATE_ORIGIN, ATSYNC_ASYNC, INFLIGHT,
            ABOUT_TARGET, LATE_TARGET, NEVER_INSERTED, DELETED_USED, DELETED_KEPT, DELETED_UNUSED, DELETED_UNUSED_HASHED,
            DESTROY_JUSTMIGRATED, RELEASE_JUSTMIGRATED, DESTROY_RESUMED, DELETE_JUSTMIGRATED,
            HELD_ORIGIN_GONE, HELD_OWNER_GONE, DELETE_ARRAY_JUSTMIGRATED, DEFERRED_NEVER_ACKED, READY_MIGRATE_OFF,
            NOT_READY_PUT, DEVICE_NO_DEVICE, DEVICE_NOREG, DEVICE_INFLIGHT, MIGRATE_OWNER_DEVICE,
            MIGRATE_ORIGIN_GROUP, MSG_TOO_BIG, MSG_TOO_BIG_GET, MIGRATE_ORIGIN_GROUP_DEVICE, MSG_DEVICE_SRC,
            MSG_DEVICE_DST, DESTROY_IN_PUP, RELEASE_IN_PUP, DESTROY_IN_PUP_MIGRATEME, NMODES };
static const char* modeNames[NMODES] = {"past_piece",  "past_offset",   "get_past",      "no_region",
                                        "no_counter",  "two_objects",   "after_destroy", "rearm_early",
                                        "rearm_auto",  "destroyed_use", "destroy_twice", "device",
                                        "stream_host_remote",
                                        "local_and_done", "not_simple", "bad_action",    "wrong_object",
                                        "value_destroyed", "after_owner_array", "helper_pe",
                                        "not_pupped",
                                        "not_reopened", "reopen_twice", "destroy_about", "partly_filled",
                                        "action_pending", "no_sync_resume", "migrate_owner", "migrate_origin",
                                        "atsync_async", "inflight", "about_target", "late_target",
                                        "never_inserted", "deleted_used",
                                        "deleted_kept", "deleted_unused", "deleted_unused_hashed",
                                        "destroy_justmigrated", "release_justmigrated", "destroy_resumed",
                                        "delete_justmigrated", "held_origin_gone",
                                        "held_owner_gone", "delete_array_justmigrated", "deferred_never_acked",
                                        "ready_migrate_off", "not_ready_put", "device_no_device",
                                        "device_noreg", "device_inflight", "migrate_owner_device",
                                        "migrate_origin_group", "msg_too_big", "msg_too_big_get",
                                        "migrate_origin_group_device", "msg_device_src", "msg_device_dst",
                                        "destroy_in_pup", "release_in_pup", "destroy_in_pup_migrateme"};
// the modes in which both elements call AtSync
static bool migrationMode(int m) {
  return (m >= NOT_PUPPED && m <= NO_SYNC_RESUME) || m == ATSYNC_ASYNC || (m >= INFLIGHT && m <= NEVER_INSERTED) ||
         (m >= DESTROY_JUSTMIGRATED && m <= DEVICE_NO_DEVICE) || m == DEVICE_INFLIGHT || m == DESTROY_IN_PUP ||
         m == RELEASE_IN_PUP;
}
static bool deletionMode(int m) { return m >= DELETED_USED && m <= DELETED_UNUSED_HASHED; }
// element 0 arrives with its arrival held, and Main or element 0 destroys an array
static bool goneMode(int m) { return m >= HELD_ORIGIN_GONE && m <= DEFERRED_NEVER_ACKED; }
// the run exits normally once element 0 says so (passed)
static bool passMode(int m) { return m == DESTROY_RESUMED || m == DELETE_JUSTMIGRATED || m == PARTLY_FILLED; }
// +region_messages: the migrations outside a step that message mode allows
static bool msgPassMode(int m) {
  return CkPersistentMessageMode() && (m == MIGRATE_OWNER || m == MIGRATE_ORIGIN || m == MIGRATE_OWNER_DEVICE);
}
// element 0, the owner, migrates (its region of host memory, or of device memory)
static bool ownerMode(int m) { return m == MIGRATE_OWNER || m == MIGRATE_OWNER_DEVICE; }
static inline int lastPe() { return CkNumPes() - 1; }
static const size_t B = 1000;
static const size_t BIG = 1u << 20;
static const size_t kHuge = (size_t)1 << 31;  // msg_too_big: above one message's limit (INT_MAX)

// The modes that run under the mock device operations, installed on every
// process before any region (a build without CUDA or HIP).
// device_no_device: the last PE has no device
static int noDeviceOnLastPe() { return CkMyPe() == CkNumPes() - 1 ? -1 : 0; }
#if !CMK_GPU
// device_noreg: the mock's table, whose allocationId fails outside process 0,
// so the network cannot register device memory there
static CmiDeviceOps noRegOps;
static int noRegAllocationId(const void* p, uint64_t* id) {
  return CkMyNode() == 0 ? CmiDeviceOpsMock()->allocationId(p, id) : -1;
}
#endif
void useMockDevice() {
#if !CMK_GPU
  char** argv = CkGetArgv();
  if (argv[1] != nullptr && !strcmp(argv[1], "device_noreg")) {
    noRegOps = *CmiDeviceOpsMock();
    noRegOps.allocationId = noRegAllocationId;
    CkPersistentUseDeviceOpsForTest(&noRegOps);
  }
  if (argv[1] != nullptr && (!strcmp(argv[1], "stream_host_remote") || !strcmp(argv[1], "device_no_device") ||
                             !strcmp(argv[1], "device_inflight") || !strcmp(argv[1], "migrate_owner_device") ||
                             !strcmp(argv[1], "migrate_origin_group_device") || !strcmp(argv[1], "msg_device_src") ||
                             !strcmp(argv[1], "msg_device_dst")))
    CkPersistentUseMockDeviceForTest();
  if (argv[1] != nullptr && !strcmp(argv[1], "device_no_device")) CkPersistentSetPeDeviceForTest(noDeviceOnLastPe);
#endif
}

// late_target: element 0 is asked to make a target after its PE's statistics
static CProxy_E lateProxy;
static void sendLateTarget(void*, double) { lateProxy[0].lateTarget(); }

// A mode that neither aborts nor finishes.
// stdout first: glibc's abort() does not flush it, and the warnings the
// never_inserted and deferred_never_acked modes check are there.
static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_errors: %s neither aborted nor finished\n", modeNames[mode]);
}

class Main : public CBase_Main {
  CProxy_E e;

public:
  Main(CkArgMsg* m) {
    mode = -1;
    for (int k = 0; k < NMODES; k++)
      if (m->argc > 1 && !strcmp(m->argv[1], modeNames[k])) mode = k;
    if (mode < 0) CkAbort("region_errors: give a mode\n");
    if (mode == DELETE_ARRAY_JUSTMIGRATED && CkNumPes() < 3) CkAbort("region_errors: %s needs 3 PEs\n", m->argv[1]);
#if CMK_GPU
    // device checks the refusal of a build without CUDA or HIP; the other two
    // run under the mock device operations, which a GPU build does not install
    if (mode == STREAM_HOST_REMOTE || mode == DEVICE_NO_DEVICE || mode == DEVICE || mode == DEVICE_NOREG ||
        mode == DEVICE_INFLIGHT || mode == MIGRATE_OWNER_DEVICE || mode == MIGRATE_ORIGIN_GROUP_DEVICE ||
        mode == MSG_DEVICE_SRC || mode == MSG_DEVICE_DST) {
      CkPrintf("region_errors: %s skipped: a CUDA or HIP build installs the native device operations\n", m->argv[1]);
      delete m;
      CkExit();
      return;
    }
#endif
    if ((mode == STREAM_HOST_REMOTE || mode == DEVICE_NOREG) && CkNumNodes() < 2)
      CkAbort("region_errors: %s needs 2 processes\n", m->argv[1]);
    delete m;
    mainProxy = thisProxy;
    helperProxy = CProxy_Helper::ckNew();
    oProxy = CProxy_O::ckNew();
    oProxy[0].insert(mode == DELETE_ARRAY_JUSTMIGRATED ? lastPe() : 0);
    oProxy.doneInserting();
    if (deletionMode(mode) && mode != DELETED_UNUSED_HASHED) {
      CkArrayOptions ao;
      ao.setBounds(2);
      e = CProxy_E::ckNew(ao);
    } else {
      e = CProxy_E::ckNew();
    }
    e[0].insert(0);
    if (mode != DELETED_KEPT)
      e[1].insert(deletionMode(mode) || mode == INFLIGHT || mode == STREAM_HOST_REMOTE || mode == DEVICE_NOREG
                      ? lastPe()
                      : 0);
    if (mode == LATE_TARGET) e[2].insert(1);
    e.doneInserting();
    lateProxy = e;  // on PE 0, where element 1 uses it
    e[0].run();
    // never_inserted: the step never ends; the warning comes after 5 s
    CcdCallFnAfter(watchdog, nullptr, mode == NEVER_INSERTED || mode == DEFERRED_NEVER_ACKED ? 20000.0 : 60000.0);
  }
  void done() {
    // passed() ends it, or the abort
    if (passMode(mode) || goneMode(mode)) return;
    // message mode: the arrivals, then element 1's put, whose action passes
    if (msgPassMode(mode)) {
      const int arrivals = 1;
      const int landings = mode == MIGRATE_ORIGIN ? 1 : 0;
      if (++msgEvents == arrivals + landings) e[1].msgPut();
      if (msgEvents == arrivals + landings + 1) passed();
      return;
    }
    // no_sync_resume: no abort; checked once the step is over
    if (mode == NO_SYNC_RESUME) {
      if (!checking) CkStartQD(CkCallback(CkIndex_Main::stepOver(), thisProxy));
      checking = true;
      return;
    }
    if (mode == NEVER_INSERTED || mode == DEFERRED_NEVER_ACKED) return;  // the step never ends
    // elements 0 and 1 both migrate: element 1 can arrive first, since element
    // 0's migration waits for its count reply (inflight: element 1 only)
    if (migrationMode(mode) && ++arrivals < (mode == INFLIGHT ? 1 : 2)) return;
    CkAbort("region_errors: %s did not abort\n", modeNames[mode]);
  }
  bool checking = false;
  int arrivals = 0, msgEvents = 0;
  // held_origin_gone, held_owner_gone: element 0 has arrived, its arrival held
  void ownerArrived() {
    if (mode == HELD_ORIGIN_GONE) CProxy_CkArray(oProxy.ckGetArrayID()).ckDestroy();
    else CProxy_CkArray(e.ckGetArrayID()).ckDestroy();
    // deferred_never_acked: no quiescence, the destroys wait
    if (mode != DEFERRED_NEVER_ACKED) CkStartQD(CkCallback(CkIndex_Main::passed(), thisProxy));
  }
  // destroy_resumed, delete_array_justmigrated, held_*
  void passed() {
    if (mode == DELETE_ARRAY_JUSTMIGRATED) {
      helperProxy[1].reportExit();
      return;
    }
    CkPrintf("region_errors: %s passed\n", modeNames[mode]);
    CkExit();
  }
  // delete_justmigrated: element 1's acknowledgement waits
  void busy() {
    const double t0 = CkWallTimer();
    while (CkWallTimer() - t0 < 1.0) {
    }
  }
  // no_sync_resume: the step was resumed on every PE together
  void stepOver() {
    LBManager* lbm = LBManager::Object();
    if (lbm->syncResumeSteps() != 1)
      CkAbort("region_errors: no_sync_resume: PE 0 resumed %d steps together, expected 1\n", lbm->syncResumeSteps());
    // The step's bit is cleared by the resume (LBManager::ResumeClients), not
    // where the balancer chooses the resume (takeSyncResume): a migration of
    // the step deferred by migration holds (device channels) is made after
    // that choice and reads the bit (CkPersistentBeforeMigrate).
    if (lbm->syncResumeStep())
      CkAbort("region_errors: no_sync_resume: the step's bit is still set after the step resumed\n");
    lbm->setStepSyncResume();
    if (!lbm->takeSyncResume() || !lbm->syncResumeStep())
      CkAbort("region_errors: no_sync_resume: takeSyncResume cleared the step's bit\n");
    CkPrintf("region_errors: no_sync_resume passed: the step was resumed on every PE together\n");
    CkExit();
  }
  // after_owner_array: the owner's destroys are done
  void ownerDone() {
    CProxy_CkArray(e.ckGetArrayID()).ckDestroy();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() { oProxy[0].putAgain(); }
};

class O : public CBase_O {
  std::vector<char> src;
  CkTarget tgt;

public:
  O() : src(B, 1) { setMigratable(false); }  // a balancer leaves it on PE 0
  void takeTarget(CkTarget t) {
    tgt = t;
    CkPut(tgt, src.data(), src.size());
  }
  void keepTarget(CkTarget t) { tgt = t; }  // never used
  void putAgain() {
    CkPut(tgt, src.data(), src.size());
    mainProxy.done();
  }
};

// not_ready_put: Helper's branch on PE 0 answers element 0's count request
static void notReadyHook(const CkObjId& origin, const CkObjId&);

// delete_array_justmigrated: O[0], on the last PE, has answered element 0's
// count request; its PE is kept busy for 1 s, so the access update, which
// comes after the pack, waits behind it
static void busyHook(const CkObjId& origin, const CkObjId&) {
  if (origin.kind != CkObjId::ArrayElement || CkMyPe() != lastPe()) return;
  const double t0 = CkWallTimer();
  while (CkWallTimer() - t0 < 1.0) {
  }
}

// helper_pe: another PE's thread, using the origin's registered target;
// not_ready_put: the origin
class Helper : public CBase_Helper {
  CkTarget tgt;
  std::vector<char> src, hbuf;
  CkRegion hreg;
  bool asked = false;

public:
  Helper() : src(B, 1) {
    if (mode == NOT_READY_PUT) CkPersistentCountReplyHookForTest = notReadyHook;
    if (mode == DELETE_ARRAY_JUSTMIGRATED && CkMyPe() == lastPe()) CkPersistentCountReplyHookForTest = busyHook;
  }
  void keepTarget(CkTarget t) {
    tgt = t;
    if (asked) putNow();
  }
  void putNow() {
#if !CMK_ERROR_CHECKING
    CkAbort("region_errors: not_ready_put skipped (no error checking): after answering its count request (the owner "
            "migrates between its AtSync and ResumeFromSync) and before its new access came\n");
#endif
    asked = true;
    if (tgt.valid()) CkPut(tgt, src.data(), B);  // aborts
  }
  // delete_array_justmigrated, on the owner's new PE
  void reportExit() {
    const int n = (int)CkPersistentMigrationCountsHere().deferredDestroys;
    const int late = (int)CkPersistentMigrationCountsHere().heldAfterDelete;
    if (n != 2 || late != 1)
      CkAbort("region_errors: delete_array_justmigrated: on PE %d %d destroys waited for the acknowledgement "
              "(expected 2), %d arrivals were reported at it after the deletion (expected 1)\n",
              CkMyPe(), n, late);
    CkPrintf("region_errors: delete_array_justmigrated passed; 2 destroys and the arrival waited for the "
             "acknowledgement on PE %d\n",
             CkMyPe());
    CkExit();
  }
  // migrate_origin_group, on PE 0: a region this branch owns, whose target
  // goes to element 0
  void ownFor(CkArrayID e) {
    CProxy_E ep(e);
    hbuf.assign(B, 0);
    if (mode == MIGRATE_ORIGIN_GROUP_DEVICE) hreg = CkRegion::alloc(B, CkMem::Device, 0);  // not M94: a group
    else hreg = CkRegion(hbuf.data(), B);
    hreg.addPiece(0, B);
    ep[0].takeGroupTarget(hreg.target(0, CkOrigin(ep[0])));
  }
  void putThrough(CmiUInt8 target, CmiUInt8 src) {
    CkPut(*(const CkTarget*)(uintptr_t)target, (const void*)(uintptr_t)src, B);
    mainProxy.done();
  }
};

static void notReadyHook(const CkObjId& origin, const CkObjId&) {
  if (origin.kind == CkObjId::GroupBranch) helperProxy.ckLocalBranch()->putNow();
}

class E : public CBase_E {
  std::vector<char> buf, src, dst;
  CkRegion reg, dreg, hreg;  // hreg: msg_too_big, a region of 2 GiB never touched
  CkCounter ctr, local, ctr2;
  CkTarget tgt, self;
  int destroys = 0;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }

public:
  E() : buf(2 * B, 0), src(2 * B, 1), dst(2 * B, 0) { usesAtSync = true; }
  // deleted_kept: element 1, with a target it never uses
  E(CkTarget t) : buf(2 * B, 0), src(2 * B, 1), dst(2 * B, 0) {
    tgt = t;
    thisProxy[thisIndex].ckDestroy();
    CkStartQD(CkCallback(CkIndex_Main::done(), mainProxy));
  }
  E(CkMigrateMessage* m) : CBase_E(m) {}
  void pup(PUP::er& p) {
    p | buf;
    p | src;
    p | dst;
    if (mode != NOT_PUPPED) p | reg;
    p | dreg;
    p | ctr;
    p | local;
    p | ctr2;
    p | tgt;
    p | self;
    p | destroys;
    if (p.isUnpacking() && reg.valid() && mode != NOT_REOPENED) {
      reg.reopen(buf.data());
      if (mode == REOPEN_TWICE) reg.reopen(buf.data());
    }
    if (p.isUnpacking() && thisIndex == 0 && (mode == DESTROY_IN_PUP || mode == DESTROY_IN_PUP_MIGRATEME))
      ctr.destroy();  // aborts (Q36)
    if (p.isUnpacking() && thisIndex == 0 && mode == RELEASE_IN_PUP) ctr = CkCounter();  // aborts (Q36)
  }
  void ckAboutToMigrate() {
    ArrayElement::ckAboutToMigrate();
    if (mode == DESTROY_ABOUT && thisIndex == 0) reg.destroy();  // element 1's reply cannot come before the pack
    if (mode == DELETE_JUSTMIGRATED && thisIndex == 0) mainProxy.busy();  // runs on PE 0 after the pack
    if (mode == ACTION_PENDING && thisIndex == 0) {
      // the round fires; under +region_messages the put is a message that
      // follows the owner, and .local's contribution fires the round instead
      if (CkPersistentMessageMode()) CkPut(self, src.data(), B, CkPutOpts().local(&ctr));
      else CkPut(self, src.data(), B);
    }
    // about_target: a target for element 1, after CkPersistentBeforeMigrate
    if (mode == ABOUT_TARGET && thisIndex == 0) tgt = reg.target(1, thisProxy[1]);
    if (mode == INFLIGHT && thisIndex == 1) {
      dst.assign(BIG, 0);
      CkGet(dst.data(), BIG, tgt);  // from the other process: in flight at the pack
    }
#if !CMK_GPU
    if (mode == DEVICE_INFLIGHT && thisIndex == 0) {
      static char s1, s2;  // mock streams: any pointers
      void* d = CmiDeviceOpsMock()->allocDevice(2 * B, 0);
      memset(d, 3, 2 * B);
      CkPut(self, d, B, CkPutOpts().stream(&s1));
      CkPut(tgt, (char*)d + B, B, CkPutOpts().stream(&s2));  // closes the first put's batch
    }
#endif
  }
  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    if (thisIndex == 0 && mode == DESTROY_JUSTMIGRATED) reg.destroy();  // aborts (Q36)
    if (thisIndex == 0 && goneMode(mode)) {
      if (CkPersistentMigrationCountsHere().heldArrivals != 1)
        CkAbort("region_errors: %s: the arrival is not held\n", modeNames[mode]);
      mainProxy.ownerArrived();
    }
    if (thisIndex == 0 && mode == RELEASE_JUSTMIGRATED) ctr = CkCounter();  // aborts (Q36)
    if (thisIndex == 0 && mode == PARTLY_FILLED && ctr2.value() != 1)
      CkAbort("region_errors: partly_filled: the round arrived with %d contributions expected, not 1\n",
              (int)ctr2.value());
    if (thisIndex == 0 && mode == DELETE_JUSTMIGRATED) {
      thisProxy[0].ckDestroy();
      CkStartQD(CkCallback(CkIndex_Main::passed(), mainProxy));
    }
    if (migrationMode(mode) && thisIndex < 2) mainProxy.done();
    if (msgPassMode(mode)) {
      if (ownerMode(mode) && thisIndex == 0)
        thisProxy[1].takeTarget((mode == MIGRATE_OWNER_DEVICE ? dreg : reg).target(0, ctr, thisProxy[1]));
      if (ownerMode(mode) == (thisIndex == 0)) mainProxy.done();
    }
  }
  void ResumeFromSync() {
    if (thisIndex == 0 && mode == PARTLY_FILLED) {
      CkPut(self, src.data(), B);  // the round's second contribution, at the new PE
      if (CkPersistentMessageMode()) {  // a message to itself: checked once it is handled
        thisProxy[0].partlyCheck();
        return;
      }
      if (ctr2.value() != 0)
        CkAbort("region_errors: partly_filled: the round did not complete (%d expected)\n", (int)ctr2.value());
      mainProxy.passed();
    }
    if (thisIndex == 0 && mode == DESTROY_RESUMED) {
      reg.destroy(cbOf(CkIndex_E::destroyed()));
      ctr.destroy(cbOf(CkIndex_E::destroyed()));
    }
  }

  // element 0
  void run() {
    if (mode == INFLIGHT) buf.assign(BIG, 0);
    reg = CkRegion(buf.data(), mode == INFLIGHT ? BIG : 2 * B);
    reg.addPiece(0, B);
    reg.addPiece(B, B);
    ctr = CkCounter(1, cbOf(CkIndex_E::action(NULL)), mode == REARM_AUTO ? CkCounter::AutoRearm : 0);
    switch (mode) {
      case NO_REGION:
        thisProxy[1].takeTarget(ctr.target(thisProxy[1]));
        break;
      case MSG_TOO_BIG:
      case MSG_TOO_BIG_GET:
        if (!CkPersistentMessageMode()) CkAbort("region_errors: %s needs +region_messages\n", modeNames[mode]);
        hreg = CkRegion(malloc(kHuge), kHuge);  // untouched: the transfer aborts before any copy
        hreg.addPiece(0, kHuge);
        thisProxy[1].takeTarget(hreg.target(0, thisProxy[1]));
        break;
      case NO_COUNTER:
        thisProxy[1].takeTarget(reg.target(0, thisProxy[1]));
        break;
      case TWO_OBJECTS:
        thisProxy[1].takeTarget(CkTarget());  // element 1 makes the target
        break;
      case REARM_EARLY:
      case REARM_AUTO: {
        // a round fires (in this process: at once), and is re-armed before its action
        tgt = reg.target(0, ctr, thisProxy[0]);
        CkPut(tgt, src.data(), B);
        ctr.rearm(1);
        break;
      }
      case DESTROYED_USE:
      case DESTROY_TWICE:
        reg.destroy(cbOf(CkIndex_E::destroyed()));
        if (mode == DESTROY_TWICE) reg.destroy();
        else reg.addPiece(0, B);
        break;
      case DEVICE: {
        CkRegion d(buf.data(), B, CkMem::Device);
        break;
      }
      case NOT_SIMPLE:
        reg.target(thisProxy[1]);
        break;
      case BAD_ACTION: {
        CkCounter c(1, cbOf(CkIndex_E::marshalled(0)));
        break;
      }
      case VALUE_DESTROYED: {
        CkCounter c(1);
        c.destroy();
        c.value();
        mainProxy.done();
        break;
      }
      case AFTER_OWNER_ARRAY:
        oProxy[0].takeTarget(reg.target(0, ctr, oProxy[0]));
        break;
      case HELPER_PE:
        thisProxy[1].takeTarget(reg.target(0, thisProxy[1]));
        break;
      case NOT_PUPPED:
      case NOT_REOPENED:
      case REOPEN_TWICE:
      case DESTROY_ABOUT:
      case NO_SYNC_RESUME:
      case DESTROY_JUSTMIGRATED:
      case RELEASE_JUSTMIGRATED:
      case DESTROY_IN_PUP:
      case RELEASE_IN_PUP:
      case DESTROY_RESUMED:
      case DELETE_JUSTMIGRATED:
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
        AtSync();
        break;
      case DEVICE_NO_DEVICE: {
        // written by its owner: its contents are live at the pack
        dreg = CkRegion::alloc(B, CkMem::Device, 0, CkRegion::SkipDeadContents);
        dreg.addPiece(0, B);
        CkTarget t = dreg.target(0, thisProxy[0]);
        CkPut(t, src.data(), B);
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
        AtSync();
        break;
      }
      case DEVICE_INFLIGHT:
        dreg = CkRegion::alloc(2 * B, CkMem::Device, 0);
        dreg.addPiece(0, B);
        dreg.addPiece(B, B);
        self = dreg.target(0, thisProxy[0]);
        tgt = dreg.target(1, thisProxy[0]);
        CkPut(self, src.data(), B);  // each target used before the step
        CkPut(tgt, src.data(), B);
        thisProxy[1].takeTarget(CkTarget());
        AtSync();
        break;
      case DEVICE_NOREG:
        dreg = CkRegion::alloc(B, CkMem::Device, 0);
        dreg.addPiece(0, B);
        thisProxy[1].takeTarget(dreg.target(0, ctr, thisProxy[1]));
        break;
      case PARTLY_FILLED:
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
        ctr2 = CkCounter(2);
        self = reg.target(1, ctr2, thisProxy[0]);
        CkPut(self, src.data(), B);  // lands at once: one of the round's 2
        if (CkPersistentMessageMode()) thisProxy[0].partlySync();  // once it has
        else AtSync();
        break;
      case NOT_READY_PUT:
        helperProxy[0].keepTarget(reg.target(0, ctr, CkOrigin(helperProxy[0])));
        thisProxy[1].takeTarget(CkTarget());
        AtSync();
        break;
      case READY_MIGRATE_OFF:
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
        AtSync();
        ReadyMigrate(false);  // aborts (Q63)
        break;
      case ACTION_PENDING:
        thisProxy[1].takeTarget(reg.target(0, ctr2 = CkCounter(2), thisProxy[1]));
        self = reg.target(1, ctr, thisProxy[0]);  // used in ckAboutToMigrate
        AtSync();
        break;
      case MIGRATE_OWNER:
        migrateMe(1);
        break;
      case MIGRATE_OWNER_DEVICE:
        dreg = CkRegion::alloc(B, CkMem::Device, 0);
        dreg.addPiece(0, B);
        migrateMe(1);  // without +region_messages: aborts (P3)
        break;
      case MIGRATE_ORIGIN_GROUP:
      case MIGRATE_ORIGIN_GROUP_DEVICE:
        helperProxy[0].ownFor(thisProxy.ckGetArrayID());  // takeGroupTarget
        break;
      case ATSYNC_ASYNC:
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
        AtSyncStart(0);
        AtSyncWait();
        break;
      case INFLIGHT:
        thisProxy[1].takeTarget(reg.target(reg.addPiece(0, BIG), thisProxy[1]));  // no counter
        // An owner that migrates asks element 1 for its counts, which can
        // reach element 1 before its own migration, and its target is then
        // not ready for the put in ckAboutToMigrate: this owner stays.
        setMigratable(false);
        AtSync();
        break;
      case ABOUT_TARGET:
      case LATE_TARGET:
        // only a target for itself: this PE does not ask for a resume together
        self = reg.target(0, ctr, thisProxy[0]);
        thisProxy[1].takeTarget(CkTarget());
        AtSync();
        break;
      case DELETE_ARRAY_JUSTMIGRATED:
        oProxy[0].keepTarget(reg.target(0, ctr, oProxy[0]));
        thisProxy[1].takeTarget(CkTarget());
        AtSync();
        break;
      case NEVER_INSERTED:
      case HELD_ORIGIN_GONE:
      case HELD_OWNER_GONE:
      case DEFERRED_NEVER_ACKED:
        // never sent; element 5 is never inserted
        if (mode == HELD_ORIGIN_GONE || mode == DEFERRED_NEVER_ACKED) tgt = reg.target(0, ctr, oProxy[5]);
        else tgt = reg.target(0, ctr, thisProxy[5]);
        thisProxy[1].takeTarget(CkTarget());
        AtSync();
        break;
      case DELETED_KEPT:
        thisProxy[1].insert(reg.target(0, ctr, thisProxy[1]), lastPe());
        break;
      case DELETED_UNUSED:
      case DELETED_UNUSED_HASHED:
        tgt = reg.target(0, ctr, thisProxy[1]);  // never sent
        thisProxy[1].ckDestroy();
        CkStartQD(CkCallback(CkIndex_E::destroyAfter(), thisProxy[0]));
        break;
      case DESTROY_IN_PUP_MIGRATEME:  // message mode: the owner migrates outside a step
        if (!CkPersistentMessageMode()) CkAbort("region_errors: %s needs +region_messages\n", modeNames[mode]);
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
        migrateMe(1);  // its pup at PE 1 destroys ctr: aborts (Q36, [combo P3])
        break;
      default:
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
    }
  }

  // element 1
  // migrate_origin_group, element 0: a direct target of a group's region
  void takeGroupTarget(CkTarget t) {
    tgt = t;
    CkPut(tgt, src.data(), B);  // an attachment
    migrateMe(1);  // aborts
  }

  void takeTarget(CkTarget t) {
    tgt = t;
    if (mode == DESTROY_IN_PUP_MIGRATEME) return;  // holds it; the watchdog ends a run that does not abort
    if (msgPassMode(mode) && ownerMode(mode)) {
      if (putWaiting) msgPut();
      return;
    }
    if (mode == DELETE_JUSTMIGRATED || mode == DELETE_ARRAY_JUSTMIGRATED) setMigratable(false);  // stays on PE 0
    switch (mode) {
      case PAST_PIECE: CkPut(tgt, src.data(), B + 1); break;
      case PAST_OFFSET: CkPut(tgt, src.data(), B, CkPutOpts().offset(1)); break;
      case STREAM_HOST_REMOTE: {
        static char stream;  // a mock stream: any pointer
        CkPut(tgt, src.data(), B, CkPutOpts().stream(&stream));
        break;
      }
#if !CMK_GPU
      case MSG_DEVICE_SRC:
      case MSG_DEVICE_DST: {  // mock device memory through a target of a host region (aborts)
        if (!CkPersistentMessageMode()) CkAbort("region_errors: %s needs +region_messages\n", modeNames[mode]);
#if !CMK_ERROR_CHECKING
        CkAbort("region_errors: %s skipped (no error checking): with a host region, device memory needs a stream, "
                "and under +region_messages a target of an array element's host region carries none [combo P35]\n",
                modeNames[mode]);
#endif
        void* d = CmiDeviceOpsMock()->allocDevice(B, 0);
        memset(d, 1, B);
        if (mode == MSG_DEVICE_SRC) CkPut(tgt, d, B);
        else CkGet(d, B, tgt);
        break;
      }
      case DEVICE_NOREG: {  // from mock device memory, which allocationId does not find here
        void* d = CmiDeviceOpsMock()->allocDevice(B, 0);
        memset(d, 1, B);
        CkPut(tgt, d, B);
        break;
      }
#endif
      case GET_PAST: CkGet(dst.data(), 2 * B, tgt); break;
      case MSG_TOO_BIG: CkPut(tgt, malloc(kHuge), kHuge); break;  // aborts (M121)
      case MSG_TOO_BIG_GET: CkGet(malloc(kHuge), kHuge, tgt); break;
      case NO_REGION: CkPut(tgt, src.data(), 8); break;
      case NO_COUNTER: CkSignal(tgt); break;
      case TWO_OBJECTS: {
        // element 0's counter, reached on this PE, with this element's region
        E* zero = thisProxy[0].ckLocal();
        reg = CkRegion(buf.data(), 2 * B);
        reg.addPiece(0, B);
        reg.target(0, zero->ctr, thisProxy[0]);
        break;
      }
      case AFTER_DESTROY:
      case DELETED_USED:
        CkPut(tgt, src.data(), B);  // the owner acts after this round's action
        break;
      case MIGRATE_ORIGIN:
        CkPut(tgt, src.data(), B);  // an attachment
        migrateMe(1);
        return;
      case LOCAL_AND_DONE:
        local = CkCounter(1);
        CkPut(tgt, src.data(), B, CkPutOpts().local(&local).done(cbOf(CkIndex_E::destroyed())));
        break;
      case WRONG_OBJECT: {
#if !CMK_ERROR_CHECKING
        // the object check is made in error-checking builds only
        CkAbort("region_errors: wrong_object skipped (no error checking): called outside the owner object\n");
#endif
        E* zero = thisProxy[0].ckLocal();
        zero->reg.addPiece(0, 1);
        break;
      }
      case HELPER_PE:
#if !CMK_ERROR_CHECKING
        // the PE check is made in error-checking builds only
        CkAbort("region_errors: helper_pe skipped (no error checking): run on the origin object's own PE thread\n");
#endif
        CkPut(tgt, src.data(), B);  // registers the copy
        helperProxy[1].putThrough((CmiUInt8)(uintptr_t)&tgt, (CmiUInt8)(uintptr_t)src.data());
        return;
      default: break;
    }
    if (migrationMode(mode)) AtSync();  // holds the target, unused
    else if (mode != AFTER_DESTROY && mode != DELETED_USED) mainProxy.done();
    // late_target: half a second after both AtSyncs, when PE 0 has built its
    // statistics (the decision waits for element 2 on PE 1)
    if (mode == LATE_TARGET) CcdCallFnAfter(sendLateTarget, nullptr, 500.0);
  }

  void action(CkDataMsg* m) {
    delete m;
    if (msgPassMode(mode)) {  // element 0: element 1's put, by message
      // mock device memory is host memory
      char* d = mode == MIGRATE_OWNER_DEVICE ? (char*)dreg.data() : buf.data();
      for (size_t k = 0; k < B; k++)
        if (d[k] != 1) CkAbort("region_errors: %s: byte %zu is %d on PE %d\n", modeNames[mode], k, d[k], CkMyPe());
      std::fill(d, d + B, 0);
      ctr.rearm(1);
      mainProxy.done();
      return;
    }
    if (mode == AFTER_DESTROY || mode == AFTER_OWNER_ARRAY) {
      reg.destroy(cbOf(CkIndex_E::destroyed()));
      ctr.destroy(cbOf(CkIndex_E::destroyed()));
    }
    if (mode == DELETED_USED) {
      thisProxy[1].ckDestroy();  // its target's region and counter are live
      CkStartQD(CkCallback(CkIndex_Main::done(), mainProxy));
    }
  }
  // deleted_unused: element 1 is gone
  void destroyAfter() {
    reg.destroy(cbOf(CkIndex_E::destroyed()));
    ctr.destroy(cbOf(CkIndex_E::destroyed()));
  }
  void destroyed() {
    if (++destroys < 2) return;
    if (mode == DESTROY_RESUMED) mainProxy.passed();
    if (mode == AFTER_DESTROY) thisProxy[1].putAgain();
    if (mode == AFTER_OWNER_ARRAY) mainProxy.ownerDone();
    if (mode == DELETED_UNUSED || mode == DELETED_UNUSED_HASHED) mainProxy.done();
  }
  void putAgain() {
    CkPut(tgt, src.data(), B);
    mainProxy.done();
  }
  // partly_filled under +region_messages: the second put's message has been
  // handled once the round is complete (asks again until then)
  void partlyCheck() {
    if (ctr2.value() != 0) {
      thisProxy[0].partlyCheck();
      return;
    }
    mainProxy.passed();
  }
  // partly_filled under +region_messages: AtSync once the first put's message
  // has been handled (asks again until then)
  void partlySync() {
    if (ctr2.value() != 1) thisProxy[0].partlySync();
    else AtSync();
  }
  // message mode, element 1: once its target is here
  void msgPut() {
    if (!tgt.valid()) {
      putWaiting = true;
      return;
    }
    CkPut(tgt, src.data(), B);
  }
  bool putWaiting = false;
  // late_target: element 0, after its AtSync
  void lateTarget() {
    tgt = reg.target(1, thisProxy[1]);
    thisProxy[2].lateAtSync();  // PE 1's statistics, and so the decision, wait for this
  }
  // late_target: element 2, on PE 1
  void lateAtSync() { AtSync(); }
  void marshalled(int) {}
};

#include "region_errors.def.h"
