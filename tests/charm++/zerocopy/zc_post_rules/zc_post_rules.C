// The post API's rules for a receiving object (doc/internals/zerocopy-post.md),
// one mode per rule. Each Recv element receives nocopypost messages of 'bytes'
// bytes from a Sender branch half the PEs away (another process when the run
// has two), or on its own PE with -near. Transfers are kept in flight
// deterministically: the Probe group keeps each completion
// (CkPostTestParkCompletions) until Main releases them. Every mode that passes
// ends by checking every field of the runtime's counts (CkPostCountsForTest,
// and the location manager's count of held-migration reports,
// CkMigrationHoldWarnings) against the values the mode implies; no claim rests
// on a delay. The held-migration reports repeat every 10 s, so a mode that
// expects some checks for at least that many.
//
// hold_me:      each element's transfer starts (-start pre: the buffer is
//               posted before the message; post: after the match; obj: a Probe
//               branch posts it with CkPostBuffer(buf, n, tag, element);
//               inline: the post entry method sets the buffer pointer), then
//               the element calls migrateMe. Every element is seen with its
//               migration pending, then the completions are released; the
//               element arrives at its new PE with its data. -near: the sender
//               is on the element's PE and the migration goes half the PEs away
//               (to the other process with two).
// hold_lb:      the same with AtSync and RotateLB (also run with +LBAsync). Under
//               +MetaLB, which balances only some steps, each round has its
//               transfer in flight at AtSync; a round whose step migrates no
//               element ends once the completions are released, and the next
//               round starts, until a step migrates them (the elements report
//               the load region_holds uses for MetaLB).
// held_back:    as hold_me; while the migrations are pending a second message
//               comes to each element. It is kept, sent after the element at its
//               pack, and its post entry method runs at the new PE. With -thr
//               the second message goes to trecv, a [threaded] entry: its post
//               entry method runs in the scheduler's thread (the delivery kept
//               back too), its regular entry method in a thread that yields
//               before it reads the data.
// stay:         as held_back, but the element calls ReadyMigrate(false) after
//               migrateMe, so the resumed migration leaves it on its PE: the kept
//               message is delivered there, and ReadyMigrate(true) in its regular
//               entry method lets the element migrate.
// two_ops:      a message with two buffers; the first is posted and its transfer
//               starts, the element calls migrateMe, and the second is posted
//               while the migration is pending. It starts on the same PE and the
//               migration waits for the whole message. -mixed: the second source
//               is CK_BUFFER_UNREG, so with two processes the two operations of
//               one message complete on different threads (the registered one in
//               the polling PE's progress, the other as an EM_ACK message on the
//               receiving PE).
// pair_pending: a message whose match waits, and a second message in flight
//               that defers migrateMe; the element posts the first buffer while
//               the migration is pending. The transfer starts on that PE (nothing
//               is carried) and the migration waits for it.
// carry:        each element's match waits for its buffer, then it migrates. The
//               match goes with it, the post entry method runs exactly once, and
//               the re-post in ckJustMigrated matches it.
// whole_array:  Recv is bound to Partner; with every Recv element's match
//               waiting for its buffer, Recv is destroyed whole: the matches are
//               dropped quietly and no hold is left on the records the Partner
//               elements keep. The test reads the Partner records' hold count
//               instead of migrating Partner elements: such a migration after
//               the destruction of the bound array crashes in CkLocCache::insert
//               (charm#4460).
// order:        each element has three messages tracked at once, their
//               transfers started; the completions are released oldest first,
//               then (three more) newest first, so the runtime removes a
//               message from the middle of its object's list and from its end.
// scoped:       elements 0 and 1 on PE 0 both use tag 7 (#4304): element 0
//               posts first, element 1's message must wait for element 1's post.
// scoped_group: the same with a group branch on PE 0 as the first object.
// wait_warn:    element 0's message waits for its post until the waiting
//               message's warning has been printed (+zc_post_warn_seconds 1).
// hold_warn:    as hold_me, with the completions kept until each element's
//               waiting migration has been reported by the location manager's
//               warning, which names the post entry method
//               (+migration_hold_warn_seconds 1).
// partial:      as two_ops, but the second buffer is held back (as a program
//               posting it only in ckJustMigrated would): the migration waits
//               for the message, and each element's distinct warning is printed
//               (Q74), as is the location manager's held-migration warning. Main
//               then posts the second buffers so the run ends.
// ckpt:         a disk checkpoint started while every element's transfer is in
//               flight waits until the completions are released; the restart
//               finds the data.
// ckpt_qd:      every element's match waits for its buffer; a checkpoint is
//               started, then CkStartQD, whose callback has the elements post.
// Aborts: destroy (an element's ckDestroy), chare_destroy and
// chare_delete_this (a plain chare's ckDestroy or delete this, Q58), each with a
// transfer in flight; about_to_migrate (a post in ckAboutToMigrate that meets a
// waiting match, Q72);
// whole_array_started (a whole-array destruction with a transfer in flight);
// rollback_remove (the runtime's removal of the array elements, as an in-memory
// checkpoint rollback does, with a transfer in flight: a refused combination);
// noobj (CkPostBuffer with no current object); smaller_late (CkMatchBuffer,
// then CkPostBuffer of a buffer one byte smaller than the source from another
// entry method): a late post's size must be at least the source size;
// smaller_inline, larger_inline (a post entry method that sets the pointer and
// writes a length one byte smaller, or 64 bytes larger, than the source's),
// smaller_second (a two-operation inline post whose second length is written
// one byte smaller, refused after the first operation's transfer started): the
// inline form must not change the length parameter.
// huge_inline, huge_late: a source of (1<<28)+1 doubles (2 GiB + 8 bytes),
//               CK_BUFFER_UNREG over a 64-byte array: nothing reads past the
//               array before the receiver's size check, which must refuse a
//               source of 2 GiB or more, posted inline or late.
// larger_late:  CkPostBuffer of a buffer 64 bytes larger than the source. The
//               source's bytes arrive, the 64 bytes after them keep their fill,
//               and the regular entry method gets the sender's length.
// larger_wrap:  as larger_late, but the posted size is 4 GiB + 1 bytes (the
//               buffer is still the source's size plus 64): the posted size is
//               clamped to INT_MAX, not narrowed to 1 byte, which would abort.
// threaded:     a [threaded] entry method of a group branch, then of a nodegroup
//               branch, then of an array element, calls CthYield and then
//               CkPostBuffer(buf, 64, 3): the object must be the current object
//               again after the resume (the thread listeners put it back). A
//               message from Sender then fills that buffer.
// stale_resume: a later migration request replaces one whose resume message is
//               queued (#4463). No post message is used: each element raises
//               migration holds on its record itself
//               (CkLocRec::noteMigrationHold), as a post transfer does. In
//               start() it raises a hold, calls ckMigrate(p1) (deferred; the
//               direct form of migrateMe, so the deferral happens inside the
//               call) and releases the hold, which posts the resume message R1
//               for p1; then it raises a hold again and calls ckMigrate(p2),
//               deferred too (p1 = first PE + 1, p2 = first PE + 2; 3 or more
//               PEs).
//               Main waits for quiescence, which R1 must have run before (it is
//               counted), and sends holdRelease(), whose release posts the
//               resume for p2. The element must arrive on p2, and arrive once
//               (ckJustMigrated runs once). Without the rule, R1 defers p1 again
//               over p2 and the element arrives on p1. -stay: the element calls
//               ReadyMigrate(false) first, so the resume leaves the move for its
//               next safe point; after quiescence Main sends go(), where it
//               calls ReadyMigrate(true), and it must then arrive on p2. -early:
//               the release comes first: at the top of start() the element
//               pushes a Converse message to its PE's queue, ahead of R1, whose
//               handler calls its holdRelease(); that posts the resume for p2
//               behind R1, so R1 runs while the later resume is queued too.
//               -buffered: the later request replaces a move left for the safe
//               point (nextPe). The element calls ReadyMigrate(false), raises a
//               hold, calls ckMigrate(p1) and releases; after quiescence R1 has
//               left p1 in nextPe. Main sends staleSecond(): the element raises
//               a hold, calls ckMigrate(p2) (deferred) and ReadyMigrate(true);
//               at the method's return the safe point finds no move left.
//               After quiescence Main sends holdRelease(), and the element must
//               arrive once, on p2. Without the rule, the safe point defers p1
//               over p2 and the element arrives on p1. -here: the later request
//               is for the element's own PE, and it stays: even elements call
//               ckMigrate(own PE) while R1 is queued, odd ones call ckMigrate(p2)
//               and then ckMigrate(own PE), both waiting for the hold. After
//               quiescence Main sends holdRelease(); after quiescence again
//               every element must be on its first PE, with no arrival.
//               -lb_here: the request to stay replaces a balancer's move. Every
//               element starts on PE 0 (PeZeroMap), sets its load
//               (UserSetLBLoad), raises a hold and calls AtSync. The balancer
//               moves elements off PE 0 (in make test GreedyCentralLB, which
//               moves some, and RotateLB, a TreeLB strategy, which moves all),
//               and the hold defers each such move. The step resumes on every
//               PE together (the default), so no PE resumes it while a move
//               waits. After quiescence Main sends lbStay(): an element whose
//               balancer's move waits checks that PE 0 has resumed no step and
//               has not handed it back, calls ckMigrate(own PE), releases the
//               hold (which posts the stay's resume message) and raises it
//               again before that message runs; the other elements release
//               their hold. The stays drop the moves and the step resumes:
//               PE 0's resume hands the element back while its stay still
//               waits for the hold raised again. After quiescence Main sends
//               lbRelease(): the element was handed back once and its stay is
//               pending; it releases the hold, and the stay's resume (the drop
//               hooks) runs after ResumeFromSync. After quiescence Main sends
//               lbCheck(): every element is on PE 0 with no arrival, was handed
//               back (ResumeFromSync) once and has nothing pending, and at
//               least one stayed; then every PE must have resumed the step once
//               (Probe::lbSteps). Without dropOrderedMove in the stay, a
//               destination still waits for the move. -lb_user_here: the
//               element calls ckMigrate(p2) (neither PE 0 nor the balancer's
//               destination), then ckMigrate(own PE), and releases the hold
//               without raising it again: the stay replaces a request that had
//               replaced the balancer's move, and must still drop that move.
//               -lb_here and -lb_user_here call ckMigrate between AtSync and
//               ResumeFromSync, which is outside the manual's rule (an element
//               that uses AtSync does not call migrateMe in that window): the
//               runtime keeps its counts consistent there, and these lines
//               check only that consistency (positions, hand-backs, every PE's
//               resume).
//               -lb_here +LBNoSyncResume: the other order. PE 0 expects no
//               arrival, so it resumes the step at once and skips the elements
//               whose moves wait (orderedMoveWaiting): in lbStay PE 0 has
//               resumed the step without handing such an element back, and in
//               lbRelease the stay has waited for the hold raised again, so the
//               element has still not been handed back. Without
//               lbCheckWaitRelease in the stay's resume, the element is never
//               handed back.
//               -lb_buffered_here: a request to stay over a balancer's move left
//               for the safe point (nextPe), with no hold. Every element starts
//               on PE 0, sets its load, calls ReadyMigrate(false) and AtSync(0).
//               A CentralLB balancer (TreeLB refuses an element that joined
//               with AtSync(0)) moves some elements off PE 0; each move is left
//               in nextPe, PE 0 resumes the step and hands every element back. A
//               destination does not hold its resume for these arrivals
//               (AtSync(0)), but its share of the step ends only when they land
//               or are dropped, and the next step waits for that. In
//               ResumeFromSync each element reports whether a balancer's move
//               waits for it; after that reduction Main sends lbStayBuffered():
//               the element calls ckMigrate(own PE), then ReadyMigrate(true), so
//               the method's return is its safe point. This is after
//               ResumeFromSync and a reduction, inside the manual's rule. After
//               quiescence Main sends lbCheck(): every element is on PE 0 with
//               no arrival, was handed back once and has nothing pending, and
//               at least one had a move left. Then Main sends lbStep2(): every
//               element calls AtSync() for a second step, which must hand every
//               element back before quiescence, and every PE must have resumed
//               two steps. Without the drop (the nextPe term in requestStay), a
//               destination's first step never ends, the second step never
//               starts and Main aborts at quiescence; without clearing nextPe,
//               the element leaves for the balancer's destination at its safe
//               point and its arrival aborts.

// Covers: CkPostBufferInternal, CkMatchBuffer, postCallerObject, CkPostCurrentObject, postMessageWaits,
//   postTransferStarts, releaseHold, messageEnds, CkRdmaPostHeldBack, CkRdmaPostDelivered, CkPostPackElement,
//   CkPostPupElement, CkPostMigrationResumed, CkPostElementDestroyed, CkPostElementGone, CkPostRecGone,
//   CkPostObjectGone, CkPostRemovalScope, postPoll, CkLocMgr::emigrate, CkLocMgr::pupElementsFor,
//   _migrateResumeHandler, CkLocMgr::flushLocalRecs, CkLocRec::noteMigrationHold,
//   CkLocRec::deferMigration, CkLocRec::requestStay, CkLocRec::resumeDeferredMigration (the stay),
//   CkLocRec::dropOrderedMove, CkMigratable::lbCheckWaitRelease and holdPoll (the shared migration-hold warning), CkPostHoldEntries,
//   CkMigrationHoldWarnings,
//   CkCheckpointWriteMgr::MigrationCounts, IrrGroup::CkAddThreadListeners,
//   CkMigratable::CkAddThreadListeners, Entry::genCall (held-back check in the post wrapper),
//   CkRdmaIssueRgets (the inline post), CkPerformRget, postTransferOp, CkPostCheckSize
// Rules: hold_me, hold_lb: migrateMe, AtSync, +LBAsync and MetaLB wait for transfers in flight (Q57);
//   held_back: a post message during a pending migration is kept, sent after the element; stay: kept
//   message delivered where the element stays; two_ops, pair_pending: a post during a pending migration
//   starts there and is waited for (two_ops -mixed: also when the message's operations complete on
//   different threads); carry: a waiting match migrates with the element (Q55); whole_array:
//   whole-array destruction drops waiting matches, leaves no hold; order: removal from any slot of an
//   object's list; scoped, scoped_group: tags per object (Z4, #4304); wait_warn: waiting message warns (Z5);
//   hold_warn: waiting migration warns through the shared migration-hold line, naming the entry (C2a-2); partial: partly posted message at a migration warns (Q74);
//   ckpt, ckpt_qd: disk checkpoint waits (Z14); destroy, chare_destroy, chare_delete_this: destruction with
//   a transfer in flight aborts (Q58); about_to_migrate: post in ckAboutToMigrate aborts (Q72);
//   rollback_remove, whole_array_started: removal with a transfer in flight aborts; noobj: CkPostBuffer
//   with no current object aborts; smaller_late: a late posted size smaller than the source's aborts
//   (charm#3989, Q82); smaller_inline, larger_inline, smaller_second: a length written in an inline post
//   aborts, also for the second operation of a message (Q83); huge_*: a source of 2 GiB or more aborts; larger_late: a larger late posted buffer
//   receives the source's bytes and nothing more, and the regular entry method the sender's length;
//   larger_wrap: a posted size of 4 GiB or more is clamped, not narrowed; hold_me -start inline: an inline post's transfer holds the migration;
//   threaded: the current object is restored after a [threaded] suspend; stale_resume: a later migration
//   request replaces one whose resume message is queued, and the element arrives once, on the later
//   request's PE (#4463); -buffered: it replaces a move left for the safe point; -here: a request to stay
//   replaces a pending one, and the element stays; -lb_here, -lb_user_here: a request to stay replaces a
//   balancer's move, or a request that replaced it: the move is dropped, the element is handed back once and every
//   PE resumes the step (default: PE resumes after the drop; +LBNoSyncResume: before); -lb_buffered_here: a request to
//   stay cancels a balancer's move left for the safe point with no hold: the element stays, and the next step runs
// From: PR #4467; issues #4304, #4382 (point-to-point case), #4398 (first follow-up); larger_*,
//   smaller_*, -start inline: the one-transfer-path change (inline posts through postTransferOp)

#include <cstring>
#include <map>
#include <vector>
#include "pup_stl.h"
#include "zc_post_rules.decl.h"

CProxy_Main mainProxy;
CProxy_Recv recvProxy;
CProxy_Partner partnerProxy;
CProxy_Sender senderProxy;
CProxy_Poster posterProxy;
CProxy_Probe probeProxy;
CProxy_ThrGroup thrGroupProxy;
CProxy_ThrNode thrNodeProxy;
CProxy_ThrElem thrElemProxy;
CProxy_PostSize postSizeProxy;
int mode;
int startKind;
bool nearSender;
int bytes;
bool thrSecond;
bool mixed;
bool stayFirst;
bool earlyRelease;
bool staleBuffered;
bool staleHere;
enum { LB_NONE, LB_HERE, LB_USER_HERE, LB_BUFFERED_HERE };
int staleLB;

// The thread that runs this PE's scheduler, recorded at startup (held_back -thr).
CkpvDeclare(CthThread, schedulerThread);
void recordSchedulerThread()
{
  CkpvInitialize(CthThread, schedulerThread);
  CkpvAccess(schedulerThread) = CthSelf();
}

// stale_resume -early: a Converse message that releases an element's hold
struct EarlyReleaseMsg {
  char header[CmiMsgHeaderSizeBytes];
  int idx;
};
CkpvDeclare(int, earlyReleaseIdx);
static void earlyReleaseHandler(void* msg);
void registerEarlyRelease()
{
  CkpvInitialize(int, earlyReleaseIdx);
  CkpvAccess(earlyReleaseIdx) = CmiRegisterHandler(earlyReleaseHandler);
}

enum Mode { HOLD_ME, HOLD_LB, HELD_BACK, STAY, TWO_OPS, PAIR_PENDING, CARRY, WHOLE_ARRAY, SCOPED, SCOPED_GROUP,
            WAIT_WARN, PARTIAL, HOLD_WARN, CKPT, CKPT_QD, DESTROY, CHARE_DESTROY, CHARE_DELETE_THIS, ABOUT_TO_MIGRATE,
            ROLLBACK_REMOVE, WHOLE_ARRAY_STARTED, ORDER, NOOBJ, THREADED, LARGER_INLINE, LARGER_LATE,
            SMALLER_INLINE, SMALLER_LATE, SMALLER_SECOND, HUGE_INLINE, HUGE_LATE, LARGER_WRAP, STALE_RESUME };
static const char* modeNames[] = {"hold_me",      "hold_lb",     "held_back",    "stay",      "two_ops",
                                  "pair_pending", "carry",       "whole_array",  "scoped",    "scoped_group",
                                  "wait_warn",    "partial",     "hold_warn",    "ckpt",        "ckpt_qd",      "destroy",   "chare_destroy",
                                  "chare_delete_this", "about_to_migrate", "rollback_remove", "whole_array_started", "order", "noobj",
                                  "threaded", "larger_inline", "larger_late", "smaller_inline", "smaller_late",
                                  "smaller_second", "huge_inline", "huge_late", "larger_wrap", "stale_resume"};
static const int nModes = sizeof(modeNames) / sizeof(modeNames[0]);
enum Start { PRE, POST, OBJ, INLINE };
static const char* startNames[] = {"pre", "post", "obj", "inline"};

// CkPostCounts, summed over the PEs
enum { HOLDS, RELEASES, RELEASES_DEFERRED, HELD_BACK_N, HELD_BACK_HERE, HELD_BACK_FORWARDED, CARRIED_OUT,
       CARRIED_IN, WAIT_WARNINGS, HOLD_WARNINGS, PARTIAL_WARNINGS, NCOUNTS };
static const char* countNames[] = {"holds",       "releases",       "releases with a migration waiting",
                                   "kept back",   "kept, delivered here", "kept, sent after the element",
                                   "carried out", "carried in",     "wait warnings",
                                   "migration hold warnings", "warnings for a partly posted message"};

// this process started the checkpoint (false in the restarted run, whose Main
// is restored from the checkpoint and receives chkptDone too)
static bool checkpointStarted = false;

static char fillOf(int idx) { return (char)('a' + idx % 26); }
static int senderPe(int pe) { return nearSender ? pe : (pe + CkNumPes() / 2) % CkNumPes(); }
static int targetPe(int pe) { return (pe + (nearSender ? CkNumPes() / 2 : 1)) % CkNumPes(); }
static bool parks()
{
  switch (mode) {
    case HOLD_ME: case HOLD_LB: case HOLD_WARN: case HELD_BACK: case STAY: case PAIR_PENDING: case WHOLE_ARRAY_STARTED:
    case ORDER:
    case CKPT: case ROLLBACK_REMOVE:
    case DESTROY: case CHARE_DESTROY: case CHARE_DELETE_THIS:
      return true;
    default:
      return false;
  }
}
static bool migrates()
{
  switch (mode) {
    case HOLD_ME: case HOLD_LB: case HELD_BACK: case STAY: case TWO_OPS: case PAIR_PENDING: case CARRY:
    case PARTIAL: case HOLD_WARN: case ABOUT_TO_MIGRATE: case STALE_RESUME:
      return true;
    default:
      return false;
  }
}
// Main sees every element's migration pending before going on
static bool pollsPending()
{
  return mode == HOLD_ME || mode == HOLD_LB || mode == HELD_BACK || mode == STAY || mode == TWO_OPS ||
         mode == PAIR_PENDING || mode == PARTIAL || mode == HOLD_WARN;
}

static void checkBytes(const char* p, int n, char fill, const char* what)
{
  for (int i = 0; i < n; i++)
    if (p[i] != fill)
      CkAbort("%s: byte %d is '%c', expected '%c'\n", what, i, p[i], fill);
}

static void watchdog(void*, double)
{
  CkPrintf("zc_post_rules: watchdog: mode %s did not finish in 30 s\n", modeNames[mode]);
  fflush(stdout);
  CkAbort("zc_post_rules: watchdog\n");
}

static char noObjBuf[16];
static void noObjPost(void*, double) { CkPostBuffer(noObjBuf, sizeof(noObjBuf), 3); }

class PeZeroMap : public CkArrayMap
{
public:
  PeZeroMap() {}
  PeZeroMap(CkMigrateMessage* m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex&) override { return 0; }
};

class Victim : public CBase_Victim
{
  std::vector<char> buf;

public:
  Victim() { senderProxy[senderPe(CkMyPe())].sendVictim(thisProxy, 4, 'V'); }
  void recv(int tag, int n, char* data, CkNcpyBufferPost* ncpyPost)
  {
    CkMatchBuffer(ncpyPost, 0, tag);
    buf.assign(bytes, '.');
    CkPostBuffer(buf.data(), bytes, tag);  // the transfer starts; its completion is kept
    thisProxy.destroy();
  }
  void recv(int tag, int n, char* data) { CkAbort("Victim: the transfer completed before its deletion\n"); }
  void destroy()
  {
    if (mode == CHARE_DELETE_THIS) delete this;  // aborts: a transfer is in flight
    else ckDestroy();                            // the same
  }
};

// huge_*: the sender's cnt is sizeof(double) * kHugeN, 2 GiB + 8 bytes
static bool huge() { return mode == HUGE_INLINE || mode == HUGE_LATE; }
static const int kHugeN = (1 << 28) + 1;
static double hugeSource[8];

class Sender : public CBase_Sender
{
  std::vector<std::vector<char>> sources;  // kept until exit

public:
  Sender() {}
  Sender(CkMigrateMessage* m) : CBase_Sender(m) {}
  char* source(char fill)
  {
    sources.emplace_back(bytes, fill);
    return sources.back().data();
  }
  void send(int to, int tag, char fill)
  {
    if (tag == 8 && thrSecond) recvProxy[to].trecv(tag, bytes, CkSendBuffer(source(fill)));
    else recvProxy[to].recv(tag, bytes, CkSendBuffer(source(fill)));
  }
  void send2(int to, int tagA, int tagB)
  {
    char* a = source(fillOf(to));
    char* b = source(fillOf(to + 1));
    if (mixed) recvProxy[to].recv2(tagA, tagB, bytes, CkSendBuffer(a), CkSendBuffer(b, CK_BUFFER_UNREG));
    else recvProxy[to].recv2(tagA, tagB, bytes, CkSendBuffer(a), CkSendBuffer(b));
  }
  void sendPoster(int tag, char fill) { posterProxy[0].recv(tag, bytes, CkSendBuffer(source(fill))); }
  void sendVictim(CProxy_Victim v, int tag, char fill) { v.recv(tag, bytes, CkSendBuffer(source(fill))); }
  void sendThr(int kind, int tag, int n)
  {
    if (kind == 0) thrGroupProxy[0].recv(tag, n, CkSendBuffer(source('T')));
    else if (kind == 1) thrNodeProxy[0].recv(tag, n, CkSendBuffer(source('T')));
    else thrElemProxy[0].recv(tag, n, CkSendBuffer(source('T')));
  }
  void sendPostSize(int tag)
  {
    if (mode == SMALLER_SECOND) postSizeProxy[0].recv2(bytes, bytes, CkSendBuffer(source('A')), CkSendBuffer(source('B')));
    else if (huge()) postSizeProxy[0].recvHuge(tag, kHugeN, CkSendBuffer(hugeSource, CK_BUFFER_UNREG));
    else postSizeProxy[0].recv(tag, bytes, CkSendBuffer(source('O')));
  }
};

// larger_*, smaller_*: the branch on PE 0 posts a buffer 64 bytes larger, or
// one byte smaller, than the source; the inline form states the size by
// writing the length parameter, which aborts.
static const int kGuard = 64;
static bool postSize()
{
  return mode == LARGER_INLINE || mode == LARGER_LATE || mode == LARGER_WRAP || mode == SMALLER_INLINE ||
         mode == SMALLER_LATE || mode == SMALLER_SECOND || huge();
}
static bool larger() { return mode == LARGER_INLINE || mode == LARGER_LATE || mode == LARGER_WRAP; }
class PostSize : public CBase_PostSize
{
  std::vector<char> buf, second;

public:
  PostSize() {}
  void recv(int& tag, int& n, char*& data, CkNcpyBufferPost* ncpyPost)
  {
    buf.assign(larger() ? n + kGuard : n - 1, '.');
    if (mode == LARGER_INLINE || mode == SMALLER_INLINE) {  // posted here: CkRdmaIssueRgets
      data = buf.data();
      n = (int)buf.size();  // not allowed: CkPostCheckSize aborts
    } else {  // posted by post(): CkMatchBuffer, then CkPostBuffer
      CkMatchBuffer(ncpyPost, 0, tag);
      thisProxy[CkMyPe()].post(tag);
    }
  }
  void post(int tag)
  {
    if (mode == LARGER_WRAP) CkPostBuffer(buf.data(), ((size_t)1 << 32) + 1, tag);  // as an int: 1
    else CkPostBuffer(buf.data(), buf.size(), tag);
  }
  void recv(int tag, int n, char* data)
  {
    if (mode != LARGER_LATE && mode != LARGER_WRAP) CkAbort("PostSize: mode %s reached the regular entry method\n", modeNames[mode]);
    if (data != buf.data()) CkAbort("PostSize: received into another buffer\n");
    if (n != bytes) CkAbort("PostSize: the regular entry method got n=%d, the sender sent %d\n", n, bytes);
    checkBytes(data, bytes, 'O', "PostSize data");
    checkBytes(data + bytes, kGuard, '.', "PostSize past the source's bytes");
    mainProxy.done();
  }
  // smaller_second: operation 0 holds its source, operation 1's length is written one byte short
  void recv2(int& na, int& nb, char*& a, char*& b, CkNcpyBufferPost* ncpyPost)
  {
    buf.assign(na, '.');
    second.assign(nb - 1, '.');
    a = buf.data();
    b = second.data();
    nb = (int)second.size();
  }
  void recv2(int na, int nb, char* a, char* b) { CkAbort("PostSize: smaller_second reached the regular entry method\n"); }
  // huge_*: posts 64 bytes; the size check refuses the source first
  void recvHuge(int& tag, int& n, double*& data, CkNcpyBufferPost* ncpyPost)
  {
    buf.assign(sizeof(hugeSource), '.');
    if (mode == HUGE_INLINE) {
      data = (double*)buf.data();
    } else {
      CkMatchBuffer(ncpyPost, 0, tag);
      thisProxy[CkMyPe()].post(tag);
    }
  }
  void recvHuge(int tag, int n, double* data) { CkAbort("PostSize: a source of 2 GiB or more was transferred\n"); }
};

// threaded: the buffer a [threaded] entry method posts after it has suspended.
// kind: 0 a group branch, 1 a nodegroup branch, 2 an array element.
static const char* thrNames[] = {"ThrGroup", "ThrNode", "ThrElem"};
struct ThrPost {
  static const int n = 64;
  char buf[n];
  void post(int kind, int tag)
  {
    memset(buf, '.', n);
    CthYield();                 // suspends; the object is put back at the resume
    CkPostBuffer(buf, n, tag);  // names the current object
    mainProxy.thrPosted(kind, tag, n);
  }
  void recv(int kind, int n_, char* data)
  {
    if (data != buf || n_ != n) CkAbort("%s: received %d bytes into another buffer\n", thrNames[kind], n_);
    checkBytes(data, n, 'T', thrNames[kind]);
    mainProxy.thrReceived(kind);
  }
};

class ThrGroup : public CBase_ThrGroup
{
  ThrPost p;

public:
  ThrGroup() {}
  ThrGroup(CkMigrateMessage* m) : CBase_ThrGroup(m) {}
  void tpost(int tag) { p.post(0, tag); }
  void recv(int tag, int n, char* data, CkNcpyBufferPost* ncpyPost) { CkMatchBuffer(ncpyPost, 0, tag); }
  void recv(int tag, int n, char* data) { p.recv(0, n, data); }
};

class ThrNode : public CBase_ThrNode
{
  ThrPost p;

public:
  ThrNode() {}
  ThrNode(CkMigrateMessage* m) : CBase_ThrNode(m) {}
  void tpost(int tag) { p.post(1, tag); }
  void recv(int tag, int n, char* data, CkNcpyBufferPost* ncpyPost) { CkMatchBuffer(ncpyPost, 0, tag); }
  void recv(int tag, int n, char* data) { p.recv(1, n, data); }
};

class ThrElem : public CBase_ThrElem
{
  ThrPost p;

public:
  ThrElem() {}
  ThrElem(CkMigrateMessage* m) : CBase_ThrElem(m) {}
  void tpost(int tag) { p.post(2, tag); }
  void recv(int tag, int n, char* data, CkNcpyBufferPost* ncpyPost) { CkMatchBuffer(ncpyPost, 0, tag); }
  void recv(int tag, int n, char* data) { p.recv(2, n, data); }
};

class Poster : public CBase_Poster
{
  std::vector<char> buf;

public:
  Poster() {}
  Poster(CkMigrateMessage* m) : CBase_Poster(m) {}
  void post(int tag)
  {
    buf.assign(bytes, '.');
    CkPostBuffer(buf.data(), bytes, tag);
    mainProxy.waiting(-1);
  }
  void recv(int tag, int n, char* data, CkNcpyBufferPost* ncpyPost) { CkMatchBuffer(ncpyPost, 0, tag); }
  void recv(int tag, int n, char* data)
  {
    if (data != buf.data()) CkAbort("Poster: received into another object's buffer\n");
    checkBytes(data, n, 'P', "Poster");
    mainProxy.received(-1);
  }
};

class Partner : public CBase_Partner
{
public:
  Partner() {}
  Partner(CkMigrateMessage* m) : CBase_Partner(m) {}
  // the migration holds left on the record this element shares with Recv's
  void holds()
  {
    int n = getCkLocRec()->migrationHolds;
    contribute(sizeof(int), &n, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, partnerHolds), mainProxy));
  }
};

class Recv : public CBase_Recv
{
  std::map<int, std::vector<char>> bufs;  // by tag
  char* leaked = nullptr;  // whole_array_started: never freed, as a get may land after the abort begins
  int gotPe = -1, startPe = -1, postRuns = 0, received = 0;
  int round = 0;             // hold_lb: the round of AtSync steps, and its tag
  int arrivals = 0;          // stale_resume: ckJustMigrated runs
  bool resumedHere = false;  // hold_lb: this round's step resumed without migrating it
  int lbResumes = 0;         // stale_resume -lb_*: ResumeFromSync runs
  bool lbStayed = false;     // stale_resume -lb_*: its balancer's move waited, and it asked to stay
  bool lbSecondStep = false; // stale_resume -lb_buffered_here: it joined the second step
  int roundTag() const { return round == 0 ? 7 : 100 + round; }

  char* buffer(int tag)
  {
    if (mode == WHOLE_ARRAY_STARTED) {
      if (leaked == nullptr) leaked = new char[bytes];
      return leaked;
    }
    std::vector<char>& b = bufs[tag];
    b.assign(bytes, '.');
    return b.data();
  }
  void post(int tag, bool notify)
  {
    CkPostBuffer(buffer(tag), bytes, tag);
    if (notify) mainProxy.waiting(thisIndex);
  }
  char fill(int tag) const { return fillOf(thisIndex + (tag == 8 ? 1 : 0)); }
  void checkTag(int tag, const char* what) { checkBytes(bufs[tag].data(), bytes, fill(tag), what); }
  // the data came on the element's first PE, and it is now on another
  void arrivedWith(int nReceived, const char* what)
  {
    if (CkMyPe() == startPe) CkAbort("element %d (%s): arrived on the PE it left\n", thisIndex, what);
    if (received != nReceived || gotPe != startPe)
      CkAbort("element %d (%s): %d messages received, the last on PE %d; expected %d, on PE %d\n", thisIndex, what,
              received, gotPe, nReceived, startPe);
  }

public:
  Recv()
  {
    usesAtSync = (mode == HOLD_LB || staleLB != LB_NONE);
    if (staleLB != LB_NONE) usesAutoMeasure = false;  // UserSetLBLoad
  }
  Recv(CkMigrateMessage* m) : CBase_Recv(m) {}

  void pup(PUP::er& p) override
  {
    if (p.isCheckpoint() && !p.isUnpacking() && received == 0)
      CkAbort("element %d: checkpoint written while the transfer of its post message is in flight\n", thisIndex);
    p | bufs;
    p | gotPe;
    p | startPe;
    p | postRuns;
    p | received;
    p | round;
    p | arrivals;
    p | lbResumes;
    p | lbStayed;
    p | lbSecondStep;
  }

  // a fresh buffer for tag, which another object posts for this element
  char* freshBuffer(int tag) { return buffer(tag); }

  void start()
  {
    startPe = CkMyPe();
    switch (mode) {
      case SCOPED:
      case SCOPED_GROUP:
      case WAIT_WARN:
        contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
        break;
      case TWO_OPS:
      case PARTIAL:
        senderProxy[senderPe(CkMyPe())].send2(thisIndex, 7, 8);
        break;
      case PAIR_PENDING:
        senderProxy[senderPe(CkMyPe())].send(thisIndex, 6, fill(6));
        senderProxy[senderPe(CkMyPe())].send(thisIndex, 7, fill(7));
        break;
      case ORDER:
        orderRound(0);
        break;
      case STALE_RESUME:
        if (staleLB == LB_BUFFERED_HERE) {  // the balancer's move is left for the safe point
          ReadyMigrate(false);
          AtSync(0);
        } else if (staleLB != LB_NONE) {  // the balancer's move waits for this hold
          getCkLocRec()->noteMigrationHold(CkMigrationHoldKind::PostTransfer);
          AtSync();
        } else {
          staleRequests();
        }
        break;
      default:  // the element asks for its message
        if (startKind == PRE && (mode == HOLD_ME || mode == HOLD_LB || mode == HOLD_WARN)) post(7, false);
        senderProxy[senderPe(CkMyPe())].send(thisIndex, 7, fill(7));
    }
  }

  void post(int tag) { post(tag, mode == SCOPED && thisIndex == 0); }

  // post entry method
  void recv(int tag, int n, char*& data, CkNcpyBufferPost* ncpyPost)
  {
    postRuns++;
    if (startKind == INLINE && tag == 7) data = buffer(tag);  // hold_me -start inline: CkRdmaIssueRgets
    else CkMatchBuffer(ncpyPost, 0, tag);
    switch (mode) {
      case HOLD_ME:
      case HOLD_LB:
      case HOLD_WARN:
      case HELD_BACK:
      case STAY:
        if (tag == 8) {  // the message kept back: at the new PE, or (stay) on this one
          if ((mode == STAY) != (CkMyPe() == startPe))
            CkAbort("element %d: kept message delivered on PE %d (first PE %d)\n", thisIndex, CkMyPe(), startPe);
          post(8, false);
          break;
        }
        if (startKind == POST) post(tag, false);
        if (startKind == OBJ) probeProxy[CkMyPe()].postFor(thisIndex, tag);  // it then calls go
        else thisProxy[thisIndex].go();
        break;
      case PAIR_PENDING:
        if (tag == 6) post(6, false);  // in flight; tag 7's match waits
        if (postRuns == 2) thisProxy[thisIndex].go();
        break;
      case CARRY:
      case ABOUT_TO_MIGRATE:
        thisProxy[thisIndex].go();  // migrates with its match waiting
        break;
      case ORDER:  // the transfer starts; its completion is kept
        post(tag, false);
        break;
      case WHOLE_ARRAY:  // the match waits; the array is destroyed with it
        contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
        break;
      case DESTROY:
      case WHOLE_ARRAY_STARTED:
      case CKPT:
      case ROLLBACK_REMOVE:
        post(tag, false);
        if (mode == DESTROY && thisIndex == 0) ckDestroy();  // aborts
        else contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
        break;
      case CKPT_QD:
        contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));  // posts later, from quiet
        break;
      case SCOPED:
      case SCOPED_GROUP:
      case WAIT_WARN:
        if (received == 0) mainProxy.waiting(thisIndex);
        break;
      default:
        break;
    }
  }

  // regular entry method
  void recv(int tag, int n, char* data)
  {
    if (data != bufs[tag].data()) CkAbort("element %d: received into another buffer (tag %d)\n", thisIndex, tag);
    checkBytes(data, n, fill(tag), "Recv");
    received++;
    gotPe = CkMyPe();
    switch (mode) {
      case ORDER:
        if (received % 3 == 0) mainProxy.orderDone();
        break;
      case HOLD_LB:
        if (resumedHere) {  // a round without a migration has its data
          resumedHere = false;
          mainProxy.roundDone();
        }
        break;
      case HELD_BACK:
        if (tag == 8) {
          if (postRuns != 2) CkAbort("element %d: %d post entry method runs, expected 2\n", thisIndex, postRuns);
          mainProxy.elemDone();
        }
        break;
      case STAY:
        if (tag == 8) {
          if (CkMyPe() != startPe) CkAbort("element %d: kept message completed on another PE\n", thisIndex);
          ReadyMigrate(true);  // the migration buffered while it stayed departs after this entry method
        }
        break;
      case CARRY:
        if (CkMyPe() == startPe) CkAbort("element %d: its carried message completed on the PE it left\n", thisIndex);
        if (postRuns != 1) CkAbort("element %d: its post entry method ran %d times, expected once\n", thisIndex, postRuns);
        mainProxy.elemDone();
        break;
      case SCOPED:
      case SCOPED_GROUP:
      case WAIT_WARN:
        mainProxy.received(thisIndex);
        break;
      default:
        break;
    }
  }

  // held_back -thr: the [threaded] entry's post entry method runs without a
  // thread, its regular entry method in one; both then act as recv
  void trecv(int tag, int n, char* data, CkNcpyBufferPost* ncpyPost)
  {
    if (CthSelf() != CkpvAccess(schedulerThread))
      CkAbort("element %d: post entry method of trecv in a thread\n", thisIndex);
    recv(tag, n, data, ncpyPost);
  }
  void trecv(int tag, int n, char* data)
  {
    if (CthSelf() == CkpvAccess(schedulerThread))
      CkAbort("element %d: regular entry method of trecv not in a thread\n", thisIndex);
    CthYield();  // suspends: the message and the buffer must outlast it
    recv(tag, n, data);
  }

  // two buffers in one message
  void recv2(int tagA, int tagB, int n, char* a, char* b, CkNcpyBufferPost* ncpyPost)
  {
    postRuns++;
    CkMatchBuffer(ncpyPost, 0, tagA);
    CkMatchBuffer(ncpyPost, 1, tagB);
    post(tagA, false);  // op 0 starts; op 1 is posted while the migration waits
    thisProxy[thisIndex].go();
  }
  void recv2(int tagA, int tagB, int n, char* a, char* b)
  {
    if (a != bufs[tagA].data() || b != bufs[tagB].data()) CkAbort("element %d: two_ops into other buffers\n", thisIndex);
    checkTag(tagA, "recv2 a");
    checkTag(tagB, "recv2 b");
    received++;
    gotPe = CkMyPe();
  }

  // stale_resume: p1 then p2, the first with its resume message queued
  int staleTo(int k) const { return (startPe + k) % CkNumPes(); }
  int staleDest() const { return staleHere ? startPe : staleTo(2); }
  void staleRequests()
  {
    CkLocRec* rec = getCkLocRec();
    if (staleBuffered) {  // R1 leaves p1 in nextPe; staleSecond() makes the later request
      ReadyMigrate(false);
      rec->noteMigrationHold(CkMigrationHoldKind::PostTransfer);
      ckMigrate(staleTo(1));        // deferred
      rec->noteMigrationRelease();  // posts the resume message for p1
      contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
      return;
    }
    if (earlyRelease) {  // queued on this PE ahead of the resume message for p1
      EarlyReleaseMsg* m = (EarlyReleaseMsg*)CmiAlloc(sizeof(EarlyReleaseMsg));
      m->idx = thisIndex;
      CmiSetHandler(m, CkpvAccess(earlyReleaseIdx));
      CmiPushPE(CmiMyRank(), m);
    }
    if (stayFirst) ReadyMigrate(false);
    rec->noteMigrationHold(CkMigrationHoldKind::PostTransfer);
    ckMigrate(staleTo(1));        // deferred
    rec->noteMigrationRelease();  // posts the resume message for p1
    rec->noteMigrationHold(CkMigrationHoldKind::PostTransfer);
    if (staleHere) {
      if (thisIndex % 2) ckMigrate(staleTo(2));  // deferred; replaces the request for p1
      ckMigrate(startPe);  // replaces the request for p1 (even) or p2 (odd)
    } else {
      ckMigrate(staleTo(2));  // deferred; replaces the request for p1
      if (rec->pendingMigrateTo != staleTo(2))
        CkAbort("element %d: migration to PE %d not deferred\n", thisIndex, staleTo(2));
    }
    if (!earlyRelease) contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }
  void staleSecond()
  {
    if (CkMyPe() != startPe) CkAbort("element %d: left PE %d before ReadyMigrate(true)\n", thisIndex, startPe);
    CkLocRec* rec = getCkLocRec();
    rec->noteMigrationHold(CkMigrationHoldKind::PostTransfer);
    ckMigrate(staleTo(2));  // deferred; replaces the move for p1 left for the safe point
    if (rec->pendingMigrateTo != staleTo(2))
      CkAbort("element %d: migration to PE %d not deferred\n", thisIndex, staleTo(2));
    ReadyMigrate(true);  // the safe point is this method's return
    contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }
  void holdRelease()
  {
    if (CkMyPe() != startPe) CkAbort("element %d: left PE %d with a hold raised\n", thisIndex, startPe);
    getCkLocRec()->noteMigrationRelease();  // posts the resume message for p2
    if (stayFirst || staleHere) contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }
  void staleCheck()
  {
    const int expect = staleHere ? 0 : 1;
    if (CkMyPe() != staleDest() || arrivals != expect)
      CkAbort("element %d: on PE %d after %d arrivals; expected PE %d after %d\n", thisIndex, CkMyPe(), arrivals,
              staleDest(), expect);
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }

  // stale_resume -lb_here, -lb_user_here: every move the balancer ordered waits
  // for the hold; under the default synchronized resume no PE has resumed the
  // step yet (under +LBNoSyncResume PE 0, which expects no arrival, has resumed)
  void lbStay()
  {
    CkLocRec* rec = getCkLocRec();
    const int b = rec->pendingMigrateTo;
    const int resumed = _lb_args.syncResume() ? 0 : 1;  // PE 0's resumes so far
    if (b == -1) {  // no move ordered: handed back by PE 0's resume
      if (lbResumes != resumed)
        CkAbort("element %d: no move, handed back %d times; expected %d\n", thisIndex, lbResumes, resumed);
      rec->noteMigrationRelease();
      return;
    }
    if (rec->lbOrderedTo != b)
      CkAbort("element %d: the waiting move to PE %d is not the balancer's (PE %d)\n", thisIndex, b, rec->lbOrderedTo);
    const int epoch = rec->getLBMgr()->resumeEpoch();
    if (epoch != resumed || lbResumes != 0)
      CkAbort("element %d: PE %d resumed %d steps and handed it back %d times; expected %d and 0 (its move waits)\n",
              thisIndex, CkMyPe(), epoch, lbResumes, resumed);
    lbStayed = true;
    if (staleLB == LB_USER_HERE) {
      const int p2 = b % (CkNumPes() - 1) + 1;  // neither PE 0 nor the balancer's destination
      ckMigrate(p2);                            // deferred; replaces the balancer's move
      if (rec->pendingMigrateTo != p2) CkAbort("element %d: migration to PE %d not deferred\n", thisIndex, p2);
    }
    ckMigrate(CkMyPe());  // the request to stay replaces the pending request
    if (rec->pendingMigrateTo != CkMyPe())
      CkAbort("element %d: pending request for PE %d after the request to stay\n", thisIndex, rec->pendingMigrateTo);
    rec->noteMigrationRelease();  // posts the stay's resume message
    if (staleLB == LB_HERE) rec->noteMigrationHold(CkMigrationHoldKind::PostTransfer);  // before it runs
  }
  // -lb_here: the stay's resume message found the hold raised again. Under the
  // default synchronized resume PE 0's resume came after the drop and handed
  // the element back.
  void lbRelease()
  {
    if (!lbStayed || staleLB != LB_HERE) return;
    CkLocRec* rec = getCkLocRec();
    const int resumes = _lb_args.syncResume() ? 1 : 0;
    if (lbResumes != resumes || rec->pendingMigrateTo != CkMyPe())
      CkAbort("element %d: handed back %d times, pending request for PE %d; expected %d and PE %d (the stay waits "
              "for the hold raised after its release)\n",
              thisIndex, lbResumes, rec->pendingMigrateTo, resumes, CkMyPe());
    rec->noteMigrationRelease();  // posts the stay's resume message again
  }
  void lbCheck()
  {
    CkLocRec* rec = getCkLocRec();
    // -lb_buffered_here leaves the balancer's move to the second step's check
    const bool moveLeft = staleLB != LB_BUFFERED_HERE && rec->lbOrderedTo != -1;
    if (CkMyPe() != startPe || lbResumes != 1 || rec->pendingMigrateTo != -1 || rec->resumePosted || moveLeft ||
        rec->migrationHolds != 0)
      CkAbort("element %d: on PE %d, handed back %d times, pending request %d, resume posted %d, balancer's move "
              "to %d, %d holds; expected PE %d, once, nothing pending, no holds\n",
              thisIndex, CkMyPe(), lbResumes, rec->pendingMigrateTo, (int)rec->resumePosted, rec->lbOrderedTo,
              rec->migrationHolds, startPe);
    int stayed = lbStayed ? 1 : 0;
    contribute(sizeof(int), &stayed, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, lbChecked), mainProxy));
  }

  // -lb_buffered_here: the request to stay replaces the balancer's move left
  // for the safe point, which is this method's return
  void lbStayBuffered()
  {
    if (CkMyPe() != startPe) CkAbort("element %d: left PE %d before ReadyMigrate(true)\n", thisIndex, startPe);
    ckMigrate(CkMyPe());
    ReadyMigrate(true);
  }
  // -lb_buffered_here: a second step, which every PE joins once its first is over
  void lbStep2()
  {
    lbSecondStep = true;
    AtSync();
  }

  // the transfer is in flight (or the match waits): migrate
  void go()
  {
    if (mode == STALE_RESUME) {  // -stay: the move left for the safe point departs after this entry method
      if (CkMyPe() != startPe) CkAbort("element %d: migrated before ReadyMigrate(true)\n", thisIndex);
      ReadyMigrate(true);
      return;
    }
    if (mode == HOLD_LB) {
      if (_lb_args.metaLbOn()) setObjTime(round % 10 == 0 ? CkMyPe() : 32.0);  // as region_holds
      AtSync();
      return;
    }
    migrateMe(targetPe(CkMyPe()));
    if (mode == STAY) ReadyMigrate(false);  // the resumed migration leaves it here
  }

  // order: three messages, tags 11-13 (phase 0) or 21-23 (phase 1)
  void orderRound(int phase)
  {
    for (int k = 1; k <= 3; k++)
      senderProxy[senderPe(CkMyPe())].send(thisIndex, 10 * (phase + 1) + k, fill(10 * (phase + 1) + k));
  }

  // hold_lb under MetaLB: the step resumed without a migration; another round
  void nextRound()
  {
    round++;
    senderProxy[senderPe(CkMyPe())].send(thisIndex, roundTag(), fill(roundTag()));
  }
  void UserSetLBLoad() override { setObjTime(1.0); }  // stale_resume -lb_*: equal loads, all on PE 0
  // -lb_buffered_here: the first step, which leaves the balancer's move in
  // nextPe and hands the element back on PE 0, or the second step
  void lbBufferedResume()
  {
    CkLocRec* rec = getCkLocRec();
    if (++lbResumes == 2 && lbSecondStep) {
      contribute(CkCallback(CkReductionTarget(Main, lbSecondDone), mainProxy));
      return;
    }
    if (lbResumes != 1 || lbSecondStep) CkAbort("element %d: handed back %d times\n", thisIndex, lbResumes);
    if (CkMyPe() != startPe || rec->pendingMigrateTo != -1 || rec->resumePosted || rec->migrationHolds != 0)
      CkAbort("element %d: handed back on PE %d, pending request %d, resume posted %d, %d holds; expected PE %d, "
              "nothing pending, no holds\n",
              thisIndex, CkMyPe(), rec->pendingMigrateTo, (int)rec->resumePosted, rec->migrationHolds, startPe);
    lbStayed = rec->lbOrderedTo >= 0;  // the balancer's move waits in nextPe
    int left = lbStayed ? 1 : 0;
    contribute(sizeof(int), &left, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, lbBuffered), mainProxy));
  }
  void ResumeFromSync() override
  {
    if (staleLB == LB_BUFFERED_HERE) {
      lbBufferedResume();
      return;
    }
    if (staleLB != LB_NONE && ++lbResumes > 1) CkAbort("element %d: handed back twice\n", thisIndex);
    if (mode == HOLD_LB && CkMyPe() == startPe) {  // not migrated at this step
      resumedHere = true;
      mainProxy.notMigrated();
    }
  }

  // Main's poll: is this element's migration deferred?
  void probe()
  {
    int pending = getCkLocRec()->pendingMigrateTo != -1 ? 1 : 0;
    contribute(sizeof(int), &pending, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, pending), mainProxy));
  }

  void ckAboutToMigrate() override
  {
    CBase_Recv::ckAboutToMigrate();
    if (mode == ABOUT_TO_MIGRATE) post(7, false);  // meets the waiting match: aborts at the pack
    if ((mode == HOLD_ME || mode == HOLD_LB || mode == HOLD_WARN || mode == HELD_BACK) && received <= round)
      CkAbort("element %d migrates before the transfer of its post message completed\n", thisIndex);
  }

  void ckJustMigrated() override
  {
    CBase_Recv::ckJustMigrated();
    if (!migrates()) return;  // a restart from the checkpoint arrives here too
    switch (mode) {
      case HOLD_ME:
      case HOLD_LB:
      case HOLD_WARN:
        arrivedWith(round + 1, "hold");
        checkTag(roundTag(), "Recv after the migration");
        mainProxy.elemDone();
        break;
      case STAY:
        arrivedWith(2, "stay");
        checkTag(7, "stay tag 7");
        checkTag(8, "stay tag 8");
        mainProxy.elemDone();
        break;
      case TWO_OPS:
      case PARTIAL:  // (partial: the program meant to post tag 8 here; Main posted it instead)
        arrivedWith(1, "two_ops");
        mainProxy.elemDone();
        break;
      case PAIR_PENDING:
        arrivedWith(2, "pair_pending");
        checkTag(6, "pair_pending tag 6");
        checkTag(7, "pair_pending tag 7");
        mainProxy.elemDone();
        break;
      case CARRY:
        if (CkMyPe() == startPe) CkAbort("element %d: arrived on the PE it left\n", thisIndex);
        post(7, false);  // matches the match that came with the element
        break;
      case STALE_RESUME:
        if (staleLB == LB_BUFFERED_HERE && lbSecondStep) break;  // moved by the second step
        if (staleHere || staleLB != LB_NONE)
          CkAbort("element %d: arrival on PE %d; expected none (the later request was to stay on PE %d)\n", thisIndex,
                  CkMyPe(), startPe);
        if (++arrivals != 1 || CkMyPe() != staleTo(2))
          CkAbort("element %d: arrival %d on PE %d; expected one arrival, on PE %d (the later request)\n", thisIndex,
                  arrivals, CkMyPe(), staleTo(2));
        mainProxy.elemDone();
        break;
      default:
        break;
    }
  }

  void check()
  {
    if (received != 1) CkAbort("element %d: no data after the checkpoint\n", thisIndex);
    checkTag(7, "Recv after the checkpoint");
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

static void earlyReleaseHandler(void* msg)
{
  const int idx = ((EarlyReleaseMsg*)msg)->idx;
  CmiFree(msg);
  Recv* e = recvProxy[idx].ckLocal();
  if (e == nullptr) CkAbort("element %d: left PE %d before its early release\n", idx, CkMyPe());
  e->holdRelease();
}

class Probe : public CBase_Probe
{
public:
  Probe() {}
  Probe(CkMigrateMessage* m) : CBase_Probe(m) {}
  void park(bool on)
  {
    CkPostTestParkCompletions(on);
    if (on) contribute(CkCallback(CkReductionTarget(Main, parked), mainProxy));
  }
  void release(bool newestFirst) { CkPostTestParkCompletions(false, newestFirst); }
  void count()
  {
    CkPostCounts c = CkPostCountsForTest();
    long long v[NCOUNTS] = {c.holds,        c.releases,          c.releasesDeferred, c.heldBack, c.heldBackHere,
                            c.heldBackForwarded, c.carriedOut,   c.carriedIn,        c.waitWarnings,
                            CkMigrationHoldWarnings(), c.partialWaitWarnings};
    contribute(sizeof(v), v, CkReduction::sum_long_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
  // the runtime's removal of every array element of this PE, as an in-memory
  // checkpoint rollback makes it (flushLocalRecs): aborts with a transfer in flight
  void removeAll() { CkRemoveArrayElements(); }
  // stale_resume -lb_*: every PE resumed each step once (no destination still waits for a dropped move)
  void lbSteps(int steps)
  {
    const int epoch = LBManager::Object()->resumeEpoch();
    if (epoch != steps)
      CkAbort("PE %d resumed %d load balancing steps; expected %d (a destination still waits for a dropped move)\n",
              CkMyPe(), epoch, steps);
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
  // a library-style post for an element of this PE, then the element migrates
  void postFor(int idx, int tag)
  {
    Recv* e = recvProxy[idx].ckLocal();
    if (e == nullptr) CkAbort("Probe: element %d is not on PE %d\n", idx, CkMyPe());
    CkPostBuffer(e->freshBuffer(tag), bytes, tag, e);  // the transfer starts, for the element
    recvProxy[idx].go();
  }
};

class Main : public CBase_Main
{
  int stage = 0, nElems = 0, nDone = 0;
  bool finalCount = false;
  int rounds = 1, notMoved = 0, roundsDone = 0;  // hold_lb under MetaLB
  bool roundReleased = false, pollOut = false;
  bool releaseSent = false;  // stale_resume: holdRelease() sent (or, -early, made by the elements)
  bool secondSent = false;   // stale_resume -buffered: staleSecond() sent
  int lbStage = 0;           // stale_resume -lb_*: the phase that the next quiescence ends
  bool secondDone = false;   // stale_resume -lb_buffered_here: the second step handed every element back

  void poll()
  {
    pollOut = true;
    CcdCallFnAfter([](void*, double) { recvProxy.probe(); }, nullptr, 5);
  }
  void recount() { CcdCallFnAfter([](void*, double) { probeProxy.count(); }, nullptr, 5); }

  // the counts every passing mode must end with
  void expected(long long* e)
  {
    const long long N = nElems;
    for (int k = 0; k < NCOUNTS; k++) e[k] = 0;
    switch (mode) {
      case HOLD_LB:  // a transfer per round; the last round's migration waited
        e[HOLDS] = e[RELEASES] = N * rounds;
        e[RELEASES_DEFERRED] = N;
        break;
      case HOLD_ME: case TWO_OPS:
        e[HOLDS] = e[RELEASES] = e[RELEASES_DEFERRED] = N;
        break;
      case PARTIAL:
        e[HOLDS] = e[RELEASES] = e[RELEASES_DEFERRED] = e[PARTIAL_WARNINGS] = e[HOLD_WARNINGS] = N;
        break;
      case HOLD_WARN:
        e[HOLDS] = e[RELEASES] = e[RELEASES_DEFERRED] = e[HOLD_WARNINGS] = N;
        break;
      case HELD_BACK:
        e[HOLDS] = e[RELEASES] = 2 * N;
        e[RELEASES_DEFERRED] = e[HELD_BACK_N] = e[HELD_BACK_FORWARDED] = N;
        break;
      case STAY:
        e[HOLDS] = e[RELEASES] = 2 * N;
        e[RELEASES_DEFERRED] = e[HELD_BACK_N] = e[HELD_BACK_HERE] = N;
        break;
      case PAIR_PENDING:
        e[HOLDS] = e[RELEASES] = e[RELEASES_DEFERRED] = 2 * N;
        break;
      case CARRY:
        e[HOLDS] = e[RELEASES] = e[CARRIED_OUT] = e[CARRIED_IN] = N;
        break;
      case CKPT: case CKPT_QD:
        e[HOLDS] = e[RELEASES] = N;
        break;
      case WHOLE_ARRAY:  // nothing started
        break;
      case ORDER:  // three transfers per element in each of two phases
        e[HOLDS] = e[RELEASES] = 6 * N;
        break;
      case SCOPED:
        e[HOLDS] = e[RELEASES] = 2;
        break;
      case SCOPED_GROUP:  // the group branch's transfer has no record to hold
        e[HOLDS] = e[RELEASES] = 1;
        break;
      case WAIT_WARN:
        e[HOLDS] = e[RELEASES] = e[WAIT_WARNINGS] = 1;
        break;
      case THREADED:  // the array element's transfer; the branches have no record to hold
        e[HOLDS] = e[RELEASES] = 1;
        break;
      case LARGER_LATE: case LARGER_WRAP:  // a group branch's transfer: no record to hold
        break;
      case STALE_RESUME:  // holds raised by the elements, not by post transfers
        break;
      default:
        CkAbort("zc_post_rules: no counts for mode %s\n", modeNames[mode]);
    }
  }

public:
  Main(CkArgMsg* m)
  {
    mainProxy = thisProxy;
    bytes = 1 << 20;
    mode = -1;
    startKind = POST;
    nearSender = false;
    thrSecond = false;
    mixed = false;
    stayFirst = false;
    earlyRelease = false;
    staleBuffered = false;
    staleHere = false;
    staleLB = LB_NONE;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-bytes") && i + 1 < m->argc) bytes = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-near")) nearSender = true;
      else if (!strcmp(m->argv[i], "-thr")) thrSecond = true;
      else if (!strcmp(m->argv[i], "-mixed")) mixed = true;
      else if (!strcmp(m->argv[i], "-stay")) stayFirst = true;
      else if (!strcmp(m->argv[i], "-early")) earlyRelease = true;
      else if (!strcmp(m->argv[i], "-buffered")) staleBuffered = true;
      else if (!strcmp(m->argv[i], "-here")) staleHere = true;
      else if (!strcmp(m->argv[i], "-lb_here")) staleLB = LB_HERE;
      else if (!strcmp(m->argv[i], "-lb_user_here")) staleLB = LB_USER_HERE;
      else if (!strcmp(m->argv[i], "-lb_buffered_here")) staleLB = LB_BUFFERED_HERE;
      else if (!strcmp(m->argv[i], "-start") && i + 1 < m->argc) {
        const char* s = m->argv[++i];
        for (int k = 0; k < 4; k++)
          if (!strcmp(s, startNames[k])) startKind = k;
      }
      for (int k = 0; k < nModes; k++)
        if (!strcmp(m->argv[i], modeNames[k])) mode = k;
    }
    delete m;
    if (mode < 0)
      CkAbort("usage: zc_post_rules <mode> [-start pre|post|obj|inline] [-near] [-thr] [-mixed] [-stay] [-early] [-buffered] [-here] [-lb_here] [-lb_user_here] [-lb_buffered_here] [-bytes N]\n");
    if (thrSecond && mode != HELD_BACK) CkAbort("zc_post_rules: -thr goes with held_back only\n");
    if (mixed && mode != TWO_OPS) CkAbort("zc_post_rules: -mixed goes with two_ops only\n");
    if (startKind == INLINE && mode != HOLD_ME) CkAbort("zc_post_rules: -start inline goes with hold_me only\n");
    if ((stayFirst || earlyRelease || staleBuffered || staleHere || staleLB != LB_NONE) && mode != STALE_RESUME)
      CkAbort("zc_post_rules: -stay, -early, -buffered, -here and -lb_* go with stale_resume only\n");
    if ((int)stayFirst + (int)earlyRelease + (int)staleBuffered + (int)staleHere + (int)(staleLB != LB_NONE) > 1 &&
        (staleBuffered || staleHere || staleLB != LB_NONE))
      CkAbort("zc_post_rules: -buffered, -here and -lb_* go alone\n");
    const int P = CkNumPes();
    if (mode == STALE_RESUME && P < 3) CkAbort("mode stale_resume needs 3 or more PEs\n");
    releaseSent = earlyRelease;
    if ((migrates() || mode == WHOLE_ARRAY) && P < 2) CkAbort("mode %s needs 2 or more PEs\n", modeNames[mode]);
    CkPrintf("zc_post_rules: %s (start %s%s%s%s%s%s%s%s%s), %d PEs, %d bytes\n", modeNames[mode], startNames[startKind],
             nearSender ? ", near sender" : "", thrSecond ? ", [threaded] second entry" : "",
             mixed ? ", second source unregistered" : "", stayFirst ? ", ReadyMigrate(false) first" : "",
             earlyRelease ? ", release ahead of the first resume" : "",
             staleBuffered ? ", later request over a move left for the safe point" : "",
             staleHere ? ", later request to stay" : "",
             staleLB == LB_HERE        ? ", request to stay over a balancer's move"
             : staleLB == LB_USER_HERE ? ", request to stay over a request that replaced a balancer's move"
             : staleLB == LB_BUFFERED_HERE ? ", request to stay over a balancer's move left for the safe point"
                                           : "",
             P, bytes);
    senderProxy = CProxy_Sender::ckNew();
    posterProxy = CProxy_Poster::ckNew();
    probeProxy = CProxy_Probe::ckNew();
    if (mode == THREADED) {
      thrGroupProxy = CProxy_ThrGroup::ckNew();
      thrNodeProxy = CProxy_ThrNode::ckNew();
      thrElemProxy = CProxy_ThrElem::ckNew(1);
    }
    if (postSize()) postSizeProxy = CProxy_PostSize::ckNew();
    int n = 2 * P;
    if (mode == SCOPED || mode == SCOPED_GROUP || mode == WAIT_WARN) n = 2;
    nElems = n;
    CkArrayOptions opts(n);
    if (mode == SCOPED || mode == SCOPED_GROUP || staleLB != LB_NONE) opts.setMap(CProxy_PeZeroMap::ckNew());
    if (mode == WHOLE_ARRAY) {
      partnerProxy = CProxy_Partner::ckNew(n);
      opts.bindTo(partnerProxy);
    }
    recvProxy = CProxy_Recv::ckNew(opts);
    CcdCallFnAfter(watchdog, nullptr, 30000);
    if (parks()) probeProxy.park(true);
    else parked();
  }
  Main(CkMigrateMessage* m) : CBase_Main(m) { mainProxy = thisProxy; }
  void pup(PUP::er& p)
  {
    p | stage;
    p | nElems;
  }

  // completions are kept on every PE (or the mode keeps none): start
  void parked()
  {
    if (mode == HOLD_LB && rounds > 1) {  // completions kept again: the next round
      roundReleased = false;
      recvProxy.nextRound();
      if (!pollOut) poll();
      return;
    }
    if (mode == ORDER) {  // the first phase, or (kept again) the second
      if (stage == 0) recvProxy.start();
      else recvProxy.orderRound(1);
      recount();
      return;
    }
    if (mode == NOOBJ) CcdCallFnAfter(noObjPost, nullptr, 10);
    else if (mode == THREADED) thrGroupProxy[0].tpost(3);
    else if (postSize()) senderProxy[senderPe(0)].sendPostSize(5);
    else if (mode == CHARE_DESTROY || mode == CHARE_DELETE_THIS) CProxy_Victim::ckNew(0);
    else recvProxy.start();
    if (pollsPending()) poll();
    if (staleLB == LB_HERE || staleLB == LB_USER_HERE) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  // every element: its migration deferred (n == nElems), or not yet
  void pending(int n)
  {
    pollOut = false;
    if (roundReleased) return;  // hold_lb: this round's step migrated nothing; nextRound polls again
    if (n < nElems) {
      poll();
      return;
    }
    stage = 1;
    switch (mode) {
      case HELD_BACK:
      case STAY:  // a second message to each element, while pending; kept
        for (int i = 0; i < nElems; i++) senderProxy[senderPe(i % CkNumPes())].send(i, 8, fillOf(i + 1));
        recount();
        break;
      case TWO_OPS:  // the second buffer, posted while the migration waits
        recvProxy.post(8);
        break;
      case PAIR_PENDING:  // the waiting match's buffer, posted while the migration waits
        recvProxy.post(7);
        recount();
        break;
      case PARTIAL:  // tag 8 is held back (the program would post it in ckJustMigrated): warning
      case HOLD_WARN:  // the completions stay kept until the warning
        recount();
        break;
      default:
        probeProxy.park(false);
    }
  }

  void counted(CkReductionMsg* m)
  {
    long long c[NCOUNTS];
    memcpy(c, m->getData(), sizeof(c));
    delete m;
    const long long N = nElems;
    if (!finalCount) {
      switch (mode) {
        case HELD_BACK:
        case STAY:  // until every second message is kept, then release the first transfers
          if (c[HELD_BACK_N] < N) recount();
          else probeProxy.park(false);
          return;
        case PAIR_PENDING:  // until the posted transfers started too
          if (c[HOLDS] < 2 * N) recount();
          else probeProxy.park(false);
          return;
        case WAIT_WARN:  // until the waiting message's warning is printed, then post
          if (c[WAIT_WARNINGS] < 1) recount();
          else recvProxy[0].post(9);
          return;
        case PARTIAL:  // until each element's partly posted message and waiting migration are reported
          if (c[PARTIAL_WARNINGS] < N || c[HOLD_WARNINGS] < N) recount();
          else recvProxy.post(8);
          return;
        case HOLD_WARN:  // until each element's waiting migration is reported, then release
          if (c[HOLD_WARNINGS] < N) recount();
          else probeProxy.park(false);
          return;
        case ORDER:  // until every element's three transfers of this phase started, then release
          if (c[HOLDS] < 3 * N * (stage + 1)) recount();
          else probeProxy.release(stage == 1);  // oldest first, then newest first
          return;
        case WHOLE_ARRAY_STARTED:  // until every element's transfer is in flight; the destruction aborts
          if (c[HOLDS] < N) recount();
          else CProxy_CkArray(recvProxy.ckGetArrayID()).ckDestroy();
          return;
        default:
          CkAbort("zc_post_rules %s: unexpected counts\n", modeNames[mode]);
      }
    }
    long long e[NCOUNTS];
    expected(e);
    CkPrintf("zc_post_rules: counts:");
    for (int k = 0; k < NCOUNTS; k++) CkPrintf(" %s %lld;", countNames[k], c[k]);
    CkPrintf("\n");
    for (int k = 0; k < NCOUNTS; k++)
      if (k == HOLD_WARNINGS && e[k] > 0 ? c[k] < e[k] : c[k] != e[k])  // the reports repeat
        CkAbort("zc_post_rules %s: %s is %lld, expected %lld\n", modeNames[mode], countNames[k], c[k], e[k]);
    CkPrintf("zc_post_rules: %s passed\n", modeNames[mode]);
    CkExit();
  }

  void ready()
  {
    switch (mode) {
      case WHOLE_ARRAY:  // every element's match waits: destroy the array, then read the partners' records
        CProxy_CkArray(recvProxy.ckGetArrayID()).ckDestroy();
        CkStartQD(CkCallback(CkIndex_Main::destroyed(), thisProxy));
        break;
      case WHOLE_ARRAY_STARTED:  // every element posted: its transfer is in flight
        recount();
        break;
      case ROLLBACK_REMOVE:  // every transfer is in flight: the removal aborts
        probeProxy.removeAll();
        break;
      case CKPT:  // every transfer is in flight: the checkpoint must wait for them
        checkpointStarted = true;
        CkStartCheckpoint("zc_post_rules.ckpt", CkCallback(CkIndex_Main::chkptDone(), thisProxy));
        CcdCallFnAfter([](void* self, double) { ((Main*)self)->ckptWaits(); }, this, 5);
        break;
      case CKPT_QD:  // every match waits; the buffers are posted from a quiescence callback
        checkpointStarted = true;
        CkStartCheckpoint("zc_post_rules.ckpt", CkCallback(CkIndex_Main::chkptDone(), thisProxy));
        CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
        break;
      case SCOPED:
        recvProxy[0].post(7);
        break;
      case SCOPED_GROUP:
        posterProxy[0].post(7);
        break;
      case WAIT_WARN:
        senderProxy[senderPe(0)].send(0, 9, fillOf(0));
        break;
      case STALE_RESUME:  // every element's requests (or, -stay, its release) made: wait for quiescence
        CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
        break;
      default:
        CkAbort("ready in mode %s\n", modeNames[mode]);
    }
  }

  // hold_lb under MetaLB: every element's step resumed without a migration
  void notMigrated()
  {
    if (++notMoved < nElems) return;
    notMoved = 0;
    roundReleased = true;
    probeProxy.park(false);
  }
  // every element of that round has its data: the next round, completions kept
  void roundDone()
  {
    if (++roundsDone % nElems != 0) return;
    rounds++;
    probeProxy.park(true);
  }

  void destroyed() { partnerProxy.holds(); }

  // order: every element has its phase's three messages
  void orderDone()
  {
    if (++nDone < nElems) return;
    nDone = 0;
    if (stage == 0) {
      stage = 1;
      probeProxy.park(true);
    } else {
      finish();
    }
  }

  void partnerHolds(int n)
  {
    if (n != 0) CkAbort("zc_post_rules whole_array: %d migration holds left on the bound elements' records\n", n);
    finish();
  }

  // ckpt: the completions are released once the checkpoint has waited
  void ckptWaits()
  {
    if (CkCheckpointMigrationWaits() == 0) {
      CcdCallFnAfter([](void* self, double) { ((Main*)self)->ckptWaits(); }, this, 5);
      return;
    }
    probeProxy.park(false);
  }

  void quiet()
  {
    if (mode != STALE_RESUME) {
      recvProxy.post(7);
      return;
    }
    if (staleLB != LB_NONE) {
      lbQuiet();
      return;
    }
    // every resume message posted so far has run
    if (nDone == nElems || (staleHere && releaseSent))
      recvProxy.staleCheck();  // every element arrived (-here: released and stayed); nothing moved it since
    else if (staleBuffered && !secondSent) {
      secondSent = true;
      recvProxy.staleSecond();
    } else if (!releaseSent) {
      releaseSent = true;
      recvProxy.holdRelease();
    } else {
      recvProxy.go();  // -stay: the resume left each move for its safe point
    }
  }

  // stale_resume -lb_*: the phases, each ended by quiescence
  void lbQuiet()
  {
    if (staleLB == LB_BUFFERED_HERE) {
      if (lbStage++ == 0) {  // every element asked to stay and reached its safe point
        recvProxy.lbCheck();
        return;
      }
      // the second step's hand-backs come before quiescence (lbSecondDone)
      if (!secondDone)
        CkAbort("zc_post_rules: the second load balancing step did not hand every element back by quiescence (a "
                "destination still waits for a move the request to stay replaced)\n");
      probeProxy.lbSteps(2);
      return;
    }
    switch (lbStage++) {
      case 0:  // every move the balancer ordered waits; no PE has resumed the step (+LBNoSyncResume: PE 0 has)
        recvProxy.lbStay();
        break;
      case 1:  // every stay's resume message has run
        recvProxy.lbRelease();
        break;
      default:  // every resume message has run
        recvProxy.lbCheck();
        return;
    }
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void lbChecked(int stayers)
  {
    if (stayers == 0) CkAbort("zc_post_rules: no balancer's move waited (give a balancer that moves elements off PE 0)\n");
    CkPrintf("zc_post_rules: %d elements stayed over their balancer's move\n", stayers);
    if (staleLB != LB_BUFFERED_HERE) {
      probeProxy.lbSteps(1);
      return;
    }
    recvProxy.lbStep2();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  // -lb_buffered_here: every element handed back by the first step, on PE 0
  void lbBuffered(int left)
  {
    if (left == 0) CkAbort("zc_post_rules: no balancer's move was left for the safe point (give a CentralLB balancer)\n");
    recvProxy.lbStayBuffered();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void lbSecondDone() { secondDone = true; }

  void chkptDone()
  {
    if (checkpointStarted) {
      const long long waits = CkCheckpointMigrationWaits();
      if (waits == 0) CkAbort("zc_post_rules %s: the checkpoint did not wait\n", modeNames[mode]);
      CkPrintf("zc_post_rules: the checkpoint counted migrations again %lld times\n", waits);
    }
    recvProxy.check();
  }

  // SCOPED: object 0 (an element, or the group branch) has posted tag 7, then
  // element 1's message waits for element 1's post. WAIT_WARN: element 0 waits.
  void waiting(int idx)
  {
    stage++;
    if (mode == WAIT_WARN) {
      recount();
      return;
    }
    if (stage == 1) senderProxy[senderPe(0)].send(1, 7, fillOf(1));
    else if (stage == 2) recvProxy[1].post(7);
  }

  void received(int idx)
  {
    if (mode == WAIT_WARN || idx != 1) {  // the first object's message comes last
      finish();
      return;
    }
    if (mode == SCOPED) senderProxy[senderPe(0)].send(0, 7, fillOf(0));
    else senderProxy[senderPe(0)].sendPoster(7, 'P');
  }

  // threaded: the group branch's buffer, then the nodegroup branch's, then the element's
  void thrPosted(int kind, int tag, int n) { senderProxy[0].sendThr(kind, tag, n); }
  void thrReceived(int kind)
  {
    if (kind == 0) thrNodeProxy[0].tpost(3);
    else if (kind == 1) thrElemProxy[0].tpost(3);
    else finish();
  }

  void done() { finish(); }
  void elemDone()
  {
    if (++nDone != nElems) return;
    if (mode == STALE_RESUME) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    else finish();
  }

  void finish()
  {
    if ((mode == CKPT || mode == CKPT_QD) && !checkpointStarted) {  // the restart: the data checked, no counts
      CkPrintf("zc_post_rules: %s passed\n", modeNames[mode]);
      CkExit();
      return;
    }
    finalCount = true;
    probeProxy.count();
  }
};

#include "zc_post_rules.def.h"
