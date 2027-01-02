// chantest: two array elements exchange a device buffer every iteration through
// device channels (CkChannel), each verifying what it received. With -l
// they swap PEs every lb_period iterations (each element calls migrateMe)
// WITHOUT exchanging the channels again: the receiver reopens its channel on the
// new buffer in its pup, and the sender's next put re-resolves.
//
// With -a the puts run free while the receivers move: each element puts again
// from the source-done of its previous put (one in flight, no barrier), and
// migrates itself from its arrival handler every lb_period arrivals while its
// peer keeps putting -- the puts a sender makes between acking a closing and
// learning the receiver's new home are staged. A move waits while the
// element's own put, a read into its buffer or a closing of its channel is in
// flight, so it can land after the element's last arrival: an element does not
// finish until it is on the PE its last migrateMe named, so every move it asks
// for is counted, and a lost one hangs the run.
//
// Every run ends by quiescence detection: PASS is printed once the runtime
// finds nothing left in flight, so the channel's protocol messages and the
// notes and credits it passes through shared memory must all be counted.
// With -q every iteration ends that way, and each element then checks it has
// taken the iteration's put: quiescence reached with an arrival not yet
// delivered fails. With -w S element 0 keeps the first put it receives for S
// seconds before releasing it, so the peer's next put waits for the credit
// long enough for the watchdog to probe its owner (two quiet 10 s ticks;
// S >= 35). With -x element 0 also writes into its own channel through a
// second copy, which must abort: one sender per channel. With -r each sender
// attaches before its first put (with -x, the attach must abort).
//
// Every run ends by destroying the channels: each receiver calls destroy(),
// and once every callback has run, each sender's copy must know its channel
// was destroyed. With -e element 0 then puts once more, which must abort.
// With -c element 0 copies its sender's channel into a vector at setup and
// puts through the copy; at the end it puts through the original, which must
// abort: the copy took the channel over.
//
// -R, -D and -W replace element 0's copy of element 1's channel after two
// iterations, in which every put names a done callback. -W: once every done
// callback has run, element 1 makes a second channel on a second buffer and
// sends it; element 0 assigns it over its idle copy, and two more iterations
// put through it. -R: element 1 sends its first channel again instead, and the
// assignment over a copy that has put must abort (a channel is sent to its
// sender once). -D: element 0 puts once more and, in the same entry method,
// assigns an empty CkChannel() over its copy, which must abort: the put is not
// done (issued and in flight, queued for a credit, or announced and not yet
// read). If it does not abort, element 0 asks to migrate and the run fails at
// quiescence, saying whether the element moved.
//
// With -d N each PE also hosts N filler elements that keep its scheduler queue
// deep (each message spins -u microseconds, 1000 by default, and sends the
// next): the channel protocol's messages wait behind them, as they would
// behind a busy application. With -a it measures how long moves are held;
// set CHARM_CHANNEL_STATS=1 for the per-PE wait times at exit.
//
// With -n (one process, +p2) element 1's channel goes to a nodegroup, which
// puts through it from PE 0 and then from PE 1, as a nodegroup's entry methods
// may run on any PE of the process: the second put must abort, since a
// sender's copy is bound to the PE of its first put. With -o the nodegroup
// puts from PE 0, and then PE 1 assigns over its copy (ch = CkChannel()),
// which must abort too: the assignment would leave PE 0's table entry for the
// copy in place.
//
// With -b K each element exports K channels to its peer, and each step writes
// its source with a kernel that spins about 10 ms on the element's stream and
// then puts it into all K channels with no stream (the default stream): each
// copy must wait for that kernel, or the receiver finds the previous step's
// contents. The K puts of one entry method are one batch, which with no
// stream is always copied one by one on the legacy stream (the runtime's
// batched copy refuses it). With -S the puts name the element's stream, and
// built with CUDA 12.8 or later (the program says so) the batch is one batched
// copy; the Makefile checks the CHAN-STATS lines for both. The steps are
// separated by quiescence, so every credit has arrived and every put goes into
// its step's batch. -b runs alone, on one host.
//
// -H and -Z are scripted: element 1 sends, element 0 receives, and the main
// chare orders every step by a reply or by quiescence, so each run takes the
// same path. Element 0 keeps put 2's note without taking it (event() not
// called), as a receiver whose SDAG waits for the note's tag does. With -H the
// sender then migrates (-m N: N times) and puts 3: put 3 must wait for put 2's
// release, so at quiescence its source must not be done, and element 0 must
// find put 2's bytes when it takes it. With -Z put 2 has zero bytes and the
// receiver migrates instead (-m N times) before taking it; put 3 goes staged.
// -Y is -Z with the sender migrating once more after the receiver. -B is -H
// with the receiver migrating after the sender: its closing reaches the PE the
// sender left and is acknowledged there for it (a blind acknowledgement, which
// the receiver's unseenBytes() reports as SIZE_MAX at its new home), and put 3
// must still wait for put 2's release.
//
// -K reaches a reply sent after a blind acknowledgement that followed one
// from the sender's copy. The receiver migrates, and the sender's live copy
// acknowledges with put 2's size (the receiver's buffer is held untaken by
// put 2); the sender migrates; the sender attaches and migrates at once: the
// migration waits for the attach's answer (attach() holds the element), so
// the receiver has answered a copy that then leaves its PE; after quiescence
// the receiver migrates again, and its closing goes to that PE and is
// acknowledged blind. Put 3's resolve must then name put 2 as the put holding
// the buffer, or the sender ends a credit short. A pack of the sender before
// the answer fails the run.
//
// -G (one process, +p2) has a staged put's DONE reach the sender before the
// credit of the put ahead of it, with a put made in between. Element 0's
// arrival callback is inline. The receiver keeps put 2 untaken and migrates
// twice, back to its PE, so the sender's copy is closed and put 3, of zero
// bytes, is staged; the reply to its resolve names put 2 as holding the
// buffer (count 0). Element 1 then spins, and element 0 takes and releases put
// 2: the release reads put 3 at once (no bytes), sends its DONE and delivers
// its note inline, and only then sends put 2's credit. Element 0 keeps that
// note, asks element 1 for put 4, ends element 1's spin and spins itself
// until put 4 is made. Element 1's PE handles the DONE first, an urgent
// message queued before the request (count -1), so put 4 is queued; put 2's
// credit then raises the count to 0 and must not issue put 4 over put 3: put
// 4's note reaching element 0 while it keeps put 3 fails, and so does put 4's
// source being done at the next quiescence. Put 4 must complete after put 3's
// release, and put 5 after put 4's. Element 1 reports whether put 4 was
// queued, which it is only if put 3's DONE was handled first; if it was not
// (the order +randomized_msgq may draw), put 4 went out staged behind put 3,
// and the run fails with "-G did not reach the case" without a verdict on the
// credit.
//
// -Q, -L, -A and -E run quiet steps (CkStartQuietStep), with +balancer
// RotateLB: every migratable element migrates to the other PE at each step, and
// done goes to the main chare on PE 0. The channels stay open; each receiver
// reopens its channel in its pup, and the sender's next put finds it again. -Q:
// every -p iterations, once quiescence shows every put taken and released, a
// quiet step; both elements must migrate at each. -L, -A and -E take one or two
// steps after iteration 0. -E: element 0 makes a channel call in its
// ckJustMigrated at the step, which must abort (a channel call during the
// step); -C names the call: r release() (the default), p a put, a attach(), d
// destroy(), n a new channel, x the destructor of its owning copy (a copy of it
// going out of scope). -L and -A: element 0 is pinned (setMigratable(false))
// for the first step, so only element 1 migrates, to PE 0, and element 0's copy
// of its channel is closed. After done, element 0 is unpinned and attaches (-L)
// or puts, staged (-A). PE 0 holds back the lookup (-L) or the put's announce
// (-A) addressed to element 1, the second step starts once it is held, and PE 0
// hands it on as its step starts: a lookup passes (the check cannot tell it
// from a staged put's lookup, which a program that kept the promise can have in
// flight), and the iterations go on; an announced put was still in flight at
// the call and must abort.
//
// In every other mode put 3 must be complete at the quiescence after put 2's
// release, and put 4 at the next: the buffer is free. Each phase also ends at
// quiescence if its event is lost, with an abort naming the phase and the
// event it waited for (not during -G's spins, whose PEs take no part
// in the detection). No timer decides anything.
//
// Run with 2 PEs: +p2 in one process (copies on the device), or two processes
// on one host (copies through the IPC mapping), or two hosts (the receiver
// reads with RDMA).
#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>
#include "pup_stl.h"
#include "chantest.decl.h"
#include "hapi.h"
#include "ck.h"            // _processHandler, _coreState: the message -L and -A hold back
#include "cksyncbarrier.h" // the begin receiver that hands it on

#define ERROR_TOLERANCE 1e-6

/* readonly */ CProxy_Main main_proxy;
/* readonly */ CProxy_Elem elem_proxy;
/* readonly */ int block_size;
/* readonly */ int n_iters;
/* readonly */ bool async_moves;
/* readonly */ int lb_period;
/* readonly */ bool qd_steps;
/* readonly */ int hold_secs;
/* readonly */ bool two_senders;
/* readonly */ bool attach_first;
/* readonly */ bool put_after_destroy;
/* readonly */ bool copy_sender;
/* readonly */ int fillers;
/* readonly */ int fill_us;
/* readonly */ CProxy_Filler filler_proxy;
/* readonly */ bool ng_sender;
/* readonly */ bool ng_assign;
/* readonly */ CProxy_NgSender ng_proxy;
/* readonly */ CProxy_Kick kick_proxy;
/* readonly */ int batch_puts;
/* readonly */ bool batch_on_stream;
/* readonly */ int script_mode;
/* readonly */ int script_moves;
/* readonly */ int swap_mode;
/* readonly */ int quiet_mode;
/* readonly */ int quiet_call;
/* readonly */ CProxy_QuietProbe probe_proxy;

// -H, -Z, -Y, -B, -K, -G: what each element reports to the main chare.
// EV_MIGRATED carries the element's own channel's unseenBytes() at its new home
// (-1 for SIZE_MAX).
// -G: EV_PUT4 carries putQueued() right after put 4 is made.
enum ScriptEvent { EV_SENT = 1, EV_TAKEN = 2, EV_HELD = 3, EV_MIGRATED = 4, EV_SPINNING = 5, EV_PUT4 = 6 };
static const int kHeldTag = 2;     // the put element 0 keeps without taking it
static const int kStagedTag = 3;   // -G: the staged put read at put 2's release, kept too

static bool inQuietStep() { return LBManager::Object()->quietStepInFlight(); }

// -E: the call -C names, as the runtime's abort names it (ABORT_E<letter> in
// the Makefile), or nullptr for an unknown letter.
static const char* quietCallName(int call) {
  switch (call) {
    case 'r': return "CkChannel::release";
    case 'p': return "CkPut (into a CkChannel)";
    case 'a': return "CkChannel::attach";
    case 'd': return "CkChannel::destroy";
    case 'n': return "CkChannel (constructor)";
    case 'x': return "~CkChannel (destructor of an owner)";
    default: return nullptr;
  }
}

// -G: set by element 0 once it keeps put 3's note (element 1 spins on it), and
// by element 1 once put 4 is made (element 0 spins on it).
static std::atomic<int> g_staged_kept{0}, g_put4_made{0};

// -d: the fillers of this process stop resending once told.
static std::atomic<int> fill_stop{0};

extern void invokeFillKernel(double*, int, double, hapiStream_t);
extern void invokeDelayFillKernel(double*, int, double, hapiStream_t);

struct Container {
  double* h_remote_data;
  double* d_local_data;
  double* d_remote_data;
  hapiStream_t stream;

  Container() : h_remote_data(nullptr), d_local_data(nullptr), d_remote_data(nullptr), stream(nullptr) {}

  ~Container() {
    if (h_remote_data) hapiCheck(hapiFreeHost(h_remote_data));
    if (d_local_data) hapiCheck(hapiFree(d_local_data));
    if (d_remote_data) hapiCheck(hapiFree(d_remote_data));
    if (stream) hapiCheck(hapiStreamDestroy(stream));
  }

  void init() {
    hapiCheck(hapiMallocHost((void**)&h_remote_data, sizeof(double) * block_size));
    hapiCheck(hapiMalloc((void**)&d_local_data, sizeof(double) * block_size));
    hapiCheck(hapiMalloc((void**)&d_remote_data, sizeof(double) * block_size));
    hapiCheck(hapiStreamCreate(&stream));
  }

  // The receive buffer is application state and migrates with the element: a
  // put whose bytes landed before the pack is in it at the new home.
  void pup(PUP::er& p) {
    if (p.isUnpacking()) init();
    if (p.isPacking()) {
      hapiCheck(hapiMemcpyAsync(h_remote_data, d_remote_data, sizeof(double) * block_size,
                                hapiMemcpyDeviceToHost, stream));
      hapiCheck(hapiStreamSynchronize(stream));
    }
    PUParray(p, h_remote_data, block_size);
    if (p.isUnpacking()) {
      hapiCheck(hapiMemcpyAsync(d_remote_data, h_remote_data, sizeof(double) * block_size,
                                hapiMemcpyHostToDevice, stream));
      hapiCheck(hapiStreamSynchronize(stream));
    }
  }

  void fill(double val) { invokeFillKernel(d_local_data, block_size, val, stream); }

  bool verify(double val, int& bad_index, double& got) { return verifyAt(d_remote_data, val, bad_index, got); }
  bool verifyAt(const double* d, double val, int& bad_index, double& got) {
    hapiCheck(hapiMemcpyAsync(h_remote_data, d, sizeof(double) * block_size, hapiMemcpyDeviceToHost, stream));
    hapiCheck(hapiStreamSynchronize(stream));
    for (int i = 0; i < block_size; i++) {
      if (fabs(h_remote_data[i] - val) > ERROR_TOLERANCE) { bad_index = i; got = h_remote_data[i]; return false; }
    }
    return true;
  }
};

class Main : public CBase_Main {
  int iter;
  int migrations;
  bool lb_test;
  double start_time;
  char pass_line[256];
  // -H, -Z, -Y, -B, -K, -G: the script's phase and what the elements reported; -K's
  // step within phase 3; the unseenBytes() code of the last migration to land;
  // whether a quiescence detection is outstanding (one at a time).
  int s_phase = 0, s_sent = 0, s_taken = 0, s_held = 0, s_moves = 0, s_moves_started = 0;
  int s_kstep = 0, s_unseen = 0;
  int s_put4_queued = -1;   // -G: whether put 4 was queued when made (-1: no report)
  bool s_spinning = false, s_qd_out = false;
  bool swap_asked = false;  // -R, -D, -W: element 0 was told to replace its copy
  int q_steps = 0;          // -Q, -L, -A, -E: quiet steps whose done has run

public:
  Main(CkArgMsg* m) {
    main_proxy = thisProxy;
    block_size = 4096;
    n_iters = 20;
    lb_period = 3;
    lb_test = false;
    async_moves = false;
    qd_steps = false;
    hold_secs = 0;
    two_senders = false;
    attach_first = false;
    put_after_destroy = false;
    copy_sender = false;
    fillers = 0;
    fill_us = 1000;
    ng_sender = false;
    ng_assign = false;
    batch_puts = 0;
    batch_on_stream = false;
    script_mode = 0;
    script_moves = 1;
    swap_mode = 0;
    quiet_mode = 0;
    quiet_call = 0;
    int c;
    while ((c = getopt(m->argc, m->argv, "s:i:lp:aqw:xrecd:u:nob:SHZYBKGm:RDWQLAEC:")) != -1) {
      switch (c) {
        case 's': block_size = atoi(optarg); break;
        case 'i': n_iters = atoi(optarg); break;
        case 'l': lb_test = true; break;
        case 'p': lb_period = atoi(optarg); break;
        case 'a': async_moves = true; lb_test = true; break;
        case 'q': qd_steps = true; break;
        case 'w': hold_secs = atoi(optarg); break;
        case 'x': two_senders = true; break;
        case 'r': attach_first = true; break;
        case 'e': put_after_destroy = true; break;
        case 'c': copy_sender = true; break;
        case 'd': fillers = atoi(optarg); break;
        case 'u': fill_us = atoi(optarg); break;
        case 'n': ng_sender = true; break;
        case 'o': ng_sender = true; ng_assign = true; break;
        case 'b': batch_puts = atoi(optarg); break;
        case 'S': batch_on_stream = true; break;
        case 'H': script_mode = 'H'; break;
        case 'Z': script_mode = 'Z'; break;
        case 'Y': script_mode = 'Y'; break;
        case 'B': script_mode = 'B'; break;
        case 'K': script_mode = 'K'; break;
        case 'G': script_mode = 'G'; break;
        case 'm': script_moves = atoi(optarg); break;
        case 'R': swap_mode = 'R'; break;
        case 'D': swap_mode = 'D'; break;
        case 'W': swap_mode = 'W'; break;
        case 'Q': quiet_mode = 'Q'; break;
        case 'L': quiet_mode = 'L'; break;
        case 'A': quiet_mode = 'A'; break;
        case 'E': quiet_mode = 'E'; break;
        case 'C': quiet_call = optarg[0]; break;
        default: CkAbort("usage: chantest [-s block] [-i iters] [-l] [-p lb_period] [-a] [-q] [-w secs] [-x] [-r] [-e] [-c] "
                         "[-d fillers] [-u us] [-n] [-o] [-b puts [-S]] [-H | -Z | -Y | -B | -K | -G [-m moves]] "
                         "[-R | -D | -W] [-Q | -L | -A | -E [-C r|p|a|d|n|x]]");
      }
    }
    delete m;
    if (CkNumPes() != 2) CkAbort("chantest: run with 2 PEs");
    if ((qd_steps || hold_secs > 0 || two_senders || copy_sender) && lb_test)
      CkAbort("chantest: -q, -w, -x and -c run without migration (no -l or -a)");
    if (copy_sender && put_after_destroy) CkAbort("chantest: -c and -e each end with their own abort");
    if (fillers > 0 && qd_steps) CkAbort("chantest: -q needs quiescence each iteration, which -d's fillers prevent");
    if (ng_sender && (lb_test || qd_steps || hold_secs > 0 || two_senders || put_after_destroy || copy_sender || fillers > 0))
      CkAbort("chantest: -n and -o run alone");
    if (ng_sender && CkNumNodes() != 1) CkAbort("chantest: -n and -o need both PEs in one process (+p2)");
    if (batch_on_stream && batch_puts == 0) CkAbort("chantest: -S goes with -b");
    if (quiet_call != 0 && quiet_mode != 'E') CkAbort("chantest: -C goes with -E");
    if (quiet_mode == 'E' && quiet_call == 0) quiet_call = 'r';
    if (quiet_mode == 'E' && quietCallName(quiet_call) == nullptr)
      CkAbort("chantest: -C takes r, p, a, d, n or x");
    if (quiet_mode != 0) {
      if (lb_test || qd_steps || hold_secs > 0 || two_senders || attach_first || put_after_destroy || copy_sender ||
          fillers > 0 || ng_sender || batch_puts != 0 || script_mode != 0 || swap_mode != 0)
        CkAbort("chantest: -Q, -L, -A and -E run alone (with -s, -i and -p)");
      if (quiet_mode == 'Q')
        CkPrintf("[chantest] -Q: a quiet step every %d iterations, after quiescence; both elements migrate\n", lb_period);
      else if (quiet_mode == 'E')
        CkPrintf("[chantest] -E -C %c: element 0 calls %s in ckJustMigrated at a quiet step; expect the abort\n",
                 quiet_call, quietCallName(quiet_call));
      else
        CkPrintf("[chantest] -%c: element 0 %s with element 1's channel closed; PE 0 holds back its %s and hands it "
                 "on inside the next quiet step%s\n", quiet_mode, quiet_mode == 'L' ? "attaches" : "puts",
                 quiet_mode == 'L' ? "lookup" : "announce", quiet_mode == 'L' ? ", which must pass" : "; expect the abort");
      probe_proxy = CProxy_QuietProbe::ckNew();
    }
    if (swap_mode != 0) {
      if (lb_test || qd_steps || hold_secs > 0 || two_senders || attach_first || put_after_destroy || copy_sender ||
          fillers > 0 || ng_sender || batch_puts != 0 || script_mode != 0)
        CkAbort("chantest: -R, -D and -W run alone (with -s)");
      n_iters = (swap_mode == 'W') ? 4 : 2;
      if (swap_mode == 'W')
        CkPrintf("[chantest] -W: after 2 iterations element 0 replaces its idle copy of element 1's channel with a "
                 "second channel element 1 makes, and puts through it for 2 more\n");
      else if (swap_mode == 'R')
        CkPrintf("[chantest] -R: after 2 iterations element 1 sends its channel again and element 0 assigns it over its "
                 "idle copy; expect the abort saying the channel was assigned again\n");
      else
        CkPrintf("[chantest] -D: after 2 iterations element 0 puts and assigns an empty channel over its copy in the "
                 "same entry method; expect the abort saying a put is not done\n");
    }
    if (script_mode != 0) {
      if (lb_test || qd_steps || hold_secs > 0 || two_senders || attach_first || put_after_destroy || copy_sender ||
          fillers > 0 || ng_sender || batch_puts != 0)
        CkAbort("chantest: -H, -Z, -Y, -B, -K and -G run alone (with -s and -m)");
      if (script_moves < 1) CkAbort("chantest: -m takes 1 or more migrations");
      if (script_mode == 'G' && CkNumNodes() != 1)
        CkAbort("chantest: -G needs both PEs in one process (+p2): each element spins on a flag the other sets in "
                "this process's memory, and between processes a release credits through shared memory, not by the "
                "credit message -G orders, so it refuses to run with %d processes\n", CkNumNodes());
      if (script_mode == 'B' || script_mode == 'K') script_moves = 1;
      if (script_mode == 'G') script_moves = 2;   // the receiver migrates away and back
      if (script_mode == 'K')
        CkPrintf("[chantest] -K: element 0 keeps put %d's note untaken; the receiver migrates, then the sender; the "
                 "sender attaches and migrates, after the answer; the receiver migrates again, acknowledged blind\n",
                 kHeldTag);
      else if (script_mode == 'G')
        CkPrintf("[chantest] -G: element 0 keeps put %d's note untaken while the receiver migrates twice; put %d "
                 "(zero bytes) is staged and read at put %d's release, and put 4 is made after put %d's DONE and before "
                 "put %d's credit\n", kHeldTag, kStagedTag, kHeldTag, kStagedTag, kHeldTag);
      else
        CkPrintf("[chantest] -%c: element 0 keeps put %d's note untaken while the %s migrates %d time(s)%s\n",
                 script_mode, kHeldTag,
                 (script_mode == 'H' || script_mode == 'B') ? "sender (element 1)" : "receiver (element 0)",
                 script_moves, script_mode == 'Y' ? ", then the sender once" : script_mode == 'B' ? ", then the receiver once" : "");
    }
    if (batch_puts != 0) {
      if (batch_puts < 2) CkAbort("chantest: -b takes 2 or more puts per step");
      if (lb_test || qd_steps || hold_secs > 0 || two_senders || put_after_destroy || copy_sender || fillers > 0 ||
          ng_sender)
        CkAbort("chantest: -b runs alone (with -s and -i)");
      if (CmiNumPhysicalNodes() != 1) CkAbort("chantest: -b needs one host (between hosts the receiver reads)");
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
      const bool expect = batch_on_stream;
#else
      const bool expect = false;
#endif
      CkPrintf("[chantest] -b: %d puts per step %s; batched copies %s\n", batch_puts,
               batch_on_stream ? "on the producing stream" : "with no stream", expect ? "expected" : "not expected");
    }
    if (ng_sender) {
      if (ng_assign)
        CkPrintf("[chantest] -o: a nodegroup puts from PE 0, then PE 1 assigns over its copy; expect the abort "
                 "naming the bound PE\n");
      else
        CkPrintf("[chantest] -n: a nodegroup puts from PE 0, then from PE 1; expect the abort naming the bound PE\n");
      ng_proxy = CProxy_NgSender::ckNew();
      kick_proxy = CProxy_Kick::ckNew();
    }
    if (two_senders) CkPrintf("[chantest] -x: element 0 writes into its own channel too; expect the abort naming two senders\n");
    if (put_after_destroy) CkPrintf("[chantest] -e: element 0 puts after the destroy; expect the abort\n");
    if (copy_sender)
      CkPrintf("[chantest] -c: element 0 puts through a copy of its sender's channel, then through the original; "
               "expect the abort saying the copy holds the channel\n");
    CkPrintf("[chantest] block %d doubles, %d iterations, migration %s (every %d), %d process(es), %d host(s)%s, "
             "%d filler(s) per PE of %d us\n",
             block_size, n_iters, async_moves ? "async" : lb_test ? "on" : "off", lb_period, CkNumNodes(),
             CmiNumPhysicalNodes(), attach_first ? ", attach first" : "", fillers, fill_us);
    // Created before the elements, so that the fillers' messages are queued
    // ahead of the channel's from the start.
    if (fillers > 0) {
      filler_proxy = CProxy_Filler::ckNew(fillers * CkNumPes());
      filler_proxy.work();
    }
    elem_proxy = CProxy_Elem::ckNew(2);
    iter = 0;
    migrations = 0;
    start_time = CkWallTimer();
    elem_proxy.setup();
  }

  void ready() {
    if (script_mode) { scriptAdvance(); return; }
    if (async_moves) elem_proxy.runAsync();
    else if (batch_puts) CkStartQD(CkCallback(CkIndex_Main::quietThenStep(), thisProxy));   // attaches answered
    else startStep();
  }

  // -b: every credit of the last step has arrived.
  void quietThenStep() { startStep(); }

  void startStep() {
    elem_proxy.step(iter);
    if (qd_steps) CkStartQD(CkCallback(CkIndex_Main::stepQuiet(), thisProxy));
  }

  // -q: nothing is in flight, so every put of this iteration has been taken.
  void stepQuiet() { elem_proxy.checkStep(iter); }

  // The end: the fillers stop, both receivers destroy their channels, each
  // sender's copy must then know, and PASS once quiescence is reached.
  void finish() {
    if (fillers > 0) filler_proxy.stop();
    elem_proxy.teardown();
  }
  void tornDown() { elem_proxy.checkDetached(); }
  // Per sender copy: 1 if told of the destroy, 100 if it still holds a
  // resolution. A copy that moved after its last put holds none (it learns of
  // the destroy at its next attach); one still holding a resolution after the
  // callbacks may still map the freed buffer.
  void detached(int sum) {
    const int told = sum % 100, held = sum / 100;
    if (held != 0) CkAbort("[chantest] FAIL: after both destroys, %d sender copies still hold a resolution\n", held);
    // -H, -Z, -Y: element 0 never puts, so its copy of element 1's channel was never attached.
    if (!async_moves && !script_mode && told != 2)
      CkAbort("[chantest] FAIL: after both destroys, %d of 2 senders were told\n", told);
    CkPrintf("[chantest] both channels destroyed; no sender holds a resolution; %d of 2 senders told\n", told);
    if (put_after_destroy) { elem_proxy[0].putAfterDestroy(); return; }
    if (copy_sender) { elem_proxy[0].putOnOriginal(); return; }
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() {
    CkPrintf("%s, quiescence reached\n", pass_line);
    CkExit();
  }

  void asyncDone(int migrated) {
    if (migrated == 0) CkAbort("[chantest] FAIL: -a given, but no element migrated");
    snprintf(pass_line, sizeof(pass_line), "[chantest] PASS: %d puts each way verified, %d element migrations (async), %.3f s",
             n_iters, migrated, CkWallTimer() - start_time);
    finish();
  }

  void iterDone(int migrated) {
    migrations += migrated;
    iter++;
    // -R, -D, -W: after two iterations element 0's copy is replaced.
    if (swap_mode && iter == 2 && !swap_asked) {
      swap_asked = true;
      elem_proxy[0].swapCopy();
      return;
    }
    if (quiet_mode != 0 && quiet_mode != 'Q' && iter == 1 && q_steps == 0) {
      if (quiet_mode == 'E') CkStartQD(CkCallback(CkIndex_Main::quietStart(), thisProxy));
      else elem_proxy[0].pin();
      return;
    }
    if (iter >= n_iters) {
      if (lb_test && migrations == 0) CkAbort("[chantest] FAIL: -l given, but no element migrated");
      if (quiet_mode == 'Q' && (q_steps == 0 || migrations != 2 * q_steps))
        CkAbort("[chantest] FAIL: -Q: %d element migrations at %d quiet steps, expected 2 per step (run with +balancer "
                "RotateLB)\n", migrations, q_steps);
      snprintf(pass_line, sizeof(pass_line), "[chantest] PASS: %d iterations verified%s, %d element migrations, %.3f s",
               n_iters,
               qd_steps ? " (each ended by quiescence)"
               : quiet_mode ? (quiet_mode == 'Q' ? " (-Q: quiet steps)" : " (-L: a lookup handed on inside a quiet step)")
               : batch_puts ? (batch_on_stream ? " (-b -S: puts on the producing stream)" : " (-b: puts with no stream)")
               : "",
               migrations, CkWallTimer() - start_time);
      finish();
      return;
    }
    if (lb_test && (iter % lb_period) == 0) elem_proxy.doLB();
    else if (quiet_mode == 'Q' && (iter % lb_period) == 0) CkStartQD(CkCallback(CkIndex_Main::quietStart(), thisProxy));
    else if (batch_puts) CkStartQD(CkCallback(CkIndex_Main::quietThenStep(), thisProxy));
    else startStep();
  }

  // -W: element 0 now puts through the second channel.
  void swapped() { startStep(); }
  // -D: the assignment did not abort; element 0 asked to migrate.
  void dropNotRefused(int pe) {
    CkPrintf("[chantest] -D: the assignment over element 0's copy with a put not done did not abort; element 0 on PE "
             "%d asked to migrate\n", pe);
    CkStartQD(CkCallback(CkIndex_Main::dropQuiet(), thisProxy));
  }
  void dropQuiet();   // after Elem

  void lbDone(int migrated) {
    migrations += migrated;
    startStep();
  }

  // -Q, -L, -A, -E. done goes to this chare, on PE 0.
  void quietStart() { CkStartQuietStep(CkCallback(CkIndex_Main::quietDone(), thisProxy)); }
  // -L, -A: element 0 is pinned for the first step.
  void pinned() { CkStartQD(CkCallback(CkIndex_Main::quietStart(), thisProxy)); }
  // -L, -A: PE 0 holds the lookup or the announce: the second step starts.
  void held() { quietStart(); }
  void quietDone();   // after QuietProbe

  // -H, -Z, -Y, -B, -K, -G. Phases: 1 put 1 (taken and released); 2 put 2
  // (element 0 keeps its note); 3 the migrations (-K: the steps of
  // scriptAdvanceK); 4 put 3, then quiescence; 5 element 0 takes put 2, then
  // quiescence; 6 put 4, then quiescence. -G from phase 5 on: scriptQuietG. One
  // quiescence detection is outstanding from phase 1 on: in phases 1-3
  // quiescence means the awaited event was lost (scriptQuiet).
  void scriptEvent(int kind, int value) {
    // Reports may arrive out of order (+randomized_msgq): keep the highest.
    if (kind == EV_SENT) s_sent = std::max(s_sent, value);
    else if (kind == EV_TAKEN) s_taken = std::max(s_taken, value);
    else if (kind == EV_HELD) s_held = value;
    else if (kind == EV_MIGRATED) { s_moves++; s_unseen = value; }
    else if (kind == EV_SPINNING) s_spinning = true;
    else if (kind == EV_PUT4) s_put4_queued = value;
    scriptAdvance();
  }
  // Started only if none is outstanding: two would fire at the same quiescence,
  // and the second would be taken for the next phase's.
  void scriptWatch() {
    if (s_qd_out) return;
    s_qd_out = true;
    CkStartQD(CkCallback(CkIndex_Main::scriptQuiet(), thisProxy));
  }
  // The element making migration i (1-based): -H the sender; -Z the receiver;
  // -Y the receiver script_moves times, then the sender; -B the sender, then the receiver.
  int scriptMovesWanted() const { return script_moves + ((script_mode == 'Y' || script_mode == 'B') ? 1 : 0); }
  CProxyElement_Elem scriptMover(int i) {
    if (script_mode == 'H') return elem_proxy[1];
    if (script_mode == 'B') return elem_proxy[i == 1 ? 1 : 0];
    return elem_proxy[i > script_moves ? 1 : 0];
  }
  void scriptAdvance() {
    const int full = (int)(sizeof(double) * block_size);
    switch (s_phase) {
      case 0:
        s_phase = 1;
        elem_proxy[1].scriptPut(1, full);
        scriptWatch();
        return;
      case 1:
        if (s_sent < 1 || s_taken < 1) return;
        s_phase = 2;
        elem_proxy[1].scriptPut(kHeldTag, (script_mode == 'Z' || script_mode == 'Y') ? 0 : full);   // -Z, -Y: zero bytes
        scriptWatch();
        return;
      case 2:
        if (s_sent < 2 || s_held != kHeldTag) return;
        s_phase = 3;
        scriptWatch();
        if (script_mode == 'K') { s_kstep = 1; elem_proxy[0].scriptMigrate(); return; }
        s_moves_started = 1;
        scriptMover(1).scriptMigrate();
        return;
      case 3:
        if (script_mode == 'K') { scriptAdvanceK(); return; }
        if (s_moves < s_moves_started) return;   // the last migration has not landed
        // -B: the receiver's closing went to the PE the sender left.
        if (script_mode == 'B' && s_moves_started == 2 && s_unseen != -1)
          CkAbort("[chantest] FAIL: -B: the receiver arrived with unseenBytes() %d, not SIZE_MAX: its closing was not "
                  "acknowledged blind, so the run did not reach the case -B is for\n", s_unseen);
        if (s_moves_started < scriptMovesWanted()) {
          s_moves_started++;
          scriptMover(s_moves_started).scriptMigrate();
          return;
        }
        // -G: the reply to put 3's resolve must find the buffer held by put 2.
        if (script_mode == 'G' && s_unseen != full)
          CkAbort("[chantest] FAIL: -G: the receiver arrived with unseenBytes() %d, not put 2's %d bytes: the "
                  "sender's copy did not name put 2 in its closing ack\n", s_unseen, full);
        scriptPhase4();
        return;
      case 5:
        // -G: element 1 spins, so element 0's release of put 2 queues put 3's
        // DONE and the request for put 4 on its PE before that PE takes either.
        if (script_mode != 'G' || !s_spinning) return;
        s_spinning = false;
        elem_proxy[0].scriptTakeHeld();
        return;
      default:
        return;
    }
  }
  void scriptPhase4() {
    s_phase = 4;
    elem_proxy[1].scriptPut(3, script_mode == 'G' ? 0 : (int)(sizeof(double) * block_size));   // -G: zero bytes
    scriptWatch();
  }
  // -G, phases 5-7, at quiescence. 5: element 1 spun, element 0 took put 2 and
  // keeps put 3, and put 4 was made between put 3's DONE and put 2's credit.
  // 6: element 0 takes put 3. 7: put 5.
  void scriptQuietG() {
    const int full = (int)(sizeof(double) * block_size);
    if (s_phase == 4) {
      s_phase = 5;
      elem_proxy[1].scriptSpin();
      scriptWatch();
      return;
    }
    if (s_phase == 5) {
      // Put 4 waits queued only if put 3's DONE came first: the case -G is for.
      if (s_put4_queued == 0)
        CkAbort("[chantest] FAIL: -G did not reach the case: put 3's DONE was handled after put 4 was made, so put 4 "
                "went out staged behind put 3 instead of waiting queued for a credit (an order +randomized_msgq may "
                "draw); no verdict on the credit\n");
      if (s_taken < kHeldTag || s_held != kStagedTag)
        CkAbort("[chantest] FAIL: -G: quiescence in phase 5 with put %d taken %s and put %d %s: an event was lost\n",
                kHeldTag, s_taken >= kHeldTag ? "yes" : "no", kStagedTag, s_held == kStagedTag ? "kept" : "not kept");
      if (s_sent >= 4)
        CkAbort("[chantest] FAIL: -G: put 4's source is done while put %d is in element 0's buffer, not taken: put "
                "%d's credit, which came after put %d's DONE, issued it\n", kStagedTag, kHeldTag, kStagedTag);
      s_phase = 6;
      elem_proxy[0].scriptTakeHeld();
      scriptWatch();
      return;
    }
    if (s_phase == 6) {
      if (s_sent < 4 || s_taken < 4)
        CkAbort("[chantest] FAIL: -G: quiescence with put 4 not complete after put %d's release (source-dones %d, "
                "taken %d): the sender waits for a credit while the receiver's buffer is free\n", kStagedTag, s_sent,
                s_taken);
      s_phase = 7;
      elem_proxy[1].scriptPut(5, full);
      scriptWatch();
      return;
    }
    if (s_sent < 5 || s_taken < 5)
      CkAbort("[chantest] FAIL: -G: quiescence with put 5 not complete (source-dones %d, taken %d): the sender waits "
              "for a credit while the receiver's buffer is free\n", s_sent, s_taken);
    snprintf(pass_line, sizeof(pass_line),
             "[chantest] PASS: -G: put %d's DONE handled before put %d's credit with put 4 queued between them; put 4 "
             "waited for put %d's release; puts 1-5 verified, %.3f s", kStagedTag, kHeldTag, kStagedTag,
             CkWallTimer() - start_time);
    finish();
  }
  // -K, phase 3. 1: the receiver (element 0) migrates; the sender's live copy
  // acknowledges its closing with put 2's size, so the buffer is held untaken by
  // put 2. 2: the sender (element 1) migrates. 3: the sender attaches and
  // migrates; the migration waits for the answer, so the receiver has answered
  // a copy that leaves its PE. 4: quiescence (scriptQuiet). 5: the receiver
  // migrates again; its closing goes to the PE the sender left and is
  // acknowledged blind.
  void scriptAdvanceK() {
    const int full = (int)(sizeof(double) * block_size);
    switch (s_kstep) {
      case 1:
        if (s_moves < 1) return;
        if (s_unseen != full)
          CkAbort("[chantest] FAIL: -K: the receiver arrived with unseenBytes() %d, not put 2's %d bytes: the sender's "
                  "copy did not name put 2 in its closing ack\n", s_unseen, full);
        s_kstep = 2;
        elem_proxy[1].scriptMigrate();
        return;
      case 2:
        if (s_moves < 2) return;
        s_kstep = 3;
        elem_proxy[1].scriptAttachMigrate();
        return;
      case 3:
        if (s_moves < 3) return;
        s_kstep = 4;
        scriptWatch();
        return;
      case 5:
        if (s_moves < 4) return;
        if (s_unseen != -1)
          CkAbort("[chantest] FAIL: -K: the receiver arrived with unseenBytes() %d, not SIZE_MAX: its second closing "
                  "was not acknowledged blind, so the run did not reach the case -K is for\n", s_unseen);
        scriptPhase4();
        return;
      default:
        return;
    }
  }
  // What phases 1-3 wait for, for the abort when quiescence comes first.
  void scriptAwaited(char* buf, size_t n) const {
    static const char* const k_steps[] = {
      "", "the receiver's first migration to land", "the sender's migration to land",
      "the sender's migration after its attach to land", "", "the receiver's second migration to land"};
    if (s_phase == 1) snprintf(buf, n, "put 1's source-done and element 0's take of it");
    else if (s_phase == 2) snprintf(buf, n, "put 2's source-done and element 0's report that it keeps the note");
    else if (s_phase == 3 && script_mode == 'K' && s_kstep >= 1 && s_kstep <= 5) snprintf(buf, n, "%s", k_steps[s_kstep]);
    else if (s_phase == 3) snprintf(buf, n, "migration %d of %d to land", s_moves_started, scriptMovesWanted());
    else snprintf(buf, n, "nothing (phase %d)", s_phase);
  }
  void scriptQuiet() {
    s_qd_out = false;
    if (s_phase == 3 && script_mode == 'K' && s_kstep == 4) {
      s_kstep = 5;
      elem_proxy[0].scriptMigrate();
      scriptWatch();
      return;
    }
    if (script_mode == 'G' && s_phase >= 4) { scriptQuietG(); return; }
    if (s_phase == 4) {
      // Nothing is in flight. -H, -B, -K, -Y: put 3 waits for put 2's credit, so
      // its source is not done (-H, -B and -K check it; put 2 has bytes there).
      // -Z: put 3 went staged (the receiver's closing closed the sender) and
      // waits for the buffer.
      if ((script_mode == 'H' || script_mode == 'B' || script_mode == 'K') && s_sent >= 3)
        CkAbort("[chantest] FAIL: -%c: put 3's source is done while put 2 is in element 0's buffer, not taken: the "
                "migrated sender was credited for an occupied buffer\n", script_mode);
      s_phase = 5;
      elem_proxy[0].scriptTakeHeld();
      scriptWatch();
      return;
    }
    if (s_phase == 5) {
      if (s_sent < 3 || s_taken < 3)
        CkAbort("[chantest] FAIL: -%c: quiescence with put 3 not complete after put 2's release (source-dones %d, "
                "taken %d): the sender waits for a credit while the receiver's buffer is free\n", script_mode, s_sent,
                s_taken);
      s_phase = 6;
      elem_proxy[1].scriptPut(4, (int)(sizeof(double) * block_size));
      scriptWatch();
      return;
    }
    if (s_phase == 6) {
      if (s_sent < 4 || s_taken < 4)
        CkAbort("[chantest] FAIL: -%c: quiescence with put 4 not complete (source-dones %d, taken %d): the sender "
                "waits for a credit while the receiver's buffer is free\n", script_mode, s_sent, s_taken);
      if (script_mode == 'K')
        snprintf(pass_line, sizeof(pass_line),
                 "[chantest] PASS: -K: put %d kept untaken across 2 migrations of the receiver (the second acknowledged "
                 "blind) and 2 of the sender; puts 1-4 verified, %.3f s", kHeldTag, CkWallTimer() - start_time);
      else
        snprintf(pass_line, sizeof(pass_line),
                 "[chantest] PASS: -%c: put %d kept untaken across %d migration(s) of the %s%s; puts 1-4 verified, %.3f s",
                 script_mode, kHeldTag, script_moves, (script_mode == 'H' || script_mode == 'B') ? "sender" : "receiver",
                 script_mode == 'Y' ? " and 1 of the sender" : script_mode == 'B' ? " and 1 of the receiver" : "",
                 CkWallTimer() - start_time);
      finish();
      return;
    }
    // Phases 1-3 end at an element's report, and at quiescence none is coming.
    char awaited[128];
    scriptAwaited(awaited, sizeof(awaited));
    CkAbort("[chantest] FAIL: -%c: quiescence in phase %d while waiting for %s (source-dones %d, taken %d, held %d, "
            "migrations %d): the event was lost\n",
            script_mode, s_phase, awaited, s_sent, s_taken, s_held, s_moves);
  }
};

class Elem : public CBase_Elem {
  Container container;
  CkChannel my_ch;     // my receive buffer, exported for the peer
  CkChannel peer_ch;   // the peer's receive buffer, written by my puts
  CkChannel own_ch;    // -x, element 0: a second copy of its own channel (never migrates)
  std::vector<CkChannel> kept;   // -c, element 0: holds the copy of peer_ch that puts (never migrates)
  bool second_sender = false;
  int takes = 0;
  // -b (no migration, so not pupped): my K receive buffers and their channels,
  // my copies of the peer's, the puts taken this step, the steps completed, and
  // the destroys completed.
  std::vector<double*> b_bufs;
  std::vector<CkChannel> b_my, b_peer;
  int b_recv = 0, b_steps = 0, b_destroyed = 0;
  // -R, -D, -W (no migration, so not pupped): puts made and their done
  // callbacks run; element 0 waits to be idle before asking for the channel;
  // element 1's second buffer and channel (-W); destroys completed.
  int w_put = 0, w_done = 0, w_destroyed = 0;
  bool w_idle_wanted = false;
  double* second_buf = nullptr;
  CkChannel second_ch;
  int peer;
  int home_pe;   // the PE this element was on at the last step: counts migrations
  // -a: puts issued, source-dones seen, puts received, moves made
  int n_put = 0, n_done = 0, n_recv = 0, moves = 0;
  bool finished = false;
  int owed_to = -1;    // -a: the PE the last migrateMe named, until the element lands there
  // -H, -Z, -Y, -B, -K, -G: the bytes of the note kept untaken (travels with
  // element 0), whether one is kept and put 2's was taken already, and the
  // kept put's tag and size.
  std::vector<char> held_note;
  bool holding = false, held_taken = false;
  int held_tag = 0, held_bytes = 0;
  bool k_leaving = false;   // -K, element 1: its next pack must find its attach answered (not pupped)
  bool g_releasing = false; // -G, element 0: inside the release of put 2 (not pupped)

public:
  Elem() {
    peer = 1 - thisIndex;
    home_pe = CkMyPe();
    container.init();
  }

  Elem(CkMigrateMessage* m) {}

  void pup(PUP::er& p) {
    // -K: attach() holds the element until the answer, so the pack finds this
    // copy resolved.
    if (p.isPacking() && k_leaving && !peer_ch.isAttached())
      CkAbort("[chantest] FAIL: -K: element 1 left PE %d before its attach was answered: attach() must hold the "
              "element until then (cell M132 migrateMeCkChannel)\n", CkMyPe());
    p|peer;
    p|home_pe;
    p|n_put; p|n_done; p|n_recv; p|moves; p|finished; p|owed_to;
    p|held_note; p|holding; p|held_taken; p|held_tag; p|held_bytes;
    p|container;   // allocates the buffers on unpack
    p|my_ch;
    p|peer_ch;
    // The receiver's channel lives on at the new home, on the new buffer.
    if (p.isUnpacking()) my_ch.reopen(container.d_remote_data);
  }

  void setup() {
    if (ng_sender && thisIndex == 0) return;   // -n: element 1 receives, the nodegroup sends
    int dev = 0;
    hapiCheck(hapiGetDevice(&dev));
    if (batch_puts) { setupBatch(dev); return; }
    // -G: element 0's arrival callback is inline, so a note delivered on its PE
    // runs inside the call that delivers it (put 3's, inside release()).
    my_ch = CkChannel(container.d_remote_data, sizeof(double) * block_size, CkMem::Device, dev,
                      CkCallback(CkIndex_Elem::arrived(NULL), thisProxy[thisIndex], script_mode == 'G' && thisIndex == 0));
    if (ng_sender) { ng_proxy.take(my_ch); return; }
    thisProxy[peer].takeChannel(my_ch);
    if (two_senders && thisIndex == 0) thisProxy[thisIndex].takeOwnCopy(my_ch);
  }

  void takeChannel(CkChannel ch) {
    peer_ch = ch;
    if (attach_first) peer_ch.attach();
    if (copy_sender && thisIndex == 0) kept.push_back(peer_ch);   // the copy takes the channel over
    took();
  }
  // -b: reserved first, so that the owners are made in place and never copied.
  void setupBatch(int dev) {
    b_bufs.resize(batch_puts);
    b_my.reserve(batch_puts);
    b_peer.resize(batch_puts);
    for (int j = 0; j < batch_puts; j++) {
      hapiCheck(hapiMalloc((void**)&b_bufs[j], sizeof(double) * block_size));
      b_my.emplace_back(b_bufs[j], sizeof(double) * block_size, CkMem::Device, dev,
                        CkCallback(CkIndex_Elem::arrivedBatch(NULL), thisProxy[thisIndex]));
      thisProxy[peer].takeBatchChannel(j, b_my[j]);
    }
  }
  void takeBatchChannel(int j, CkChannel ch) {
    b_peer[j] = ch;
    b_peer[j].attach();
    if (++takes == batch_puts) contribute(CkCallback(CkReductionTarget(Main, ready), main_proxy));
  }
  void takeOwnCopy(CkChannel ch) {
    own_ch = ch;
    second_sender = true;
    if (attach_first) own_ch.attach();
    took();
  }
  void took() {
    if (++takes < ((two_senders && thisIndex == 0) ? 2 : 1)) return;
    contribute(CkCallback(CkReductionTarget(Main, ready), main_proxy));
  }

  static double valueOf(int iter, int from) { return 1000.0 * (from + 1) + iter; }
  // The copy that holds the peer's channel: -c's, or peer_ch.
  CkChannel& sendCh() { return kept.empty() ? peer_ch : kept.back(); }

  void step(int iter) {
    if (batch_puts) {
      // -b: without -S no .stream, so each copy goes on the default stream,
      // which must wait for the kernel on container.stream.
      invokeDelayFillKernel(container.d_local_data, block_size, valueOf(iter, thisIndex), container.stream);
      CkPutOpts opts = CkPutOpts().tag(iter);
      if (batch_on_stream) opts.stream(container.stream);
      for (int j = 0; j < batch_puts; j++)
        CkPut(b_peer[j], container.d_local_data, sizeof(double) * block_size, opts);
      return;
    }
    container.fill(valueOf(iter, thisIndex));
    // The iteration travels as the put's tag: the peer's arrival can run before
    // its own step(iter) message, so its counter is not what to verify against.
    CkPutOpts opts = CkPutOpts().stream(container.stream).tag(iter);
    if (swap_mode) {   // -R, -D, -W: element 0 replaces its copy only when idle
      opts.done(CkCallback(CkIndex_Elem::stepSent(), thisProxy[thisIndex]));
      w_put++;
    }
    CkPut(sendCh(), container.d_local_data, sizeof(double) * block_size, opts);
    if (second_sender)
      CkPut(own_ch, container.d_local_data, sizeof(double) * block_size,
            CkPutOpts().stream(container.stream).tag(iter));
  }

  // The end of every run: destroy my channel; the buffer stays until the callback.
  void teardown() {
    if (batch_puts) {
      for (CkChannel& ch : b_my) ch.destroy(CkCallback(CkIndex_Elem::destroyed(), thisProxy[thisIndex]));
      return;
    }
    my_ch.destroy(CkCallback(CkIndex_Elem::destroyed(), thisProxy[thisIndex]));
    if (second_buf) second_ch.destroy(CkCallback(CkIndex_Elem::destroyed(), thisProxy[thisIndex]));   // -W
  }
  void destroyed() {
    if (batch_puts) {
      if (++b_destroyed < batch_puts) return;
      for (double* d : b_bufs) hapiCheck(hapiFree(d));
      b_bufs.clear();
    }
    if (second_buf) {   // -W, element 1: both channels
      if (++w_destroyed < 2) return;
      hapiCheck(hapiFree(second_buf));
      second_buf = nullptr;
    }
    contribute(CkCallback(CkReductionTarget(Main, tornDown), main_proxy));
  }
  // Every destroy's callback has run: my copy of the peer's channel must have
  // been told (the destroy closes the sender's resolution before completing).
  void checkDetached() {
    int v = (sendCh().isDestroyed() ? 1 : 0) + (sendCh().isAttached() ? 100 : 0);
    if (batch_puts) {   // -b: told only if every copy was; one held resolution counts
      int told = 1, held = 0;
      for (const CkChannel& ch : b_peer) { told &= ch.isDestroyed() ? 1 : 0; held |= ch.isAttached() ? 1 : 0; }
      v = told + 100 * held;
    }
    contribute(sizeof(int), &v, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, detached), main_proxy));
  }
  // -e: must abort.
  void putAfterDestroy() {
    CkPut(peer_ch, container.d_local_data, sizeof(double) * block_size, CkPutOpts().stream(container.stream));
    CkAbort("[chantest] FAIL: a put after the destroy did not abort\n");
  }
  // -c: peer_ch was copied into kept; a put on it must abort.
  void putOnOriginal() {
    CkPut(peer_ch, container.d_local_data, sizeof(double) * block_size, CkPutOpts().stream(container.stream));
    CkAbort("[chantest] FAIL: a put on a copied channel's original did not abort\n");
  }

  // -R, -D, -W, element 0, after two iterations.
  void swapCopy() {
    if (swap_mode == 'D') { putThenDrop(); return; }
    w_idle_wanted = true;
    swapIfIdle();
  }
  void stepSent() {
    w_done++;
    swapIfIdle();
  }
  // -R, -W: every put's done callback has run, so the copy is idle.
  void swapIfIdle() {
    if (!w_idle_wanted || w_done < w_put) return;
    w_idle_wanted = false;
    thisProxy[peer].sendChannel();
  }
  // Element 1: -R its first channel again, -W a second channel on a second buffer.
  void sendChannel() {
    if (swap_mode == 'R') {
      thisProxy[peer].takeReplacement(my_ch);
      return;
    }
    int dev = 0;
    hapiCheck(hapiGetDevice(&dev));
    hapiCheck(hapiMalloc((void**)&second_buf, sizeof(double) * block_size));
    second_ch = CkChannel(second_buf, sizeof(double) * block_size, CkMem::Device, dev,
                          CkCallback(CkIndex_Elem::arrived(NULL), thisProxy[thisIndex]));
    thisProxy[peer].takeReplacement(second_ch);
  }
  // Element 0, idle: -R must abort here (the same channel again over a copy
  // that has put); -W goes on through the second channel.
  void takeReplacement(CkChannel ch) {
    peer_ch = ch;
    if (swap_mode == 'R')
      CkAbort("[chantest] FAIL: -R: element 1's channel assigned again over element 0's copy, which made %d put(s), did "
              "not abort\n", w_put);
    main_proxy.swapped();
  }
  // -D, element 0: a put with bytes, then the copy replaced before its done
  // callback. Issued, the put is in flight until its source is done (or, read
  // by the receiver, until its DONE); without a credit it is queued.
  void putThenDrop() {
    container.fill(valueOf(n_iters, thisIndex));
    CkPut(peer_ch, container.d_local_data, sizeof(double) * block_size,
          CkPutOpts().stream(container.stream).tag(n_iters).done(CkCallback(CkIndex_Elem::stepSent(), thisProxy[thisIndex])));
    w_put++;
    peer_ch = CkChannel();   // must abort
    migrateMe(1 - CkMyPe());
    main_proxy.dropNotRefused(CkMyPe());
  }
  int holdCount() const { return getCkLocRec()->migrationHolds; }
  int pendingTo() const { return getCkLocRec()->pendingMigrateTo; }

  // -q: quiescence after step(iter): the put of iteration iter must have been taken.
  void checkStep(int iter) {
    if (n_recv != iter + 1)
      CkAbort("[chantest] FAIL: quiescence reached before element %d on PE %d took iteration %d's put (%d taken)\n",
              thisIndex, CkMyPe(), iter, n_recv);
    int migrated = 0;
    contribute(sizeof(int), &migrated, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, iterDone), main_proxy));
  }

  // -w: the release held back from arrived().
  static void releaseLater(void* arg, double) { elem_proxy[(int)(intptr_t)arg].lateRelease(); }
  void lateRelease() {
    CkPrintf("[chantest] element %d releases the first put after %d s\n", thisIndex, hold_secs);
    my_ch.release();
  }

  void arrived(CkDataMsg* m) {
    if (script_mode) { scriptArrived(m); return; }
    // -W, element 1: the second channel's events come here too.
    bool second = false;
    if (second_buf && m->getLength() >= (int)sizeof(CkChannelEvent)) {
      CkChannelEvent raw;
      memcpy(&raw, m->getData(), sizeof(raw));
      second = (raw.channel == second_ch.id());
    }
    CkChannel& rc = second ? second_ch : my_ch;
    const CkChannelEvent* e = rc.event(m);
    delete m;
    if (e == NULL) return;   // an attach or an announce, handled by the runtime
    int bad = -1; double got = 0.0;
    const int iter = (int)e->tag;
    const double want = valueOf(iter, peer);
    // -x: both senders write this buffer, so its contents say nothing; the
    // runtime must abort at the second sender's resolve.
    if (!two_senders && !(second ? container.verifyAt(second_buf, want, bad, got) : container.verify(want, bad, got))) {
      CkAbort("[chantest] element %d on PE %d: iteration %d put %llu (%zu bytes) wrong at index %d: expected %.1f, got %.1f\n",
              thisIndex, CkMyPe(), iter, (unsigned long long)e->seq, e->bytes, bad, want, got);
    }
    if (ng_sender) { my_ch.release(); return; }   // -n: the run ends in the second put's abort
    if (hold_secs > 0 && thisIndex == 0 && n_recv == 0 && !async_moves)
      CcdCallFnAfter(releaseLater, (void*)(intptr_t)thisIndex, 1000.0 * hold_secs);
    else
      rc.release();
    if (async_moves) {
      n_recv++;
      if (n_recv == n_iters) { checkDone(); return; }
      // Nothing after the call (see doLB); the peer keeps putting meanwhile.
      if (n_recv % lb_period == 0) {
        owed_to = 1 - CkMyPe();
        migrateMe(1 - CkMyPe());
      }
      return;
    }
    n_recv++;
    if (qd_steps) return;   // the iteration ends by quiescence (checkStep)
    int migrated = (home_pe != CkMyPe()) ? 1 : 0;
    home_pe = CkMyPe();
    contribute(sizeof(int), &migrated, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, iterDone), main_proxy));
  }

  // -b: the K puts of a step arrive here, each through its own channel.
  void arrivedBatch(CkDataMsg* m) {
    CkChannelEvent raw;
    memcpy(&raw, m->getData(), sizeof(raw));
    int j = 0;
    while (j < batch_puts && b_my[j].id() != raw.channel) j++;
    if (j == batch_puts) CkAbort("[chantest] element %d: an event for channel %llx, none of mine\n", thisIndex,
                                 (unsigned long long)raw.channel);
    const CkChannelEvent* e = b_my[j].event(m);
    delete m;
    if (e == NULL) return;   // an attach
    const int iter = (int)e->tag;
    if (iter != b_steps)
      CkAbort("[chantest] element %d: channel %d took step %d's put during step %d\n", thisIndex, j, iter, b_steps);
    int bad = -1; double got = 0.0;
    const double want = valueOf(iter, peer);
    if (!container.verifyAt(b_bufs[j], want, bad, got))
      CkAbort("[chantest] element %d on PE %d: step %d, channel %d wrong at index %d: expected %.1f, got %.1f "
              "(a copy that did not wait for the producing kernel)\n",
              thisIndex, CkMyPe(), iter, j, bad, want, got);
    b_my[j].release();
    if (++b_recv < batch_puts) return;
    b_recv = 0;
    b_steps++;
    int migrated = 0;
    contribute(sizeof(int), &migrated, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, iterDone), main_proxy));
  }

  // -H, -Z, -Y, -B, -K, -G: element 1's puts.
  void scriptPut(int tag, int bytes) {
    container.fill(valueOf(tag, thisIndex));
    CkPut(peer_ch, container.d_local_data, (size_t)bytes,
          CkPutOpts().stream(container.stream).done(CkCallback(CkIndex_Elem::sent(), thisProxy[thisIndex])).tag(tag));
    if (script_mode == 'G' && tag == 4) {
      main_proxy.scriptEvent(EV_PUT4, peer_ch.putQueued() ? 1 : 0);
      g_put4_made.store(1, std::memory_order_release);   // ends element 0's spin
    }
  }
  void scriptMigrate() { migrateMe(1 - CkMyPe()); }
  // -G, element 1: report, then spin until element 0, on the other PE of the
  // process, keeps put 3's note; put 3's DONE and the request for put 4 are
  // then both queued here.
  void scriptSpin() {
    if (script_mode == 'G' && thisProxy[peer].ckLocal() != NULL)
      CkAbort("[chantest] FAIL: -G: element 0 is on PE %d with element 1, whose PE must handle put %d's DONE while "
              "element 0 waits\n", CkMyPe(), kStagedTag);
    main_proxy.scriptEvent(EV_SPINNING, 0);
    while (!g_staged_kept.load(std::memory_order_acquire)) {}
  }
  // -K, element 1: the resolve goes to element 0; the migration waits for the
  // answer (attach() holds the element).
  void scriptAttachMigrate() {
    peer_ch.attach();
    k_leaving = true;
    migrateMe(1 - CkMyPe());
  }
  // The unseenBytes() code that EV_MIGRATED carries.
  int scriptUnseen() const {
    const size_t u = my_ch.unseenBytes();
    return u == SIZE_MAX ? -1 : (int)u;
  }
  // Element 0's notes. Put kHeldTag's is kept, not taken (with -G, put
  // kStagedTag's too); any other note is taken, checked and released. A note
  // arriving while one is kept means its put was written into the buffer
  // before the kept one was released.
  void scriptArrived(CkDataMsg* m) {
    CkChannelEvent raw;
    memset(&raw, 0, sizeof(raw));
    if (m->getLength() >= (int)sizeof(raw)) memcpy(&raw, m->getData(), sizeof(raw));
    if (raw.kind != CkChannelEvent::DATA) {   // an attach or an announce, handled by the runtime
      my_ch.event(m);
      delete m;
      return;
    }
    if (holding) {
      int bad = -1; double got = 0.0;
      if (held_bytes == 0) {
        const bool landed = container.verify(valueOf((int)raw.tag, peer), bad, got);
        CkAbort("[chantest] FAIL: -%c: element 0 received put %llu's note while put %d, not taken, was in its buffer "
                "(put %d has no bytes; the buffer %s put %llu's)\n", script_mode, (unsigned long long)raw.seq,
                held_tag, held_tag, landed ? "now holds" : "does not hold", (unsigned long long)raw.seq);
      }
      const bool intact = container.verify(valueOf(held_tag, peer), bad, got);
      CkAbort("[chantest] FAIL: -%c: element 0 received put %llu's note while put %d, not taken, was in its buffer "
              "(the buffer now %s: index %d holds %.1f, put %d wrote %.1f)\n", script_mode,
              (unsigned long long)raw.seq, held_tag, intact ? "still holds it" : "was written over", bad, got,
              held_tag, valueOf(held_tag, peer));
    }
    const int tag = (int)raw.tag;
    if ((tag == kHeldTag && !held_taken) || (script_mode == 'G' && tag == kStagedTag)) {
      held_note.assign((const char*)m->getData(), (const char*)m->getData() + m->getLength());
      holding = true;
      held_tag = tag;
      held_bytes = (int)raw.bytes;
      delete m;
      main_proxy.scriptEvent(EV_HELD, tag);
      if (script_mode == 'G' && tag == kStagedTag) scriptStagedKept();
      return;
    }
    scriptTake(m);
  }
  // -G, element 0, inside the release of put 2 (the note came inline): put 3's
  // DONE is queued on element 1's PE, put 2's credit is not sent yet. The
  // request for put 4 is queued there behind the DONE; element 1's spin ends;
  // this waits until put 4 is made, and the release then sends the credit.
  void scriptStagedKept() {
    if (!g_releasing)
      CkAbort("[chantest] FAIL: -G: put %d's note reached element 0 outside the release of put %d: put %d was not "
              "read at that release, so the run did not reach the case -G is for\n", kStagedTag, kHeldTag, kStagedTag);
    thisProxy[peer].scriptPut(4, (int)(sizeof(double) * block_size));
    g_staged_kept.store(1, std::memory_order_release);
    while (!g_put4_made.load(std::memory_order_acquire)) {}
  }
  void scriptTakeHeld() {
    if (!holding) CkAbort("[chantest] FAIL: -%c: element 0 holds no note to take\n", script_mode);
    CkDataMsg* m = CkDataMsg::buildNew((int)held_note.size(), held_note.data());
    held_note.clear();
    holding = false;
    held_taken = true;
    scriptTake(m);
  }
  void scriptTake(CkDataMsg* m) {
    const CkChannelEvent* e = my_ch.event(m);
    delete m;
    if (e == NULL) CkAbort("[chantest] FAIL: -%c: a data note gave no event\n", script_mode);
    const int tag = (int)e->tag;
    if (e->bytes > 0) {
      int bad = -1; double got = 0.0;
      if (!container.verify(valueOf(tag, peer), bad, got))
        CkAbort("[chantest] FAIL: -%c: element 0 on PE %d: put %d (%zu bytes) wrong at index %d: expected %.1f, got %.1f\n",
                script_mode, CkMyPe(), tag, e->bytes, bad, valueOf(tag, peer), got);
    }
    g_releasing = (script_mode == 'G' && tag == kHeldTag);
    my_ch.release();
    g_releasing = false;
    main_proxy.scriptEvent(EV_TAKEN, tag);
  }

  // -L, -A: element 0 stays on its PE at the first quiet step.
  void pin() {
    setMigratable(false);
    main_proxy.pinned();
  }
  // -L, -A, after the first step: element 1 migrated to PE 0 and closed this
  // copy of its channel. -L attaches; -A puts, staged.
  void probe() {
    setMigratable(true);
    if (peer_ch.isAttached()) CkAbort("[chantest] FAIL: -%c: element 0's copy is still attached\n", quiet_mode);
    if (quiet_mode == 'L') {
      peer_ch.attach();
      return;
    }
    container.fill(valueOf(1, thisIndex));
    CkPut(peer_ch, container.d_local_data, sizeof(double) * block_size, CkPutOpts().stream(container.stream).tag(1));
  }

  // Swap with the peer's PE. Nothing after the call: the element may already be
  // packed when it returns, or the move is deferred until its channels' senders
  // have acknowledged the closing.
  void doLB() { migrateMe(1 - CkMyPe()); }

  void runAsync() { putNext(); }
  void putNext() {
    n_put++;
    container.fill(valueOf(n_put, thisIndex));
    CkPut(peer_ch, container.d_local_data, sizeof(double) * block_size,
          CkPutOpts().stream(container.stream).done(CkCallback(CkIndex_Elem::sent(), thisProxy[thisIndex])).tag(n_put));
  }
  // The source of the previous put is done: the next put may refill it.
  void sent() {
    n_done++;
    if (script_mode) { main_proxy.scriptEvent(EV_SENT, n_done); return; }
    if (n_put < n_iters) putNext();
    else checkDone();
  }
  void checkDone() {
    if (finished || owed_to != -1 || n_done < n_iters || n_recv < n_iters) return;
    finished = true;
    contribute(sizeof(int), &moves, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, asyncDone), main_proxy));
  }

  // -E: element 0's channel call inside the quiet step, in ckJustMigrated on
  // its new PE: my_ch is reopened (its pup), and peer_ch is element 1's channel.
  void quietCall() {
    switch (quiet_call) {
      case 'r': my_ch.release(); break;
      case 'p':
        CkPut(peer_ch, container.d_local_data, sizeof(double) * block_size, CkPutOpts().stream(container.stream));
        break;
      case 'a': peer_ch.attach(); break;
      case 'd': my_ch.destroy(CkCallback(CkCallback::ignore)); break;
      case 'n': {
        int dev = 0;
        hapiCheck(hapiGetDevice(&dev));
        CkChannel c(container.d_remote_data, sizeof(double) * block_size, CkMem::Device, dev,
                    CkCallback(CkCallback::ignore));
        break;
      }
      case 'x': {
        // The copy takes the ownership over (my_ch is left holding nothing);
        // its destructor then tears the live channel down, as destroy() would.
        CkChannel gone(my_ch);
        break;
      }
    }
  }

  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    if (quiet_mode) {   // counted at the next arrival (home_pe)
      if (!inQuietStep()) CkAbort("[chantest] FAIL: -%c: element %d migrated outside a quiet step\n", quiet_mode, thisIndex);
      if (quiet_mode != 'E' || thisIndex != 0) return;
#if CMK_ERROR_CHECKING
      quietCall();
      CkAbort("[chantest] FAIL: -E -C %c: %s during the quiet step did not abort\n", quiet_call,
              quietCallName(quiet_call));
#else
      CkAbort("[chantest] -E skipped (no error checking): %s: called on PE %d during a quiet step [combo M147]\n",
              quietCallName(quiet_call), CkMyPe());
#endif
    }
    int migrated = (home_pe != CkMyPe()) ? 1 : 0;
    home_pe = CkMyPe();
    if (script_mode) { main_proxy.scriptEvent(EV_MIGRATED, scriptUnseen()); return; }
    if (async_moves) {
      moves += migrated;
      if (CkMyPe() == owed_to) owed_to = -1;
      checkDone();
      return;
    }
    contribute(sizeof(int), &migrated, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, lbDone), main_proxy));
  }
};

// -D: quiescence after the assignment that did not abort and element 0's
// migrateMe: where element 0 is.
void Main::dropQuiet() {
  Elem* e = elem_proxy[0].ckLocal();
  if (e)
    CkAbort("[chantest] FAIL: -D: the assignment over a sender's copy with a put not done did not abort, and at "
            "quiescence element 0 is still on PE %d with %d migration hold(s) and its move to PE %d waiting\n",
            CkMyPe(), e->holdCount(), e->pendingTo());
  CkAbort("[chantest] FAIL: -D: the assignment over a sender's copy with a put not done did not abort; element 0 "
          "migrated\n");
}

// -L, -A: PE 0's branch holds back the first lookup (-L) or announce (-A) that
// reaches element 1 there, and hands it on as PE 0's next quiet step starts
// (the handler override as in tests/charm++/persistent/region_quiet.C).
class QuietProbe : public CBase_QuietProbe {
  envelope* kept = nullptr;
  bool holding = false, handed = false;

  static bool toHold(envelope*& env) {
    if (env->getMsgtype() != ForArrayEltMsg ||
        env->getEpIdx() != CkIndex_ArrayElement::idx_ckDeviceChannelControl_CkMessage() ||
        !(env->getArrayMgr() == (CkGroupID)elem_proxy.ckGetArrayID()))
      return false;
    CkUnpackMessage(&env);
    const CkDataMsg* m = (const CkDataMsg*)EnvToUsr(env);
    CkChannelEvent ev;
    memcpy(&ev, m->getData(), sizeof(ev));
    return ev.kind == (quiet_mode == 'L' ? CkChannelEvent::RESOLVE : CkChannelEvent::ANNOUNCE);
  }
  static void holdHandler(void* msg, void* ck) {
    QuietProbe* q = probe_proxy.ckLocalBranch();
    envelope* env = (envelope*)msg;
    if (q->holding && toHold(env)) {
      q->holding = false;
      q->kept = env;
      main_proxy.held();
    } else {
      _processHandler(env, (CkCoreState*)ck);
    }
  }

public:
  QuietProbe() {
    if (CkMyPe() != 0 || (quiet_mode != 'L' && quiet_mode != 'A')) return;
    thisProxy[0].install();   // after startup, which sets the handler again
    CkSyncBarrier::object()->addBeginReceiver([this] { handOn(); });
  }
  void install() { CmiNumberHandlerEx(_charmHandlerIdx, holdHandler, CkpvAccess(_coreState)); }
  // After the first step: element 1 is here, and element 0 may go on.
  void arm() {
    if (elem_proxy[1].ckLocal() == nullptr)
      CkAbort("[chantest] FAIL: -%c: element 1 is not on PE 0 after the first quiet step (run with +balancer "
              "RotateLB)\n", quiet_mode);
    holding = true;
    elem_proxy[0].probe();
  }
  bool handedInStep() const { return handed; }
  void handOn() {
    if (kept == nullptr) return;
    envelope* env = kept;
    kept = nullptr;
    handed = inQuietStep();
#if !CMK_ERROR_CHECKING
    if (quiet_mode == 'A')
      CkAbort("[chantest] -A skipped (no error checking): CkPut: a put reached PE %d during a quiet step [combo M147]: "
              "the put was still in flight at CkStartQuietStep\n", CkMyPe());
#endif
    _processHandler(env, CkpvAccess(_coreState));
    if (quiet_mode == 'A') CkAbort("[chantest] FAIL: -A: the announce handed on inside the quiet step did not abort\n");
  }
};

void Main::quietDone() {
  q_steps++;
  if (quiet_mode == 'E')
    CkAbort("[chantest] FAIL: -E -C %c: the quiet step ended without the abort of %s\n", quiet_call,
            quietCallName(quiet_call));
  if (quiet_mode == 'Q' || (quiet_mode == 'L' && q_steps == 2)) {
    if (quiet_mode == 'L' && !probe_proxy.ckLocalBranch()->handedInStep())
      CkAbort("[chantest] FAIL: -L: the held lookup was not handed on inside PE 0's quiet step\n");
    startStep();
    return;
  }
  if (q_steps != 1) CkAbort("[chantest] FAIL: -%c: quiet step %d ended\n", quiet_mode, q_steps);
  // after the first step: PE 0 arms its hold, then element 0 attaches or puts
  probe_proxy[0].arm();
}

// -d: keeps its PE's scheduler queue deep. One message per filler is in the
// queue at any time, each spinning fill_us microseconds.
class Filler : public CBase_Filler {
public:
  Filler() {}
  Filler(CkMigrateMessage* m) {}
  void work() {
    const double until = CkWallTimer() + 1e-6 * fill_us;
    while (CkWallTimer() < until) {}
    if (!fill_stop.load(std::memory_order_relaxed)) thisProxy[thisIndex].work();
  }
  void stop() { fill_stop.store(1, std::memory_order_relaxed); }
};

// -n, -o: holds the sender's copy of element 1's channel for the whole process.
class NgSender : public CBase_NgSender {
  CkChannel ch;
  double* d_src = nullptr;
  hapiStream_t stream = nullptr;

public:
  NgSender() {}
  void take(CkChannel c) {
    ch = c;
    kick_proxy[0].put();
  }
  // Called on the PE that runs Kick::put. The source is made on the first
  // caller's PE (PE 0); the put from PE 1 must abort before it touches it.
  void putHere() {
    if (d_src == nullptr) {
      hapiCheck(hapiMalloc((void**)&d_src, sizeof(double) * block_size));
      hapiCheck(hapiStreamCreate(&stream));
      invokeFillKernel(d_src, block_size, Elem::valueOf(0, 0), stream);
    }
    CkPrintf("[chantest] %s: put from PE %d\n", ng_assign ? "-o" : "-n", CkMyPe());
    CkPut(ch, d_src, sizeof(double) * block_size, CkPutOpts().stream(stream).tag(0));
  }
  // -o: on PE 1, after PE 0's put bound the copy; must abort.
  void assignHere() {
    CkPrintf("[chantest] -o: assignment over the copy on PE %d\n", CkMyPe());
    ch = CkChannel();
  }
};

// -n, -o: runs the nodegroup's put on PE 0, then its put (-n) or the
// assignment over its copy (-o) on PE 1.
class Kick : public CBase_Kick {
public:
  Kick() {}
  void put() {
    NgSender* ng = ng_proxy.ckLocalBranch();
    if (CkMyPe() == 0) {
      ng->putHere();
      thisProxy[1].put();
      return;
    }
    if (ng_assign) ng->assignHere();
    else ng->putHere();
    CkAbort("[chantest] FAIL: %s on a second PE through a nodegroup's channel did not abort\n",
            ng_assign ? "an assignment over the copy" : "a put");
  }
};

#include "chantest.def.h"
