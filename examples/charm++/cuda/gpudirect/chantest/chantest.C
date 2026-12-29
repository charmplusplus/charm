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
// Run with 2 PEs: +p2 in one process (copies on the device), or two processes
// on one host (copies through the IPC mapping), or two hosts (the receiver
// reads with RDMA).
#include <atomic>
#include <cstring>
#include <vector>
#include "chantest.decl.h"
#include "hapi.h"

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
    int c;
    while ((c = getopt(m->argc, m->argv, "s:i:lp:aqw:xrecd:u:nob:S")) != -1) {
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
        default: CkAbort("usage: chantest [-s block] [-i iters] [-l] [-p lb_period] [-a] [-q] [-w secs] [-x] [-r] [-e] [-c] "
                         "[-d fillers] [-u us] [-n] [-o] [-b puts [-S]]");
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
    if (!async_moves && told != 2) CkAbort("[chantest] FAIL: after both destroys, %d of 2 senders were told\n", told);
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
    if (iter >= n_iters) {
      if (lb_test && migrations == 0) CkAbort("[chantest] FAIL: -l given, but no element migrated");
      snprintf(pass_line, sizeof(pass_line), "[chantest] PASS: %d iterations verified%s, %d element migrations, %.3f s",
               n_iters,
               qd_steps ? " (each ended by quiescence)"
               : batch_puts ? (batch_on_stream ? " (-b -S: puts on the producing stream)" : " (-b: puts with no stream)")
               : "",
               migrations, CkWallTimer() - start_time);
      finish();
      return;
    }
    if (lb_test && (iter % lb_period) == 0) elem_proxy.doLB();
    else if (batch_puts) CkStartQD(CkCallback(CkIndex_Main::quietThenStep(), thisProxy));
    else startStep();
  }

  void lbDone(int migrated) {
    migrations += migrated;
    startStep();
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
  int peer;
  int home_pe;   // the PE this element was on at the last step: counts migrations
  // -a: puts issued, source-dones seen, puts received, moves made
  int n_put = 0, n_done = 0, n_recv = 0, moves = 0;
  bool finished = false;
  int owed_to = -1;    // -a: the PE the last migrateMe named, until the element lands there

public:
  Elem() {
    peer = 1 - thisIndex;
    home_pe = CkMyPe();
    container.init();
  }

  Elem(CkMigrateMessage* m) {}

  void pup(PUP::er& p) {
    p|peer;
    p|home_pe;
    p|n_put; p|n_done; p|n_recv; p|moves; p|finished; p|owed_to;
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
    my_ch = CkChannel(container.d_remote_data, sizeof(double) * block_size, CkMem::Device, dev,
                      CkCallback(CkIndex_Elem::arrived(NULL), thisProxy[thisIndex]));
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
    CkPut(sendCh(), container.d_local_data, sizeof(double) * block_size,
          CkPutOpts().stream(container.stream).tag(iter));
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
  }
  void destroyed() {
    if (batch_puts) {
      if (++b_destroyed < batch_puts) return;
      for (double* d : b_bufs) hapiCheck(hapiFree(d));
      b_bufs.clear();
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
    const CkChannelEvent* e = my_ch.event(m);
    delete m;
    if (e == NULL) return;   // an attach or an announce, handled by the runtime
    int bad = -1; double got = 0.0;
    const int iter = (int)e->tag;
    const double want = valueOf(iter, peer);
    // -x: both senders write this buffer, so its contents say nothing; the
    // runtime must abort at the second sender's resolve.
    if (!two_senders && !container.verify(want, bad, got)) {
      CkAbort("[chantest] element %d on PE %d: iteration %d put %llu (%zu bytes) wrong at index %d: expected %.1f, got %.1f\n",
              thisIndex, CkMyPe(), iter, (unsigned long long)e->seq, e->bytes, bad, want, got);
    }
    if (ng_sender) { my_ch.release(); return; }   // -n: the run ends in the second put's abort
    if (hold_secs > 0 && thisIndex == 0 && n_recv == 0 && !async_moves)
      CcdCallFnAfter(releaseLater, (void*)(intptr_t)thisIndex, 1000.0 * hold_secs);
    else
      my_ch.release();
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
    if (n_put < n_iters) putNext();
    else checkDone();
  }
  void checkDone() {
    if (finished || owed_to != -1 || n_done < n_iters || n_recv < n_iters) return;
    finished = true;
    contribute(sizeof(int), &moves, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, asyncDone), main_proxy));
  }

  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    int migrated = (home_pe != CkMyPe()) ? 1 : 0;
    home_pe = CkMyPe();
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
