/* region_errors: misuse that must abort (Details 7). Each mode is run alone,
 * with 2 PEs in one process, and must exit nonzero with its message (see the
 * Makefile). Element 0 owns a region of two pieces and a counter of 1;
 * element 1 is its origin unless the mode says otherwise. Elements 0 and 1 are
 * on PE 0.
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
 *   device          a region of device memory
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
 *
 * A target used by another object than its origin, migrations with live
 * regions, chare and nodegroup origins: region_basic, region_teardown and
 * region_sdag.
 */
#include "region_errors.decl.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int mode;
/*readonly*/ CProxy_O oProxy;
/*readonly*/ CProxy_Helper helperProxy;

enum Mode { PAST_PIECE, PAST_OFFSET, GET_PAST, NO_REGION, NO_COUNTER, TWO_OBJECTS, AFTER_DESTROY, REARM_EARLY,
            REARM_AUTO, DESTROYED_USE, DESTROY_TWICE, DEVICE, LOCAL_AND_DONE, NOT_SIMPLE, BAD_ACTION, WRONG_OBJECT,
            VALUE_DESTROYED, AFTER_OWNER_ARRAY, HELPER_PE, NMODES };
static const char* modeNames[NMODES] = {"past_piece",  "past_offset",   "get_past",      "no_region",
                                        "no_counter",  "two_objects",   "after_destroy", "rearm_early",
                                        "rearm_auto",  "destroyed_use", "destroy_twice", "device",
                                        "local_and_done", "not_simple", "bad_action",    "wrong_object",
                                        "value_destroyed", "after_owner_array", "helper_pe"};
static const size_t B = 1000;

class Main : public CBase_Main {
  CProxy_E e;

public:
  Main(CkArgMsg* m) {
    mode = -1;
    for (int k = 0; k < NMODES; k++)
      if (m->argc > 1 && !strcmp(m->argv[1], modeNames[k])) mode = k;
    if (mode < 0) CkAbort("region_errors: give a mode\n");
    delete m;
    mainProxy = thisProxy;
    helperProxy = CProxy_Helper::ckNew();
    oProxy = CProxy_O::ckNew();
    oProxy[0].insert(0);
    oProxy.doneInserting();
    e = CProxy_E::ckNew();
    e[0].insert(0);
    e[1].insert(0);
    e.doneInserting();
    e[0].run();
  }
  void done() { CkAbort("region_errors: %s did not abort\n", modeNames[mode]); }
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
  O() : src(B, 1) {}
  void takeTarget(CkTarget t) {
    tgt = t;
    CkPut(tgt, src.data(), src.size());
  }
  void putAgain() {
    CkPut(tgt, src.data(), src.size());
    mainProxy.done();
  }
};

// helper_pe: another PE's thread, using the origin's registered target
class Helper : public CBase_Helper {
public:
  Helper() {}
  void putThrough(CmiUInt8 target, CmiUInt8 src) {
    CkPut(*(const CkTarget*)(uintptr_t)target, (const void*)(uintptr_t)src, B);
    mainProxy.done();
  }
};

class E : public CBase_E {
  std::vector<char> buf, src, dst;
  CkRegion reg;
  CkCounter ctr, local;
  CkTarget tgt;
  int destroys = 0;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }

public:
  E() : buf(2 * B, 0), src(2 * B, 1), dst(2 * B, 0) {}

  // element 0
  void run() {
    reg = CkRegion(buf.data(), 2 * B);
    reg.addPiece(0, B);
    reg.addPiece(B, B);
    ctr = CkCounter(1, cbOf(CkIndex_E::action(NULL)), mode == REARM_AUTO ? CkCounter::AutoRearm : 0);
    switch (mode) {
      case NO_REGION:
        thisProxy[1].takeTarget(ctr.target(thisProxy[1]));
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
      default:
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
    }
  }

  // element 1
  void takeTarget(CkTarget t) {
    tgt = t;
    switch (mode) {
      case PAST_PIECE: CkPut(tgt, src.data(), B + 1); break;
      case PAST_OFFSET: CkPut(tgt, src.data(), B, CkPutOpts().offset(1)); break;
      case GET_PAST: CkGet(dst.data(), 2 * B, tgt); break;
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
        CkPut(tgt, src.data(), B);  // the owner destroys after this round's action
        break;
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
    if (mode != AFTER_DESTROY) mainProxy.done();
  }

  void action(CkDataMsg* m) {
    delete m;
    if (mode == AFTER_DESTROY || mode == AFTER_OWNER_ARRAY) {
      reg.destroy(cbOf(CkIndex_E::destroyed()));
      ctr.destroy(cbOf(CkIndex_E::destroyed()));
    }
  }
  void destroyed() {
    if (++destroys < 2) return;
    if (mode == AFTER_DESTROY) thisProxy[1].putAgain();
    if (mode == AFTER_OWNER_ARRAY) mainProxy.ownerDone();
  }
  void putAgain() {
    CkPut(tgt, src.data(), B);
    mainProxy.done();
  }
  void marshalled(int) {}
};

#include "region_errors.def.h"
