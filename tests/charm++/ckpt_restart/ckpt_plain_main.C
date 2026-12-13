// charm#4468: a message to a mainchare that a restart did not restore.
//
// Main is a plain mainchare (no [migratable], no migration constructor), so a
// disk checkpoint writes no state for it and +restart creates no Main object.
// The checkpoint callback still targets Main, so after a restart a message
// arrives for a mainchare that does not exist. The runtime must abort with a
// message that names the mainchare and says how to keep it. Before the fix
// the message was delivered through the uninitialized MainInfo::obj: a crash
// in the runtime, or this entry running with a garbage or null this.
//
//   ./ckpt_plain_main +p2                  writes the checkpoint to plain_main.log
//   ./ckpt_plain_main +p2 +restart plain_main.log   must abort with the message
#include "ckpt_plain_main.decl.h"
#include <cstdio>

static const int kMagic = 0x4468;

class Main : public CBase_Main {
  int magic = kMagic;
public:
  Main(CkArgMsg *m) {
    delete m;
    CkPrintf("ckpt_plain_main: writing a checkpoint to plain_main.log\n");
    CkStartCheckpoint("plain_main.log",
                      CkCallback(CkIndex_Main::checkpointed(), thisProxy));
  }

  void checkpointed() {
    // Reached after a restart only when the runtime delivers the callback
    // to a mainchare that was not restored: this is then not a Main.
    if (magic != kMagic) {
      CkPrintf("ckpt_plain_main: checkpointed() ran on a mainchare that the "
               "restart did not restore (this=%p, magic=%d)\n", (void *)this, magic);
      CkExit(2);
    }
    CkPrintf("ckpt_plain_main: checkpoint written\n");
    CkExit();
  }
};

#include "ckpt_plain_main.def.h"
