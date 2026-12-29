// No object may be created in a pup method or a migration constructor
// [combo P77], in any run.
//
//   ./create_in_pup +p2 [-at SITE -make KIND]
//       An element moves to PE 1, then Main writes a disk checkpoint to
//       create.log and exits.
//   ./create_in_pup +p2 +restart create.log [-at SITE -make KIND]
//
// SITE is where the program creates one more object, and the run must abort
// there: elemctor, elempup, groupctor, grouppup, nodector, nodepup, charepup,
// mainctor or mainpup (ctor: the migration constructor). Also justmigrated
// (ckJustMigrated), where only a restart must abort. KIND: chare, group,
// nodegroup, array, asyncarray or element. Without the options the runs must pass. That a
// mainchare's migration constructor may create a singleton chare is tested by
// ckpt_singleton.

#include <cstring>
#include "create_in_pup.decl.h"

/*readonly*/ CProxy_Main mainProxy;

// The argument that follows option, or "".
static const char *argOf(const char *option) {
  char **argv = CkGetArgv();
  for (int i = 1; argv[i] != nullptr && argv[i + 1] != nullptr; i++)
    if (!strcmp(argv[i], option)) return argv[i + 1];
  return "";
}

static void createAt(const char *site, const CProxy_E *elements = nullptr) {
  if (strcmp(argOf("-at"), site)) return;
  const char *kind = argOf("-make");
  if (!strcmp(kind, "chare")) CProxy_Single::ckNew();
  else if (!strcmp(kind, "group")) CProxy_G::ckNew();
  else if (!strcmp(kind, "nodegroup")) CProxy_N::ckNew();
  else if (!strcmp(kind, "array")) CProxy_E::ckNew(2);
  else if (!strcmp(kind, "asyncarray"))
    CProxy_E::ckNew(CkArrayOptions(2), CkCallback(CkCallback::ignore));
  else if (!strcmp(kind, "element") && elements != nullptr) (*elements)[100].insert();
  else CkAbort("create_in_pup: cannot create \"%s\" at %s\n", kind, site);
  CkPrintf("create_in_pup: created a %s at %s\n", kind, site);
}

class Main : public CBase_Main {
  CProxy_E elements;

 public:
  Main(CkArgMsg *m) {
    delete m;
    CkEnforce(CkNumPes() > 1);
    mainProxy = thisProxy;
    CProxy_Single::ckNew(0);
    CProxy_G::ckNew();
    CProxy_N::ckNew();
    elements = CProxy_E::ckNew(2);
    CkStartQD(CkCallback(CkIndex_Main::migrate(), thisProxy));
  }
  Main(CkMigrateMessage *m) : CBase_Main(m) { createAt("mainctor"); }
  void pup(PUP::er &p) {
    p | elements;
    createAt("mainpup");
  }
  void migrate() {
    elements[0].move();
    CkStartQD(CkCallback(CkIndex_Main::done(), thisProxy));
  }
  void done() { CkStartCheckpoint("create.log", CkCallback(CkIndex_Main::checkpointed(), thisProxy)); }
  void checkpointed() {
    CkPrintf("create_in_pup: PASS\n");
    CkExit();
  }
};

class Single : public CBase_Single {
 public:
  Single() {}
  Single(CkMigrateMessage *m) : CBase_Single(m) {}
  void pup(PUP::er &) { createAt("charepup"); }
};

class G : public CBase_G {
 public:
  G() {}
  G(CkMigrateMessage *m) : CBase_G(m) { createAt("groupctor"); }
  void pup(PUP::er &) { createAt("grouppup"); }
};

class N : public CBase_N {
 public:
  N() {}
  N(CkMigrateMessage *m) : CBase_N(m) { createAt("nodector"); }
  void pup(PUP::er &) { createAt("nodepup"); }
};

class E : public CBase_E {
 public:
  E() {}
  E(CkMigrateMessage *m) : CBase_E(m) { createAt("elemctor"); }
  void pup(PUP::er &) { createAt("elempup", &thisProxy); }
  void ckJustMigrated() {
    CBase_E::ckJustMigrated();
    createAt("justmigrated");
  }
  void move() { migrateMe(1); }
};

#include "create_in_pup.def.h"
