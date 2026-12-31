// An initproc or initnode routine that creates an object must abort and say so.
//
//   ./create_in_init +pN <where> <kind>
//     where: proc or node; kind: plain, witharg, group,
//     nodegroup or array
//   ./create_in_init +pN        creates them in the mainchare: must pass
#include "create_in_init.decl.h"
#include <cstring>

struct Plain : public CBase_Plain { Plain() { delete this; } };
struct WithArg : public CBase_WithArg { WithArg(int) { delete this; } };
struct Grp : public CBase_Grp { Grp() {} };
struct NodeGrp : public CBase_NodeGrp { NodeGrp() {} };
struct Arr : public CBase_Arr {
  Arr() {}
  Arr(CkMigrateMessage *) {}
};

static void create(const char *kind) {
  if (!strcmp(kind, "plain")) CProxy_Plain::ckNew();
  if (!strcmp(kind, "witharg")) CProxy_WithArg::ckNew(1);
  if (!strcmp(kind, "group")) CProxy_Grp::ckNew();
  if (!strcmp(kind, "nodegroup")) CProxy_NodeGrp::ckNew();
  if (!strcmp(kind, "array")) CProxy_Arr::ckNew(2);
}

static void createIf(const char *where) {
  char **argv = CkGetArgv();
  for (int i = 1; CkMyPe() == 0 && argv[i] != nullptr && argv[i + 1] != nullptr; i++)
    if (!strcmp(argv[i], where)) create(argv[i + 1]);
}
void early() { createIf("proc"); }
void earlyNode() { createIf("node"); }

struct Main : public CBase_Main {
  Main(CkArgMsg *m) {
    if (m->argc > 1) CkAbort("create_in_init: the creation did not abort\n");
    delete m;
    for (const char *kind : {"plain", "witharg", "group", "nodegroup", "array"}) create(kind);
    CkStartQD(CkCallback(CkCallback::ckExit));
  }
};

#include "create_in_init.def.h"
