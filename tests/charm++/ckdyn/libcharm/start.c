/* Opens libcharm at run time, as a Python or Julia program does, and starts it
 * with a main chare that exits right after startup. With +balancer <name> the run fails if
 * the library does not register that balancer.
 *   start <libcharm> [runtime options] */
#include "ckdyn.h"
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

static void (*printf_)(const char *);
static void (*exit_)(int);
static void (*call_after)(void (*)(void *, double), void *, double);
static void (*register_class)(const CkDynClassDesc *, int *);

static void finish(void *arg, double now) { exit_(0); }

/* It does not exit here: the trace modes of a -g build end the program with
 * messages to their groups, which are not delivered before startup is over. */
static void main_chare(void *data, void **handle, const CkDynTarget *t, int argc, char **argv) {
  static int object;
  *handle = &object;
  printf_("libcharm start: the main chare ran\n");
  call_after(finish, NULL, 1.0);
}

static void register_classes(void *global) {
  static const CkDynEntryDesc entry = {"Main.main", 0, 0};
  static const CkDynClassDesc main_class = {"Main", CKDYN_MAINCHARE, 0, 1, &entry, NULL, NULL};
  int ep;
  register_class(&main_class, &ep);
}

static void *symbol(void *lib, const char *name) {
  void *p = dlsym(lib, name);
  if (!p) fprintf(stderr, "libcharm start: %s\n", dlerror());
  return p;
}

int main(int argc, char **argv) {
  CkDynHooks hooks;
  void (*init)(const CkDynHooks *);
  void (*start)(int, char **);
  void *lib = argc > 1 ? dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL) : NULL;
  if (!lib) {
    fprintf(stderr, "libcharm start: %s\n", argc > 1 ? dlerror() : "no library named");
    return 2;
  }
  *(void **)&init = symbol(lib, "CkDynInit");
  *(void **)&start = symbol(lib, "CkDynStart");
  *(void **)&printf_ = symbol(lib, "CkDynPrintf");
  *(void **)&exit_ = symbol(lib, "CkDynExit");
  *(void **)&call_after = symbol(lib, "CkDynCallAfter");
  *(void **)&register_class = symbol(lib, "CkDynRegisterClass");
  if (!init || !start || !printf_ || !exit_ || !call_after || !register_class) return 2;
  memset(&hooks, 0, sizeof hooks);
  hooks.version = CKDYN_API_VERSION;
  hooks.size = sizeof hooks;
  hooks.register_classes = register_classes;
  hooks.mainchare = main_chare;
  init(&hooks);
  argv[1] = argv[0];
  start(argc - 1, argv + 1); /* does not return */
  return 2;
}
