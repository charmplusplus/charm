// +gpumap none with devices selected by the program.
//
// The program selects each PE's device the way ChaNGa does: in a group
// constructor, hapiSetDevice((CmiMyNode() + shift) % devices), so all PEs of a
// process use one device and, with two or more devices, some process (or,
// with -shift, a one-process run) uses a device other than 0. Each PE then
// creates a stream on its device and runs -r rounds of a host-to-device and a
// device-to-host copy with a hapiAddCallback, checking the bytes that came
// back.
//
// The program checks that hapiMyDevice() names the selected device, and that a
// run with two or more devices put some PE on a device other than 0. The
// Makefile's test target checks the run's output: no "completion by event
// query" note and, where the runtime detects completions by pinned flags,
// +gpucompletionstats lines with no completion by event query.
//
// -cross makes another device current on each PE after its stream is created:
// the first hapiAddCallback must abort, since the stream's device is no longer
// the thread's current one (the Makefile expects the abort's message).
//
// Flags: -shift <s, default 0>   -r <rounds per PE, default 64>   -cross

#include "gpumapnone.decl.h"
#include "hapi.h"

#include <cstdlib>
#include <cstring>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int deviceShift;
/*readonly*/ int nRounds;
/*readonly*/ int crossDevice;

enum { V_PES = 0, V_NONZERO, V_ERRORS, V_CALLBACKS, V_DEVICES, V_WIDTH };

class Main : public CBase_Main {
 public:
  Main(CkArgMsg* m) {
    deviceShift = 0;
    nRounds = 64;
    crossDevice = 0;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-shift") && i + 1 < m->argc) deviceShift = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-r") && i + 1 < m->argc) nRounds = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-cross")) crossDevice = 1;
    }
    delete m;
    if (crossDevice) {
      int devices = 0;
      hapiCheck(hapiGetDeviceCount(&devices));
      if (devices < 2) {
        CkPrintf("gpumapnone: -cross needs two devices, not run\n");
        CkExit();
        return;
      }
    }
    mainProxy = thisProxy;
    CProxy_DeviceSelect sel = CProxy_DeviceSelect::ckNew();
    sel.run();
  }

  void done(int n, int v[]) {
    CkEnforce(n == V_WIDTH);
    const int devices = v[V_DEVICES] / v[V_PES];
    if (v[V_ERRORS] != 0 || (devices > 1 && v[V_NONZERO] == 0)) {
      CkPrintf("gpumapnone FAIL: %d PEs, %d errors, %d PEs on a device other than 0 of %d devices\n",
               v[V_PES], v[V_ERRORS], v[V_NONZERO], devices);
      CkExit(1);
    }
    CkPrintf("gpumapnone PASS: %d PEs, %d on a device other than 0 of %d devices, %d callbacks%s\n",
             v[V_PES], v[V_NONZERO], devices, v[V_CALLBACKS],
             devices > 1 ? "" : " (one device: the case of a device other than 0 did not run)");
    CkExit();
  }
};

class DeviceSelect : public CBase_DeviceSelect {
  static const int kElems = 1024;
  int devices, device, round, errors;
  hapiStream_t stream;
  unsigned int* hostIn;
  unsigned int* hostOut;
  unsigned int* dev;

 public:
  DeviceSelect() : devices(0), device(0), round(0), errors(0), hostIn(NULL), hostOut(NULL), dev(NULL) {
    hapiCheck(hapiGetDeviceCount(&devices));
    CkEnforce(devices > 0);
    device = (CmiMyNode() + deviceShift) % devices;
    hapiCheck(hapiSetDevice(device));
  }

  void run() {
    // The device HAPI reports for this PE is the selected one.
    if ((int)(hapiMyDevice() & 0xffffffffu) != device) {
      CkPrintf("[%d] hapiMyDevice() names device %d, the program selected %d\n", CkMyPe(),
               (int)(hapiMyDevice() & 0xffffffffu), device);
      errors++;
    }
    const size_t bytes = kElems * sizeof(unsigned int);
    hapiCheck(hapiStreamCreateWithFlags(&stream, hapiStreamNonBlocking));
    hapiCheck(hapiMallocHost(&hostIn, bytes));
    hapiCheck(hapiMallocHost(&hostOut, bytes));
    hapiCheck(hapiMalloc((void**)&dev, bytes));
    if (crossDevice) hapiCheck(hapiSetDevice((device + 1) % devices));
    issue();
  }

  static unsigned int value(int pe, int round, int i) {
    return (unsigned int)pe * 1000003u + (unsigned int)round * 4099u + (unsigned int)i;
  }

  void issue() {
    const size_t bytes = kElems * sizeof(unsigned int);
    for (int i = 0; i < kElems; i++) {
      hostIn[i] = value(CkMyPe(), round, i);
      hostOut[i] = 0xdeadbeefu;
    }
    hapiCheck(hapiMemcpyAsync(dev, hostIn, bytes, hapiMemcpyHostToDevice, stream));
    hapiCheck(hapiMemcpyAsync(hostOut, dev, bytes, hapiMemcpyDeviceToHost, stream));
    hapiAddCallback(stream, CkCallback(CkIndex_DeviceSelect::roundDone(), thisProxy[CkMyPe()]));
  }

  void roundDone() {
    for (int i = 0; i < kElems; i++)
      if (hostOut[i] != value(CkMyPe(), round, i)) {
        errors++;
        break;
      }
    if (++round < nRounds) {
      issue();
      return;
    }
    hapiCheck(hapiFree(dev));
    hapiCheck(hapiFreeHost(hostIn));
    hapiCheck(hapiFreeHost(hostOut));
    hapiCheck(hapiStreamDestroy(stream));
    int v[V_WIDTH];
    v[V_PES] = 1;
    v[V_NONZERO] = device != 0;
    v[V_ERRORS] = errors;
    v[V_CALLBACKS] = round;
    v[V_DEVICES] = devices;
    contribute(sizeof(v), v, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

#include "gpumapnone.def.h"
