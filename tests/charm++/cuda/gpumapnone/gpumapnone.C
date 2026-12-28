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
// -switch moves each PE to the next device halfway through its rounds: it
// frees its buffer and stream, selects the device, and makes new ones there.
// Later completions must be detected on the new device (with event queries,
// an event of the earlier device cannot be recorded on the new stream), and
// hapiMyDevice() must name it. The Makefile runs it with -n large enough that
// a callback run before its copies finished fails the data check.
//
// Flags: -shift <s, default 0>   -r <rounds per PE, default 64>
//        -n <unsigned ints per copy, default 1024>   -cross   -switch

#include "gpumapnone.decl.h"
#include "hapi.h"

#include <cstdlib>
#include <cstring>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int deviceShift;
/*readonly*/ int nRounds;
/*readonly*/ int crossDevice;
/*readonly*/ int switchDevice;
/*readonly*/ int nElems;

enum { V_PES = 0, V_NONZERO, V_ERRORS, V_CALLBACKS, V_DEVICES, V_SWITCHED, V_WIDTH };

class Main : public CBase_Main {
 public:
  Main(CkArgMsg* m) {
    deviceShift = 0;
    nRounds = 64;
    crossDevice = 0;
    switchDevice = 0;
    nElems = 1024;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-shift") && i + 1 < m->argc) deviceShift = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-r") && i + 1 < m->argc) nRounds = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-n") && i + 1 < m->argc) nElems = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-cross")) crossDevice = 1;
      else if (!strcmp(m->argv[i], "-switch")) switchDevice = 1;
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
    // Under -switch with two or more devices every PE must have switched.
    const int wantSwitched = (switchDevice && devices > 1) ? v[V_PES] : 0;
    if (v[V_ERRORS] != 0 || (devices > 1 && v[V_NONZERO] == 0) || v[V_SWITCHED] != wantSwitched) {
      CkPrintf("gpumapnone FAIL: %d PEs, %d errors, %d PEs on a device other than 0 of %d devices, "
               "%d PEs switched device (expected %d)\n",
               v[V_PES], v[V_ERRORS], v[V_NONZERO], devices, v[V_SWITCHED], wantSwitched);
      CkExit(1);
    }
    CkPrintf("gpumapnone PASS: %d PEs, %d on a device other than 0 of %d devices, %d switched device, "
             "%d callbacks%s\n",
             v[V_PES], v[V_NONZERO], devices, v[V_SWITCHED], v[V_CALLBACKS],
             devices > 1 ? "" : " (one device: the case of a device other than 0 did not run)");
    CkExit();
  }
};

class DeviceSelect : public CBase_DeviceSelect {
  int devices, device, round, errors, switched;
  hapiStream_t stream;
  unsigned int* hostIn;
  unsigned int* hostOut;
  unsigned int* dev;

 public:
  DeviceSelect() : devices(0), device(0), round(0), errors(0), switched(0), hostIn(NULL), hostOut(NULL), dev(NULL) {
    hapiCheck(hapiGetDeviceCount(&devices));
    CkEnforce(devices > 0);
    // No mapping, so no PE represents a device
    if (hapiIsDeviceRep()) CkAbort("gpumapnone: hapiIsDeviceRep() is true under +gpumap none");
    device = (CmiMyNode() + deviceShift) % devices;
    hapiCheck(hapiSetDevice(device));
  }

  // The device HAPI reports for this PE is the selected one.
  void checkMyDevice() {
    if ((int)(hapiMyDevice() & 0xffffffffu) != device) {
      CkPrintf("[%d] hapiMyDevice() names device %d, the program selected %d\n", CkMyPe(),
               (int)(hapiMyDevice() & 0xffffffffu), device);
      errors++;
    }
  }

  // A stream and a buffer on the current device; closeDevice needs their
  // device current.
  void openDevice() {
    hapiCheck(hapiStreamCreateWithFlags(&stream, hapiStreamNonBlocking));
    hapiCheck(hapiMalloc((void**)&dev, (size_t)nElems * sizeof(unsigned int)));
  }
  void closeDevice() {
    hapiCheck(hapiFree(dev));
    hapiCheck(hapiStreamDestroy(stream));
  }

  void run() {
    checkMyDevice();
    const size_t bytes = (size_t)nElems * sizeof(unsigned int);
    hapiCheck(hapiMallocHost(&hostIn, bytes));
    hapiCheck(hapiMallocHost(&hostOut, bytes));
    openDevice();
    if (crossDevice) hapiCheck(hapiSetDevice((device + 1) % devices));
    issue();
  }

  static unsigned int value(int pe, int round, int i) {
    return (unsigned int)pe * 1000003u + (unsigned int)round * 4099u + (unsigned int)i;
  }

  void issue() {
    const size_t bytes = (size_t)nElems * sizeof(unsigned int);
    for (int i = 0; i < nElems; i++) {
      hostIn[i] = value(CkMyPe(), round, i);
      hostOut[i] = 0xdeadbeefu;
    }
    hapiCheck(hapiMemcpyAsync(dev, hostIn, bytes, hapiMemcpyHostToDevice, stream));
    hapiCheck(hapiMemcpyAsync(hostOut, dev, bytes, hapiMemcpyDeviceToHost, stream));
    hapiAddCallback(stream, CkCallback(CkIndex_DeviceSelect::roundDone(), thisProxy[CkMyPe()]));
  }

  void roundDone() {
    for (int i = 0; i < nElems; i++)
      if (hostOut[i] != value(CkMyPe(), round, i)) {
        errors++;
        break;
      }
    if (++round < nRounds) {
      if (switchDevice && devices > 1 && round == nRounds / 2) {
        closeDevice();
        device = (device + 1) % devices;
        hapiCheck(hapiSetDevice(device));
        openDevice();
        checkMyDevice();
        switched = 1;
      }
      issue();
      return;
    }
    closeDevice();
    hapiCheck(hapiFreeHost(hostIn));
    hapiCheck(hapiFreeHost(hostOut));
    int v[V_WIDTH];
    v[V_PES] = 1;
    v[V_NONZERO] = device != 0 || switched;
    v[V_SWITCHED] = switched;
    v[V_ERRORS] = errors;
    v[V_CALLBACKS] = round;
    v[V_DEVICES] = devices;
    contribute(sizeof(v), v, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

#include "gpumapnone.def.h"
