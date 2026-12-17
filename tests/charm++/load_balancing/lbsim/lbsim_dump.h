// lbsim_dump.h -- reader for the files CentralLB writes with +LBDump.
//
// The file is the PUP::toDisk image CentralLB::writeStatsMsgs produces:
//
//   machineInfo (16 bytes), int version, [int gpuLayout if version > 3],
//   int stats_msg_count, then BaseLB::LDStats::pup:
//   int n_migrateobjs, vector<ProcStats>, vector<LDObjData>, vector<int>
//   from_proc, vector<LDCommData>.
//
// The version number does not say which optional fields a record carries:
// those follow the writer's build (CMK_LB_CPUTIMER, CMK_LB_USER_DATA,
// CMK_GPU) and, for files from the diffusionlb branch, a position vector in
// every LDObjData and an n_nodes field in LDStats. So the reader tries each
// layout in turn and keeps the one that consumes the file exactly, the way
// lbdump.py does. It is plain C++ with no Charm++ dependency.
//
// Layouts it accepts:
//   recharm format 3 and 4 (format 4 adds the int gpuLayout; only
//     gpuLayout == 0, a build without CMK_GPU, is read), each with or
//     without CPU times and LB user data;
//   "pos": format 3 with a position vector in every object (charm
//     diffusionlb branch 2024-10-14 to 2025-10-16, the pgms sample dumps);
//   "pos-nnodes": "pos" plus an int n_nodes in LDStats (diffusionlb branch
//     from 2025-10-17).
#ifndef LBSIM_DUMP_H
#define LBSIM_DUMP_H

#include <cstdint>
#include <string>
#include <vector>

struct DumpObj
{
  int omId = 0, omHandle = 0;
  uint64_t objId = 0;
  int handle = 0;
  double wallTime = 0.0;
  double cpuTime = 0.0;            // only with CPU times in the layout
  std::vector<double> position;    // "pos" layouts only
  std::vector<unsigned char> userData;  // only with LB user data in the layout
  bool migratable = true;
  bool asyncArrival = false;
  uint16_t pupSize = 0;            // pup_encodeSize() of the object's packed size
};

struct DumpComm
{
  int srcProc = -1;                // -1: sent by an object (sender is valid)
  int senderOm = 0;
  uint64_t senderId = 0;
  int type = 0;                    // 1 to a PE, 2 to an object, 3 to an object list
  int destProc = -1;               // type 1: the PE; type 2: the receiver's PE then
  int destOm = 0;
  uint64_t destId = 0;             // type 2
  int listLen = 0;                 // type 3 (members are skipped)
  int messages = 0;
  int bytes = 0;
};

struct DumpProc
{
  double totalWall = 0.0, idle = 0.0, bgWall = 0.0, speed = 1.0;
  bool available = true;
  int nObjs = 0;
  int pe = -1;
};

struct DumpData
{
  std::string path;
  std::string layout;     // e.g. "recharm format 4", "+user data 12 B", "pos"
  int version = 0;
  int gpuLayout = -1;     // -1: format 3 (absent)
  int statsMsgCount = 0;
  int nMigrateObjs = 0;
  int nNodes = -1;        // "pos-nnodes" only
  std::vector<DumpProc> procs;
  std::vector<DumpObj> objs;
  std::vector<int> fromProc;
  std::vector<DumpComm> comm;
};

// Reads `path`. On failure returns false and says why in `err` (every
// layout's reason, one per line).
bool lbsimReadDump(const std::string& path, DumpData& out, std::string& err);

// pup_encodeSize / pup_decodeSize (src/util/pup_c.C), so that callers need no
// Charm++ library.
size_t lbsimDecodeSize(uint16_t a);

#endif
