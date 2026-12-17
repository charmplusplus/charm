// lbsim_dump.C -- see lbsim_dump.h.
#include "lbsim_dump.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {

struct Layout
{
  const char* name;
  bool pos = false;      // position vector after wallTime
  bool nNodes = false;   // int n_nodes after n_migrateobjs
  bool cpu = false;      // cpuTime per object, total/bg cputime per PE
  bool user = false;     // LB user data per object (format > 2)
};

class Reader
{
public:
  Reader(const std::vector<unsigned char>& b) : b_(b) {}
  size_t off = 0;
  template <class T> T get()
  {
    if (off + sizeof(T) > b_.size()) throw std::runtime_error("read past the end at offset " + std::to_string(off));
    T v;
    memcpy(&v, b_.data() + off, sizeof(T));
    off += sizeof(T);
    return v;
  }
  uint64_t count(uint64_t limit, const char* what)
  {
    const uint64_t n = get<uint64_t>();
    if (n > limit) throw std::runtime_error(std::string("implausible ") + what + " count " + std::to_string(n));
    return n;
  }
  bool atEnd() const { return off == b_.size(); }
  size_t size() const { return b_.size(); }

private:
  const std::vector<unsigned char>& b_;
};

void parse(const std::vector<unsigned char>& bytes, const Layout& L, DumpData& D)
{
  Reader r(bytes);
  r.off = 16;  // PUP::machineInfo
  D.version = r.get<int32_t>();
  if (D.version < 2 || D.version > 4) throw std::runtime_error("version " + std::to_string(D.version) + " not read");
  D.gpuLayout = -1;
  if (D.version > 3)
  {
    if (L.pos) throw std::runtime_error("position layouts are format 3 only");
    D.gpuLayout = r.get<int32_t>();
    if (D.gpuLayout != 0)
      throw std::runtime_error("gpuLayout " + std::to_string(D.gpuLayout) +
                               ": a CMK_GPU build's dump, not read yet");
  }
  D.statsMsgCount = r.get<int32_t>();
  D.nMigrateObjs = r.get<int32_t>();
  D.nNodes = L.nNodes ? r.get<int32_t>() : -1;

  const uint64_t np = r.count(10000000, "PE");
  D.procs.resize(np);
  for (DumpProc& p : D.procs)
  {
    p.totalWall = r.get<double>();
    p.idle = r.get<double>();
    p.bgWall = r.get<double>();
    if (L.cpu) { r.get<double>(); r.get<double>(); }
    p.speed = r.get<double>();
    p.available = r.get<uint8_t>() != 0;
    p.nObjs = r.get<int32_t>();
    p.pe = r.get<int32_t>();
  }

  const uint64_t no = r.count(1000000000, "object");
  D.objs.resize(no);
  for (DumpObj& o : D.objs)
  {
    o.omId = r.get<int32_t>();
    o.omHandle = r.get<int32_t>();
    o.objId = r.get<uint64_t>();
    o.handle = r.get<int32_t>();
    o.wallTime = r.get<double>();
    if (L.pos)
    {
      const uint64_t d = r.count(16, "position");
      o.position.resize(d);
      for (double& x : o.position) x = r.get<double>();
    }
    if (L.cpu) o.cpuTime = r.get<double>();
    o.migratable = r.get<uint8_t>() != 0;
    o.asyncArrival = r.get<uint8_t>() != 0;
    if (L.user && D.version > 2)
    {
      const uint64_t u = r.count(1 << 20, "user-data byte");
      o.userData.resize(u);
      for (unsigned char& c : o.userData) c = r.get<uint8_t>();
    }
    o.pupSize = r.get<uint16_t>();
  }

  const uint64_t nf = r.count(1000000000, "from_proc");
  if (nf != no) throw std::runtime_error("from_proc has " + std::to_string(nf) + " entries for " + std::to_string(no) + " objects");
  D.fromProc.resize(nf);
  for (int& p : D.fromProc) p = r.get<int32_t>();

  const uint64_t nc = r.count(4000000000ULL, "comm record");
  D.comm.resize(nc);
  for (DumpComm& c : D.comm)
  {
    c.srcProc = r.get<int32_t>();
    c.senderOm = r.get<int32_t>();
    c.senderId = r.get<uint64_t>();
    c.type = r.get<int8_t>();
    if (c.type == 1) c.destProc = r.get<int32_t>();
    else if (c.type == 2)
    {
      c.destOm = r.get<int32_t>();
      c.destId = r.get<uint64_t>();
      c.destProc = r.get<int32_t>();
    }
    else if (c.type == 3)
    {
      c.listLen = r.get<int32_t>();
      if (c.listLen < 0 || c.listLen > (1 << 24)) throw std::runtime_error("implausible object-list length");
      for (int i = 0; i < c.listLen; i++) { r.get<int32_t>(); r.get<uint64_t>(); }
    }
    else throw std::runtime_error("comm record of type " + std::to_string(c.type) + " at offset " + std::to_string(r.off));
    c.messages = r.get<int32_t>();
    c.bytes = r.get<int32_t>();
  }
  if (!r.atEnd())
    throw std::runtime_error("parses but leaves " + std::to_string(r.size() - r.off) + " bytes");
}

}  // namespace

size_t lbsimDecodeSize(uint16_t a)
{
  const unsigned power = a >> 13;
  const size_t factor = (size_t)1 << (8 * power);
  const size_t base = a & ((1u << 13) - 1);
  return base * factor;
}

bool lbsimReadDump(const std::string& path, DumpData& out, std::string& err)
{
  FILE* f = fopen(path.c_str(), "rb");
  if (f == NULL)
  {
    err = "cannot open " + path;
    return false;
  }
  std::vector<unsigned char> bytes;
  unsigned char buf[1 << 16];
  size_t k;
  while ((k = fread(buf, 1, sizeof(buf), f)) > 0) bytes.insert(bytes.end(), buf, buf + k);
  fclose(f);
  if (bytes.size() < 24)
  {
    err = path + ": too short for a dump";
    return false;
  }
  // machineInfo: magic 0x10 0xea 0xbd 0xf9, then the sizes this reader assumes
  // (int 4, long 8, double 8) and little-endian byte order.
  const unsigned char magic[4] = {0x10, 0xea, 0xbd, 0xf9};
  if (memcmp(bytes.data(), magic, 4) != 0)
  {
    err = path + ": no PUP machineInfo header; not a +LBDump file";
    return false;
  }

  const Layout layouts[] = {
      {"recharm"},
      {"recharm, LB user data", false, false, false, true},
      {"recharm, CPU times", false, false, true, false},
      {"recharm, CPU times, LB user data", false, false, true, true},
      {"pos (diffusionlb 2024-10..2025-10)", true, false, false, false},
      {"pos-nnodes (diffusionlb from 2025-10-17)", true, true, false, false},
  };
  err.clear();
  for (const Layout& L : layouts)
  {
    DumpData D;
    try
    {
      parse(bytes, L, D);
    }
    catch (const std::exception& e)
    {
      err += std::string("  layout ") + L.name + ": " + e.what() + "\n";
      continue;
    }
    D.path = path;
    D.layout = L.name;
    if (!L.pos) D.layout += " format " + std::to_string(D.version);
    out = std::move(D);
    return true;
  }
  err = path + ": no layout reads this file exactly:\n" + err;
  return false;
}
