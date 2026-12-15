// CkIO ReadAssembler::serveRead (issue #4494). A read session covers file bytes
// [S, S+B) with min(N, B) readers (BufferChares); with n readers, q = B/n and
// E = B mod n, readers 0..E-1 own q+1 bytes and the others q. N = 0 uses the default
// reader count, min(CmiNumNodes(), CkNumPes()). The mainchare (PE 0) issues one read at a
// time and, at quiescence after each read, checks:
//  - that the read callback has run, including for reads that cross the boundary
//    E*(q+1) between (q+1)-byte and q-byte readers;
//  - that the data matches the file's byte pattern;
//  - that PE 0 has no new entries in ncpyPostedBufferMap: serveRead posts a buffer
//    only for a reader that overlaps the read, since only those answer.
// Usage: ./serveread <numReaders> <sessionOffset> <sessionBytes> off:len [off:len ...]
// with off relative to the session start; a negative off reads before the session
// start, which CkIO rejects with an abort. Exits nonzero on any failed check.
#include "serveread.decl.h"
#include "init.h"  // ObjTagBufferMap
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

CkpvExtern(ObjTagBufferMap, ncpyPostedBufferMap);

static unsigned char pattern(size_t i) { return (unsigned char)((i * 7 + 3) & 0xff); }
static const char* fname = "serveread_test.dat";

class Main : public CBase_Main
{
  size_t N, S, B;
  std::vector<std::pair<size_t, size_t>> reads;
  size_t k = 0;
  bool done = false;
  int failures = 0;
  char* buf = nullptr;
  size_t base = 0;
  Ck::IO::File f;
  Ck::IO::Session session;

  size_t posted() { return CkpvAccess(ncpyPostedBufferMap).n; }

public:
  Main(CkArgMsg* m)
  {
    if (m->argc < 5) CkAbort("usage: serveread N S B off:len ...\n");
    N = strtoull(m->argv[1], 0, 10);
    S = strtoull(m->argv[2], 0, 10);
    B = strtoull(m->argv[3], 0, 10);
    for (int a = 4; a < m->argc; a++)
    {
      long long o;
      size_t l;
      if (sscanf(m->argv[a], "%lld:%zu", &o, &l) != 2) CkAbort("bad read %s\n", m->argv[a]);
      reads.push_back({(size_t)o, l});  // o < 0: S + o, in unsigned arithmetic
    }
    delete m;
    FILE* fp = fopen(fname, "wb");
    for (size_t i = 0; i < S + B; i++) fputc(pattern(i), fp);
    fclose(fp);
    size_t n = N ? N : std::min((size_t)CmiNumNodes(), (size_t)CkNumPes());
    if (n > B) n = B;
    if (n)
      CkPrintf("session offset %zu, bytes %zu, readers %zu (requested %zu): %zu of %zu "
               "bytes, then %zu\n",
               S, B, n, N, B % n, B / n + 1, B / n);
    Ck::IO::Options opts;
    opts.numReaders = N;
    Ck::IO::open(fname, CkCallback(CkIndex_Main::opened(0), thisProxy), opts);
  }

  void opened(Ck::IO::FileReadyMsg* m)
  {
    f = m->file;
    delete m;
    Ck::IO::startReadSession(f, B, S, CkCallback(CkIndex_Main::sessionReady(0), thisProxy));
  }

  void sessionReady(Ck::IO::SessionReadyMsg* m)
  {
    session = m->session;
    delete m;
    base = posted();
    next();
  }

  void next()
  {
    if (k == reads.size())
    {
      Ck::IO::closeReadSession(session, CkCallback(CkIndex_Main::sessionClosed(0), thisProxy));
      return;
    }
    done = false;
    buf = new char[reads[k].second];
    Ck::IO::read(session, reads[k].second, S + reads[k].first, buf,
                 CkCallback(CkIndex_Main::readDone(0), thisProxy));
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void readDone(Ck::IO::ReadCompleteMsg* m)
  {
    size_t o = reads[k].first, l = reads[k].second;
    size_t bad = 0;
    for (size_t i = 0; i < l; i++)
      if ((unsigned char)buf[i] != pattern(S + o + i)) bad++;
    if (bad) failures++;
    CkPrintf("read %zu (session offset +%zu, %zu bytes): completed, %zu wrong bytes\n", k, o,
             l, bad);
    done = true;
    delete m;
  }

  void quiet()
  {
    size_t o = reads[k].first, l = reads[k].second;
    if (!done)
    {
      failures++;
      CkPrintf("read %zu (session offset +%zu, %zu bytes): NOT COMPLETED at quiescence\n", k,
               o, l);
      // buf stays allocated: CkIO still holds the read
    }
    else
      delete[] buf;
    size_t left = posted() - base;
    if (left) failures++;
    CkPrintf("read %zu: unmatched posted buffers on PE 0: %zu\n", k, left);
    base = posted();
    k++;
    next();
  }

  void sessionClosed(CkReductionMsg* m)
  {
    delete m;
    CkStartQD(CkCallback(CkIndex_Main::quietAfterClose(), thisProxy));
  }

  void quietAfterClose()
  {
    CkPrintf("after closeReadSession: unmatched posted buffers on PE 0: %zu\n", posted());
    Ck::IO::close(f, CkCallback(CkIndex_Main::fileClosed(0), thisProxy));
  }

  void fileClosed(CkReductionMsg* m)
  {
    delete m;
    CkPrintf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    if (failures) CkExit(1);
    CkExit();
  }
};

#include "serveread.def.h"
