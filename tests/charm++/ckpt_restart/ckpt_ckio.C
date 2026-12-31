// A disk checkpoint after a CkIO read session was closed.
//
// Closing a read session (Ck::IO::closeReadSession) destroys its array of
// readers and deletes the session's ReadAssembler group on every PE; that group
// is not [migratable], so it has no migration constructor, and ~IrrGroup
// leaves its group table entry NULL. Main writes a file, reads it whole through
// a CkIO read session, closes the session and the file, and at quiescence
// checks that every PE holds such a destroyed group (Probe). It then writes a
// disk checkpoint to ckio.log, which must save the destroyed group as not
// present; before the fix the checkpoint aborted with "needs a migration
// constructor and PUP'er routine for restart". A restart must restore Main
// with the sum of the bytes it read.
//
//   ./ckpt_ckio +p2                     writes the checkpoint to ckio.log
//   ./ckpt_ckio +p2 +restart ckio.log   checks the restored sum (also +p4)
#include "ckpt_ckio.decl.h"
#include "init.h"      // _groupTable, _groupIDTable
#include "register.h"  // _chareTable
#include <cstdio>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;

static const size_t kBytes = 1000;
static const char *kFile = "ckpt_ckio.dat";
static unsigned char pattern(size_t i) { return (unsigned char)((i * 7 + 3) & 0xff); }

static long expectedSum() {
  long s = 0;
  for (size_t i = 0; i < kBytes; i++) s += pattern(i);
  return s;
}

class Probe : public CBase_Probe {
 public:
  Probe() {}
  Probe(CkMigrateMessage *m) : CBase_Probe(m) {}

  void count() {
    int n = 0;
    GroupIDTable &ids = *CkpvAccess(_groupIDTable);
    for (size_t i = 0; i < ids.size(); i++) {
      TableEntry &ent = CkpvAccess(_groupTable)->find(ids[i]);
      if (ent.getObj() == nullptr && _chareTable[ent.getcIdx()]->migCtor == -1) {
        if (CkMyPe() == 0)
          CkPrintf("ckpt_ckio: PE 0: destroyed group %s, no migration constructor\n",
                   _chareTable[ent.getcIdx()]->name);
        n++;
      }
    }
    contribute(sizeof(int), &n, CkReduction::min_int,
               CkCallback(CkReductionTarget(Main, counted), mainProxy));
  }
};

class Main : public CBase_Main {
  long sum = -1;           // of the bytes read; restored by the restart
  bool restarted = false;  // not pupped: true only in the restarted run
  CProxy_Probe probes;
  Ck::IO::File f;
  Ck::IO::Session session;
  std::vector<char> buf;

 public:
  Main(CkArgMsg *m) {
    delete m;
    mainProxy = thisProxy;
    probes = CProxy_Probe::ckNew();
    FILE *fp = fopen(kFile, "wb");
    if (fp == nullptr) CkAbort("ckpt_ckio: cannot write %s\n", kFile);
    for (size_t i = 0; i < kBytes; i++) fputc(pattern(i), fp);
    fclose(fp);
    Ck::IO::Options opts;
    Ck::IO::open(kFile, CkCallback(CkIndex_Main::opened(0), thisProxy), opts);
  }
  Main(CkMigrateMessage *m) : CBase_Main(m), restarted(true) {}

  void pup(PUP::er &p) {
    p | sum;
    p | probes;
  }

  void opened(Ck::IO::FileReadyMsg *m) {
    f = m->file;
    delete m;
    Ck::IO::startReadSession(f, kBytes, 0,
                             CkCallback(CkIndex_Main::sessionReady(0), thisProxy));
  }

  void sessionReady(Ck::IO::SessionReadyMsg *m) {
    session = m->session;
    delete m;
    buf.resize(kBytes);
    Ck::IO::read(session, kBytes, 0, buf.data(),
                 CkCallback(CkIndex_Main::readDone(0), thisProxy));
  }

  void readDone(Ck::IO::ReadCompleteMsg *m) {
    delete m;
    sum = 0;
    for (size_t i = 0; i < kBytes; i++) {
      if ((unsigned char)buf[i] != pattern(i))
        CkAbort("ckpt_ckio: byte %zu read as %d, expected %d\n", i, (unsigned char)buf[i],
                pattern(i));
      sum += (unsigned char)buf[i];
    }
    Ck::IO::closeReadSession(session, CkCallback(CkIndex_Main::sessionClosed(0), thisProxy));
  }

  void sessionClosed(CkReductionMsg *m) {
    delete m;
    Ck::IO::close(f, CkCallback(CkIndex_Main::fileClosed(0), thisProxy));
  }

  // The session's ReadAssembler branches are deleted by a broadcast that may
  // still be in flight when the callbacks arrive: count at quiescence.
  void fileClosed(CkReductionMsg *m) {
    delete m;
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void quiet() { probes.count(); }

  void counted(int fewest) {
    if (fewest < 1)
      CkAbort("ckpt_ckio: a PE holds no destroyed group without a migration constructor\n");
    CkPrintf("ckpt_ckio: read %zu bytes (sum %ld); every PE holds a destroyed group "
             "without a migration constructor; writing a checkpoint to ckio.log\n",
             kBytes, sum);
    CkStartCheckpoint("ckio.log", CkCallback(CkIndex_Main::checkpointed(), thisProxy));
  }

  void checkpointed() {
    if (!restarted) {
      CkPrintf("ckpt_ckio: checkpoint written\n");
      CkExit();
      return;
    }
    if (sum != expectedSum())
      CkAbort("ckpt_ckio: restored sum %ld, expected %ld\n", sum, expectedSum());
    CkPrintf("ckpt_ckio: restarted on %d PEs with the sum restored; PASS\n", CkNumPes());
    CkExit();
  }
};

#include "ckpt_ckio.def.h"
