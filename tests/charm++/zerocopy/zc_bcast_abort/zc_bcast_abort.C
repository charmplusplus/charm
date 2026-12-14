// The post API (nocopypost) is point to point, and a section proxy does not
// support the zero-copy send API (nocopy). Each abort mode makes one call that
// the generated proxy code must refuse on the sender, with a message naming the
// entry method:
//   array          an array broadcast to a nocopypost entry method;
//   group          a group broadcast to a nocopypost entry method;
//   nodegroup      a nodegroup broadcast to a nocopypost entry method;
//   group_pes      a group send to a list of PEs, to a nocopypost entry method;
//   cmigroup       a group send to a CmiGroup, to a nocopypost entry method;
//   section_post   an array section multicast to a nocopypost entry method;
//   section_nocopy an array section multicast to a nocopy entry method;
//   group_section_post, group_section_nocopy, nodegroup_section_post,
//   nodegroup_section_nocopy  a group or nodegroup section multicast to a
//                  nocopypost or a nocopy entry method;
//   group_pes_nocopy  a group send to a list of PEs, to a nocopy entry method;
//   cmigroup_nocopy   a group send to a CmiGroup, to a nocopy entry method;
//   group_elem_post, group_elem_nocopy, nodegroup_elem_post,
//   nodegroup_elem_nocopy <index>  a send through a group or nodegroup element
//                  proxy with a negative index (CK_PE_ALL, CK_PE_ALL_BUT_ME,
//                  CK_PE_ANY or another) to a nocopypost or a nocopy entry
//                  method; the generated element send aborts before marshalling.
// The pass mode checks that the same entry methods still work through element
// proxies (a send to each element, group branch and nodegroup branch) and that
// an array broadcast to the nocopy entry method still works.
//
// Usage: ./zc_bcast_abort <mode> [index] (any number of PEs)

// Covers: ParamList::size, the group PE-list, CmiGroup and negative-index element forms
//   (the generated aborts),
//   CkRdmaAsyncPostPreprocess, CkRdmaIssueRgets, CkRdmaPrepareBcastMsg
// Rules: array, group, nodegroup, group_pes, cmigroup, section_post, group_section_post,
//   nodegroup_section_post: a nocopypost entry method takes point-to-point messages only;
//   section_nocopy, group_section_nocopy, nodegroup_section_nocopy: no nocopy through a section
//   proxy of an array, a group or a nodegroup;
//   group_pes_nocopy, cmigroup_nocopy: no nocopy in a group send to a list of PEs or a CmiGroup;
//   group_elem_*, nodegroup_elem_*: zero-copy parameters need a single receiver, so a
//   group or nodegroup element proxy with a negative index refuses them;
//   pass: element sends to nocopypost entry methods and a nocopy broadcast still work
// From: PR #4483 (the post API made point to point, post broadcasts removed); the element
//   modes from its review

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "zc_bcast_abort.decl.h"

CProxy_Main mainProxy;

static const int kSize = 4096;
static const int kPerPe = 2;

static void checkData(const char *d, int n, const char *who)
{
  if (n != kSize) CkAbort("%s: got %d bytes, expected %d\n", who, n, kSize);
  for (int i = 0; i < n; i++)
    if (d[i] != (char)(i % 251)) CkAbort("%s: byte %d is wrong\n", who, i);
}

class Main : public CBase_Main
{
  std::vector<char> src;
  int expected = 0, got = 0;

 public:
  Main(CkArgMsg *m)
  {
    if (m->argc < 2) CkAbort("usage: %s <mode>\n", m->argv[0]);
    std::string mode = m->argv[1];
    int argc = m->argc;
    int index = argc > 2 ? atoi(m->argv[2]) : 0;
    delete m;
    mainProxy = thisProxy;
    src.resize(kSize);
    for (int i = 0; i < kSize; i++) src[i] = (char)(i % 251);

    int nElems = kPerPe * CkNumPes();
    CProxy_Arr arr = CProxy_Arr::ckNew(nElems);
    CProxy_Grp grp = CProxy_Grp::ckNew();
    CProxy_NodeGrp ng = CProxy_NodeGrp::ckNew();
    CkNcpyBuffer b(src.data(), kSize);

    if (mode == "array") {
      arr.recv(kSize, b);
    } else if (mode == "group") {
      grp.recv(kSize, b);
    } else if (mode == "nodegroup") {
      ng.recv(kSize, b);
    } else if (mode == "group_pes") {
      int pes[1] = {0};
      grp.recv(kSize, b, 1, pes);
    } else if (mode == "cmigroup") {
      int pes[1] = {0};
      CmiGroup g = CmiEstablishGroup(1, pes);
      grp.recv(kSize, b, g);
    } else if (mode == "section_post") {
      CProxySection_Arr sec = CProxySection_Arr::ckNew(arr.ckGetArrayID(), 0, nElems - 1, 1);
      sec.recv(kSize, b);
    } else if (mode == "section_nocopy") {
      CProxySection_Arr sec = CProxySection_Arr::ckNew(arr.ckGetArrayID(), 0, nElems - 1, 1);
      sec.recvNocopy(kSize, b);
    } else if (mode == "group_section_post" || mode == "group_section_nocopy") {
      int pes[1] = {0};
      CProxySection_Grp sec(grp.ckGetGroupID(), pes, 1);
      if (mode == "group_section_post")
        sec.recv(kSize, b);
      else
        sec.recvNocopy(kSize, b);
    } else if (mode == "nodegroup_section_post" || mode == "nodegroup_section_nocopy") {
      int nodes[1] = {0};
      CProxySection_NodeGrp sec(ng.ckGetGroupID(), nodes, 1);
      if (mode == "nodegroup_section_post")
        sec.recv(kSize, b);
      else
        sec.recvNocopy(kSize, b);
    } else if (mode == "group_pes_nocopy") {
      int pes[1] = {0};
      grp.recvNocopy(kSize, b, 1, pes);
    } else if (mode == "cmigroup_nocopy") {
      int pes[1] = {0};
      CmiGroup g = CmiEstablishGroup(1, pes);
      grp.recvNocopy(kSize, b, g);
    } else if (mode == "group_elem_post" || mode == "group_elem_nocopy" ||
               mode == "nodegroup_elem_post" || mode == "nodegroup_elem_nocopy") {
      if (argc < 3) CkAbort("mode %s needs an index\n", mode.c_str());
      if (mode == "group_elem_post")
        grp[index].recv(kSize, b);
      else if (mode == "group_elem_nocopy")
        grp[index].recvNocopy(kSize, b);
      else if (mode == "nodegroup_elem_post")
        ng[index].recv(kSize, b);
      else
        ng[index].recvNocopy(kSize, b);
    } else if (mode == "pass") {
      for (int i = 0; i < nElems; i++) arr[i].recv(kSize, b);
      for (int pe = 0; pe < CkNumPes(); pe++) grp[pe].recv(kSize, b);
      for (int node = 0; node < CkNumNodes(); node++) ng[node].recv(kSize, b);
      arr.recvNocopy(kSize, b);
      expected = 2 * nElems + CkNumPes() + CkNumNodes();
      return;
    } else {
      CkAbort("unknown mode %s\n", mode.c_str());
    }
    CkAbort("mode %s: the call returned instead of aborting\n", mode.c_str());
  }

  void done()
  {
    if (++got < 4) return;  // the array's two entry methods, the group, the nodegroup
    CkPrintf("zc_bcast_abort pass: %d deliveries checked\n", expected);
    CkExit();
  }
};

class Arr : public CBase_Arr
{
  std::vector<char> buf;

 public:
  Arr() : buf(kSize, 0) {}
  void recv(int &n, char *&d, CkNcpyBufferPost *ncpyPost) { d = buf.data(); }
  void recv(int n, char *d)
  {
    if (d != buf.data()) CkAbort("Arr %d: not its posted buffer\n", thisIndex);
    checkData(d, n, "Arr::recv");
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
  void recvNocopy(int n, char *d)
  {
    checkData(d, n, "Arr::recvNocopy");
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

class Grp : public CBase_Grp
{
  std::vector<char> buf;

 public:
  Grp() : buf(kSize, 0) {}
  void recv(int &n, char *&d, CkNcpyBufferPost *ncpyPost) { d = buf.data(); }
  void recv(int n, char *d)
  {
    if (d != buf.data()) CkAbort("Grp %d: not its posted buffer\n", thisIndex);
    checkData(d, n, "Grp::recv");
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
  // Reached by no mode: its PE-list, CmiGroup, section and negative-index element forms
  // abort at the sender.
  void recvNocopy(int n, char *d) { CkAbort("Grp %d: recvNocopy ran\n", thisIndex); }
};

class NodeGrp : public CBase_NodeGrp
{
  std::vector<char> buf;

 public:
  NodeGrp() : buf(kSize, 0) {}
  void recv(int &n, char *&d, CkNcpyBufferPost *ncpyPost) { d = buf.data(); }
  void recv(int n, char *d)
  {
    if (d != buf.data()) CkAbort("NodeGrp %d: not its posted buffer\n", thisIndex);
    checkData(d, n, "NodeGrp::recv");
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
  // Reached by no mode: its section and negative-index element forms abort at the sender.
  void recvNocopy(int n, char *d) { CkAbort("NodeGrp %d: recvNocopy ran\n", thisIndex); }
};

#include "zc_bcast_abort.def.h"
