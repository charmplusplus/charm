// Multicasts through a nodegroup section proxy (CProxySection_NG, sent with
// CkSendMsgNodeBranchMulti): every listed node receives the message once, with
// its payload intact.
//
// Usage: ./nodegroup_section_multi [-r rounds] [-n payload ints]
//
// Main asks node s = round % N to send round `round` of each of three cases
// (all rounds of all cases at once), with N the number of nodes (processes):
//   case 0  every node, in ascending order (the sender's node among them);
//   case 1  every node but the sender's (none with one node: not sent);
//   case 2  the next node, then the sender's own: with three or more nodes, a
//           subset that includes the sender's node, listed last.
// The message carries the case, round, sender and n ints computed from them.
// Each receiving branch checks that its node is listed for that send and that
// every int is right, and reports to Main. At quiescence Main checks that
// every listed node reported each send exactly once.

#include "nodegroup_section_multi.decl.h"
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_NG ngProxy;
/*readonly*/ int rounds;
/*readonly*/ int payloadLen;

enum { NCASES = 3 };

static std::vector<int> destinations(int kase, int sender)
{
  const int n = CkNumNodes();
  std::vector<int> nodes;
  switch (kase) {
    case 0:
      for (int i = 0; i < n; i++) nodes.push_back(i);
      break;
    case 1:
      for (int i = 0; i < n; i++)
        if (i != sender) nodes.push_back(i);
      break;
    case 2:
      if (n > 1) nodes.push_back((sender + 1) % n);
      nodes.push_back(sender);
      break;
  }
  return nodes;
}

static int payloadValue(int kase, int round, int sender, int i)
{
  return (int)(((unsigned)kase * 1000003u + (unsigned)round * 7919u + (unsigned)sender * 104729u +
                (unsigned)i * 31u) ^ 0x5a5a5a5au);
}

class Main : public CBase_Main
{
  // seen[(kase * rounds + round) * N + node]: reports of that send from that node
  std::vector<int> seen;
  long got = 0;

public:
  Main(CkArgMsg* m)
  {
    rounds = 200;
    payloadLen = 256;
    for (int i = 1; i + 1 < m->argc; i += 2) {
      if (!strcmp(m->argv[i], "-r")) rounds = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-n")) payloadLen = atoi(m->argv[i + 1]);
      else CkAbort("usage: %s [-r rounds] [-n payload ints]", m->argv[0]);
    }
    delete m;
    mainProxy = thisProxy;
    ngProxy = CProxy_NG::ckNew();
    seen.assign((size_t)NCASES * rounds * CkNumNodes(), 0);
    CkPrintf("nodegroup_section_multi: %d nodes, %d PEs, %d rounds of %d cases, %d ints\n",
             CkNumNodes(), CkNumPes(), rounds, NCASES, payloadLen);
    for (int r = 0; r < rounds; r++)
      for (int k = 0; k < NCASES; k++) ngProxy[r % CkNumNodes()].send(k, r);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void delivered(int kase, int round, int node)
  {
    int& s = seen[((size_t)kase * rounds + round) * CkNumNodes() + node];
    if (++s > 1) CkAbort("case %d round %d delivered twice to node %d", kase, round, node);
    got++;
  }

  void quiet()
  {
    long expected = 0;
    for (int k = 0; k < NCASES; k++)
      for (int r = 0; r < rounds; r++) {
        std::vector<int> nodes = destinations(k, r % CkNumNodes());
        if (k == 1 && nodes.empty()) continue;
        expected += nodes.size();
        for (int node : nodes)
          if (seen[((size_t)k * rounds + r) * CkNumNodes() + node] != 1)
            CkAbort("case %d round %d: node %d received it %d times, expected once", k, r, node,
                    seen[((size_t)k * rounds + r) * CkNumNodes() + node]);
      }
    if (got != expected) CkAbort("%ld deliveries, expected %ld", got, expected);
    CkPrintf("nodegroup_section_multi: PASS, %ld deliveries\n", got);
    CkExit();
  }
};

class NG : public CBase_NG
{
public:
  NG() {}

  void send(int kase, int round)
  {
    std::vector<int> nodes = destinations(kase, CkMyNode());
    if (nodes.empty()) return;
    std::vector<int> data(payloadLen);
    for (int i = 0; i < payloadLen; i++) data[i] = payloadValue(kase, round, CkMyNode(), i);
    CProxySection_NG sec(thisProxy.ckGetGroupID(), nodes.data(), (int)nodes.size());
    sec.recv(kase, round, CkMyNode(), payloadLen, data.data());
  }

  void recv(int kase, int round, int sender, int n, int* data)
  {
    if (kase < 0 || kase >= NCASES || round < 0 || round >= rounds)
      CkAbort("node %d: message with case %d round %d", CkMyNode(), kase, round);
    if (sender != round % CkNumNodes())
      CkAbort("node %d: case %d round %d from node %d, sent by node %d", CkMyNode(), kase, round,
              sender, round % CkNumNodes());
    std::vector<int> nodes = destinations(kase, sender);
    bool listed = false;
    for (int node : nodes) listed = listed || node == CkMyNode();
    if (!listed)
      CkAbort("node %d: case %d round %d from node %d, but this node is not listed", CkMyNode(),
              kase, round, sender);
    if (n != payloadLen)
      CkAbort("node %d: case %d round %d: %d ints, expected %d", CkMyNode(), kase, round, n,
              payloadLen);
    for (int i = 0; i < n; i++)
      if (data[i] != payloadValue(kase, round, sender, i))
        CkAbort("node %d: case %d round %d from node %d: int %d is %d, expected %d", CkMyNode(),
                kase, round, sender, i, data[i], payloadValue(kase, round, sender, i));
    mainProxy.delivered(kase, round, CkMyNode());
  }
};

#include "nodegroup_section_multi.def.h"
