#include <stdio.h>
#include <vector>
#include "homebuffer.decl.h"

// A message that reaches an element's home PE before the element's location does
// is held there, by id, until the element registers; it must then leave with the
// element's whole id as its recipient id. Element id 0 (index 0 of a packed-kind
// array) is the case to watch: whole recipient id 0 means "no id", and a holding
// path that tells the two apart by the element id sends the message on with
// recipient id 0 (#4409).
//
// Every element is sent one token, before any element exists, by a PE other than
// its home; the token goes to the home, which holds it. Quiescence orders the
// phases: (0) start-up done; (1) every token held at its home; (2) every element
// inserted on a PE other than its home and every token delivered. Each element
// checks that its token is its own, arrived addressed to its own id, and was
// forwarded once. When there are two or more processes, the sender and the
// inserting PE are in the process after the home's, as in a restart where a
// neighbour's message reaches the home before the restored element's location
// update.

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Elem arrProxy;
/*readonly*/ CProxy_Sender senderProxy;
/*readonly*/ int N;

class Token : public CMessage_Token
{
public:
  int index;
};

static int homeOf(int i)
{
  return arrProxy.ckLocMgr()->homePe(CkArrayIndex1D(i));
}

// The PE that sends to element i, and the PE that creates it: never its home.
static int senderOf(int i)
{
  const int h = homeOf(i);
  if (CkNumNodes() > 1) return CkNodeFirst((CkNodeOf(h) + 1) % CkNumNodes());
  return (h + 1) % CkNumPes();
}

static int creatorOf(int i)
{
  const int h = homeOf(i);
  if (CkNumNodes() > 1)
  {
    const int n = (CkNodeOf(h) + 1) % CkNumNodes();
    return CkNodeFirst(n) + CkNodeSize(n) - 1;
  }
  return (h + CkNumPes() - 1) % CkNumPes();
}

class Elem : public CBase_Elem
{
public:
  Elem() {}
  Elem(CkMigrateMessage*) {}
  void take(Token* m)
  {
    // The token must be this element's, addressed to its whole id, and forwarded
    // exactly once, by the home that held it: the delivery here finds the element
    // by that id directly, without another forward. Element 0 must have element
    // id 0, the case under test.
    envelope* env = UsrToEnv(m);
    const CmiUInt8 rid = env->getRecipientID();
    const int hops = env->getsetArrayHops();
    const bool ok = m->index == thisIndex && rid == ckGetID().getID() && hops == 1 &&
                    (thisIndex != 0 || ckGetID().getElementID() == 0);
    if (!ok)
      CkPrintf("objid_homebuffer: element %d (element id 0x%llx) on PE %d got the token"
               " for %d with recipient id 0x%llx (expected 0x%llx), %d hops (expected"
               " 1)\n", thisIndex, (unsigned long long)ckGetID().getElementID(),
               CkMyPe(), m->index, (unsigned long long)rid,
               (unsigned long long)ckGetID().getID(), hops);
    delete m;
    mainProxy.got(thisIndex, ok);
  }
};

class Sender : public CBase_Sender
{
public:
  Sender() {}
  void send()
  {
    for (int i = 0; i < N; i++)
    {
      if (senderOf(i) != CkMyPe()) continue;
      Token* t = new Token;
      t->index = i;
      arrProxy[i].take(t);
    }
  }
};

class Main : public CBase_Main
{
  int phase = 0, received = 0, failures = 0;
  std::vector<int> seen;

public:
  Main(CkArgMsg* m)
  {
    delete m;
    mainProxy = thisProxy;
    if (CkNumPes() < 2)
    {
      CkPrintf("objid_homebuffer: needs two PEs; skipped\n");
      CkPrintf("All done\n");
      CkExit();
      return;
    }
    N = 2 * CkNumPes();
    seen.assign(N, 0);
    CkArrayOptions opts;
    opts.setBounds(N);  // packed kind: element i has id i, element 0 has id 0
    arrProxy = CProxy_Elem::ckNew(opts);
    senderProxy = CProxy_Sender::ckNew();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void quiet()
  {
    const int p = phase++;
    if (p == 0)
    {
      CkPrintf("objid_homebuffer: %d PEs in %d processes, %d elements; element 0: home"
               " PE %d, sender PE %d, created on PE %d\n", CkNumPes(), CkNumNodes(), N,
               homeOf(0), senderOf(0), creatorOf(0));
      senderProxy.send();
    }
    else if (p == 1)
    {
      if (received != 0)
        CkAbort("objid_homebuffer: %d tokens delivered before any element existed\n",
                received);
      for (int i = 0; i < N; i++) arrProxy[i].insert(creatorOf(i));
      arrProxy.doneInserting();
    }
    else
    {
      if (received != N || failures != 0)
        CkAbort("objid_homebuffer: %d of %d tokens delivered at quiescence, %d wrong\n",
                received, N, failures);
      CkPrintf("objid_homebuffer: %d tokens held at their homes, each delivered once"
               " to its own element and id\n", N);
      CkPrintf("All done\n");
      CkExit();
      return;
    }
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void got(int index, int ok)
  {
    if (index < 0 || index >= N || seen[index]++ != 0 || !ok) failures++;
    received++;
  }
};

#include "homebuffer.def.h"
