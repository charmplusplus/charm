#include <utility>

#include "cksyncbarrier.h"

#if CMK_LBDB_ON
#  include "LBManager.h"
#  include "ckpersistent.h"
#endif
#include "ckrescale.h"

CkGroupID _syncBarrier;

CkpvDeclare(bool, CkSyncBarrierInited);

void _CkSyncBarrierInit()
{
  CkpvInitialize(bool, CkSyncBarrierInited);
  CkpvAccess(CkSyncBarrierInited) = false;
}

// mainchare
CkSyncBarrierInit::CkSyncBarrierInit(CkArgMsg* m)
{
  _syncBarrier = CProxy_CkSyncBarrier::ckNew();
  delete m;
}

void CkSyncBarrier::reset()
{
  startedAtSync = false;

  if (isRank0pe)
  {
    std::fill(rankNeedsKick.begin(), rankNeedsKick.end(), true);
    receivedFromLeft = false;
    receivedFromRight = false;
  }
  else
    receivedFromRank0 = false;
}

// Since AtSync() is global across all registered objects, the epoch is valid across PEs.
// The incoming client might have called AtSync() before it gets migrated in, so track it
// and check the barrier if necessary.
LDBarrierClient CkSyncBarrier::addClient(Chare* chare, std::function<void()> fn,
                                         int epoch)
{
  if (epoch == -1)
    epoch = curEpoch;
  else if (epoch > curEpoch)
  {
    // If the incoming client is ahead of us, then record those syncs
    atCount += epoch - curEpoch;
  }

  const auto client = LDBarrierClient(
      clients.insert(clients.end(), new LBClient(chare, std::move(fn), epoch)));
  // Check the barrier if it can trigger. Do this asynchronously so that the caller
  // functions for object construction finish first.
  if (on && !startedAtSync && atCount >= clients.size())
    thisProxy[thisIndex].checkBarrier();
  return client;
}

void CkSyncBarrier::removeClient(LDBarrierClient c)
{
  const auto epoch = (*c)->epoch;
  if (epoch > curEpoch)
    atCount -= epoch - curEpoch;
  delete *(c);
  clients.erase(c);
  if (on && !startedAtSync && atCount >= clients.size())
    thisProxy[thisIndex].checkBarrier();
}

LDBarrierReceiver CkSyncBarrier::addReceiverHelper(std::function<void()> fn,
                                                   std::list<LBReceiver*>& receiverList)
{
  LBReceiver* newReceiver = new LBReceiver(std::move(fn));
  return LDBarrierReceiver(receiverList.insert(receiverList.end(), newReceiver));
}

LDBarrierReceiver CkSyncBarrier::addReceiver(std::function<void()> fn)
{
  return addReceiverHelper(std::move(fn), receivers);
}

LDBarrierReceiver CkSyncBarrier::addBeginReceiver(std::function<void()> fn)
{
  return addReceiverHelper(std::move(fn), beginReceivers);
}

LDBarrierReceiver CkSyncBarrier::addEndReceiver(std::function<void()> fn)
{
  return addReceiverHelper(std::move(fn), endReceivers);
}

void CkSyncBarrier::removeReceiverHelper(LDBarrierReceiver r,
                                         std::list<LBReceiver*>& receiverList)
{
  delete *(r);
  receiverList.erase(r);
}

void CkSyncBarrier::removeReceiver(LDBarrierReceiver r)
{
  removeReceiverHelper(r, receivers);
}

void CkSyncBarrier::removeBeginReceiver(LDBarrierReceiver r)
{
  removeReceiverHelper(r, beginReceivers);
}

void CkSyncBarrier::removeEndReceiver(LDBarrierReceiver r)
{
  removeReceiverHelper(r, endReceivers);
}

void CkSyncBarrier::turnOnReceiver(LDBarrierReceiver r) { (*r)->on = true; }

void CkSyncBarrier::turnOffReceiver(LDBarrierReceiver r) { (*r)->on = false; }

void CkSyncBarrier::atBarrier(LDBarrierClient c)
{
  (*c)->epoch++;
  atCount++;

  checkBarrier();
}

// Whenever a PE triggers the barrier, send a kick through the system to tell PEs without
// any AtSync elements on them to also trigger the barrier.
// Without this, PEs devoid of AtSync elements would never trigger their receivers, which
// would cause a hang if the receiver uses group reductions (as load balancing does, for
// example).
void CkSyncBarrier::propagateKick()
{
  const int myPe = CkMyPe();
  const int myNode = CkNodeOf(myPe);
  if (!isRank0pe)
  {  // Propagate kick to rank 0 if we haven't received from it
    if (!receivedFromRank0)
    {
      const int rank0Pe = CkNodeFirst(myNode);
      thisProxy[rank0Pe].kick(curEpoch, myNode, myPe);
    }
  }
  else
  {  // Rank 0 PE
    // Propagate kick to the rest of the ranks on this node
    for (int i = 1; i < rankNeedsKick.size(); ++i)
    {
      if (rankNeedsKick[i])
      {
        thisProxy[myPe + i].kick(curEpoch, myNode, myPe);
      }
    }
    if (!receivedFromLeft && myNode > 0)
    {  // Kick left node
      const int pe = CkNodeFirst(myNode - 1);
      thisProxy[pe].kick(curEpoch, myNode, myPe);
    }
    if (!receivedFromRight && myNode < CkNumNodes() - 1)
    {  // Kick right node
      const int pe = CkNodeFirst(myNode + 1);
      thisProxy[pe].kick(curEpoch, myNode, myPe);
    }
  }
}

void CkSyncBarrier::kick(int kickEpoch, const int sourceNode, const int sourcePe)
{
  curKickEpoch = std::max(kickEpoch, curKickEpoch);

  // Ignore the kick if it's for an epoch we've already completed or we're currently
  // triggered
  if (kickEpoch <= curEpoch || startedAtSync)
    return;

  const int myPe = CkMyPe();
  const int myNode = CkNodeOf(myPe);
  if (sourceNode < myNode)
    receivedFromLeft = true;
  else if (sourceNode > myNode)
    receivedFromRight = true;
  else if (isRank0pe)  // myNode = sourceNode, so convert incoming pe number to local rank
    rankNeedsKick[sourcePe - myPe] = false;
  else
    receivedFromRank0 = true;

  if (clients.empty())
    checkBarrier();  // Empty PE invokes barrier on self on receiving a kick
}

#if CMK_LBDB_ON
void CkStartQuietStep(const CkCallback& done)
{
  CkSyncBarrier* b = CkSyncBarrier::object();
  if (b == nullptr)
    CkAbort("CkStartQuietStep: called on PE %d before the runtime started\n", CkMyPe());
  // PE 0 stays in every rescale with its number (P25), so done needs no renumbering.
  if (done.rescalePe() != 0)
    CkAbort("CkStartQuietStep: called on PE %d with a done callback that does not run on PE 0 "
            "(the callback must name PE 0, or node 0 for a nodegroup): give done an entry method of "
            "the main chare or of a group element on PE 0, or a C function callback made on PE 0, "
            "and broadcast from there\n",
            CkMyPe());
  if (b->stepInFlight())
    CkAbort("CkStartQuietStep: called on PE %d while a load balancing step is in flight there. Make "
            "one call per quiet step, after the previous quiet step's done callback has run\n",
            CkMyPe());
  // The caller's epoch: a second call for the same step aborts on every PE it
  // reaches, in any arrival order (quietStart).
  CProxy_CkSyncBarrier(_syncBarrier).quietStart(b->epoch(), done);
}

// One PE's start of a quiet step: the barrier fires as at an AtSync step, with no
// client to wait for (doc/internals/async-lb.md, "Quiet steps").
void CkSyncBarrier::quietStart(int epoch, const CkCallback& done)
{
  LBManager* lbm = LBManager::Object();
  if (stepInFlight() || epoch != curEpoch)
    CkAbort("CkStartQuietStep: a second call for one quiet step reached PE %d (it is at step %d, the "
            "call was made at step %d%s). Make exactly one call per quiet step\n",
            CkMyPe(), curEpoch, epoch, stepInFlight() ? ", and a step is in flight here" : "");
  const char* refused = nullptr;
  const char* cell = nullptr;
  if (!clients.empty())
    refused = "a registered AtSync client (an element with usesAtSync true) is on this PE: a program "
              "uses AtSync steps or quiet steps, not both", cell = "M136";
  else if (_lb_args.lbAsync())
    refused = "+LBAsync (or CkLBSetAsync(true)) is on: quiet steps are blocking", cell = "M137";
  else if (_lb_args.metaLbOn())
    refused = "+MetaLB is on: MetaLB decides when to balance at AtSync calls", cell = "M138";
  else if (_lb_args.lbperiod() != -1.0)
    refused = "+LBPeriod is on: periodic steps need no quiet point", cell = "M139";
  else if (!lbm->syncResumeStep())
    refused = "+LBNoSyncResume is on: a quiet step resumes every PE together", cell = "M140";
  else if (lbm->getNLoadBalancers() == 0)
    refused = "no balancer is loaded (give +balancer)", cell = nullptr;
  else if (!on)
    refused = "an array on this PE is still being inserted into: doneInserting() must have reached "
              "every PE before the quiet step (start the first step after an insertion from that "
              "array's own reduction or from quiescence detection)", cell = "M142";
  if (refused != nullptr)
  {
    if (cell != nullptr)
      CkAbort("CkStartQuietStep on PE %d: %s [combo %s]\n", CkMyPe(), refused, cell);
    CkAbort("CkStartQuietStep on PE %d: %s\n", CkMyPe(), refused);
  }
  quietDone = done;
  quietStep = true;
  _TRACE_END_PHASE();
  startedAtSync = true;
  curEpoch++;
  callReceiverList(beginReceivers);
  callReceiverList(receivers);
}
#else
void CkSyncBarrier::quietStart(int, const CkCallback&)
{
  CkAbort("CkStartQuietStep: quiet steps need a build with load balancing\n");
}
#endif

void CkSyncBarrier::checkBarrier()
{
  if (!on)
    return;

  const auto clientCount = clients.size();

  // If there are no clients and the current kick is out of date or we're currently in the
  // barrier, then return without triggering the barrier
  if ((clientCount == 0 && curKickEpoch <= curEpoch) || startedAtSync)
    return;

  if (atCount >= clientCount)
  {
    bool atBarrier = true;

    // Ensure that all AtSync elements on this PE have completed the current epoch before
    // triggering the barrier
    for (const auto& c : clients)
    {
      if (c->epoch <= curEpoch)
      {
        atBarrier = false;
        break;
      }
    }

    if (atBarrier)
    {
      _TRACE_END_PHASE();
      startedAtSync = true;
      curEpoch++;
      // Propagate kick message to trigger barrier on PEs that don't have any AtSync
      // elements on them
      propagateKick();
      atCount -= clientCount;
      callReceiverList(beginReceivers);
      callReceiverList(receivers);
    }
  }
}

void CkSyncBarrier::callReceiverList(const std::list<LBReceiver*>& receiverList)
{
  for (const auto& r : receiverList)
  {
    if (r->on)
    {
      r->fn();
    }
  }
}

void CkSyncBarrier::resumeClients()
{
  // The end receiver or client functions may trigger the barrier again, so make sure
  // reset() is called before them to put the barrier in a valid state to be triggered
  reset();

#if CMK_LBDB_ON
  // The end of this PE's quiet step: done runs once every PE has left its step,
  // so no message the program sends after done reaches a PE still inside it.
  if (quietStep)
  {
    CkPersistentQuietStepResumed();
    quietStep = false;
    contribute(quietDone);
  }
#endif

  callReceiverList(endReceivers);

  // The fire of the next step is attempted here also when no end receiver
  // released this PE's last registration (it was released earlier in the step):
  // a kick recorded during the step would be lost otherwise. A balancer that
  // still holds its registration here (CentralLB in a step that balances,
  // DistBaseLB) leaves it off.
  checkBarrier();

  for (const auto& c : clients) c->fn();
}

void CkSyncBarrier::pup(PUP::er& p)
{
  IrrGroup::pup(p);
  // A PE that joins at a quiet step's rescale point is inside the step: it gets
  // PE 0's done, and joins the reduction to it at its resume.
  p | quietStep;
  p | quietDone;
  // A restart from a disk checkpoint is in no step.
  if (p.isUnpacking() && !_ckRescaleJoining()) quietStep = false;
}

#include "CkSyncBarrier.def.h"
