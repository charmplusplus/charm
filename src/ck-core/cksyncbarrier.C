#include <utility>

#include "cksyncbarrier.h"

#if CMK_LBDB_ON
#  include "LBManager.h"
#endif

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

void CkSyncBarrier::reset() { startedAtSync = false; }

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

// Whenever a PE triggers the barrier, tell the PEs without any AtSync elements to
// trigger theirs too. Without this, PEs devoid of AtSync elements would never trigger
// their receivers, which would cause a hang if the receiver uses group reductions (as
// load balancing does, for example). The epoch goes up the process spanning tree to
// process 0 (kickUp), which broadcasts the kick to every PE (doc/internals/async-lb.md).
void CkSyncBarrier::propagateKick()
{
  if (curKickEpoch >= curEpoch) return;  // this epoch's kick reached this PE, or went up
  if (CkMyRank() == 0)
    kickUp(curEpoch, 0);
  else
    thisProxy[CkNodeFirst(CkMyNode())].kickUp(curEpoch, 0);
}

// Rank 0 of a process: pass the epoch up to the parent process once; process 0
// broadcasts it. It does not depend on this PE's barrier, so a process that has not
// fired does not hold the kick back.
void CkSyncBarrier::kickUp(int kickEpoch, int hops)
{
  if (kickEpoch <= curKickEpoch) return;  // passed up already, or its broadcast is here
  curKickEpoch = kickEpoch;
  const int parent = CmiNodeSpanTreeParent(CkMyNode());
  if (parent >= 0)
    thisProxy[CkNodeFirst(parent)].kickUp(kickEpoch, hops + 1);
  else
  {
#if CMK_LBDB_ON
    if (_lb_args.debug() >= 3)
      CkPrintf("[CkSyncBarrier] epoch %d: broadcast after %d hop(s) up\n", kickEpoch, hops);
#endif
    thisProxy.kick(kickEpoch);
  }
  if (clients.empty()) checkBarrier();  // this epoch has started somewhere
}

void CkSyncBarrier::kick(int kickEpoch)
{
  curKickEpoch = std::max(kickEpoch, curKickEpoch);

  // Ignore the kick if it's for an epoch we've already completed or we're currently
  // triggered
  if (kickEpoch <= curEpoch || startedAtSync)
    return;

  if (clients.empty())
    checkBarrier();  // Empty PE invokes barrier on self on receiving a kick
}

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
#if CMK_LBDB_ON
      if (_lb_args.debug() >= 3)
        CkPrintf("[CkSyncBarrier] PE %d epoch %d: fired by %s\n", CkMyPe(), curEpoch,
                 clientCount > 0 ? "its clients" : "a kick");
#endif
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

  callReceiverList(endReceivers);

  // The fire of the next step is attempted here also when no end receiver
  // released this PE's last registration (it was released earlier in the step):
  // a kick recorded during the step would be lost otherwise. A balancer that
  // still holds its registration here (CentralLB in a step that balances,
  // DistBaseLB) leaves it off.
  checkBarrier();

  for (const auto& c : clients) c->fn();
}

void CkSyncBarrier::pup(PUP::er& p) { IrrGroup::pup(p); }

#include "CkSyncBarrier.def.h"
