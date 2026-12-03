#ifndef PHASELIB_H
#define PHASELIB_H
// Runs one Charm++ phase: an array broadcast and a sum reduction. Called by
// every rank; returns when the phase has ended (CkExit -> LibCkExit).
void PhaseRun(int iter);
// The reduction result of the last phase; meaningful on PE 0 only.
long PhaseResult();
// The result PhaseRun(iter) must produce.
long PhaseExpected(int iter);
// Called by every rank: the array's last element, which is on the last PE,
// calls CkAbort. Does not return.
void PhaseAbort();
// Called by rank 0 only: sends a message with bytes of data to the first PE
// of every other process, and returns without scheduling.
void PhaseBlockSend(int bytes);
// Called by every other rank: returns when that message has arrived.
void PhaseBlockWait();
#endif
