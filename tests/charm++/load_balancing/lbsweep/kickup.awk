# Checks the barrier's kick (cksyncbarrier.C) from the +LBDebug 3 lines of
# lbsweep -trigger 2 under RotateLB: the job's one AtSync client starts on PE 0
# and moves one PE on at every step, so epoch e starts on PE (e - 1) mod pes.
# In each of the epochs 1 to steps process 0 broadcasts once, after as many
# hops up as that PE's process is deep in the process spanning tree (parent of
# n is (n-1)/4), and every PE fires once. It assumes every step involves every
# PE (not a TreeLB step that stops below the root, where a later epoch's
# broadcast can overtake an earlier one). With -v src=n every epoch starts on
# process n instead (lbsweep -trigger 3).
#   awk -v pes=8 -v ppn=1 -v steps=8 -f kickup.awk out
#   awk -v pes=8 -v ppn=1 -v steps=4 -v src=7 -f kickup.awk out
function depth(n,   d) { d = 0; while (n > 0) { n = int((n - 1) / 4); d++ } return d }
/^\[CkSyncBarrier\] epoch [0-9]+: broadcast after / {
  ep = $3 + 0; hops = $(NF - 2) + 0
  s = src != "" ? src + 0 : int(((ep - 1) % pes) / ppn)
  if (bcast[ep]++) { printf "kickup: epoch %d broadcast twice\n", ep; bad = 1 }
  if (hops != depth(s)) { printf "kickup: epoch %d: %d hop(s) up, expected %d from process %d\n", ep, hops, depth(s), s; bad = 1 }
  if (hops > maxh) maxh = hops
}
/^\[CkSyncBarrier\] PE [0-9]+ epoch [0-9]+: fired by / {
  pe = $3 + 0; ep = $5 + 0
  if (fired[ep, pe]++) { printf "kickup: PE %d fired twice in epoch %d\n", pe, ep; bad = 1 }
}
END {
  for (ep = 1; ep <= steps; ep++) {
    if (!bcast[ep]) { printf "kickup: no broadcast in epoch %d\n", ep; bad = 1 }
    for (pe = 0; pe < pes; pe++)
      if (!fired[ep, pe]) { printf "kickup: PE %d did not fire in epoch %d\n", pe, ep; bad = 1 }
  }
  if (!bad) printf "kickup: %d PEs x %d epochs, at most %d hop(s) up\n", pes, steps, maxh
  exit bad
}
