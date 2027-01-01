# Checks the barrier's kick over the process spanning tree (cksyncbarrier.C)
# from the lines "[CkSyncBarrier] PE p epoch e: fired by ..., h hop(s)" that
# +LBDebug 3 prints, for a run with one AtSync client (lbsweep -trigger): in
# each of the epochs 1 to steps every PE fires once, the PEs of process src by
# their clients or by a kick inside the process with 0 hops, every other PE by
# a kick after as many hops as its process is from src in the tree (parent of
# n is (n-1)/4), and no PE after more hops than that.
#   awk -v pes=8 -v ppn=1 -v src=0 -v steps=4 -f kickhops.awk out
function depth(n,   d) { d = 0; while (n > 0) { n = int((n - 1) / 4); d++ } return d }
function dist(a, b,   d) {
  d = 0
  while (depth(a) > depth(b)) { a = int((a - 1) / 4); d++ }
  while (depth(b) > depth(a)) { b = int((b - 1) / 4); d++ }
  while (a != b) { a = int((a - 1) / 4); b = int((b - 1) / 4); d += 2 }
  return d
}
/^\[CkSyncBarrier\] PE [0-9]+ epoch [0-9]+: fired by / {
  pe = $3 + 0; ep = $5 + 0
  hops = $(NF - 1) + 0
  proc = int(pe / ppn)
  if (fired[ep, pe]++) { printf "kickhops: PE %d fired twice in epoch %d\n", pe, ep; bad = 1 }
  want = dist(proc, src)
  if (hops != want) {
    printf "kickhops: PE %d (process %d) epoch %d: %d hop(s), expected %d from process %d\n", pe, proc, ep, hops, want, src
    bad = 1
  }
  if (hops > maxh) maxh = hops
}
END {
  for (ep = 1; ep <= steps; ep++)
    for (pe = 0; pe < pes; pe++)
      if (!fired[ep, pe]) { printf "kickhops: PE %d did not fire in epoch %d\n", pe, ep; bad = 1 }
  if (!bad) printf "kickhops: %d PEs x %d epochs, at most %d hop(s) from process %d\n", pes, steps, maxh, src
  exit bad
}
