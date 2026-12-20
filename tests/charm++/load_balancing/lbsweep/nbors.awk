# Checks DiffusionLB's neighbour lists, printed under +LBDebug 2 as
#   [DiffusionLB] process P: load L, neighbours a b c
# taking the first line of each process: the graph is symmetric, has no
# self-edge or repeated neighbour, covers `procs` processes, and each process
# has from `least` to `most` neighbours, and with reach=1 at least one has
# `most`. Exits 1, saying why, otherwise.
#   awk -v procs=6 -v least=2 -v most=4 -f nbors.awk nbors.out
/^\[DiffusionLB\] process [0-9]+: load [0-9.]+, neighbours/ {
  p = $3
  sub(":", "", p)
  if (p in count) next
  count[p] = 0
  for (i = 7; i <= NF; i++) {
    q = $i
    if (q == p || ((p SUBSEP q) in edge)) { print "nbors: process " p " lists " q " wrongly"; bad = 1 }
    edge[p, q] = 1
    count[p]++
  }
}
END {
  n = 0
  top = 0
  for (p in count) {
    n++
    if (count[p] > top) top = count[p]
    if (count[p] < least || count[p] > most) {
      print "nbors: process " p " has " count[p] " neighbours"
      bad = 1
    }
  }
  if (n != procs) { print "nbors: " n " processes listed, expected " procs; bad = 1 }
  if (reach && top != most) { print "nbors: no process has " most " neighbours"; bad = 1 }
  for (k in edge) {
    split(k, e, SUBSEP)
    if (!((e[2] SUBSEP e[1]) in edge)) { print "nbors: " e[1] " lists " e[2] ", not the reverse"; bad = 1 }
  }
  exit bad
}
