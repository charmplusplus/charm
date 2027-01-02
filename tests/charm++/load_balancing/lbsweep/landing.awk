# lbsweep output with +LBDebug 1 under a CentralLB balancer deciding on PE 0
# (the landing rows of the Makefile): each "orders to landing" time must be at
# most the step's duration in PE 0's "CharmLB> <name>: PE [0] step <n>
# finished at <t> duration <s> s". Both are PE 0's clock, and that interval
# contains the other: it starts in ProcessAtSync, before PE 0 receives its
# orders, and ends in CheckMigrationComplete, after LBManager::ResumeClients
# prints the line. 0.001 ms covers the rounding of the two printed values.
# TreeLB's "[0] lb time" and DistBaseLB's "finished ... duration" are read
# before LBManager::ResumeClients, so they bound nothing.
function fail(msg) { print "landing.awk: " msg; bad = 1 }
{ sub(/\r$/, "") }
/^CharmLB> [A-Za-z]+ step [0-9]+: orders to landing / {
  n++; step[n] = $4 + 0
  t = $0; sub(/.*orders to landing /, "", t); sub(/ ms.*/, "", t)
  land[n] = t + 0
}
/^CharmLB> .*: PE \[0\] step [0-9]+ finished at .* duration / {
  s = $0; sub(/.* step /, "", s); sub(/ .*/, "", s)
  d = $0; sub(/.* duration /, "", d); sub(/ .*/, "", d)
  dur[s + 0] = d * 1000
}
END {
  if (n == 0) fail("no orders-to-landing line")
  for (i = 1; i <= n; i++) {
    if (!(step[i] in dur)) { fail("step " step[i] ": no step duration on PE 0"); continue }
    if (land[i] > dur[step[i]] + 0.001)
      fail(sprintf("step %d: orders to landing %.3f ms, longer than the step's %.3f ms",
                   step[i], land[i], dur[step[i]]))
  }
  exit bad
}
