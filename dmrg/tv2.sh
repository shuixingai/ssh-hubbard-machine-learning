#!/bin/bash
# ============================================================================
# (a) REFINE the spinless boundary shift:  V_c(lam)/V_c(0) = 1 - kappa*lam^2
#
# First pass (spinless_tv.jl, L=64 only, V step 0.3) gave kappa = 0.64 +- 0.05
# while the single-particle estimate is 2.17.  This run fixes the two known
# weaknesses: V step 0.3 -> 0.1 (the crossing was interpolated over 0.3!), and
# only one L -> three L (48 / 64 / 80).
#
# Cost: 3 L x 5 lam x 2 phi x 7 V = 210 DMRG runs, L up to 80, chi <= 400.
#       Estimate 1.5-3 h.  MUST be run with nohup.
#
# WHAT WOULD SETTLE IT
#   * kappa identical at L = 48 / 64 / 80  ->  a clean single number, (b) is worth doing
#   * kappa drifting with L                ->  the number is an artefact, stop and rethink
#   * lam^4 coefficient d ~ 0              ->  the lam^2 law is exact to lam = 0.85
#   * d > 0 and large                      ->  the lam = 0.85 point really does break it
#
# CHECK THE chi COLUMN.  If chi sits at the first maxdim (50) the point is not
# converged; raise nsweeps (3rd arg of spinless_tv2.jl) and rerun that L.
# ============================================================================
cd /home/weiyx/dmrg || exit 1
for L in 64 48 80; do
  echo "=== L=$L  start $(date +%H:%M:%S)"
  julia --project=. spinless_tv2.jl $L 400 12
  echo "=== L=$L  done  $(date +%H:%M:%S)"
done
echo "=== ALL DONE $(date +%H:%M:%S)"
