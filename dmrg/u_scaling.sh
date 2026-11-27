#!/bin/bash
# ============================================================================
# (c) SPINFUL U-scaling: is the CDW boundary generically  V_c ~ U/2 , and does
#     the bond-modulation shift shrink as U grows?
#
# Reason: at t = 0, half filling, the two candidate states are
#     (1,1,1,1) uniform : U-energy 0   , V-energy V  per site  ->  V
#     (2,0,2,0) CDW      : U-energy U/2 , V-energy 0           ->  U/2
#   =>  V_c(t=0) = U/2 exactly.  At U = 4 we measured V_c = 2.3 vs U/2 = 2.0.
#   => the boundary is ATOMIC; the bond modulation only reaches it through the
#      small t-dependent correction, which is why it moves by 3.5%, not 51%.
#
# TEST: run the same V window around U/2 at U = 6 and U = 8, for lam = 0 and 0.85.
#     * V_c tracks U/2                          -> atomic boundary confirmed
#     * the lam = 0.85 shift shrinks as U grows -> the shift lives in the t part
#
# Cost: 2 U x 2 lam x 5 V = 20 runs, L=32 half filling, nsweeps = 20 (driver default).
#       Estimate 2-4 h.  MUST be run with nohup.
#
# AFTERWARDS, read amp_s (the established estimator of the step) with:
#     cd /home/weiyx/dmrg && for U in 6 8; do for L in 0 0.85; do \
#       echo "--- U=$U lam=$L"; julia --project=. dump_env.jl $L $U; done; done
#   V_c is where amp_s jumps.  Compare U=6 and U=8, and lam=0 vs lam=0.85.
# ============================================================================
cd /home/weiyx/dmrg || exit 1
for U in 6 8; do
  if [ "$U" = "6" ]; then VS="2.6 2.8 3.0 3.2 3.4"; else VS="3.6 3.8 4.0 4.2 4.4"; fi
  for LAM in 0 0.85; do
    for V in $VS; do
      echo "=== U=$U lam=$LAM V=$V  start $(date +%H:%M:%S)"
      julia --project=. ssh_dmrg_qp.jl --L 32 --lams $LAM --alphas golden --Us $U \
            --V $V --no-gap
      echo "=== U=$U lam=$LAM V=$V  done  $(date +%H:%M:%S)"
    done
  done
done
echo "=== ALL DONE $(date +%H:%M:%S)"
