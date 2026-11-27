#!/bin/bash
# ============================================================================
# LAST structural gate  (memory: ml-label-feasibility-gate  §11.15 D)
#
# Question: the half-filled CDW has exactly ONE phase-slip bond.  At phi=0 it
# sits on bond 20, while the mirror-invariant bond of a 31-bond chain is 16,
# so the modulation buys a displacement of +4 bonds.  Does that displacement
# MOVE when we change the phase phi?
#
#   moves      -> the modulation really does position the wall; axis ALIVE
#   stays put  -> the position is a closed form of (N,L,boundary)  -> C class
#                 -> gate-0 kill, and the charge-order axis is closed for good
#
# Settings: L=32, lam=0.85, alpha=golden, U=4, V=2.3  (largest displacement = 4
# bonds, best sensitivity point; chi ~= 268, well under the 1000 cap).
# phi=0 is ALREADY on disk from the V-scan -> only phi=0.25/0.5/0.75 are new.
# --no-gap: only the density profile and E0 are needed, skip the gap ladder.
# ============================================================================
cd /home/weiyx/dmrg || exit 1
for P in 0.25 0.5 0.75; do
  echo "=== phi=$P  start $(date +%H:%M:%S)"
  julia --project=. ssh_dmrg_qp.jl --L 32 --lams 0.85 --alphas golden --Us 4 \
        --V 2.3 --phi $P --no-gap
  echo "=== phi=$P  done  $(date +%H:%M:%S)"
done
echo "=== ALL DONE $(date +%H:%M:%S)"
