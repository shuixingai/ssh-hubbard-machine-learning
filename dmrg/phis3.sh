#!/bin/bash
# ============================================================================
# phi-scan at V=3.0 -- the SHARP-wall regime.
#
# Why a second phi-scan:
#   At V=2.3 the wall moves with phi (bond ~20.5 / 18.5 / 16.5 / 16.5 for
#   phi = 0/0.25/0.5/0.75) BUT the transition region is 2-3 bonds wide, the two
#   estimators disagree, and chi=268.  At V=2.7-3.0 the wall is a SINGLE sharp
#   bond and chi is only 65-76, i.e. 4x cheaper.
#
# Pre-registered decision (do not move it afterwards):
#   wall stays at 16 for every phi  -> "sharp => insensitive, sensitive =>
#       not sharp"  =>  the wall-position axis is structurally dead.  Stop.
#   wall moves                      -> sharp AND phi-sensitive  =>  alive,
#       promote to an 8-point scan plus a second L.
#
# Settings: L=32, lam=0.85, alpha=golden, U=4, V=3.0, half filling.
# phi=0 is already on disk (file ccacfb19, wall=16) -> only 3 new points.
# --no-gap: only the density profile and E0 are needed.
# ============================================================================
cd /home/weiyx/dmrg || exit 1
for P in 0.25 0.5 0.75; do
  echo "=== V=3.0 phi=$P  start $(date +%H:%M:%S)"
  julia --project=. ssh_dmrg_qp.jl --L 32 --lams 0.85 --alphas golden --Us 4 \
        --V 3 --phi $P --no-gap
  echo "=== V=3.0 phi=$P  done  $(date +%H:%M:%S)"
done
echo "=== ALL DONE $(date +%H:%M:%S)"
