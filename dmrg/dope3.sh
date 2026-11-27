#!/bin/bash
# Control point for the doped soliton lattice (memory 11.13 -- doped escape route).
# Same everything as dope2.sh (V=3, N=30) but lam = 0  ->  w_n = w = 1 constant.
# Purpose: gate-0 C-class test.  If the soliton node positions at V=3 are identical
# with and without the quasiperiodic modulation, the positions are a closed form of
# (N,L,boundary) and carry ZERO information -> this axis is dead, stop here.
# If lam=0 gives different positions (or none), the modulation is doing real work
# and the phi-scan at V=3 becomes worth running.
cd /home/weiyx/dmrg || exit 1
echo "=== N=30 lam=0 V=3 start $(date +%H:%M:%S)"
julia --project=. ssh_dmrg_qp.jl --L 32 --lams 0 --alphas golden --Us 4 \
      --V 3 --no-gap --npart 30
echo "=== done $(date +%H:%M:%S)"
