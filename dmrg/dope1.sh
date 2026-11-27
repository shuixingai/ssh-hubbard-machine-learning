#!/bin/bash
# First doped point (memory 11.13).  L=32, U=4, lambda=0.3, V=2, npart=30
# n = 0.9375  ->  2k_F = pi*n = 2.945 ; 2pi - q_m = 2.400 (q_m = 2*pi*alpha)
#   => |2k_F - (2pi - q_m)| = 0.545  =>  beat period 2*pi/0.545 ~ 11.5 sites  (visible on L=32)
# Initial state: 15 doublons + 17 holes, alternating, 2 solitons spread evenly.
# Self-check printed at start: electron count == 30, wall count == |2*15-32| == 2
cd /home/weiyx/dmrg || exit 1
echo "=== N=30 lam=0.3 V=2 start $(date +%H:%M:%S)"
julia --project=. ssh_dmrg_qp.jl --L 32 --lams 0.3 --alphas golden --Us 4 \
      --V 2 --no-gap --npart 30
echo "=== done $(date +%H:%M:%S)"
