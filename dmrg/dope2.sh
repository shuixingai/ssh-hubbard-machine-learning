#!/bin/bash
# Second doped point (memory 11.13).  V=3 (deep ordered side) at n=30/32=0.9375
# Purpose: V=2 was still in the disordered/Friedel regime -> raise V until the
# incommensurate CDW is robust, then look at the solitons (2 holes => 2 walls).
cd /home/weiyx/dmrg || exit 1
echo "=== N=30 lam=0.3 V=3 start $(date +%H:%M:%S)"
julia --project=. ssh_dmrg_qp.jl --L 32 --lams 0.3 --alphas golden --Us 4 \
      --V 3 --no-gap --npart 30
echo "=== done $(date +%H:%M:%S)"
