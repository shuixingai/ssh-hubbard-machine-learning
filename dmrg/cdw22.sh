#!/bin/bash
# V=2.2, lambda=0.85, L=32, U=4: does a CDW initial state find a BULK-ORDERED
# state at the same energy as the neel run? (see memory sec 9.34)
# neel reference: E0 = 42.508826, chi = 354, bulk amplitude ~0
cd /home/weiyx/dmrg || exit 1
for INIT in cdw cdw_alt; do
  echo "=== V=2.2 init=$INIT start $(date +%H:%M:%S)"
  julia --project=. ssh_dmrg_qp.jl --L 32 --lams 0.85 \
        --alphas golden --Us 4 --V 2.2 --no-gap --init "$INIT"
  echo "=== V=2.2 init=$INIT done  $(date +%H:%M:%S)"
done
echo "=== ALL DONE $(date +%H:%M:%S)"
