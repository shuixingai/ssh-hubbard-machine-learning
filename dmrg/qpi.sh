#!/bin/bash
# Charge-channel S(pi) = n_stag_sq  (added 2026-11-09, see memory 11.12)
# seed-offset 9 -> filename gets _so9, so the existing 11-point files are NOT overwritten
# points: 2.0 (uniform baseline), 2.2/2.3 (the disputed step), 2.4 (already ordered),
#         3.0 (positive control, known strong CDW)
cd /home/weiyx/dmrg || exit 1
for V in 2.0 2.2 2.3 2.4 3.0; do
  echo "=== V=$V so9 start $(date +%H:%M:%S)"
  julia --project=. ssh_dmrg_qp.jl --L 32 --lams 0.85 \
        --alphas golden --Us 4 --V "$V" --no-gap --seed-offset 9
  echo "=== V=$V so9 done  $(date +%H:%M:%S)"
done
echo "=== ALL DONE $(date +%H:%M:%S)"
