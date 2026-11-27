#!/bin/bash
# lamdep.sh —— λ 依赖的转变陡度测试（4 点）
#   λ=0 与 0.3，各取 V=2.2、2.3
#   目的：看准周期调制是否在"抹平"这个 crossover
#   估计 4 × ~400 s ≈ 27 min
cd /home/weiyx/dmrg || exit 1
for LAM in 0 0.3; do
  for V in 2.2 2.3; do
    echo "=== lam=$LAM V=$V $(date +%H:%M:%S)"
    julia --project=. ssh_dmrg_qp.jl --L 32 --lams "$LAM" --alphas golden --Us 4 --V "$V" --no-gap
  done
done
echo ALLDONE
