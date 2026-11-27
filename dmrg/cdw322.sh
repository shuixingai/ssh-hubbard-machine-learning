#!/bin/bash
# V_c 附近的两态共存 / 滞回测试（A 论文，λ=0.85）
# 用法: bash cdw322.sh [L] [V] [U] [lambda]
# 默认: L=32, V=3.22, U=6, lambda=0.85
# 三个初态 neel / cdw / cdw_alt 同点跑；输出文件名自动带 _initcdw / _initcdw_alt，不会互相覆盖。
set -u

L=${1:-32}
V=${2:-3.22}
U=${3:-6}
LAM=${4:-0.85}

cd /home/weiyx/dmrg || exit 1

for INIT in neel cdw cdw_alt; do
  echo "=== L=$L V=$V U=$U lambda=$LAM init=$INIT start $(date +%H:%M:%S)"
  julia --project=. ssh_dmrg_qp.jl --L "$L" --lams "$LAM" \
        --alphas golden --Us "$U" --V "$V" --no-gap --init "$INIT"
  echo "=== L=$L V=$V U=$U lambda=$LAM init=$INIT done  $(date +%H:%M:%S)"
done

echo "=== ALL DONE $(date +%H:%M:%S)"