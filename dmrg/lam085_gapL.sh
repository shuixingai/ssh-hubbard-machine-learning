#!/bin/bash
# ============================================================================
# 2026-11-24  spinful λ=0.85, U=6：PI-CDW 转变是「Ising 连续」还是「一阶」？
#
# 与 u_scaling.sh 的唯一区别：**去掉 --no-gap**。要 `charge_gap` 这一列。
#
# 判据（写完数据后按 dump_gapL.jl 读）：
#   连续 (Ising, z=1)  ->  gap_min(L) ~ 1/L      log-log 斜率 ~ -1
#   一阶 (相分离)      ->  最低激发是畴壁移动     gap ~ 1/L^2  斜率 ~ -2
#   附加：一阶在 V_c 处 sig 串会多出一个域壁（半链一个相位）
#
# 用法（一条一条发，不要并发；都带 nohup）：
#   nohup bash lam085_gapL.sh 32 "2.90 2.95 3.00 3.05 3.10" > gap_L32.log 2>&1 &
#   nohup bash lam085_gapL.sh 48 "3.00 3.05"                > gap_L48.log 2>&1 &
#   nohup bash lam085_gapL.sh 64 "3.00 3.05"                > gap_L64.log 2>&1 &
#
# 成本（估）：--no-gap 单点 L=64 ≈ 570 s；带隙多算 N±1 两个扇区 => 约 3x
#   L=32  ~8  min/点
#   L=48  ~18 min/点
#   L=64  ~28 min/点
#
# ⚠️ 覆盖：文件名 sha8 只含 (L,v,w,phi,V,lams,alphas,Us)，**不含 no_gap**
#    => 与既有 --no-gap 点同 (L,λ,U,V) 会覆盖旧 jld2。
#    新文件是严格超集（同一态 + charge_gap），但想留旧的就先备份：
#      mkdir -p bak_nogap && cp -a dmrg_qp_L*_v0.7_w1.0_nl1_na1_nU1_*.jld2 bak_nogap/
# ============================================================================
cd /home/weiyx/dmrg || exit 1

L=${1:?用法: bash lam085_gapL.sh <L> "<V1 V2 ...>"}
VS=${2:?缺 V 列表，例如 "3.00 3.05"}
LAM=0.85
U=6

for V in $VS; do
  echo "=== L=$L lam=$LAM U=$U V=$V  start $(date +%H:%M:%S)"
  julia --project=. ssh_dmrg_qp.jl --L "$L" --lams "$LAM" --alphas golden --Us "$U" --V "$V"
  echo "=== L=$L lam=$LAM U=$U V=$V  done  $(date +%H:%M:%S)"
done

echo "=== ALL DONE $(date +%H:%M:%S)"
