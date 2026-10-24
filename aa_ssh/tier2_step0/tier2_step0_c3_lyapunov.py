#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tier2_step0_c3_lyapunov.py —— Tier-2 Step 0 计算项 C3：ε_c(λ) 复算（验收闸门）
================================================================================
目的：证明本任务的单粒子约定与主线完全一致（简报 §5 C3）。

做法（照抄简报，不另立口径）：
- 直接 import 上游引擎 aa_ssh_lyap_engine.py（纯 numpy，无 numba 依赖）⇒ 零口径漂移
- 能量网格 E ∈ [−2.2, 2.2]，nE = 241
- α = golden（无理，0.6180339887498949，引擎常数 ALPHA_G），φ = 0，v/w = 0.7，w = 1
- 转移矩阵两 N 标度：N₁ = 8000, N₂ = 96000，r = γ(N₂)/γ(N₁)，扩展判据 r < 0.35
- ε_c = 稳健段（连续 ≥3 网格点）的扩展区上界，段中点口径（window_stats 的 'hi'）
- λ 网格 = 主 7 值 + 验收点 0.10（简报 §2.2 验收要求 ε_c(0.10)≈1.696、ε_c(0.90)≈0.105）

验收闸门（简报 §9.2）：ε_c(0.10)、ε_c(0.90) 与 §2.2 差超过 ±0.02 ⇒ 停，先修约定。
【注意】C1 已判 P1 不成立、(A) 不做；C3 属于 (B) 的约定对账（证明单粒子约定与主线一致），
        无论 (A) 与否都必须通过，否则后续 C4/C5 不可信。

输出（中间 npz，最终由 assemble 脚本合并）：
  C3_eps_c  (8,)   λ = [0.10] + LAMS 对应的 ε_c（段中点口径；全局域时为 nan）
  C3_cover  (8,)   扩展区总能量宽度（cover_pts·dE）
  C3_nseg   (8,)   稳健扩展段段数
  C3_segs   (8,) object  各 λ 的稳健段列表 [(lo, hi), ...]
  C3_lam    (8,)   本计算项自己的 λ 网格（比 meta_lam 多一个 0.10）
  C3_gamma1, C3_gamma2, C3_r  (8,241)  γ(E) 曲线与比值（原始数据，供报告/复核）
  C3_Egrid  (241,)
"""

import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Users\32493\Desktop\data_creation\aa_ssh")
import aa_ssh_lyap_engine as eng   # 上游只读引擎，直接复用（不复制公式）

W = 1.0
V = 0.7
LAMS_MAIN = [0.30, 0.60, 0.75, 0.90, 0.95, 0.97, 0.99]
LAM_ACCEPT = 0.10                   # 验收点（简报 §2.2）
LAMS_C3 = [LAM_ACCEPT] + LAMS_MAIN  # 0.10 在前

N1, N2 = 8000, 96000
E_MIN, E_MAX, NE = -2.2, 2.2, 241

OUT_DIR = r"C:\Users\32493\Desktop\data_creation\aa_ssh\tier2_step0"
NPZ_OUT = OUT_DIR + r"\tier2_step0_c3.npz"

# 验收目标（简报 §2.2 / §5 C3）
ACCEPT = {0.10: 1.696, 0.90: 0.105}
TOL = 0.02


def main():
    t_all = time.time()
    print(f"Python: {sys.executable}")
    print(f"numpy:  {np.__version__}")
    print(f"引擎:    aa_ssh_lyap_engine（{eng.__name__}，直接 import，零口径漂移）")
    print(f"参数:    v/w={V}/{W}，α=golden={eng.ALPHA_G}，φ=0，N₁={N1}，N₂={N2}，"
          f"E∈[{E_MIN},{E_MAX}] nE={NE}")
    print(f"λ 网格:  {LAMS_C3}（0.10 为验收点）")

    EF = np.linspace(E_MIN, E_MAX, NE)
    n_lam = len(LAMS_C3)
    eps_c = np.full(n_lam, np.nan)
    cover = np.zeros(n_lam)
    nseg = np.zeros(n_lam, dtype=int)
    segs_arr = np.empty(n_lam, dtype=object)
    g1_all = np.zeros((n_lam, NE))
    g2_all = np.zeros((n_lam, NE))
    r_all = np.zeros((n_lam, NE))

    for il, lam in enumerate(LAMS_C3):
        t0 = time.time()
        seq = eng.w_seq(N2, W, lam, eng.ALPHA_G, 0.0)
        g1, g2, r, lab = eng.classify(EF, seq, V, N1, N2)
        st = eng.window_stats(EF, lab)
        g1_all[il], g2_all[il], r_all[il] = g1, g2, r
        segs_arr[il] = np.array(st["segs"], dtype=float).reshape(-1, 2)
        nseg[il] = st["nseg"]
        cover[il] = st["cover"]
        if st["found"]:
            eps_c[il] = st["hi"]          # 段中点口径上界 = ε_c
            print(f"  λ={lam:.2f}  ε_c={eps_c[il]:+.6f}  cover={cover[il]:.4f}  "
                  f"nseg={nseg[il]}  扩展区[{st['lo_lo']:+.4f},{st['hi_lo']:+.4f}]  "
                  f"γ_min(N₂)={g2.min():.3e}  [{time.time()-t0:.1f}s]")
        else:
            print(f"  λ={lam:.2f}  ε_c=nan（无稳健扩展段 ⇒ 全局域）  "
                  f"γ_min(N₂)={g2.min():.3e}  [{time.time()-t0:.1f}s]")

    # 验收闸门
    print("\n[验收] 简报 §2.2 对照（容差 ±0.02）：")
    ok = True
    for lam, target in ACCEPT.items():
        got = eps_c[LAMS_C3.index(lam)]
        dev = abs(got - target)
        this_ok = dev <= TOL
        ok = ok and this_ok
        print(f"  ε_c(λ={lam:.2f}) = {got:+.6f}  vs  {target:+.3f}  "
              f"|Δ|={dev:.4f}  {'通过' if this_ok else '不通过'}")
    print(f"[闸门] C3 验收{'通过' if ok else '不通过'}")

    np.savez(NPZ_OUT,
             C3_eps_c=eps_c, C3_cover=cover, C3_nseg=nseg, C3_segs=segs_arr,
             C3_lam=np.array(LAMS_C3),
             C3_gamma1=g1_all, C3_gamma2=g2_all, C3_r=r_all,
             C3_Egrid=EF,
             meta_v=np.float64(V), meta_w=np.float64(W),
             meta_alpha_engine=np.float64(eng.ALPHA_G))
    print(f"\n已保存: {NPZ_OUT}")
    print(f"总耗时 {time.time()-t_all:.1f}s")
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
