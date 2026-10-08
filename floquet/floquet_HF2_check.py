#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
floquet_HF2_check.py —— H_F 的 Omega 展开：**测量**各距离扇区的系数
===============================================================================
【⚠️ 本文档的开放问题已由 floquet_HF2_formula_check.py 解决（2026-10-06）】
   本脚本报出的 5.9601 / 1.0000 / 2.8001（staggered）等已由闭式给出解析解释：
       H_F = H_0 + (1/Om^2)( [H_0,[D,H_0]] - (1/4)[D,[D,H_0]] ) + O(Om^-4)
   且 1/Om 展开只含偶次幂（故 Omega^{-1} 与 Omega^{-3} 系数皆为零）。
   本脚本的测量数已由新脚本 K4 逐位复现；保留它作为“纯测量”的独立记录。
===============================================================================
模型：H(t) = H_0 + D cos(Omega t) + U sum n_up n_dn ， D = diag(V_i)

## 已严格成立（两条独立论证 + 数值验证）
  H_F^{(1)} = 0
  (a) 原框架：H_{±1} = D/2 = C 且 [C,C] = 0，Magnus 二阶的两个时间积分
      ∫_0^T sin(Omega t)dt 与 ∫_0^T t cos(Omega t)dt 恒为零。
  (b) 旋转框架：h~^{(m)}_{ij} = h_{ij} J_m(z_{ij})，z_{ij}=(V_i-V_j)/Omega，
      而 J_{-m}(z) = (-1)^m J_m(z)  =>  h~^{(-m)} = (-1)^m h~^{(m)}
      =>  [h~^{(m)}, h~^{(-m)}] == 0 恒成立。
  => 领头修正必为 Omega^{-2} ⇒ 实测残差每加倍 Omega 掉 4 倍 ✓（本脚本核验）

## ⚠️ 已撤回：我对 Omega_3 的手算
  我曾得到 H_F = H_0 - (1/12/Omega^2) sum_ij h_ij (V_i-V_j)^2 c†_i c_j，
  即「只重标度最近邻键、无在位势、无次近邻」。**这是错的。**
  实测（见输出）Omega^{-2} 扇区**同时存在**：对角（在位势）、距离1（最近邻）、距离2（次近邻），
  且最近邻系数 = (DeltaV)^2/4（= 纯 J_0 展开之值），而我手算给的是 (DeltaV)^2/12。
  => 手算那一步（Omega_3 的时间积分/结构）未通过核验，**不得引用**。
  => 但它**不影响** H_F^{(1)}=0 的结论（那是两条独立论证）。

## 本脚本做的事（只测量，不预设解析式）
  对幺正 U_F 用 Schur 分解取主值对数得精确 H_F = -Z diag(angle(lam)) Z† / T，
  然后按矩阵元的「距离」分扇区，报告 Omega^2 * max|H_F - H_0|，看它收敛到哪个常数。

用法
-------------------------------------------------------------------------------
    python floquet_HF2_check.py
    python floquet_HF2_check.py --L 6 --Omegas 20 40 80 160 320 640
"""
import argparse
import sys

import os
import sys

import numpy as np
from scipy.linalg import expm, schur

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floquet_ssh_probe import build_ssh, site_profiles


def exact_HF(H0, Vd, Om, nsteps):
    """H_F = i ln U_F / T 的主值分支（U_F 幺正 => 正规 => Schur 形对角）。"""
    T = 2.0 * np.pi / Om
    dt = T / nsteps
    dg = np.diag_indices_from(H0)
    U = np.eye(H0.shape[0], dtype=complex)
    for m in range(nsteps):
        H = H0.copy()
        H[dg] += Vd * np.cos(Om * (m + 0.5) * dt)
        U = expm(-1j * dt * H) @ U
    Tm, Z = schur(U, output="complex")
    return -Z @ np.diag(np.angle(np.diag(Tm))) @ Z.conj().T / T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--t1", type=float, default=0.7)
    ap.add_argument("--t2", type=float, default=1.0)
    ap.add_argument("--V", type=float, default=1.0)
    ap.add_argument("--Omegas", type=float, nargs="+",
                    default=[20.0, 40.0, 80.0, 160.0, 320.0, 640.0])
    args = ap.parse_args()

    L, t1, t2, V = args.L, args.t1, args.t2, args.V
    H0 = build_ssh(L, t1, t2)
    N = 2 * L
    dist = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))

    print("=" * 92)
    print("H_F 的 Omega 展开：各距离扇区的 Omega^2 系数（应收敛到常数）")
    print("=" * 92)
    print(f"  L = {L} (2L = {N} 格点)   t1 = {t1}   t2 = {t2}   V = {V}")
    print("  距离 0 = 在位势；距离 1 = 最近邻；距离 2 = 次近邻")

    for kind in ("staggered", "cell_alt", "quasi"):
        Vd = site_profiles(L, kind, V)
        rows, r0scale = {}, {}
        for Om in args.Omegas:
            nst = max(600, int(300 * Om / 20.0))
            d = exact_HF(H0, Vd, Om, nst) - H0
            rows[Om] = [float(np.max(np.abs(d[dist == dd]))) for dd in range(5)]
            r0scale[Om] = float(np.max(np.abs(d)))
        print(f"\n  --- {kind} ---")
        hdr = "  " + f"{'距离':>5s} " + " ".join(f"{Om:>10.0f}" for Om in args.Omegas)
        print(hdr)
        for dd in range(5):
            vals = [rows[Om][dd] * Om**2 for Om in args.Omegas]
            print(f"  {dd:5d} " + " ".join(f"{v:10.4f}" for v in vals))
        print("  （距离 >= 3 的系数若随 Omega 增大而衰减 => 那些是更高效阶）")
        # Omega^{-2} 标度核验
        rat = [r0scale[args.Omegas[i]] / r0scale[args.Omegas[i + 1]]
               for i in range(len(args.Omegas) - 1)]
        print(f"  每加倍 Omega 的残差比值 = {['%.2f' % x for x in rat]}   "
              f"(4.00 => H_F^{(1)} = 0，领头为 Omega^-2)")

    # 键系数对照（只对均匀 |dV| 的 staggered 给出干净解释）
    Vd = site_profiles(L, "staggered", V)
    Om = args.Omegas[-1]
    d = exact_HF(H0, Vd, Om, max(600, int(300 * Om / 20.0))) - H0
    m1 = dist == 1
    c_nn = float(np.max(np.abs(d[m1]))) * Om**2
    dv2 = 4.0 * V * V
    print("\n" + "=" * 92)
    print("最近邻扇区系数对照（staggered：处处 |dV| = 2V）")
    print("=" * 92)
    print(f"    实测          Omega^2 * max|HF-H0|_(距离1) = {c_nn:.6f}")
    print(f"    纯 J_0 展开    (dV)^2/4 = {dv2/4:.6f}   <== 实测与此一致")
    print(f"    我手算(已撤回) (dV)^2/12 = {dv2/12:.6f}")

    # ------------------------------------------------------------------
    # 扇区的「sigma_0 型（冗余）vs sigma_z 型（真物理）」判定
    #   d_0 != 0 且 d_z == 0  => 纯恒等 => 本征矢/标签不变 => 冗余
    #   在位势：A 格点与 B 格点**相同** => sigma_0；相反 => sigma_z
    #   次近邻：tA == tB => sigma_0；tA != tB => 真物理
    # ------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("扇区性质：sigma_0 型（冗余）还是 sigma_z 型（真物理）？")
    print("=" * 92)
    Om = 80.0
    for kind in ("staggered", "cell_alt", "quasi"):
        Vd = site_profiles(L, kind, V)
        d = exact_HF(H0, Vd, Om, 4800) - H0
        ons = np.diag(d).real
        A = ons[0::2]
        B = ons[1::2]
        tA = np.array([d[i, i + 2].real for i in range(0, N - 2, 2)])
        tB = np.array([d[i, i + 2].real for i in range(1, N - 2, 2)])
        same_ons = np.max(np.abs(A - B))
        same_nnn = np.max(np.abs(tA - tB))
        print(f"\n  --- {kind} ---")
        print(f"    在位势  A 格点 = {np.round(A, 6)}")
        print(f"            B 格点 = {np.round(B, 6)}")
        print(f"            |A-B|max = {same_ons:.3e}  "
              f"=> {'sigma_0 型（冗余）' if same_ons < 1e-9 else 'sigma_z 型（真物理）'}")
        print(f"    次近邻  tA(A-A) = {np.round(tA, 6)}")
        print(f"            tB(B-B) = {np.round(tB, 6)}")
        print(f"            |tA-tB|max = {same_nnn:.3e}  "
              f"=> {'sigma_0 型（冗余）' if same_nnn < 1e-9 else 'sigma_z 型（真物理）'}")


if __name__ == "__main__":
    main()
