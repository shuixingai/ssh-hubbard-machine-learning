#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
floquet_HF2_formula_check.py —— 核验 H_F 的 Omega 展开闭式（含奇偶性定理）
================================================================================
模型:  H(t) = H_0 + D cos(Omega t),   D = diag(V_i),  H_0 = SSH (OBC, 2L 格点)

## 【定理 1】H_F 的 1/Omega 展开只含偶次幂
   H(t) 实对称且 H(T-t) = H(t)  =>  U_F 复对称:  U_F^T = U_F
   且 Omega -> -Omega (T = 2pi/Omega 带号) 时  U_F(-Om) = U_F(Om)^{-1} = conj(U_F(Om))
   =>  H_F = i ln U_F / T 是**实对称**，且 H_F(-Om) = H_F(Om)
   =>  泰勒级数里 Omega^{-1}, Omega^{-3}, ... 系数全为零。

## 【定理 2】Omega^{-2} 阶闭式（旋转框架 + Magnus，本脚本主核验对象）
   W(t) = exp(-i D sin(Om t)/Om)   =>  W(0) = W(T) = 1  =>  U_F = U'
   H'(t) = sum_ij h_ij exp(i (V_i-V_j) sin(Om t)/Om) c+_i c_j
         = sum_m e^{i m Om t} h~^{(m)},     h~^{(m)}_ij = h_ij J_m((V_i-V_j)/Om)
   阶数计数  H_F^{[Omega_n]} = O(Om^{1-n-sum|m_j|})  =>  Om^{-2} 阶只有 n=1,2:
     Omega_1 -> h~^{(0)}
     Omega_2 -> 精确闭式 (2/Om) sum_{m odd>=1} [h~^{(0)}, h~^{(m)}]/m
                (I(m,n) 三类非零中 n=-m 类因 h~^{(-m)}=(-1)^m h~^{(m)} 恒零，余两类合并)
     Omega_3 -> 要到 Om^{-2} 需 sum|m_j| = 0  =>  [h~^{(0)},[h~^{(0)},h~^{(0)}]] = 0
   取 J_0(z)=1-z^2/4+..., J_1(z)=z/2+... (z_ij=(V_i-V_j)/Om)，且
     [h~^{(0)},h~^{(1)}] = (1/2Om)[H_0,[D,H_0]] + O(Om^{-3})
   =>  H_F = H_0 + (1/Om^2) ( [H_0,[D,H_0]] - (1/4)[D,[D,H_0]] ) + G_4/Om^4 + ...

   矩阵元 (tau_i = h_{i,i+1} = t1 (i 偶) / t2 (i 奇)):
      在位   (i,i)    :  2 sum_{j~i} tau_ij^2 (V_j - V_i)
      最近邻 (i,i+1)  :  -(1/4) tau_i (V_i - V_{i+1})^2       (= 纯 J_0 展开)
      次近邻 (i,i+2)  :  tau_i tau_{i+1} (2 V_{i+1} - V_i - V_{i+2})
      距离 >=3        :  0

## 核验项
  K1  原框架 vs 旋转框架 两条独立实现 exact H_F  -> 一致
  K2  奇偶性: H_F 实对称; 2-项 Magnus 闭式残差比值 ~16 (=> Om^{-3}=0), 非 8
  K3  Om^2 (H_F-H_0) 逐扇区 vs 闭式; 残差 (Om^2 res) 收敛到常数 (=|G_4|)
  K4  复现 floquet_HF2_check.py 实测数
  K5  结构核验: [H_0,K_1] 最近邻元==0; K_2 只在最近邻; 闭式距离>=3 ==0
  K6  Omega^{-4} 系数 |G_4| 的收敛（比值->1）

用法
--------------------------------------------------------------------------------
    python floquet_HF2_formula_check.py
    python floquet_HF2_formula_check.py --L 6 --t1 0.7 --t2 1.0 --V 1.0
"""
import argparse
import sys

import os
import sys

import numpy as np
from scipy.linalg import expm, schur
from scipy.special import jv

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floquet_ssh_probe import build_ssh, site_profiles, floquet_U_rotframe

LOG = []
FAILS = []


def say(s=""):
    print(s)
    LOG.append(s)


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        say(f"      [!!] {msg}")


# ---------------------------------------------------------------------------
def _logU(U, T):
    """H_F = i ln U / T 主值分支。U 幺正 => 正规 => Schur 形对角。
    (防退化：np.linalg.eig 对退化幺正矩阵给非正交本征矢 —— 此前踩过的坑)"""
    Tm, Z = schur(U, output="complex")
    return -Z @ np.diag(np.angle(np.diag(Tm))) @ Z.conj().T / T


def exact_HF_orig(H0, Vd, Om, nsteps):
    """原框架直接时间演化（中点法，与 floquet_HF2_check.py 同路线）。"""
    T = 2.0 * np.pi / Om
    dt = T / nsteps
    dg = np.diag_indices_from(H0)
    U = np.eye(H0.shape[0], dtype=complex)
    for m in range(nsteps):
        H = H0.copy()
        H[dg] += Vd * np.cos(Om * (m + 0.5) * dt)
        U = expm(-1j * dt * H) @ U
    return _logU(U, T), U


def formula_HF2(H0, Vd):
    """Omega^2*(H_F - H_0) 的闭式预测矩阵。"""
    D = np.diag(Vd.astype(complex))
    K1 = D @ H0 - H0 @ D                      # [D,H_0]
    K2 = D @ K1 - K1 @ D                      # [D,[D,H_0]]
    return (H0 @ K1 - K1 @ H0) - 0.25 * K2    # [H_0,[D,H_0]] - (1/4)[D,[D,H_0]]


def magnus2_pred(H0, Vd, Om):
    """h~(0) + (2/Om) sum_{m odd} [h~(0),h~(m)]/m  —— Om_2 的**未展开**精确闭式。"""
    dV = Vd[:, None] - Vd[None, :]
    f0 = H0 * jv(0, dV / Om)
    acc = np.zeros_like(H0)
    for m in range(1, 12, 2):
        fm = H0 * jv(m, dV / Om)
        acc += (f0 @ fm - fm @ f0) / m
    return f0 + (2.0 / Om) * acc


def sect(M, dist, nmax=4):
    return [float(np.max(np.abs(M[dist == d]))) if np.any(dist == d) else 0.0
            for d in range(nmax)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--t1", type=float, default=0.7)
    ap.add_argument("--t2", type=float, default=1.0)
    ap.add_argument("--V", type=float, default=1.0)
    ap.add_argument("--Omegas", type=float, nargs="+",
                    default=[20.0, 40.0, 80.0, 160.0, 320.0])
    args = ap.parse_args()

    L, t1, t2, V = args.L, args.t1, args.t2, args.V
    H0 = build_ssh(L, t1, t2)
    N = 2 * L
    dist = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    KINDS = ("staggered", "cell_alt", "quasi", "random", "uniform")
    prof = {k: site_profiles(L, k, V) for k in KINDS}
    nst = lambda Om: max(600, int(300 * Om / 20.0))       # noqa: E731
    ex = {}
    for k in KINDS:
        for Om in args.Omegas:
            ex[(k, Om)] = exact_HF_orig(H0, prof[k], Om, nst(Om))

    say("=" * 94)
    say("H_F 的 Omega 展开闭式核验")
    say("  定理1: 1/Omega 展开只含偶次幂   (实对称 + Omega 偶性)")
    say("  定理2: H_F = H_0 + (1/Om^2)( [H_0,[D,H_0]] - (1/4)[D,[D,H_0]] ) + O(Om^-4)")
    say("=" * 94)
    say(f"  L = {L} (2L = {N})   t1 = {t1}   t2 = {t2}   V = {V}")
    say("  距离 0 = 在位势；1 = 最近邻；2 = 次近邻；>=3 应为更高阶")

    # =====================================================================
    say("\n" + "=" * 94)
    say("K1  原框架 vs 旋转框架：同一 U_F 的两条独立实现")
    say("=" * 94)
    say("    注：两条路径的差只受积分器离散误差限制，应为 c/Om^4")
    K1_OMS = [o for o in (40.0, 80.0) if o in args.Omegas] or list(args.Omegas[-2:])
    OMREF = 80.0 if 80.0 in args.Omegas else args.Omegas[-1]
    for k in KINDS:
        for Om in K1_OMS:
            b = _logU(floquet_U_rotframe(H0, prof[k], Om, nst(Om)),
                      2.0 * np.pi / Om)
            r = float(np.max(np.abs(ex[(k, Om)][0] - b)))
            say(f"    {k:>10s}  Om={Om:6.0f}   max|dH_F| = {r:.3e}   "
                f"Om^4*max|dH_F| = {r * Om**4:.4f}")
            check(r * Om**4 < 0.2, f"K1 {k} Om={Om} 两条路径不一致 {r:.2e}")

    # =====================================================================
    say("\n" + "=" * 94)
    say("K2a 定理1 必要条件：H_F 实对称（虚部/非对称部分 = 0）")
    say("=" * 94)
    for k in KINDS:
        hf = ex[(k, OMREF)][0]
        mi = float(np.max(np.abs(hf.imag)))
        mt = float(np.max(np.abs(hf - hf.T)))
        say(f"    {k:>10s}  max|Im H_F| = {mi:.3e}   max|H_F - H_F^T| = {mt:.3e}")
        check(mi < 1e-10 and mt < 1e-10, f"K2a {k} H_F 非实对称")

    say("\n" + "=" * 94)
    say("K2b 定理1 核心：2-项 Magnus 闭式（本身严格偶）的残差标度")
    say("=" * 94)
    say("    预测: h~(0) + (2/Om) sum_{m odd} [h~(0),h~(m)]/m")
    say("    残差比值 16.0 => Omega^{-3} 系数为零（奇次幂全灭）；若是 8.0 => 有 Omega^{-3}")
    for k in ("staggered", "cell_alt", "quasi", "random"):
        res = {}
        for Om in args.Omegas:
            res[Om] = float(np.max(np.abs(
                ex[(k, Om)][0] - magnus2_pred(H0, prof[k], Om))))
        rat = [res[args.Omegas[i]] / res[args.Omegas[i + 1]]
               for i in range(len(args.Omegas) - 1)]
        say(f"    {k:>10s} 残差比值 = {['%.3f' % x for x in rat]}")
        check(rat[-1] > 14.0, f"K2b {k} 残差标度 {rat[-1]:.2f} 非 Om^-4（=> 存在 Om^-3 项）")

    # =====================================================================
    say("\n" + "=" * 94)
    say("K3  Om^2*(H_F-H_0) 逐扇区：exact vs 闭式；残差应 ~ Om^-2")
    say("=" * 94)
    for k in KINDS:
        F2 = formula_HF2(H0, prof[k])
        say(f"\n    --- {k} ---")
        say("      " + f"{'Om':>7s} {'扇区':>4s} {'exact*Om^2':>13s} {'闭式':>13s} "
            f"{'|差|':>11s} {'Om^2|差|':>10s}")
        g4 = {}
        for Om in args.Omegas:
            d = ex[(k, Om)][0] - H0
            e = sect(d * Om**2, dist, 4)
            f_ = sect(F2, dist, 4)
            g4[Om] = max(abs(e[dd] - f_[dd]) * Om**2 for dd in range(4))
            for dd in range(4):
                say(f"      {Om:7.0f} {dd:4d} {e[dd]:13.6f} {f_[dd]:13.6f} "
                    f"{abs(e[dd]-f_[dd]):11.3e} {abs(e[dd]-f_[dd])*Om**2:10.4f}")
        rat = [g4[args.Omegas[i]] / g4[args.Omegas[i + 1]]
               for i in range(len(args.Omegas) - 1)]
        say(f"      |G_4| = Om^2|差|_max 收敛: {['%.4f' % g4[o] for o in args.Omegas]}")
        if np.max(np.abs(F2)) < 1e-14:
            ab = float(np.max(np.abs(ex[(k, args.Omegas[-1])][0] - H0)))
            say(f"      闭式恒为 0（均匀驱动 V_i==V 是精确 no-op）；"
                f"exact 的 max|H_F-H_0| = {ab:.2e}（= 积分器噪声）-> 通过")
            check(ab < 1e-5, f"K3 {k} 闭式为零但 exact 非零 {ab:.2e}")
        else:
            say(f"      相邻比值 = {['%.3f' % x for x in rat]}   "
                f"(->1.00 表示闭式精确到 Om^-2)")
            check(abs(rat[-1] - 1.0) < 0.02, f"K3 {k} |G_4| 未收敛, 比值 {rat[-1]:.3f}")

    # =====================================================================
    say("\n" + "=" * 94)
    say("K4  与 floquet_HF2_check.py 的实测数对照")
    say("    旧脚本默认 Omegas 一直加到 640，报出 staggered 5.9601/1.0000/2.8001、")
    say("    cell_alt 4.0000/1.0000/1.4000、quasi 4.9783/0.6346/2.3952")
    say("=" * 94)
    OLD = {"staggered": (5.9601, 1.0000, 2.8001),
           "cell_alt": (4.0000, 1.0000, 1.4000),
           "quasi": (4.9783, 0.6346, 2.3952)}
    for k in ("staggered", "cell_alt", "quasi"):
        f_ = sect(formula_HF2(H0, prof[k]), dist, 4)
        say(f"\n    --- {k} ---   闭式(解析, 无限 Om): "
            f"{f_[0]:.6f} / {f_[1]:.6f} / {f_[2]:.6f}")
        for Om in (80.0, 640.0):
            if (k, Om) not in ex:
                ex[(k, Om)] = exact_HF_orig(H0, prof[k], Om, nst(Om))
            e = sect((ex[(k, Om)][0] - H0) * Om**2, dist, 4)
            say(f"      Om={Om:5.0f}  exact {e[0]:9.4f} / {e[1]:8.4f} / {e[2]:8.4f}"
                f"    |exact-闭式| <= {max(abs(e[dd] - f_[dd]) for dd in range(3)):.2e}"
                f"    >=3 exact {e[3]:.2e}")
            for dd in (0, 1, 2):
                check(abs(e[dd] - f_[dd]) < 0.02, f"K4 {k} Om={Om} 扇区 {dd} 不符")
        o = OLD[k]
        e640 = sect((ex[(k, 640.0)][0] - H0) * 640.0**2, dist, 4)
        say(f"      旧脚本报 {o[0]:.4f} / {o[1]:.4f} / {o[2]:.4f}   "
            f"本脚本 Om=640 实测 {e640[0]:.4f} / {e640[1]:.4f} / {e640[2]:.4f}")
        for dd in range(3):
            check(abs(e640[dd] - o[dd]) < 5e-4,
                  f"K4 {k} 扇区 {dd}: 与旧脚本实测差 {abs(e640[dd]-o[dd]):.2e}")

    for k in ("staggered", "cell_alt"):
        Om = 80.0
        d = ex[(k, Om)][0] - H0
        F2 = formula_HF2(H0, prof[k])
        say(f"\n    逐元明细（{k}；值 = Om^2 * 矩阵元，Om={Om:.0f}）")
        for nm, idx in (("在位", np.arange(N)), ("NN", np.arange(N - 1)),
                        ("NNN", np.arange(N - 2))):
            off = {"在位": 0, "NN": 1, "NNN": 2}[nm]
            a = np.array([d[i, i + off].real for i in idx]) * Om**2
            b = np.array([F2[i, i + off].real for i in idx])
            say(f"      {nm:>3s} exact {np.round(a, 6)}")
            say(f"      {nm:>3s} 闭式 {np.round(b, 6)}")

    # =====================================================================
    say("\n" + "=" * 94)
    say("K6  【独立路线】原框架 Omega_3 的单纯形积分（不依赖旋转框架）")
    say("    [H_1,[H_2,H_3]] + [H_3,[H_2,H_1]] = -(c1+c3-2c2)[H_0,K_1]")
    say("                                       - (2c1c3-c2c3-c1c2) K_2")
    say("    H_F^{(2)} = I_A/(6T) [H_0,K_1] + I_B/(6T) K_2   =>  I_A = 6T/Om^2,")
    say("                                                     I_B = -3T/(2 Om^2)")
    say("=" * 94)

    def simplex_int(f, T, Om, n=64):
        """∫_0^T dt1 ∫_0^{t1} dt2 ∫_0^{t2} dt3 f(t1,t2,t3)，映射到立方体
           t1=T u1, t2=T u1u2, t3=T u1u2u3，Jacobian = T^3 u1^2 u2。"""
        x, w = np.polynomial.legendre.leggauss(n)
        u, wu = 0.5 * (x + 1.0), 0.5 * w
        U1, U2, U3 = np.meshgrid(u, u, u, indexing="ij")
        W = wu[:, None, None] * wu[None, :, None] * wu[None, None, :]
        t1, t2, t3 = T * U1, T * U1 * U2, T * U1 * U2 * U3
        return float(np.sum(W * (T**3 * U1**2 * U2) * f(t1, t2, t3)))

    for Om in (20.0, 80.0):
        T = 2.0 * np.pi / Om
        cc = lambda t: np.cos(Om * t)                              # noqa: E731
        IA = simplex_int(lambda a, b, d: cc(a) + cc(d) - 2.0 * cc(b), T, Om)
        IB = simplex_int(lambda a, b, d: 2.0 * cc(a) * cc(d)
                         - cc(b) * cc(d) - cc(a) * cc(b), T, Om)
        pA, pB = 6.0 * T / Om**2, -1.5 * T / Om**2
        say(f"    Om={Om:5.0f}   I_A = {IA:.10e}  预测 6T/Om^2 = {pA:.10e}"
            f"   相对差 {abs(IA-pA)/pA:.2e}")
        say(f"    {'':>11s}  I_B = {IB:.10e}  预测 -3T/2Om^2 = {pB:.10e}"
            f"   相对差 {abs(IB-pB)/abs(pB):.2e}")
        say(f"    {'':>11s}  => H_F^{(2)} = (1/Om^2)[ ([H_0,K_1]) - (1/4)K_2 ]  (与旋转框架一致)")
        check(abs(IA - pA) / pA < 1e-9, f"K6 Om={Om}: I_A 不符")
        check(abs(IB - pB) / abs(pB) < 1e-9, f"K6 Om={Om}: I_B 不符")

    # =====================================================================
    say("\n" + "=" * 94)
    say("K5  结构核验")
    say("=" * 94)
    for k in KINDS:
        D = np.diag(prof[k].astype(complex))
        K1 = D @ H0 - H0 @ D
        K2 = D @ K1 - K1 @ D
        F2 = (H0 @ K1 - K1 @ H0) - 0.25 * K2
        m = {
            "K1 只含最近邻": float(np.max(np.abs(K1[dist != 1]))),
            "K2 只含最近邻": float(np.max(np.abs(K2[dist >= 2]))),
            "闭式距离>=3 为零": float(np.max(np.abs(F2[dist >= 3]))),
            "闭式 厄米": float(np.max(np.abs(F2 - F2.conj().T))),
        }
        say(f"    {k:>10s}  " + "   ".join(f"{a}={b:.2e}" for a, b in m.items()))
        for a, b in m.items():
            check(b < 1e-12, f"K5 {k}: {a} 被破坏 ({b:.2e})")

    # =====================================================================
    say("\n" + "=" * 94)
    say(f"总结：{'全部核验通过' if not FAILS else '*** %d 项不通过 ***' % len(FAILS)}")
    for f in FAILS:
        say("   - " + f)
    say("=" * 94)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    code = main()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "floquet_HF2_formula_log.txt"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit(code)
