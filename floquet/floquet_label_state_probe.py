#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
floquet_label_state_probe.py —— 【#1】Floquet 多体标签的「态」到底取哪一个？
===============================================================================
两个候选（θ 是穿透通量，TBC）：

  (i)  |Psi_F^{(i)}(θ)⟩ = U_F(θ) 的**本征态**（占据 ε<0 那一支，即 ε≈0 分支）
  (ii) |Psi_ev(θ)⟩      = U_F(θ)|Psi_0(θ)⟩，|Psi_0⟩ = **静态** H_0(θ) 的占据本征态

为什么只有 (i) 可能给出拓扑不变量
-------------------------------------------------------------------------------
Wilson loop  γ = -arg ∏_j det M_j ,  M_j[a,b] = ⟨ψ_a(θ_j)|ψ_b(θ_{j+1})⟩
要量子化 ⇒ 占据子空间必须是**算符族（这里是 U_F(θ)）的非简并本征子空间**，
这样才能在不跨隙的前提下随 θ 光滑演化。(ii) **一般不是** U_F 的本征态，
它的 Wilson loop **不保证**量子化。

本脚本做的单粒子判据（L 个 2 格点胞 = 2L 格点，半满 = 占据 L 个态）
-------------------------------------------------------------------------------
  A. 两个候选各自的 γ，与「离 0/π 的距离」dev = min(|γ|, |γ-π|)
  B. 两者的**占据子空间重叠** |det(⟨ψ^i|ψ^ev⟩)|  （=1 表示同一个子空间）
  C. 质量诊断：Wilson loop 上 min|det M_j|；ε=0 隙 min|ε|
  D. 静态极限 V=0 的对照（此时两者必须给出同一个量子化 γ）

用法
-------------------------------------------------------------------------------
    python floquet_label_state_probe.py
    python floquet_label_state_probe.py --L 8 --nsteps 400 --ntheta 24
"""
import argparse
import sys
import time

import numpy as np
from scipy.linalg import expm, schur

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------------------
# ⚠️ 陷阱 D-1（本脚本踩过）：**不要用 np.linalg.eig 对角化幺正矩阵 U_F**。
#    在 θ=0 处 U_F 有系统简并（k <-> -k，谱成对出现），而 np.linalg.eig 对
#    **简并**矩阵不保证本征矢正交归一 —— 实测 psi_i 正交性偏差 4.77e-01，
#    整个 Wilson loop 被污染（并造成 (ii) 看起来比 (i) 好的假象）。
#    U_F 是正规矩阵 ⇒ 用 Schur 分解（对正规矩阵必为对角），Z 酉 ⇒ 列正交归一。
# ---------------------------------------------------------------------------


def unitary_eig(U):
    """对幺正（正规）矩阵做可靠对角化。返回 (本征值, 正交归一本征矢, Schur 非对角残差)。"""
    T_, Z = schur(U, output="complex")
    off = np.max(np.abs(T_ - np.diag(np.diag(T_)))) if T_.size else 0.0
    return np.diag(T_).copy(), Z, float(off)


def site_profiles(L, kind, V, alpha=0.3819660112501051, seed=12345):
    idx = np.arange(2 * L)
    V = float(V)
    if kind == "uniform":
        return np.full(2 * L, V)
    if kind == "staggered":
        return np.where(idx % 2 == 0, +V, -V)
    if kind == "cell_alt":
        return V * ((-1.0) ** (idx // 2))
    if kind == "quasi":
        return V * np.cos(2.0 * np.pi * alpha * idx)
    raise ValueError(kind)


def build_twisted(L, t1, t2, theta):
    """PBC + 穿透通量 θ 加在跨边界的胞间键 (B_{L-1} <- A_0) 上。"""
    N = 2 * L
    H = np.zeros((N, N), dtype=complex)
    for n in range(L):
        H[2 * n, 2 * n + 1] += t1
        H[2 * n + 1, 2 * n] += t1
    for n in range(L - 1):
        H[2 * n + 2, 2 * n + 1] += t2
        H[2 * n + 1, 2 * n + 2] += t2
    H[0, N - 1] += t2 * np.exp(1j * theta)
    H[N - 1, 0] += t2 * np.exp(-1j * theta)
    return H


def floquet_op(H0, Vd, Omega, n_steps, t_start=0.0):
    """U(t_start -> t_start+T) = Texp[-i ∫ (H0 + diag(Vd) cos Omega t) dt]，中点法。"""
    T = 2.0 * np.pi / Omega
    dt = T / n_steps
    dg = np.diag_indices_from(H0)
    U = np.eye(H0.shape[0], dtype=complex)
    for m in range(n_steps):
        tm = t_start + (m + 0.5) * dt
        H = H0.copy()
        H[dg] += Vd * np.cos(Omega * tm)
        U = expm(-1j * dt * H) @ U
    return U


def chirality_residual(U, L):
    """||Gamma U Gamma - U^{-1}||：手征条件 Eq.(3) 的残差。"""
    N = 2 * L
    G = np.diag([1.0 if i % 2 == 0 else -1.0 for i in range(N)])
    return float(np.max(np.abs(G @ U @ G - np.linalg.inv(U))))


def wilson_loop(bases):
    """bases: list of (N, L) 正交归一基。返回 (gamma, min|det M_j|)。"""
    n = len(bases)
    prod = 1.0 + 0j
    dmin = 1.0
    for j in range(n):
        M = bases[j].conj().T @ bases[(j + 1) % n]
        d = np.linalg.det(M)
        dmin = min(dmin, abs(d))
        prod *= d
    return float(-np.angle(prod)), float(dmin)


def dev_from_quantized(g):
    g = (g + np.pi) % (2 * np.pi) - np.pi
    return min(abs(g), abs(abs(g) - np.pi))


def run_point(L, t1, t2, V, Om, kind, ntheta, nsteps, origin_frac=0.0):
    T = 2.0 * np.pi / Om
    t_start = origin_frac * T
    Vd = site_profiles(L, kind, V)
    thetas = 2.0 * np.pi * np.arange(ntheta) / ntheta

    b_i, b_ev, b_0 = [], [], []
    ov_min, ov_max = 1.0, 0.0
    orth_max = 0.0
    schur_max = 0.0
    chir_max = 0.0
    eps_gap = np.inf
    for th in thetas:
        H0 = build_twisted(L, t1, t2, th)
        w0, V0 = np.linalg.eigh(H0)
        psi0 = V0[:, :L]                       # 静态占据（下带，L 个态）
        b_0.append(psi0)
        U = floquet_op(H0, Vd, Om, nsteps, t_start)
        chir_max = max(chir_max, chirality_residual(U, L) / np.sqrt(U.shape[0]))
        ev, VU, soff = unitary_eig(U)           # 不用 np.linalg.eig（见陷阱 D-1）
        schur_max = max(schur_max, soff)
        # (i) 占据 ε<0 支（最负的 L 个）
        epsq = -np.angle(ev) / T
        idx_i = np.argsort(epsq)[:L]
        psi_i = VU[:, idx_i]
        orth_max = max(orth_max, float(np.max(np.abs(psi_i.conj().T @ psi_i - np.eye(L)))))
        b_i.append(psi_i)
        eps_gap = min(eps_gap, float(np.max(epsq[idx_i])))
        # (ii) 演化态子空间
        b_ev.append(U @ psi0)
        ov = abs(np.linalg.det(psi_i.conj().T @ (U @ psi0)))
        ov_min = min(ov_min, ov)
        ov_max = max(ov_max, ov)

    g_i, dm_i = wilson_loop(b_i)
    g_ev, dm_ev = wilson_loop(b_ev)
    g_0, dm_0 = wilson_loop(b_0)
    return dict(g_i=g_i, g_ev=g_ev, g_0=g_0, dm_i=dm_i, dm_ev=dm_ev, dm_0=dm_0,
                ov_min=ov_min, ov_max=ov_max, eps_gap=eps_gap,
                orth_max=orth_max, schur_max=schur_max, chir=chir_max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--ntheta", type=int, default=24)
    ap.add_argument("--nsteps", type=int, default=400)
    ap.add_argument("--t2", type=float, default=1.0)
    ap.add_argument("--V", type=float, default=6.0)
    ap.add_argument("--Omega", type=float, default=20.0)
    args = ap.parse_args()
    t0 = time.time()

    L, t2, V, Om = args.L, args.t2, args.V, args.Omega
    print("=" * 100)
    print("#1  Floquet 标签的「态」：(i) U_F 的 eps~0 本征态  vs  (ii) U_F|Psi_0>")
    print("=" * 100)
    print(f"  L = {L} (2L = {2*L} 格点，半满占 {L} 个态)   ntheta = {args.ntheta}   "
          f"nsteps = {args.nsteps}   t2 = {t2}   V = {V}   Omega = {Om}")
    print("  dev = min(|gamma|, |gamma - pi|)；量子化时 dev -> 0")
    print()

    hdr = (f"  {'kind':10s} {'t1':>5s} | {'gamma(i)':>10s} {'dev(i)':>9s} "
           f"{'gamma(ii)':>10s} {'dev(ii)':>9s} | {'gamma(V=0)':>10s} {'dev0':>9s} | "
           f"{'ov':>6s} {'min|det|':>8s} {'eps0gap':>8s} {'orth':>7s}")
    kinds = ("uniform", "staggered", "cell_alt", "quasi")
    for kind in kinds:
        print(hdr)
        for t1v in (0.6, 0.7, 0.9, 1.1, 1.4):
            r = run_point(L, t1v, t2, V, Om, kind, args.ntheta, args.nsteps)
            di = dev_from_quantized(r["g_i"])
            de = dev_from_quantized(r["g_ev"])
            d0 = dev_from_quantized(r["g_0"])
            print(f"  {kind:10s} {t1v:5.2f} | {r['g_i']:+10.6f} {di:9.2e} "
                  f"{r['g_ev']:+10.6f} {de:9.2e} | {r['g_0']:+10.6f} {d0:9.2e} | "
                  f"{r['ov_min']:6.4f} {r['dm_i']:8.4f} {r['eps_gap']:8.4f} "
                  f"{r['orth_max']:7.1e}")
        print()

    # ---- V = 0 的静态极限：两者必须一致 ----
    print("=" * 100)
    print("静态极限 V = 0（此时 (i) 与 (ii) 必须给出同一个量子化 gamma）")
    print("=" * 100)
    print(hdr)
    for kind in ("uniform", "cell_alt"):
        for t1v in (0.7, 1.4):
            r = run_point(L, t1v, t2, 0.0, Om, kind, args.ntheta, args.nsteps)
            di = dev_from_quantized(r["g_i"])
            de = dev_from_quantized(r["g_ev"])
            d0 = dev_from_quantized(r["g_0"])
            print(f"  {kind:10s} {t1v:5.2f} | {r['g_i']:+10.6f} {di:9.2e} "
                  f"{r['g_ev']:+10.6f} {de:9.2e} | {r['g_0']:+10.6f} {d0:9.2e} | "
                  f"{r['ov_min']:6.4f} {r['dm_i']:8.4f} {r['eps_gap']:8.4f} "
                  f"{r['orth_max']:7.1e}")

    # ---- 时间原点扫描：手征条件只在 t0/T = 0.25, 0.75 成立 ----
    print("=" * 100)
    print("时间原点扫描 t0/T：手征条件  ||Gamma U_F(t0) Gamma - U_F(t0)^-1|| 只在 t0/T = 0.25, 0.75 成立")
    print("=" * 100)
    hdr2 = (f"  {'kind':10s} {'t0/T':>5s} | {'chir残差':>9s} | {'gamma(i)':>10s} {'dev(i)':>9s} "
            f"{'gamma(ii)':>10s} {'dev(ii)':>9s} | {'ov':>6s}")
    for kind in ("staggered", "cell_alt"):
        print(hdr2)
        for of in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875):
            r = run_point(L, 0.7, t2, V, Om, kind, args.ntheta, args.nsteps, origin_frac=of)
            di = dev_from_quantized(r["g_i"])
            de = dev_from_quantized(r["g_ev"])
            print(f"  {kind:10s} {of:5.3f} | {r['chir']:9.2e} | {r['g_i']:+10.6f} {di:9.2e} "
                  f"{r['g_ev']:+10.6f} {de:9.2e} | {r['ov_min']:6.4f}")
        print()

    # ---- 标签跳变位置 vs H_eff 预言（固定正确原点 t0/T = 0.25） ----
    print("=" * 100)
    print("固定 t0/T = 0.25 细扫 t1：标签跳变落在 H_eff 预言上吗？")
    print("=" * 100)
    js = float(np.math.sqrt(1.0)) if False else None
    from scipy.special import j0 as bessel_j0
    zeta = V / Om
    print(f"  H_eff 预言：staggered t1* = t2 = {t2:.4f}；"
          f"cell_alt t1* = t2*J0(2V/Omega) = {float(bessel_j0(2*zeta))*t2:.6f}")
    hdr3 = f"  {'kind':10s} {'t1':>6s} | {'gamma(i)':>10s} {'dev(i)':>9s} | {'ov':>6s}"
    for kind, grid in (("staggered", np.arange(0.86, 1.10, 0.02)),
                       ("cell_alt", np.arange(0.85, 1.00, 0.01))):
        print(hdr3)
        for t1v in grid:
            r = run_point(L, float(t1v), t2, V, Om, kind, 16, args.nsteps, origin_frac=0.25)
            di = dev_from_quantized(r["g_i"])
            print(f"  {kind:10s} {t1v:6.3f} | {r['g_i']:+10.6f} {di:9.2e} | {r['ov_min']:6.4f}")
        print()

    print(f"\n  用时 {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
