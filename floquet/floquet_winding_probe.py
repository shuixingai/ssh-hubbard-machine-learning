#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
floquet_winding_probe.py -- 单粒子 Floquet 标签 (nu_0, nu_pi) 的**正确**构造与数值核验
===============================================================================
依据：Asboth, Tarasinski, Delplace, PRB 90, 125143 (2014) = arXiv:1405.1709,
      "Chiral symmetry and bulk-boundary correspondence in periodically driven
       one-dimensional systems".

### 为什么需要重做（上一版 probe 检验了错误的条件）
`floquet_label_probe.py` 检验的是 "U_F 是不是分块反对角"，实测**不是**。
但 1405.1709 **从未**要求 U_F 分块反对角。它要求的是（论文 Eq.(3)）

        Gamma H_eff Gamma = -H_eff   <=>   Gamma U_F Gamma = U_F^{-1}

而这**正是**我们实测到的 `r_dag -> 0`（t0/T = 0.25 / 0.75，残差 1.9e-6 = Magnus 精度）。
论文的原文说法是："*Because of the block off-diagonal structure of H_eff, the first
term in the sum above corresponds to the block diagonal and the second to the block
off-diagonal parts of U*" —— 分块结构属于 **H_eff**（`U = cos H_eff - i sin H_eff`），
不属于 U_F 本身。

真正的观测量是**周期前半段**传播子 F 在**正则基（canonical / 手征基）**下的四个块：

        F(k) = [[a, b], [c, d]]                                    (Eq. 11)
        nu_0  = nu[b] = (1/2*pi*i) ∮ dk (d/dk) ln det b(k)          (Eq. 17)
        nu_pi = nu[d] = (1/2*pi*i) ∮ dk (d/dk) ln det d(k)          (Eq. 17)

★★ **pi 不变量来自对角块 d**，不是反对角块。所以 `H_eff` 原理上看不见 nu_pi
   （主文档 §3.3.2 B），这正是"冗余方向"结论必须修正的地方。

### 拆分时刻（本脚本数值核验）
论文要求存在 `0 < t1 < 1` 与起点 `tau'`，使得前半段 `F = Texp(-i int_{tau'}^{tau'+t1} H)`
与后半段满足 Eq.(5) `Gamma F^dag Gamma = <后半段>`。
我们的驱动 `H(t) = H_hop + D cos(Omega t)` 满足 `Gamma H(t) Gamma = -H(T/2 - t)`，
取

        tau' = T/4 ,   t1 = T/2      =>   F = U(T/4 -> 3T/4)

则 Eq.(5) 精确成立（V3 数值核验），且此时 `tau'' = 3T/4`。
两个拆分点 T/4、3T/4 恰好是**瞬时**手征点（`cos(Omega t) = 0`，即 `H = H_hop`）。

### 本脚本核验清单
V1 `Gamma H_hop Gamma = -H_hop`、`Gamma D Gamma = +D`（驱动是 SLS-even）
V2 `Gamma H(t) Gamma = -H(T/2 - t)` 对任意 t
V3 `Gamma F^dag Gamma = U(3T/4 -> 5T/4)`                             论文 Eq.(5)
V4 F 幺正 => `a^dag b + c^dag d = 0`、`a c^dag + b d^dag = 0`          论文 Eq.(12)
V5 `nu[a]+nu[b]+nu[c]+nu[d] = 0`                                     论文 Eq.(14)
V6 `nu' = nu[b]-nu[a] = nu[d]-nu[c]`；`nu'' = nu[a]-nu[c] = nu[b]-nu[d]`  Eq.(16)
V7 `(nu'+nu'')/2 = nu[b] = nu_0`；`(nu'-nu'')/2 = nu[d] = nu_pi`       Eq.(17)
V8 `Gamma U_F(T/4) Gamma = U_F(T/4)^{-1}`                            论文 Eq.(3)
V9 V=0 静态极限：`nu_0` = 静态 SSH 缠绕数，`nu_pi = 0`
P  物理扫描：`(nu_0, nu_pi)` 随 t1 的跳变位置，并与 OBC 边缘态数对照

用法
-------------------------------------------------------------------------------
    python floquet_winding_probe.py
    python floquet_winding_probe.py --quick
    python floquet_winding_probe.py --nk 160 --nsteps 900

只依赖 numpy/scipy；OBC 交叉检验复用同目录的 `floquet_ssh_probe.py`。
"""
import argparse
import math
import sys
import time

import numpy as np
from scipy.linalg import expm

import floquet_ssh_probe as fsp

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

PASS, FAIL, NOTE = "  [OK] ", "  [!!] ", "  [--] "
_issues = []


def check(name, cond, detail=""):
    print(f"{PASS if cond else FAIL}{name}{('  ' + detail) if detail else ''}")
    if not cond:
        _issues.append(name)
    return cond


def note(msg):
    print(f"{NOTE}{msg}")


def banner(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


# ============================================================================
# 模型：从实空间 OBC 哈密顿量里抽出原胞块（保证与 site_profiles 的约定一致）
# ============================================================================
NSITE_PER_CELL = {"uniform": 2, "staggered": 2, "cell_alt": 4}


def model_blocks(t1, t2, V, kind, ncell=8):
    """返回 (H0, H1, D, Gam, ns, Vd)。

    2 格点跳跃图案：A_n = 2n, B_n = 2n+1；胞内 t1（A_n-B_n），胞间 t2（B_n-A_{n+1}）。
    单胞取 `ns` 个格点（uniform/staggered: 2；cell_alt: 4，因为位势周期是 4 格点）。
    布洛赫化：H(k) = H0 + H1 e^{ik} + H1^dag e^{-ik}，其中
      H0 = H[0:ns, 0:ns]，H1 = H[0:ns, ns:2*ns]。
    """
    ns = NSITE_PER_CELL[kind]
    ncell = max(ncell, 2 * ns)
    N = 2 * ncell
    Hhop = fsp.build_ssh(ncell, t1, t2)
    Vd_full = fsp.site_profiles(ncell, kind, V)
    H0 = Hhop[0:ns, 0:ns].copy()
    H1 = Hhop[0:ns, ns:2 * ns].copy()
    Vd = Vd_full[0:ns].copy()
    D = np.diag(Vd).astype(complex)
    Gam = np.diag([1.0 if (i % 2 == 0) else -1.0 for i in range(ns)]).astype(complex)
    return H0, H1, D, Gam, ns, Vd


def bloch_H(k, H0, H1):
    return H0 + H1 * np.exp(1j * k) + H1.conj().T * np.exp(-1j * k)


def bloch_Ht(k, H0, H1, D, Omega, t):
    return bloch_H(k, H0, H1) + D * np.cos(Omega * t)


def propagator(H0, H1, D, Omega, k, t_i, t_f, n_steps):
    """U(t_f, t_i) = Texp[-i int_{t_i}^{t_f} H(k,t) dt]（中点法，二阶，步数取得足够大）。"""
    dt = (t_f - t_i) / n_steps
    U = np.eye(H0.shape[0], dtype=complex)
    for m in range(n_steps):
        tm = t_i + (m + 0.5) * dt
        U = expm(-1j * dt * bloch_Ht(k, H0, H1, D, Omega, tm)) @ U
    return U


def blocks(F, ns):
    """正则基下的四个块 a,b,c,d（子格 A = 偶格点，B = 奇格点）。"""
    A = np.arange(0, ns, 2)
    B = np.arange(1, ns, 2)
    a = F[np.ix_(A, A)]
    b = F[np.ix_(A, B)]
    c = F[np.ix_(B, A)]
    d = F[np.ix_(B, B)]
    return a, b, c, d


def nu_of(mats):
    """nu[X] = (1/2*pi*i) ∮ dk (d/dk) ln det X(k)。mats: (nk, m, m) 已闭合。"""
    nk = mats.shape[0]
    dets = np.array([np.linalg.det(mats[i]) for i in range(nk)])
    if np.min(np.abs(dets)) < 1e-12:
        return None, float(np.min(np.abs(dets)))
    ph = np.angle(dets)
    dph = np.diff(np.concatenate([ph, ph[:1]]))
    dph = (dph + np.pi) % (2 * np.pi) - np.pi
    return float(np.sum(dph) / (2 * np.pi)), float(np.min(np.abs(dets)))


def collect_F(H0, H1, D, Omega, nk, n_steps, split_frac=0.25, full=True):
    """在 nk 个动量点上算 F = U(T/4 -> 3T/4)，返回 (ks, Fs, Ss, Ups, Udps)。

    full=True 时同时带回第二段 S = U(3T/4 -> 5T/4)、整周期 U'(T/4)=S F、U''(3T/4)=F S
    （用于 Eq.(5)/Eq.(3) 与 Eq.(16) 的恒等式核验）；full=False 时后三者返回 None。
    """
    T = 2.0 * np.pi / Omega
    t0 = split_frac * T
    tm = t0 + 0.5 * T
    ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    ns = H0.shape[0]
    Fs = np.empty((nk, ns, ns), dtype=complex)
    if not full:
        for i, k in enumerate(ks):
            Fs[i] = propagator(H0, H1, D, Omega, k, t0, tm, n_steps)
        return ks, Fs, None, None, None
    Ss = np.empty((nk, ns, ns), dtype=complex)
    Ups = np.empty((nk, ns, ns), dtype=complex)
    Udps = np.empty((nk, ns, ns), dtype=complex)
    for i, k in enumerate(ks):
        F = propagator(H0, H1, D, Omega, k, t0, tm, n_steps)
        S = propagator(H0, H1, D, Omega, k, tm, tm + 0.5 * T, n_steps)
        Fs[i] = F
        Ss[i] = S
        Ups[i] = S @ F
        Udps[i] = F @ S
    return ks, Fs, Ss, Ups, Udps


def winding_from_Fs(Fs, ns):
    """从已算好的 F(k) 数组里读 (nu_0, nu_pi, min|det b|, min|det d|)。"""
    nk = Fs.shape[0]
    bb, dd = [], []
    for i in range(nk):
        _, b, _, d = blocks(Fs[i], ns)
        bb.append(b)
        dd.append(d)
    n0, db = nu_of(np.array(bb))
    npi, ddp = nu_of(np.array(dd))
    return n0, npi, db, ddp


def winding_pair(H0, H1, D, Omega, nk, n_steps):
    """只算 (nu_0, nu_pi) = (nu[b], nu[d])，用于扫描。"""
    ks, Fs, _, _, _ = collect_F(H0, H1, D, Omega, nk, n_steps, full=False)
    return winding_from_Fs(Fs, H0.shape[0])


# ============================================================================
# 主流程
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nk", type=int, default=100)
    ap.add_argument("--nsteps", type=int, default=400)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--t2", type=float, default=1.0)
    ap.add_argument("--V", type=float, default=6.0)
    ap.add_argument("--Omega", type=float, default=20.0)
    args = ap.parse_args()

    if args.quick:
        args.nk = 80
        args.nsteps = 400

    t2, V, Om = args.t2, args.V, args.Omega
    T = 2.0 * np.pi / Om
    zeta = V / Om
    t0 = 0.25 * T
    tm = 0.75 * T
    nk, nsteps = args.nk, args.nsteps
    t_start = time.time()

    print("=" * 78)
    print("Floquet 单粒子标签 (nu_0, nu_pi) —— Asboth-Tarasinski-Delplace 构造")
    print("=" * 78)
    print(f"  t2 = {t2}   V = {V}   Omega = {Om}   V/Omega = {zeta}")
    print(f"  T = 2*pi/Omega = {T:.6f}   拆分 tau' = T/4 = {t0:.6f} , tau'' = 3T/4 = {tm:.6f}")
    print(f"  nk = {nk}   nsteps = {nsteps} (每半周期)")

    # ------------------------------------------------------------------
    banner("V1 手征结构：Gamma H_hop Gamma = -H_hop，Gamma D Gamma = +D")
    # ------------------------------------------------------------------
    for kind in ("uniform", "staggered", "cell_alt"):
        H0, H1, D, Gam, ns, Vd = model_blocks(1.0, t2, V, kind)
        r_hop = np.max(np.abs(Gam @ H0 @ Gam + H0))
        r_drv = np.max(np.abs(Gam @ D @ Gam - D))
        # 更直接：Gamma H(k) Gamma = -H(k)
        r_k = np.max(np.abs(Gam @ bloch_H(0.3, H0, H1) @ Gam + bloch_H(0.3, H0, H1)))
        check(f"V1[{kind:9s}] ns={ns}  |Gam H0 Gam + H0| = {r_hop:.2e}   "
              f"|Gam D Gam - D| = {r_drv:.2e}   |Gam H(k) Gam + H(k)| = {r_k:.2e}",
              r_hop < 1e-12 and r_drv < 1e-12 and r_k < 1e-12)

    # ------------------------------------------------------------------
    banner("V2 瞬时手征： Gamma H(t) Gamma = -H(T/2 - t)")
    # ------------------------------------------------------------------
    for kind in ("uniform", "staggered", "cell_alt"):
        H0, H1, D, Gam, ns, Vd = model_blocks(1.0, t2, V, kind)
        k = 0.7
        worst = 0.0
        for frac in np.linspace(0.0, 1.0, 17):
            t = frac * T
            lhs = Gam @ bloch_Ht(k, H0, H1, D, Om, t) @ Gam
            rhs = -bloch_Ht(k, H0, H1, D, Om, T / 2 - t)
            worst = max(worst, float(np.max(np.abs(lhs - rhs))))
        check(f"V2[{kind:9s}] max_t |Gam H(t) Gam + H(T/2-t)| = {worst:.2e}", worst < 1e-12)

    # ------------------------------------------------------------------
    banner("V3 拆分条件： Gamma F^dag Gamma = U(3T/4 -> 5T/4)   (论文 Eq.(5))")
    # ------------------------------------------------------------------
    for kind in ("uniform", "staggered", "cell_alt"):
        H0, H1, D, Gam, ns, Vd = model_blocks(0.7, t2, V, kind)
        worst = 0.0
        for k in (-2.1, -0.7, 0.0, 0.55, 1.9):
            F = propagator(H0, H1, D, Om, k, t0, tm, nsteps)
            S = propagator(H0, H1, D, Om, k, tm, tm + 0.5 * T, nsteps)
            worst = max(worst, float(np.max(np.abs(Gam @ F.conj().T @ Gam - S))))
        check(f"V3[{kind:9s}] max_k |Gam F^dag Gam - S| = {worst:.2e}", worst < 1e-6)

    # ------------------------------------------------------------------
    banner("V0 步长收敛性：(nu_0, nu_pi) 对 nsteps 不敏感（整数 = 收敛）")
    # ------------------------------------------------------------------
    for kind in ("uniform", "cell_alt"):
        H0, H1, D, Gam, ns, Vd = model_blocks(0.7, t2, V, kind)
        row = []
        for nst in (100, 200, 400, 800):
            n0, npi, db, ddp = winding_pair(H0, H1, D, Om, 64, nst)
            row.append((nst, n0, npi, db))
        txt = "  ".join(f"n={r[0]}:({r[1]},{r[2]}) min|b|={r[3]:.4f}" for r in row)
        vals = {(round(r[1]), round(r[2])) for r in row}
        check(f"V0[{kind:9s}] {txt}", len(vals) == 1)

    # ------------------------------------------------------------------
    banner("V4/V5/V6/V7 缠绕数恒等式（论文 Eq.12/14/16/17）")
    # ------------------------------------------------------------------
    store = {}
    for kind in ("uniform", "staggered", "cell_alt"):
        # 注意：恒等式核验必须避开相变点 t1 = t2（那里 det b(k=pi) = 0，缠绕数无定义）
        H0, H1, D, Gam, ns, Vd = model_blocks(0.7, t2, V, kind)
        ks, Fs, Ss, Ups, Udps = collect_F(H0, H1, D, Om, nk, nsteps)
        blk = {n: [] for n in "abcd"}
        for i in range(nk):
            a, b, c, d = blocks(Fs[i], ns)
            blk["a"].append(a); blk["b"].append(b)
            blk["c"].append(c); blk["d"].append(d)
        M = {n: np.array(blk[n]) for n in "abcd"}

        # V4 幺正性
        r12 = np.max(np.abs(M["a"].conj().transpose(0, 2, 1) @ M["b"]
                            + M["c"].conj().transpose(0, 2, 1) @ M["d"]))
        r13 = np.max(np.abs(M["a"] @ M["c"].conj().transpose(0, 2, 1)
                            + M["b"] @ M["d"].conj().transpose(0, 2, 1)))
        check(f"V4[{kind:9s}] |a^dag b + c^dag d| = {r12:.2e}   "
              f"|a c^dag + b d^dag| = {r13:.2e}", r12 < 1e-6 and r13 < 1e-6)

        # V5 论文 Eq.(14)
        nus = {}
        for n in "abcd":
            val, dmin = nu_of(M[n])
            nus[n] = val
        tot = None if None in nus.values() else sum(nus.values())
        check(f"V5[{kind:9s}] nu[a]={nus['a']} nu[b]={nus['b']} nu[c]={nus['c']} "
              f"nu[d]={nus['d']}   sum = {tot}",
              tot is not None and abs(tot) < 1e-9)

        # V6 论文 Eq.(16)
        nup = nu_of(M["a"].conj().transpose(0, 2, 1) @ M["b"]
                    - M["c"].conj().transpose(0, 2, 1) @ M["d"])[0]
        nupp = nu_of(-M["a"] @ M["c"].conj().transpose(0, 2, 1)
                     + M["b"] @ M["d"].conj().transpose(0, 2, 1))[0]
        ok6 = (nup is not None and nupp is not None
               and abs(nup - (nus["b"] - nus["a"])) < 1e-9
               and abs(nup - (nus["d"] - nus["c"])) < 1e-9
               and abs(nupp - (nus["a"] - nus["c"])) < 1e-9
               and abs(nupp - (nus["b"] - nus["d"])) < 1e-9)
        check(f"V6[{kind:9s}] nu'={nup} (=nu[b]-nu[a]=nu[d]-nu[c])   "
              f"nu''={nupp} (=nu[a]-nu[c]=nu[b]-nu[d])", ok6)

        # V7 论文 Eq.(17)
        n0 = None if nup is None else 0.5 * (nup + nupp)
        npi = None if nup is None else 0.5 * (nup - nupp)
        ok7 = (n0 is not None and abs(n0 - nus["b"]) < 1e-9 and abs(npi - nus["d"]) < 1e-9)
        check(f"V7[{kind:9s}] (nu'+nu'')/2 = {n0} = nu[b]   "
              f"(nu'-nu'')/2 = {npi} = nu[d]", ok7)

        # V8 论文 Eq.(3)：起点 T/4 的整周期 Floquet 算符
        r8 = max(float(np.max(np.abs(Gam @ Ups[i] @ Gam - np.linalg.inv(Ups[i]))))
                 for i in range(0, nk, max(1, nk // 12)))
        check(f"V8[{kind:9s}] max_k |Gam U_F(T/4) Gam - U_F^{-1}| = {r8:.2e}", r8 < 1e-5)
        store[kind] = dict(nus=nus, n0=n0, npi=npi, nup=nup, nupp=nupp, ns=ns)

    # ------------------------------------------------------------------
    banner("V9 静态极限（V=0）：nu_0 = 静态 SSH 缠绕数，nu_pi = 0")
    # ------------------------------------------------------------------
    for t1v in (0.6, 1.4):
        H0, H1, D, Gam, ns, Vd = model_blocks(t1v, t2, 0.0, "uniform")
        nb, nd, _, _ = winding_pair(H0, H1, D, Om, nk, max(nsteps // 2, 200))
        expect = 1 if t1v < t2 else 0
        check(f"V9[t1={t1v}] nu_0 = {nb} (期望 {expect})   nu_pi = {nd} (期望 0)",
              nb is not None and abs(abs(nb) - expect) < 1e-9 and abs(nd) < 1e-9)

    # ------------------------------------------------------------------
    banner("P 物理扫描：(nu_0, nu_pi) 随 t1 的跳变")
    # ------------------------------------------------------------------
    t1_grid = [0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.01, 1.05, 1.1, 1.2, 1.4, 1.6]
    j0 = float(fsp.bessel_j0(2.0 * zeta))
    print(f"  参考：cell_alt 的 H_eff 相边界预言 t1* = t2*J0(2V/Omega) = {j0:.6f}")
    print(f"  参考：uniform / staggered 的 H_eff 相边界预言 t1* = t2 = {t2:.6f}")
    print()
    hdr = (f"  {'kind':10s} {'t1':>6s} {'nu_0':>6s} {'nu_pi':>6s} "
           f"{'min|det b|':>11s} {'min|det d|':>11s}")
    for kind in ("uniform", "staggered", "cell_alt"):
        print(hdr)
        for t1v in t1_grid:
            H0, H1, D, Gam, ns, Vd = model_blocks(t1v, t2, V, kind)
            n0, npi, db, ddp = winding_pair(H0, H1, D, Om, nk, nsteps)
            s0 = "  n/a" if n0 is None else f"{n0:6.0f}"
            spi = "  n/a" if npi is None else f"{npi:6.0f}"
            print(f"  {kind:10s} {t1v:6.3f} {s0:>6s} {spi:>6s} "
                  f"{db:11.3e} {ddp:11.3e}")
        print()

    # ------------------------------------------------------------------
    banner("OBC 交叉检验：真实 Floquet 链的 0 / pi 边缘态（含边缘权重）")
    # ------------------------------------------------------------------
    # 说明：固定阈值 |eps| < 1e-2 会因为有限尺寸下 0 模的指数劈裂而误判，
    #       所以这里直接给出最靠近 0 与 pi/T 的几个准能级及其**边缘权重**。
    L = 20
    for kind in ("uniform", "staggered", "cell_alt"):
        print(f"  --- {kind} (L={L} 个 2 格点胞) ---")
        for t1v in (0.6, 0.9, 1.1, 1.4):
            H0r = fsp.build_ssh(L, t1v, t2)
            Vdr = fsp.site_profiles(L, kind, V)
            U = fsp.floquet_U(H0r, Vdr, Om, 800)
            ev, evec = np.linalg.eig(U)
            eps = -np.angle(ev) / T
            wgt = [fsp._edge_weight(evec[:, i], L) for i in range(len(eps))]
            order0 = np.argsort(np.abs(eps))[:3]
            orderp = np.argsort(np.abs(np.abs(eps) - np.pi / T))[:2]
            s0 = "  ".join(f"{eps[i]:+.4f}(w={wgt[i]:.2f})" for i in order0)
            sp = "  ".join(f"{eps[i]:+.4f}(w={wgt[i]:.2f})" for i in orderp)
            print(f"      t1={t1v:5.2f}  near0: {s0}")
            print(f"      {'':11s}  nearpi/T: {sp}")

    # ------------------------------------------------------------------
    banner("Q nu_pi 何时非零？—— 可检验的机制： max_k |f(k)| 是否越过 pi/2")
    # ------------------------------------------------------------------
    # 对两带模型 F(k) = e^{-i f(k)·sigma}，d(k) = cos|f| + i (f_z/|f|) sin|f|，
    # 于是 |arg d| < pi/2  whenever  cos|f| > 0  <=>  |f| < pi/2。
    # 若所有 k 都有 |f(k)| < pi/2，则 d(k) 永远在右半平面 ⇒ nu_pi = 0（受保护）。
    # |f| 由 |Tr F|/2 = |cos|f|| 反解（仅当 |f| <= pi 时可靠）。
    # 高频区 |f| ~ |H|*T/2 ~ |H|*pi/Omega，所以降低 Omega 才能越过 pi/2。
    print("  机制：|f(k)| < pi/2 对一切 k  =>  d(k) 恒在右半平面  =>  nu_pi = 0")
    print("  高频区 |f| ~ |H|*pi/Omega，故只有 Omega 降到 ~|H| 量级才可能打开 nu_pi")
    print()
    print(f"  {'kind':10s} {'Omega':>7s} {'V/Omega':>8s} {'max_k|f|':>9s} "
          f"{'nu_0':>6s} {'nu_pi':>6s} {'min|det d|':>11s}")
    for kind in ("staggered", "cell_alt"):
        for Om_v in (20.0, 12.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0):
            H0, H1, D, Gam, ns, Vd = model_blocks(0.7, t2, V, kind)
            ks, Fs, _, _, _ = collect_F(H0, H1, D, Om_v, nk, nsteps, full=False)
            trc = np.array([np.trace(Fs[i]) for i in range(nk)])
            fmax = float(np.max(np.arccos(np.minimum(1.0, np.abs(trc) / 2.0))))
            n0, npi, db, ddp = winding_from_Fs(Fs, ns)
            s0 = "  n/a" if n0 is None else f"{n0:6.0f}"
            spi = "  n/a" if npi is None else f"{npi:6.0f}"
            print(f"  {kind:10s} {Om_v:7.2f} {V / Om_v:8.3f} {fmax:9.4f} "
                  f"{s0:>6s} {spi:>6s} {ddp:11.3e}")
        print()

    print()
    if _issues:
        print(f"  [!!] 有 {len(_issues)} 项未通过: {_issues}")
    else:
        print("  [OK] 全部核验通过。")
    print(f"  用时 {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
