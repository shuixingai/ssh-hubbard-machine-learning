# -*- coding: utf-8 -*-
r"""ff_es.py -- 自由费米子 (U=0) 的**精确**纠缠谱，带 (N_left, S_z) 扇区标签

为什么需要它
------------
DMRG 存下的 `ent_spectra` 只有排好序的 ξ 值，QN 标签在 `diag(S_diag)` 时被拍平了。
于是"2 重简并"二义：既可能是 SU(2) 的 S=1/2 多重态，也可能是 Li-Haldane 边模加倍。
U=0 时约化密度矩阵是 Gaussian：

    rho ∝ exp(-K),  K = Σ_k ε_k f†_k f_k,  ε_k = ln((1-ν_k)/ν_k)

ν_k 是左块关联矩阵 C_{ij} = <c†_i c_j> 的本征值。因为 U=0 时 H 在自旋上对角，
C = C↑ ⊕ C↓**各自独立对角化** ⇒ **每个纠缠轨道有确定自旋** ⇒
每个多体 ES 能级自动带 (N_left, S_z) 标签，且 SU(2) 的多重度 = 2S+1 可以直接读出来。

多体能级（DMRG 存的 ξ = -ln p）就是子集和：

    ξ_S = Σ_{k∈S} ε_k + ln Z,    ln Z = Σ_k ln(1 + e^{-ε_k})

用法
----
  python ff_es.py --L 12 --lams 0.30,0.85 --bond 6                 # 与 DMRG U=0 对账
  python ff_es.py --L 50 --lams 0.3,0.6,0.8,0.85,0.9,0.95,0.99 --bond 25 --scan
  python ff_es.py --L 50 --bond 25 --scan --lo 0.70 --hi 0.99 --step 0.01
"""

import argparse
import numpy as np

from ssh_model import SSHModel

ALPHA_GOLD = 0.6180339887498949


def eps_free(L, lam, alpha, phi, v, w, b):
    """返回左块 (sites 1..b) 的单粒子纠缠能级 ε（升序）。

    U=0 且自旋简并 ⇒ ↑ 与 ↓ 的 ε 谱完全相同，调用方各取一份。
    """
    m = SSHModel.from_quasiperiodic(L, v, w, lam, alpha, phi=phi)
    hop = np.asarray(m._hopping_amplitudes(), dtype=float)
    H = np.zeros((L, L))
    for i, h in enumerate(hop):
        H[i, i + 1] = -h
        H[i + 1, i] = -h
    ev, V = np.linalg.eigh(H)
    occ = V[:, : L // 2]                 # 半满：每自旋填 L/2 个最低轨道
    O = occ[:b, :]                       # 只取左块的行
    C = O @ O.conj().T                   # b x b 关联矩阵
    nu = np.linalg.eigvalsh(C)
    nu = np.clip(nu.real, 1e-13, 1.0 - 1e-13)
    return np.sort(np.log((1.0 - nu) / nu))


def many_body_es(eps, nlev=12, m=18):
    """由单粒子 ε 造多体能级，返回 [(xi, N_left, Sz_left)]（已按 xi 升序）。

    eps 是**带自旋**的完整列表（↑ 与 ↓ 各一套，同一套数值）。

    ★ 关键：ρ ∝ exp(-K) 里 ε<0 的轨道在最大权重态里是**占满**的。
    激发有两种，代价都等于 |ε|：
        ε>0  -> 加一个占据   (+ε,  dN=+1, dSz=+s)
        ε<0  -> 掏空一个     (−ε,  dN=−1, dSz=−s)
    只算前者会漏掉全部"空穴型"激发（2026-11-06 实测：漏了 4/6/… 重简并）。
    """
    eps = np.asarray(eps, float)
    n = len(eps) // 2
    spin = np.array([+0.5] * n + [-0.5] * n)
    neg = eps < 0.0
    base = float(eps[neg].sum())
    N0 = int(neg.sum())
    Sz0 = float(spin[neg].sum())
    lnZ = float(np.sum(np.log1p(np.exp(-eps))))
    cost = np.abs(eps)
    dN = np.where(neg, -1, +1)
    dSz = np.where(neg, -spin, +spin)
    order = np.argsort(cost)
    m = min(m, len(cost))
    cost, dN, dSz = cost[order][:m], dN[order][:m], dSz[order][:m]
    sums = np.zeros(1)
    Ns = np.zeros(1, dtype=np.int32)
    Ss = np.zeros(1)
    for val, dn, ds in zip(cost, dN, dSz):
        sums = np.concatenate([sums, sums + val])
        Ns = np.concatenate([Ns, Ns + dn])
        Ss = np.concatenate([Ss, Ss + ds])
    xi = base + lnZ + sums
    N = N0 + Ns
    Sz = Sz0 + Ss
    order = np.argsort(xi)
    return xi[order], N[order], Sz[order]


def describe(xi, N, Sz, tol=1e-6, nlev=8):
    """把最低若干能级按 (xi, 简并集) 分组，给出每组的 Sz 集合 -> 推断自旋。"""
    out = []
    i = 0
    while i < len(xi) and len(out) < nlev:
        j = i
        while j + 1 < len(xi) and abs(xi[j + 1] - xi[i]) <= tol:
            j += 1
        szs = sorted(set(np.round(Sz[i:j + 1], 6)))
        ns = sorted(set(N[i:j + 1].tolist()))
        # 由 Sz 集合推最可能的 S
        smax = max(abs(np.array(szs)))
        out.append((float(xi[i]), j - i + 1, tuple(szs), tuple(ns), smax))
        i = j + 1
    return out


def spin_of_lowest(eps, tol=1e-6):
    xi, N, Sz = many_body_es(eps)
    grp = describe(xi, N, Sz, tol=tol, nlev=1)
    xi0, mult, szs, ns, smax = grp[0]
    return mult, len(szs), xi0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--bond", type=int, default=0)
    ap.add_argument("--lams", type=str, default="0.30,0.85")
    ap.add_argument("--alpha", type=float, default=ALPHA_GOLD)
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--lo", type=float, default=0.70)
    ap.add_argument("--hi", type=float, default=0.99)
    ap.add_argument("--step", type=float, default=0.01)
    ap.add_argument("--nlev", type=int, default=6)
    a = ap.parse_args()

    b = a.bond if a.bond > 0 else a.L // 2
    kind = "w" if (b % 2 == 1) else "v"
    print(f"ff_es: L={a.L} 左块=前 {b} 站 (切口在 site {b}/{b+1}), "
          f"键型={kind}-bond, alpha={a.alpha:.10f}")
    print(f"lambda_topo = 0.916515139")

    if a.scan:
        lams = np.arange(a.lo, a.hi + 1e-12, a.step)
    else:
        lams = [float(x) for x in a.lams.split(",")]

    print(f"\n{'lam':>6} {'ξ1':>9} {'多重度':>7} {'Sz集合':>14} "
          f"{'N_left':>14} {'Δ1':>9}  判")
    print("-" * 78)
    for lam in lams:
        eps1 = eps_free(a.L, lam, a.alpha, a.phi, a.v, a.w, b)
        eps = np.concatenate([eps1, eps1])
        xi, N, Sz = many_body_es(eps)
        grp = describe(xi, N, Sz, nlev=max(a.nlev, 2))
        xi0, mult, szs, ns, smax = grp[0]
        d1 = grp[1][0] - grp[0][0] if len(grp) > 1 else np.nan
        verdict = f"S={smax:.1f}" if mult > 1 else "S=0"
        if len(a.lams.split(",")) == 2 and not a.scan:
            print(f"\n  --- λ={lam} 前 {a.nlev} 个能级 ---")
            for (x, mu, sz, nn, sm) in grp:
                print(f"    ξ={x:9.5f}  简并={mu:2d}  Sz={sz}  N_left={nn}")
        print(f"{lam:6.3f} {xi0:9.5f} {mult:7d} {str(szs):>14} "
              f"{str(ns):>14} {d1:9.4f}  {verdict}")


if __name__ == "__main__":
    main()
