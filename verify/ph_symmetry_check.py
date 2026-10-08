#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ph_symmetry_check.py
====================
半满 SSH-Hubbard 的「电子-空穴（分格粒子-空穴）对称性」—— 解析结论 + 逐条数值验证

要纠正的一句话
--------------
项目文档在 U≠0 处写的是
    「手征对称保护 ⇒ 与 U=0 参考绝热连通 ⇒ 边界不移动」。
若按字面在**二次量子化**层面检查单粒子手征条件  Γ h Γ = −h，
会得到  Γ H_U Γ = +H_U（因为 Γ 与 H_U 都对角）⇒ 看起来像"被破坏"。

但正确的对象不是单粒子 Γ，而是**多体（分格）粒子-空穴变换**

        P : c_{iσ} → η_i c†_{iσ},     η_i = +1 (A 子格),  −1 (B 子格)

实现为   P = [ ∏_q (c_q + c†_q) ] · ∏_{j ∈ B 模式} (−1)^{n_j}     （unitary）

解析结论（本脚本逐条验证）
--------------------------
  (1)  P c_{iσ} P† = η_i c†_{iσ}
  (2)  P H_hop P† = +H_hop        （A–B 键上 η_iη_j = −1，配合 t 实对称 ⇒ 不动）
  (3)  P H_U  P† = H_U + U(N_site − N)   （n_{i↑}n_{i↓} → (1−n_{i↑})(1−n_{i↓})）
  ⇒    P H P† = H + U(N_site − N)
  ⇒ ★ 在 N = N_site = 2L（半满）扇区上  P H P† = H **精确成立**，
       对任意 U、任意 A–B 跃迁位形。

⇒ "破坏保护"的精确刻画：
      任意 A–B 跃迁（含**准周期 hopping 调制**）   保持   ★ 新主线落在这一支
      在位势（随机 / 准周期 / 交错）                破坏
      A–A / B–B 跃迁（次近邻 t2'）                 破坏
      化学势 μ ≠ U/2（偏离半满）                   破坏
      在位 Hubbard U                              保持   ★

⚠️ 概念澄清：PH 对称在**拓扑相与平庸相里都存在**（U=0 的手征 Γ 也一样），
   "PH 保护" ≠ "PH 区分两相"。它是 SPT 分类里的保护对称性，不是序参量。

模块比特序（与项目 dqap_ssh_hubbard.py 一致）
    A_i↑ = 4i+0,  A_i↓ = 4i+1,  B_i↑ = 4i+2,  B_i↓ = 4i+3
"""

import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                  # 仓库根（脚本已移入 verify/）
PROJ = os.path.join(ROOT, "qiskit_simulation")

RESULTS = []


def rec(name, value, ok=None, note=""):
    RESULTS.append((name, value, ok, note))
    tag = "" if ok is None else ("  ✅" if ok else "  ❌")
    print(f"  {name:<58s} {value}{tag}   {note}")


def popcount_arr(x):
    x = np.asarray(x, dtype=np.int64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int64)
    out = np.zeros_like(x)
    y = x.copy()
    for _ in range(64):
        out += y & 1
        y >>= 1
    return out


# ---------------------------------------------------------------- 基本算符

def build_annihilation(M):
    """c_q（Jordan-Wigner 位序：第 q 位 = 第 q 个模式）作为稀疏矩阵。"""
    dim = 1 << M
    n = np.arange(dim, dtype=np.int64)
    ops = []
    for q in range(M):
        src = np.nonzero((n >> q) & 1)[0].astype(np.int64)
        dst = src ^ (1 << q)
        low = src & ((1 << q) - 1)
        sgn = 1.0 - 2.0 * (popcount_arr(low) & 1)
        ops.append(sp.csr_matrix((sgn, (dst, src)), shape=(dim, dim)))
    return ops


def num_op(M, q, dim):
    n = np.arange(dim, dtype=np.int64)
    return sp.diags(((n >> q) & 1).astype(float)).tocsr()


def n_tot(M):
    dim = 1 << M
    return sp.diags(popcount_arr(np.arange(dim)).astype(float))


# ---------------------------------------------------------------- 哈密顿量

def build_H(M, bonds, U, L, onsite=None, nnn=None):
    """
    H = −Σ_bonds t_ij (c†_i c_j + h.c.) + Σ_onsite V_q n_q
        + U Σ_{site s} (n_{s↑}n_{s↓})
    bonds : [(i, j, t)]      （i<j，任意位形）
    onsite: [(q, V)]
    nnn   : 与 bonds 同格式（A–A / B–B）—— 只用于"破坏对称性"的对照
    """
    dim = 1 << M
    Cd = build_annihilation(M)
    H = sp.csr_matrix((dim, dim))
    for (i, j, t) in list(bonds) + list(nnn or []):
        T = Cd[i].T @ Cd[j]
        H = H - float(t) * (T + T.T)
    for (q, V) in (onsite or []):
        H = H + float(V) * num_op(M, q, dim)
    if U:
        for s in range(L):
            for base in (4 * s, 4 * s + 2):          # A 站点 与 B 站点
                H = H + float(U) * (num_op(M, base, dim) @ num_op(M, base + 1, dim))
    return H.tocsr(), Cd


def build_P(M, Cd, Bmodes):
    dim = 1 << M
    P = sp.identity(dim, format="csr", dtype=float)
    for q in range(M):
        P = P @ (Cd[q] + Cd[q].T)
    n = np.arange(dim, dtype=np.int64)
    par = np.zeros(dim, dtype=np.int64)
    for q in Bmodes:
        par += (n >> q) & 1
    G = sp.diags((1.0 - 2.0 * (par & 1)).astype(float))
    return (P @ G).tocsr()


# ------------------------------------------------- 位形生成（全部只连 A–B）

def bonds_uniform(L, v, w, boundary="PBC"):
    """项目口径：胞内 v，胞间 w；闭合键幅度 = 完整 w（PBC: +w, APBC: −w）。"""
    b = []
    for i in range(L):
        b.append((4 * i + 0, 4 * i + 2, v))          # A↑–B↑
        b.append((4 * i + 1, 4 * i + 3, v))          # A↓–B↓
    for i in range(L - 1):
        b.append((4 * i + 2, 4 * (i + 1) + 0, w))    # B↑–A↑
        b.append((4 * i + 3, 4 * (i + 1) + 1, w))    # B↓–A↓
    if boundary == "PBC":
        b.append((4 * (L - 1) + 2, 0, w))
        b.append((4 * (L - 1) + 3, 1, w))
    elif boundary == "APBC":
        b.append((4 * (L - 1) + 2, 0, -w))
        b.append((4 * (L - 1) + 3, 1, -w))
    return b


def bonds_pattern(L, t_intra, t_inter, boundary="PBC"):
    """任意 A–B 跃迁位形（胞内 / 胞间各自给 L 个幅度）。"""
    b = []
    for i in range(L):
        b.append((4 * i + 0, 4 * i + 2, t_intra[i]))
        b.append((4 * i + 1, 4 * i + 3, t_intra[i]))
    for i in range(L - 1):
        b.append((4 * i + 2, 4 * (i + 1) + 0, t_inter[i]))
        b.append((4 * i + 3, 4 * (i + 1) + 1, t_inter[i]))
    if boundary == "PBC":
        b.append((4 * (L - 1) + 2, 0, t_inter[L - 1]))
        b.append((4 * (L - 1) + 3, 1, t_inter[L - 1]))
    elif boundary == "APBC":
        b.append((4 * (L - 1) + 2, 0, -t_inter[L - 1]))
        b.append((4 * (L - 1) + 3, 1, -t_inter[L - 1]))
    return b


def aa_pattern(L, v, w, lam, alpha, phi):
    """准周期（Aubry–André）hopping 调制 —— 新主线。仍是纯 A–B 键。"""
    n = np.arange(L)
    t_intra = v * (1.0 + lam * np.cos(2 * np.pi * alpha * n + phi))
    t_inter = w * (1.0 + lam * np.cos(2 * np.pi * alpha * (n + 0.5) + phi))
    return bonds_pattern(L, t_intra, t_inter, boundary="PBC")


def dev(P, H, U, M, Nsite, sector=None):
    """max |P H P† − H − U(N_site − N)|（可限定在给定扇区）。"""
    N = n_tot(M)
    D = P @ H @ P.T - H - U * (Nsite * sp.identity(1 << M, format="csr") - N)
    if sector is not None:
        idx = np.nonzero(popcount_arr(np.arange(1 << M)) == sector)[0]
        D = D[idx][:, idx]
    return abs(D).max() if D.nnz else 0.0


# ================================================================ 主流程

def main():
    t0 = time.time()
    L = int(os.environ.get("PH_L", "4"))
    M = 4 * L
    Nsite = 2 * L
    dim = 1 << M
    Bmodes = [q for q in range(M) if q % 4 in (2, 3)]
    print("=" * 100)
    print(f"ph_symmetry_check.py   L={L}  模式数 M={M}  Fock 维数={dim}  格点数 N_site={Nsite}")
    print("=" * 100)

    # ---------------------------------------------------------- 0. 约定锁定
    print("\n【0】约定锁定：我方 Fock 表示 vs 项目 build_ssh_hubbard_hamiltonian")
    v, w = 0.7, 1.0
    try:
        sys.path.insert(0, PROJ)
        from dqap_ssh_hubbard import build_ssh_hubbard_hamiltonian as bproj

        def spo_to_sparse(op):
            mats = {"I": sp.identity(2, format="csr", dtype=complex),
                    "X": sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex)),
                    "Y": sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex)),
                    "Z": sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))}
            tot = sp.csr_matrix((1 << op.num_qubits, 1 << op.num_qubits), dtype=complex)
            for lab, co in zip(op.paulis.to_labels(), op.coeffs):
                m = sp.identity(1, format="csr", dtype=complex)
                for ch in lab:                       # 最左 = 最高位 qubit
                    m = sp.kron(m, mats[ch], format="csr")
                tot = tot + complex(co) * m
            return tot.tocsr()

        for U0 in (0.0, 1.0):
            Hp = spo_to_sparse(bproj(L, v, w, U0, boundary="PBC"))
            Ho, _ = build_H(M, bonds_uniform(L, v, w, "PBC"), U0, L)
            d = abs(Hp - Ho.astype(complex)).max()
            rec(f"L={L} U={U0}  |H_own − H_project|_max", f"{d:.3e}", d < 1e-12,
                "（PBC，闭合键 = 完整 w）")
        # 对角元 = U × 双占位点数（与 JW 符号约定无关，锁死比特-轨道映射）
        Hp = spo_to_sparse(bproj(L, v, w, 1.0, boundary="OBC"))
        nn = np.arange(dim)
        cnt = np.zeros(dim, dtype=int)
        for s in range(L):
            for base in (4 * s, 4 * s + 2):
                cnt += (((nn >> base) & 1) & ((nn >> (base + 1)) & 1)).astype(int)
        d = np.abs(np.real(Hp.diagonal()) - cnt).max()
        rec("对角元 == U·(双占位点数)", f"{d:.3e}", d < 1e-12, "比特↔轨道映射锁定")
    except Exception as e:                                     # pragma: no cover
        rec("项目函数对照", "跳过", None, f"{type(e).__name__}: {e}")

    # ---------------------------------------------------- A. P 的定义与作用
    print("\n【A】粒子-空穴算符 P 的定义性质")
    bonds0 = bonds_uniform(L, v, w, "PBC")
    H0, Cd = build_H(M, bonds0, 1.0, L)
    P = build_P(M, Cd, Bmodes)
    d = abs(P @ P.T - sp.identity(dim, format="csr")).max()
    rec("P 幺正（P P† = 1）", f"{d:.3e}", d < 1e-12)
    # 单项式性
    rn = np.abs(P).max(axis=1).toarray().ravel()
    rec("P 是单项式矩阵（每行一个非零，|·|=1）",
        f"max|row max|=1: {abs(rn - 1).max():.1e}", abs(rn - 1).max() < 1e-12,
        f"nnz={P.nnz} (=dim {dim})")

    obs = []
    for q in range(M):
        eta = 1.0 if q % 4 in (0, 1) else -1.0
        Dq = P @ Cd[q] @ P.T
        plus = abs(Dq - eta * Cd[q].T).max()
        minus = abs(Dq + eta * Cd[q].T).max()
        obs.append("+η" if plus < 1e-12 else ("-η" if minus < 1e-12 else "?"))
    pat = sorted(set(obs))
    rec("P c_q P† = s·η_q c†_q（η=+1 on A，−1 on B）",
        f"全部 q 的模式：{pat}", len(pat) == 1 and pat[0] in ("+η", "-η"),
        "整体符号 s 无关紧要（A–B 键上 η_iη_j 不变）")

    # ------------------------------------- U=0 化身：单粒子谱 ±E 配对（分格性）
    print("\n  · U=0 化身：分格 ⇒ 单粒子谱关于 0 对称（任意 A–B 位形）")
    _r = np.random.default_rng(1)
    for tag, bl in [("均匀", bonds_uniform(L, v, w, "PBC")),
                    ("随机", bonds_pattern(L, _r.uniform(.3, 1.2, L), _r.uniform(.3, 1.2, L), "PBC")),
                    ("准周期", aa_pattern(L, v, w, 0.7, 0.37, 0.2))]:
        hues = []
        for spin in (0, 1):
            idx = [q for q in range(M) if q % 4 in (spin, spin + 2)]
            iu = {q: k for k, q in enumerate(idx)}
            h = np.zeros((len(idx), len(idx)))
            for (i, j, t) in bl:
                if i in iu and j in iu:
                    h[iu[i], iu[j]] -= t
                    h[iu[j], iu[i]] -= t
            hues.append(np.linalg.eigvalsh(h))
        e = np.sort(np.concatenate(hues))
        d = np.abs(e + e[::-1]).max()
        rec(f"  [{tag}] max|E_k + E_{{-k}}|", f"{d:.3e}", d < 1e-12)

    # ------------------------------------------------ B. 全 Fock 空间恒等式
    print("\n【B】全 Fock 空间恒等式  P H P† = H + U(N_site − N)")
    for U0 in (0.0, 1.0, 2.0, 4.0):
        Ho, _ = build_H(M, bonds0, U0, L)
        d = dev(P, Ho, U0, M, Nsite)
        rec(f"均匀 PBC   U={U0}", f"{d:.3e}", d < 1e-11)
    rng = np.random.default_rng(7)
    ti = rng.uniform(0.2, 1.5, L)
    te = rng.uniform(0.2, 1.5, L)
    Ho, _ = build_H(M, bonds_pattern(L, ti, te, "PBC"), 1.7, L)
    d = dev(P, Ho, 1.7, M, Nsite)
    rec("随机 A–B 跃迁位形   U=1.7", f"{d:.3e}", d < 1e-11, "任意位形都成立")
    Ho, _ = build_H(M, aa_pattern(L, v, w, 0.85, 0.37, 0.2), 1.7, L)
    d = dev(P, Ho, 1.7, M, Nsite)
    rec("★ 准周期 A–B hopping 调制   U=1.7", f"{d:.3e}", d < 1e-11,
        "新主线落在保持 PH 的那一支")
    Ho, _ = build_H(M, bonds_uniform(L, v, w, "APBC"), 1.7, L)
    d = dev(P, Ho, 1.7, M, Nsite)
    rec("APBC（闭合键 −w，仍 A–B）", f"{d:.3e}", d < 1e-11)

    # ------------------------------------------------- C. 半满扇区上的严格性
    print("\n【C】半满扇区 N = N_site = 2L 上  P H P† = H（严格）")
    for U0 in (0.0, 1.0, 2.0, 4.0):
        Ho, _ = build_H(M, bonds0, U0, L)
        idx = np.nonzero(popcount_arr(np.arange(dim)) == Nsite)[0]
        D = P @ Ho @ P.T - Ho
        D = D[idx][:, idx]
        d = abs(D).max() if D.nnz else 0.0
        # 同时确认 P 把该扇区映到自身
        off = abs((P[idx][:, :] .tocsc()[:, np.setdiff1d(np.arange(dim), idx)])).max() if len(idx) < dim else 0.0
        rec(f"均匀 PBC   U={U0}   ┃ 扇区维数 {len(idx)}", f"{d:.3e}", d < 1e-11,
            f"P 不离开扇区：{off:.1e}")

    # ------------------------------------------------------ D. 破坏性对照
    print("\n【D】破坏性对照（半满扇区上量 max|P H P† − H|，U=1.0）")
    U0 = 1.0
    idx = np.nonzero(popcount_arr(np.arange(dim)) == Nsite)[0]
    scale = None

    def sector_dev(Hx, Px):
        D = Px @ Hx @ Px.T - Hx
        D = D[idx][:, idx]
        return abs(D).max() if D.nnz else 0.0

    Href, _ = build_H(M, bonds0, U0, L)
    Hhop, _ = build_H(M, bonds0, 0.0, L)
    HU, _ = build_H(M, [], U0, L)
    print(f"  （标尺：max|H| = {abs(Href).max():.3f}  =  max|H_hop| {abs(Hhop).max():.3f}"
          f"  +  max|H_U| {abs(HU).max():.3f}）")
    rows = [
        ("原位参照：均匀 A–B 跃迁", bonds0, None, None, "保持"),
        ("★ 准周期 hopping 调制 λ=0.85", aa_pattern(L, v, w, 0.85, 0.37, 0.2), None, None, "保持"),
        ("在位势：交错 (−1)^i·0.5", bonds0,
         [(q, 0.5 if (q // 2) % 2 else -0.5) for q in range(M)], None, "破坏"),
        ("在位势：随机 ∈[−1,1]", bonds0,
         [(q, float(rng.uniform(-1, 1))) for q in range(M)], None, "破坏"),
        ("在位势：准周期 0.6cos(2παn+φ)", bonds0,
         [(q, 0.6 * np.cos(2 * np.pi * 0.37 * (q // 4) + 0.3)) for q in range(M)], None, "破坏"),
        ("次近邻 A–A / B–B：t_A = t_B = 0.3", bonds0, None,
         [(4 * i, 4 * (i + 1), 0.3) for i in range(L - 1)] +
         [(4 * i + 1, 4 * (i + 1) + 1, 0.3) for i in range(L - 1)] +
         [(4 * i + 2, 4 * (i + 1) + 2, 0.3) for i in range(L - 1)] +
         [(4 * i + 3, 4 * (i + 1) + 3, 0.3) for i in range(L - 1)], "破坏"),
        ("次近邻 A–A / B–B：t_A = −t_B = 0.3", bonds0, None,
         [(4 * i, 4 * (i + 1), 0.3) for i in range(L - 1)] +
         [(4 * i + 1, 4 * (i + 1) + 1, 0.3) for i in range(L - 1)] +
         [(4 * i + 2, 4 * (i + 1) + 2, -0.3) for i in range(L - 1)] +
         [(4 * i + 3, 4 * (i + 1) + 3, -0.3) for i in range(L - 1)], "破坏"),
    ]
    for name, bl, on, nn, expect in rows:
        Hx, _ = build_H(M, bl, U0, L, onsite=on, nnn=nn)
        d = sector_dev(Hx, P)
        ok = (d < 1e-11) if expect == "保持" else (d > 1e-3)
        rec(f"{name}", f"{d:.3e}", ok, f"预注册：{expect} ⇒ 实测{'保持' if d < 1e-11 else '破坏'}")

    # --------------------------------------------------- E. 谱层面的推论
    print("\n【E】谱层面推论（小 L 全谱）")
    Ls = 2
    Ms = 4 * Ls
    Ns = 2 * Ls
    Hs, Cds = build_H(Ms, bonds_uniform(Ls, 0.5, 1.0, "PBC"), 1.3, Ls)
    Hs = np.array(Hs.todense(), dtype=float)
    nlist = popcount_arr(np.arange(1 << Ms))
    Psm = np.array(build_P(Ms, Cds, [q for q in range(Ms) if q % 4 in (2, 3)]).todense())
    # ⚠️ 必须按扇区**分别**对角化：eigvalsh 给的是全局排序谱，不能按扇区切片
    sec = {}
    for N in range(Ms + 1):
        ix = np.nonzero(nlist == N)[0]
        sec[N] = np.linalg.eigvalsh(Hs[np.ix_(ix, ix)])
    print(f"  L={Ls}：N_site={Ns}，M={Ms}，半满 N = M/2 = {Ms // 2}；扫描候选位移")
    for label, sh in [("U(N−2L)", lambda N: 1.3 * (N - Ns)),
                      ("U(2L−N)", lambda N: 1.3 * (Ns - N)),
                      ("0（无位移）", lambda N: 0.0)]:
        worst = max(np.abs(sec[N] - (sec[Ms - N] + sh(N))).max() for N in range(Ms + 1))
        rec(f"  E(N) = E(4L−N) + {label}", f"{worst:.3e}", None)
    d_chk = max(np.abs(sec[N] - (sec[Ms - N] + 1.3 * (N - Ns))).max() for N in range(Ms + 1))
    rec("  ★ 正确位移：基准点是半满 N = 2L", f"{d_chk:.3e}", d_chk < 1e-10,
        "E(N) = E(4L−N) + U(N−2L)")

    print("  逐 N 明细（每扇区最低能级）：")
    for N in range(Ms + 1):
        d = np.abs(sec[N] - (sec[Ms - N] + 1.3 * (N - Ns))).max()
        print(f"    N={N}  dim={len(sec[N]):4d}  E_min={sec[N][0]:+.6f}   "
              f"E_min(4L−N)={sec[Ms - N][0]:+.6f}   dev={d:.3e}")

    print("  直接的本征矢映射检验：|φ⟩ = P|GS(N)⟩ 落在 4L−N 扇区，是否本征态？")
    for Na in (0, 1, 2, 3, 4):
        Nb = Ms - Na
        ia = np.nonzero(nlist == Na)[0]
        ib = np.nonzero(nlist == Nb)[0]
        Ha = Hs[np.ix_(ia, ia)]
        Hb = Hs[np.ix_(ib, ib)]
        wa, Va = np.linalg.eigh(Ha)
        phi = Psm[np.ix_(ib, ia)] @ Va[:, 0]
        nrm = np.linalg.norm(phi)
        if nrm < 1e-12:
            rec(f"  N={Na}→{Nb}: P|GS⟩ 范数", f"{nrm:.3e}", False)
            continue
        phi = phi / nrm
        e_phi = float(phi @ Hb @ phi)
        res = float(np.linalg.norm(Hb @ phi - e_phi * phi))
        pred = wa[0] - 1.3 * (Ns - Ms + Na)
        rec(f"  N={Na}→{Nb}: P|GS⟩ 本征残差", f"{res:.3e}", res < 1e-9,
            f"E={e_phi:+.6f}，预测 {pred:+.6f}，差 {e_phi - pred:+.2e}")
    # 半满扇区上 [P,H]=0 与两个 P 宇称块
    isl = np.nonzero(nlist == Ns)[0]
    Hsec = Hs[np.ix_(isl, isl)]
    Psec = Psm[np.ix_(isl, isl)]
    rec("半满扇区 [P,H] = 0", f"{np.abs(Psec @ Hsec - Hsec @ Psec).max():.3e}",
        np.abs(Psec @ Hsec - Hsec @ Psec).max() < 1e-10)
    ev2, V2 = np.linalg.eigh(Psec)
    plus = ev2 > 0
    print(f"  P 的本征值：+1 × {plus.sum()}，−1 × {(~plus).sum()}（扇区维数 {len(isl)}）")
    rec("P² = +1", f"{np.abs(Psec @ Psec - np.eye(len(isl))).max():.3e}",
        np.abs(Psec @ Psec - np.eye(len(isl))).max() < 1e-10)
    # 两个宇称块的基态
    for sgn, sel in (("+1", plus), ("−1", ~plus)):
        Q = V2[:, sel]
        hq = Q.T @ Hsec @ Q
        rec(f"  P={sgn} 块基态能量", f"{np.linalg.eigvalsh(hq)[0]:.10f}")

    # --------------- F. 与 Watanabe 2602.22578 的「密度约束」独立对照
    print("\n【F】半满基态的格点占据（独立对照 arXiv:2602.22578 的 density constraint）")
    Lf = 3
    Mf = 4 * Lf
    Nsf = 2 * Lf
    dimf = 1 << Mf
    nlf = popcount_arr(np.arange(dimf))
    ilf = np.nonzero(nlf == Nsf)[0]
    Nq_mats = [np.array(num_op(Mf, q, dimf)[np.ix_(ilf, ilf)].todense()) for q in range(Mf)]

    def occ_profile(Hsp, tag):
        Hd = np.array(Hsp.tocsr()[ilf][:, ilf].todense())
        w, V = np.linalg.eigh(Hd)
        g = V[:, 0]
        occ = np.array([float(np.real(np.vdot(g, Nq @ g))) for Nq in Nq_mats])
        devn = float(np.abs(occ - 0.5).max())
        rec(f"{tag}", f"max|⟨n_q⟩−1/2| = {devn:.3e}", devn < 1e-9, f"E_GS={w[0]:+.8f}")
        return occ

    try:
        for U0 in (0.0, 1.0, 2.0, 4.0):
            Hf = spo_to_sparse(bproj(Lf, 0.5, 1.0, U0, boundary="PBC"))
            occ_profile(Hf, f"θ=0    U={U0}   （PH 严格成立）")
        print("  · θ ≠ 0：PH 被破坏（复的边界跃迁），半满密度是否仍被钉住？")
        Cd_f = build_annihilation(Mf)
        Pf = build_P(Mf, Cd_f, [q for q in range(Mf) if q % 4 in (2, 3)])
        for th in (0.0, np.pi / 2, np.pi):
            Hf = spo_to_sparse(bproj(Lf, 0.5, 1.0, 2.0, boundary="PBC",
                                     boundary_phase=th, boundary_phase_dn=th))
            occ_profile(Hf, f"θ={th / np.pi:.2f}π  U=2.0")
            d = dev(Pf, Hf, 2.0, Mf, Nsf, sector=Nsf)
            keep = th in (0.0, np.pi)
            rec(f"  θ={th / np.pi:.2f}π 的 PH 残差", f"{d:.3e}",
                (d < 1e-11) if keep else (d > 1e-3),
                "预注册：" + ("保持 θ=0,π 实键" if keep else "破坏 θ=π/2 复键"))
    except Exception as e:                                     # pragma: no cover
        rec("【F】项目函数调用", "跳过", None, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------ 汇总
    print("\n" + "=" * 100)
    nfail = sum(1 for (_, _, ok, _) in RESULTS if ok is not None and not bool(ok))
    print(f"汇总：共 {len(RESULTS)} 条判据，失败 {nfail} 条。  用时 {time.time() - t0:.1f}s")
    print("结论：P H P† = H + U(N_site − N)  ⇒  半满扇区上 P 是 H 的**精确**对称性（任意 U、"
          "任意 A–B 跃迁位形）。")
    print("      ⇒ 「手征对称保护」在 U≠0 处的正确表述是「半满电子-空穴（分格粒子-空穴）对称性保护」。")
    print("=" * 100)
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
