#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_hubbard_mobility_edge.py —— **U != 0 时迁移率边是否存活 / 是否被 U 移动？**
================================================================================
## 为什么这是判决性的
旧主线的死因是「标签与 U 严格无关 ⇒ 信息含量为零」。所以对新主线，必须问同一个问题：
    **U 会不会移动局域化转变？**
  * 若**不会** => 新标签同样 U 无关 => **重复旧主线的病**（只是换成非闭式的 U 无关量）
  * 若**会**   => 标签成为 (v,w,lambda,alpha,phi,U) 的多体函数 => 真正的多体标签

## 关键设计：怎么在 U != 0 时谈"局域"
迁移率边是**单粒子**概念，U != 0 时没有单粒子谱。用**单体密度矩阵的自然轨道**：
    rho^{(sigma)}_{ab} = <c+_{a sigma} c_{b sigma}>
    rho = sum_i n_i |phi_i><phi_i|
U = 0 时 n_i ∈ {0,1} 且 phi_i **就是**单粒子本征态 => 与单粒子结果完全可比；
U != 0 时是被相互作用穿衣后的版本。局域度仍用分形维数 D2 = -ln(IPR)/ln(2L)。
观测量（对两个自旋通道取平均）：
    D2bar = sum_i n_i D2(phi_i) / sum_i n_i        （占据加权平均）

## 预注册判据（先写死，避免事后解读）
  记 lam_c(U) := D2bar 穿过 0.5 的 lambda；size 不确定度 sigma := |lam_c^{L=4} - lam_c^{L=5}|
  * 成功 : |lam_c(U=1) - lam_c(U=0)| > 3 sigma   => 标签是**多体**的
  * 失败 : 该差 < sigma                          => 标签**有效单粒子**（U 无关）
  * 中性 : 迁移率边**结构**（D2 随占据 n 的分离）在 U != 0 时消失 => 需换观测量

## 模型（与 §3.3.9 一致：只调制**跃迁**，保持对角为零）
  H = sum_{i,sigma} [ -v c+_{A sigma i} c_{B sigma i}
                      - w_i c+_{B sigma i} c_{A sigma,i+1} + h.c. ]
      + U sum_i (n_{A i up} n_{A i dn} + n_{B i up} n_{B i dn})
  w_i = w (1 + lambda cos(2 pi alpha i + phi)),  alpha = 1/phi_golden,  OBC, 半满 N = 2L
  比特序与原项目一致：A_i↑=4i, A_i↓=4i+1, B_i↑=4i+2, B_i↓=4i+3

用法
--------------------------------------------------------------------------------
    python aa_ssh_hubbard_mobility_edge.py                 # L=4（快）
    python aa_ssh_hubbard_mobility_edge.py --sizes 4 5     # 加 L=5 做尺寸不确定度
"""
import argparse
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


# ---------------------------------------------------------------- 基础工具
def popcount(x):
    x = np.asarray(x, dtype=np.int64).copy()
    c = np.zeros_like(x)
    while np.any(x):
        c += x & 1
        x >>= 1
    return c


def make_basis(n_orb, N):
    allst = np.arange(1 << n_orb, dtype=np.int64)
    states = allst[popcount(allst) == N]
    pos = -np.ones(1 << n_orb, dtype=np.int64)
    pos[states] = np.arange(states.size)
    return states, pos


def cdagc(states, pos, a, b):
    """c+_a c_b 的 (rows, cols, vals)。

    ⚠️ a == b（即 c+_a c_a = n_a）必须单独处理：通用分支假设"b 占据且 a 空"，
       对 a == b 自相矛盾，会返回**空算符** => 1-RDM 对角全零、迹为零
       => 自然轨道完全错（曾把 D2bar 炸到 -9e9）。"""
    if a == b:
        idx = np.arange(states.size)
        return idx, idx, ((states >> a) & 1).astype(float)
    ob = (states >> b) & 1
    oa = (states >> a) & 1
    m = (ob == 1) & (oa == 0)
    src = states[m]
    if src.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    lo, hi = (a, b) if a < b else (b, a)
    if hi - lo > 1:
        mid = (src >> (lo + 1)) & ((1 << (hi - lo - 1)) - 1)
        sgn = np.where(popcount(mid) % 2 == 0, 1.0, -1.0)
    else:
        sgn = np.ones(src.size)
    tgt = (src & ~(1 << b)) | (1 << a)
    return pos[tgt], pos[src], sgn


def build_H(L, v, wn, U, states, pos):
    n_orb = 4 * L
    dim = states.size
    rows, cols, vals = [], [], []

    def add(a, b, t):
        if t == 0.0:
            return
        r, c, s = cdagc(states, pos, a, b)
        rows.append(r)
        cols.append(c)
        vals.append(t * s)
        r2, c2, s2 = cdagc(states, pos, b, a)      # h.c.
        rows.append(r2)
        cols.append(c2)
        vals.append(t * s2)

    for i in range(L):                              # 胞内 -v
        for s_off in (0, 1):                        # ↑, ↓
            a = 4 * i + s_off                        # A_i sigma
            b = 4 * i + 2 + s_off                    # B_i sigma
            add(a, b, -v)
    for i in range(L - 1):                          # 胞间 -w_i
        for s_off in (0, 1):
            a = 4 * i + 2 + s_off                    # B_i sigma
            b = 4 * (i + 1) + s_off                  # A_{i+1} sigma
            add(a, b, -wn[i])
    rc = (np.concatenate(rows), np.concatenate(cols))
    H = coo_matrix((np.concatenate(vals), rc), shape=(dim, dim)).tocsr()
    # Hubbard（对角）
    if U != 0.0:
        diag = np.zeros(dim)
        for i in range(L):
            for base in (0, 2):                      # A_i: 4i, B_i: 4i+2
                up = 4 * i + base
                dn = up + 1
                diag += ((states >> up) & 1) * ((states >> dn) & 1)
        H = H + coo_matrix((U * diag, (np.arange(dim), np.arange(dim))),
                           shape=(dim, dim)).tocsr()
    return H


def one_rdm(L, vec, states, pos):
    """按自旋通道返回 2L x 2L 的单体密度矩阵（实对称）。"""
    res = {}
    for s_off, nm in ((0, 'up'), (1, 'dn')):
        sites = [4 * i + s_off for i in range(L)] + [4 * i + 2 + s_off for i in range(L)]
        # 站点序：0..L-1 = A_0..A_{L-1}；L..2L-1 = B_0..B_{L-1}
        rho = np.zeros((2 * L, 2 * L))
        for p, a in enumerate(sites):
            for q, b in enumerate(sites):
                r, c, s = cdagc(states, pos, a, b)
                rho[p, q] = float(np.sum(vec[r].conj() * s * vec[c]).real)
        res[nm] = rho
    return res


def d2_of(phi, Nsite):
    ipr = np.sum(np.abs(phi) ** 4)
    return float(-np.log(max(ipr, 1e-300)) / np.log(Nsite))


def lam_for(L, v, w, lam, U, alpha, phi):
    return w * (1.0 + lam * np.cos(2.0 * np.pi * alpha * np.arange(L) + phi))


def analyze_point(L, v, w, lam, U, alpha, phi):
    n_orb, N = 4 * L, 2 * L
    states, pos = make_basis(n_orb, N)
    wn = lam_for(L, v, w, lam, U, alpha, phi)
    H = build_H(L, v, wn, U, states, pos)
    ev, vec = eigsh(H, k=2, which='SA')
    order = np.argsort(ev.real)
    E0, E1 = ev.real[order[0]], ev.real[order[1]]
    gs = vec[:, order[0]]
    rd = one_rdm(L, gs, states, pos)
    out = {}
    for nm in ('up', 'dn'):
        rho = rd[nm]
        n_i, phi_i = np.linalg.eigh(rho)
        idx = np.argsort(n_i)[::-1]
        n_i, phi_i = n_i[idx], phi_i[:, idx]
        d2 = np.array([d2_of(phi_i[:, k], 2 * L) for k in range(2 * L)])
        out[nm] = (n_i, d2)
    n_all = np.concatenate([out['up'][0], out['dn'][0]])
    d_all = np.concatenate([out['up'][1], out['dn'][1]])
    wsum = max(n_all.sum(), 1e-12)
    return dict(d2bar=float(np.sum(n_all * d_all) / wsum),
                gap=float(E1 - E0), n=n_all, d2=d_all)


def lam_c(rows):
    """D2bar 穿过 0.5 的 lambda（线性插值）；无穿越返回 None。"""
    for k in range(len(rows) - 1):
        a, b = rows[k], rows[k + 1]
        if (a[1] - 0.5) * (b[1] - 0.5) < 0:
            t = (0.5 - a[1]) / (b[1] - a[1])
            return a[0] + t * (b[0] - a[0])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[4])
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--Us", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--lams", type=float, nargs="+",
                    default=[0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    args = ap.parse_args()
    alpha, phi = 0.6180339887498949, 0.0

    say("=" * 96)
    say("U != 0 时局域化转变是否被 U 移动？（判决性实验，预注册判据）")
    say("=" * 96)
    say(f"  v = {args.v}  w = {args.w}  alpha = {alpha:.16f}  phi = {phi}")
    say(f"  观测量：占据加权的自然轨道分形维数 D2bar = sum_i n_i D2(phi_i)/sum n_i")
    say(f"  判据：lam_c(U) := D2bar 穿过 0.5 的 lambda；sigma = |lam_c(L=4)-lam_c(L=5)|")
    say("        成功: |lam_c(1)-lam_c(0)| > 3 sigma   失败: < sigma")

    # ---------------- 自检：与项目原函数对齐 ----------------
    say("\n" + "=" * 96)
    say("自检：本脚本的扇区哈密顿量 vs 项目 build_ssh_hubbard_hamiltonian（均匀 w）")
    say("  ⚠️ 必须在**同一粒子数扇区**里比：项目矩阵是全 Hilbert 空间，")
    say("     eigsh 的第 2/3 个本征值会落在 N±1 扇区（如 L=2 的 -3.0807 = 2e1+e2 是 N=3 的基态）。")
    say("=" * 96)
    try:
        _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(_ROOT,
                                        "qiskit_simulation"))
        from dqap_ssh_hubbard import build_ssh_hubbard_hamiltonian
        for L in (2, 3):
            n_orb, N = 4 * L, 2 * L
            states, pos = make_basis(n_orb, N)
            for U in (0.0, 1.0):
                Hfull = build_ssh_hubbard_hamiltonian(L, args.v, args.w, U, 'OBC')\
                    .to_matrix(sparse=True).tocsr()
                keep = popcount(np.arange(Hfull.shape[0])) == N
                idx = np.where(keep)[0]
                Hsec = Hfull[idx][:, idx]
                ref = np.sort(eigsh(Hsec, k=3, which='SA',
                                    return_eigenvectors=False).real)
                mine = np.sort(eigsh(build_H(L, args.v, np.full(L, args.w), U,
                                             states, pos), k=3, which='SA',
                                     return_eigenvectors=False).real)
                d = float(np.max(np.abs(ref - mine)))
                say(f"  L={L} U={U:.1f}  项目(N扇区) {np.round(ref,6)}  "
                    f"本脚本 {np.round(mine,6)}   max|diff| = {d:.2e}  "
                    f"{'✓' if d < 1e-9 else '✗'}")
    except Exception as e:                                    # noqa: BLE001
        say(f"  [跳过自检] {type(e).__name__}: {e}")

    # ---------------- 理论结果：HF 无法移动迁移率边（含数值验证）----------------
    say("\n" + "=" * 96)
    say("★ 理论结果：半满 + 手征跳跃 => 平均场（HF）不可能移动迁移率边")
    say("=" * 96)
    say("  占据投影子  P = (1 - sgn(h))/2。手征 h 满足 Gamma h Gamma = -h => sgn(h) 是 SLS-odd")
    say("  => sgn(h) 对角恒为零 => diag(P) = 1/2 **逐格点精确**（任意键位形！）")
    say("  => HF 自能 Sigma_i = U <n_{i,-sigma}> = U/2 是**均匀常数** => 只是化学势平移")
    say("  => HF 哈密顿量 = h + (U/2) I => **本征矢完全不变** => 迁移率边不动。")
    say("  => 任何 U 的效应都必须来自**关联**（超越平均场），不是平均场。")
    say("")
    say("  数值验证（PBC 应**精确**成立；OBC 下边缘态例外，故分体/边报告）：")
    say(f"    {'L':>4s} {'位形':>8s} {'边界':>5s} {'max|diag(P)-0.5|':>20s} {'体隙 E_L..E_L+1':>16s}")
    rng = np.random.default_rng(12345)

    def dens_dev(Lchk, wn_c, pbc):
        Nn = 2 * Lchk
        h = np.zeros((Nn, Nn))
        for i in range(Lchk):
            h[2 * i, 2 * i + 1] = -args.v
            h[2 * i + 1, 2 * i] = -args.v
        nb = Lchk if pbc else Lchk - 1
        for i in range(nb):
            j = (i + 1) % Lchk
            h[2 * i + 1, 2 * j] = -wn_c[i]
            h[2 * j, 2 * i + 1] = -wn_c[i]
        ev, evec = np.linalg.eigh(h)
        P = evec[:, :Lchk] @ evec[:, :Lchk].conj().T
        d = np.abs(np.diag(P).real - 0.5)
        bulkgap = float(ev[Lchk] - ev[Lchk - 1]) if Nn > Lchk else np.nan
        return d, bulkgap

    ok = True
    for Lchk in (6, 50, 200):
        cfgs = {
            "uniform": np.full(Lchk, args.w),
            "random":  args.w * (1.0 + 0.8 * rng.uniform(-1, 1, Lchk)),
            "quasi":   lam_for(Lchk, args.v, args.w, 0.8, 0.0, alpha, phi),
        }
        for nm, wn_c in cfgs.items():
            for pbc in (True, False):
                d, bg = dens_dev(Lchk, wn_c, pbc)
                if pbc:
                    dev, tag = float(np.max(d)), "全部"
                else:
                    m = int(0.25 * Lchk)                       # 中间 50% 为体
                    s = slice(2 * m, 2 * (Lchk - m))
                    dev, tag = float(np.max(d[s])), "体"
                say(f"    {Lchk:4d} {nm:>8s} {'PBC' if pbc else 'OBC':>5s} {tag:>4s} "
                    f"{dev:20.3e} {bg:16.3e}"
                    + ("   <== 体隙闭合" if bg < 1e-8 else ""))
                if (pbc or tag == "体") and bg > 1e-8 and dev > 1e-10:
                    ok = False
    say(f"  => 定理数值验证（体态）：{'全部通过' if ok else '*** 有不通过项 ***'}")
    say("  ⚠️ 前提：**费米面处体隙张开**。（OBC 的拓扑边缘态在零能，那是边界效应不是体隙闭合；")
    say("     所以上表 OBC 行只查体区，并同时报体隙 E_L..E_{L+1}。）")

    # ---------------- 主扫描 ----------------
    res = {}
    say("\n" + "=" * 96)
    say("⚠️ 尺寸警告：迁移率边需要 L ≳ 100（单粒子）；U != 0 只能 ED 到 L ~ 5。")
    say("   下面的 ED 扫描**看不见转变**，只用来观察 U 是否改变自然轨道结构。")
    say("   → 要回答'U 是否移动迁移率边'，必须用 MPS/DMRG（项目已有 dmrg/），不是 ED。")
    say("=" * 96)
    for L in args.sizes:
        for U in args.Us:
            say("\n" + "=" * 96)
            say(f"L = {L} （{4*L} 自旋轨道，N = {2*L}，dim = C({4*L},{2*L})）   U = {U}")
            say("=" * 96)
            say(f"  {'lambda':>7s} {'D2bar':>9s} {'gap':>10s}   （自然轨道 D2 分布）")
            rows = []
            for lam in args.lams:
                r = analyze_point(L, args.v, args.w, lam, U, alpha, phi)
                rows.append((lam, r['d2bar']))
                n_sorted = np.sort(r['n'])[::-1]
                say(f"  {lam:7.2f} {r['d2bar']:9.4f} {r['gap']:10.3e}   "
                    f"n_top4={np.round(n_sorted[:4],3)}  "
                    f"D2(n>0.5)={np.round(r['d2'][r['n']>0.5][:4],3)}")
                res[(L, U, lam)] = r
            say(f"  => lam_c(U={U}) = "
                f"{lam_c(rows) if lam_c(rows) is not None else '未穿越 0.5'}")

    # ---------------- 判决 ----------------
    say("\n" + "=" * 96)
    say("判决")
    say("=" * 96)
    def get_lc(L, U):
        rows = [(lam, res[(L, U, lam)]['d2bar']) for lam in args.lams
                if (L, U, lam) in res]
        return lam_c(rows)
    lcs = {(L, U): get_lc(L, U) for L in args.sizes for U in args.Us}
    say("")
    for L in args.sizes:
        say(f"  L={L}: " + "   ".join(
            f"lam_c(U={U})={lcs[(L,U)] if lcs[(L,U)] is None else round(lcs[(L,U)],4)}"
            for U in args.Us))
    if len(args.sizes) >= 2 and None not in (lcs.get((args.sizes[0], 0.0)),
                                             lcs.get((args.sizes[1], 0.0))):
        sigma = abs(lcs[(args.sizes[0], 0.0)] - lcs[(args.sizes[1], 0.0)])
        say(f"\n  尺寸不确定度 sigma = |lam_c(L={args.sizes[0]},U=0) - "
            f"lam_c(L={args.sizes[1]},U=0)| = {sigma:.4f}")
        L0 = args.sizes[0]
        if None not in (lcs.get((L0, 0.0)), lcs.get((L0, 1.0))):
            shift = abs(lcs[(L0, 1.0)] - lcs[(L0, 0.0)])
            say(f"  |lam_c(U=1) - lam_c(U=0)| (L={L0}) = {shift:.4f}")
            if shift > 3 * sigma:
                say("  ★★ 判据：**成功** —— U 移动了局域化转变 => 标签是多体的")
            elif shift < sigma:
                say("  ★★ 判据：**失败** —— U 不动 => 标签有效单粒子（重复旧主线的病）")
            else:
                say("  ★★ 判据：**不确定** —— 介于 sigma 与 3 sigma 之间，需加大 L 或加密网格")
    else:
        say("  （只有一个尺寸或 U=0 未穿越 0.5，无法给尺寸不确定度）")
    say("=" * 96)
    return 0


if __name__ == "__main__":
    code = main()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "aa_ssh_hubbard_mobility_edge_log.txt"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit(code)
