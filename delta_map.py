# -*- coding: utf-8 -*-
r"""delta_map.py -- U=0、加了交错在位势 Δ 之后的 (Δ, λ) 相图（单粒子精确）

模型
----
    H = -Σ_n v (a†_n b_n + h.c.) - Σ_n w_n (b†_n a_{n+1} + h.c.)
        + Δ Σ_i (-1)^i n_i
    w_n = w (1 + λ cos(2πα n)),   v = 0.7, w = 1

Δ 是**交错在位势**（`ssh_model.py` 的 `Delta`），它破缺手征对称性 ⇒
    · 单粒子手征 S = diag(+1,-1,…) 不再满足 S H S = -H
    · 1D 无 PHS 无 S 的 spinful 体系归 AII（1D 平凡）⇒ **拓扑分类消失**
    · 但两个边缘态还在，只是被推到 E ≈ ±Δ 附近，Δ 足够大时并入体带

★ 注意：`DeltaU`（交错相互作用 = 正负交替的 U）是**两体项**，U=0 时无效，
   本脚本不涉及。这里只做单体 Δ。

要回答的问题（§11.6 的前提）
--------------------------
1. Δ 把边缘态推到哪？（E_edge vs Δ）
2. 边缘态在 Δ 多大时并入体带？（Δ_c(λ)）
3. Δ_c 在 (Δ, λ) 平面上有没有非平凡结构，还是单调无趣？

方法
----
同一个 L 同时算开链(OBC)和环(PBC)：
  · 环的中间隙 = 真实**体隙** g_bulk（环上没有边缘态）
  · 开链中 |E| < g_bulk/2 且两端权重大的本征态 = **边缘态**
这样"边缘态"的定义不依赖断点，也不受准周期的公度涨落干扰。

用法
----
  python delta_map.py                                  # 默认 L=120
  python delta_map.py --L 200 --lams 0.3,0.6,0.85,0.92,0.95,0.99
  python delta_map.py --map                            # 额外打印 ASCII 相图
"""

import argparse
import numpy as np

from ssh_model import SSHModel

ALPHA_GOLD = 0.6180339887498949
EDGE_PTS = 3          # 两端各取这么多站算"边缘权重"


def bonds_obc(L, lam, alpha, phi, v, w):
    m = SSHModel.from_quasiperiodic(L, v, w, lam, alpha, phi=phi)
    return np.asarray(m._hopping_amplitudes(), float)


def build(L, hop, ring=False):
    """hop 长度 L-1（开链）或 L（环，最后一个回绕）。"""
    H = np.zeros((L, L))
    for i, h in enumerate(hop):
        j = i + 1
        if j == L:
            if not ring:
                break
            j = 0
        H[i, j] = -h
        H[j, i] = -h
    return H


def analyse(L, lam, delta, alpha, phi, v, w):
    hop_obc = bonds_obc(L, lam, alpha, phi, v, w)
    m = SSHModel.from_quasiperiodic(L, v, w, lam, alpha, phi=phi)
    hop_ring = np.asarray(m._tbc_hopping_amplitudes(), float)
    D = np.array([delta * (1 if i % 2 == 0 else -1) for i in range(L)])
    H_ring = build(L, hop_ring, ring=True) + np.diag(D)
    H_obc = build(L, hop_obc, ring=False) + np.diag(D)

    e_ring = np.linalg.eigvalsh(H_ring)
    g_bulk = float(e_ring[L // 2] - e_ring[L // 2 - 1])

    e, V = np.linalg.eigh(H_obc)
    idx = np.arange(EDGE_PTS).tolist() + np.arange(L - EDGE_PTS, L).tolist()
    ww = np.sum(np.abs(V[idx, :]) ** 2, axis=0)      # 每个本征态的边缘权重
    # ★ 必须先在**隙内**筛，再比权重：否则会选到体里某个被强键局域的态，
    #   然后用它的能量去判"有没有边缘态"，把明确的拓扑点判成无（已踩过）。
    inside = np.where(np.abs(e) < 0.40 * g_bulk)[0]
    if inside.size == 0:
        return dict(g_bulk=g_bulk, n_edge=0, e_edge=np.nan, w_edge=0.0,
                    ratio=np.nan, alive=False)
    k = int(inside[int(np.argmax(ww[inside]))])
    return dict(g_bulk=g_bulk, n_edge=int(inside.size),
                e_edge=float(e[k]), w_edge=float(ww[k]),
                ratio=float(abs(e[k]) / (0.5 * g_bulk)) if g_bulk > 0 else np.nan,
                alive=bool(ww[k] > 0.30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=120)
    ap.add_argument("--lams", type=str,
                    default="0.0,0.3,0.6,0.8,0.85,0.90,0.92,0.95,0.99")
    ap.add_argument("--deltas", type=str,
                    default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.0,1.2")
    ap.add_argument("--alpha", type=float, default=ALPHA_GOLD)
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--map", action="store_true")
    a = ap.parse_args()

    lams = [float(x) for x in a.lams.split(",")]
    deltas = [float(x) for x in a.deltas.split(",")]

    print(f"delta_map: L={a.L}  v={a.v} w={a.w}  alpha={a.alpha:.10f} phi={a.phi}")
    print(f"  w-v = {a.w - a.v:.3f}（均匀 SSH + 交错势的教科书值：边缘态在 |Δ| < w-v 存活）")
    print(f"  λ_topo(U=0,Δ=0) = 0.916515139")
    print()
    hdr = (f"  {'lam':>5} {'Delta':>6} {'g_bulk':>8} {'nEdge':>6} "
           f"{'E_edge':>9} {'E/g_half':>8} {'w_edge':>7}  判")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    res = {}
    for lam in lams:
        for d in deltas:
            r = analyse(a.L, lam, d, a.alpha, a.phi, a.v, a.w)
            res[(lam, d)] = r
            print(f"  {lam:5.3f} {d:6.3f} {r['g_bulk']:8.4f} {r['n_edge']:6d} "
                  f"{r['e_edge']:9.4f} {r['ratio']:8.3f} {r['w_edge']:7.4f}  "
                  f"{'边缘态' if r['alive'] else '无(带边/已并入)'}")

    print()
    print("=== 每个 λ 的边缘态消失点 Δ_c（第一个 alive=False 的 Δ）===")
    print(f"  {'lam':>5} {'Delta_c':>9} {'最后一个存活的Δ':>16}")
    print("  " + "-" * 34)
    for lam in lams:
        dc, prev = np.nan, np.nan
        for d in deltas:
            if res[(lam, d)]["alive"]:
                prev = d
            else:
                dc = d
                break
        print(f"  {lam:5.3f} {dc:9.3f} {prev:16.3f}")

    if a.map:
        print()
        print("=== ASCII 相图（E=边缘态, . = 无；行=λ, 列=Δ）===")
        print("        " + "".join(f"{d:>6.2f}" for d in deltas))
        for lam in lams:
            row = "".join("   E  " if res[(lam, d)]["alive"] else "   .  "
                          for d in deltas)
            print(f"  {lam:5.2f} {row}")

    print()
    print("判读要点：")
    print("  · Δ_c(λ) 若单调无结构 ⇒ 这条路只是把 λ_topo 换成 Δ_c，仍是一个可解析标签，")
    print("    对 ML 没有帮助 ⇒ §11.6 的判定为'否'，直接转 DeltaU 或收尾。")
    print("  · 若 Δ_c(λ) 出现非单调/回折/谷 ⇒ 存在可进一步研究的相图结构。")
    print("  · 注意 Δ 破缺手征 ⇒ 边缘态不再受保护，'有边缘态'不再是拓扑概念，只是谱学事实。")


if __name__ == "__main__":
    main()
