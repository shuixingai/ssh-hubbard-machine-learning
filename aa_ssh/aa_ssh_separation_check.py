#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_separation_check.py —— 准周期（Aubry-Andre）hopping 调制的 SSH：
                               **局域化转变**与**拓扑转变**是否分离？
================================================================================
## 为什么要问这个（决策性，不是"看看物理丰富不丰富"）
Wang 建议③（准周期调制）：局域化转变与拓扑转变"可能一致也可能分离"，边界由
调制强度/相位/跃迁参数的复杂组合决定。对我们的 ML 计划，这决定：
  * 若两个转变**重合** => 标签是 1 维、且拓扑边界由几何平均闭式给出
                       => **仍然解析可约 => 信息含量为零，被困住**
  * 若它们**分离**   => 标签是 2 维 (拓扑 x 局域)，其中"局域"坐标非闭式
                       => **这才是真正的出路**
所以本脚本是**判决性**的。

## 手征（AIII）拓扑边界的闭式预言（§3.3.5 记录的 Lambda^{-1}=0 边界条件）
    <ln w_n> = (1/L) sum_n ln w_n -> ln w + ln[(1+sqrt(1-lam^2))/2]
    => v_c^topo(lam) = w * (1 + sqrt(1-lam^2)) / 2        （**与相位 phi 无关**）
    v = 0.7, w = 1.0 时  =>  lam_c^topo = sqrt(1-(2v/w-1)^2) = sqrt(0.84) = 0.916515

## 模型（手征保持：只调制跃迁，不动在位势 —— 因为 §3.3.8 B 证明 SLS-odd 要求对角为零）
    H = sum_n [ v c+_{A,n} c_{B,n} + w_n c+_{A,n+1} c_{B,n} + h.c. ]
    w_n = w (1 + lam cos(2 pi alpha n + phi)),   alpha = 1/phi_golden（非公度）, OBC

## 诊断量
    拓扑 : n0 = #{|eps| < 1e-6}（近零模数）；max_edge = 近零模在边缘 5% 的权重
    局域 : D2 = -ln(IPR)/ln(N)（分形维数）；D2_bulk = 谱中央 60% 的平均
           D2 -> 1 扩展；D2 -> 0 局域

用法
--------------------------------------------------------------------------------
    python aa_ssh_separation_check.py
    python aa_ssh_separation_check.py --L 400 --v 0.7 --w 1.0
"""
import argparse
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


def build_aa_ssh(L, v, w, lam, alpha, phi):
    """准周期 hopping 调制的 SSH（OBC，2L 格点）。A_n=2n, B_n=2n+1。"""
    N = 2 * L
    H = np.zeros((N, N), dtype=float)
    n = np.arange(L)
    wn = w * (1.0 + lam * np.cos(2.0 * np.pi * alpha * n + phi))
    for k in range(L):
        H[2 * k, 2 * k + 1] = v
        H[2 * k + 1, 2 * k] = v
    for k in range(L - 1):
        H[2 * k + 2, 2 * k + 1] = wn[k]
        H[2 * k + 1, 2 * k + 2] = wn[k]
    return H, wn


def diagnostics(H, N):
    eps, psi = np.linalg.eigh(H)
    ipr = np.sum(psi**4, axis=0)                       # 归一化列向量
    d2 = -np.log(ipr) / np.log(N)
    edge = int(max(4, N // 20))
    wed = np.sum(psi[:edge, :] ** 2, axis=0) + np.sum(psi[-edge:, :] ** 2, axis=0)
    near = np.abs(eps) < 1e-6
    n0 = int(np.sum(near))
    max_edge = float(np.max(wed[near])) if n0 else 0.0
    # 谱中央 60%
    lo, hi = int(0.2 * N), int(0.8 * N)
    d2_bulk = float(np.mean(d2[lo:hi]))
    return dict(n0=n0, max_edge=max_edge, d2_bulk=d2_bulk,
                min_abs=float(np.min(np.abs(eps))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=400)
    ap.add_argument("--v", type=float, default=0.7)
    ap.add_argument("--w", type=float, default=1.0)
    args = ap.parse_args()
    L, v, w = args.L, args.v, args.w
    alpha = 0.6180339887498949
    lam_c_pred = float(np.sqrt(max(0.0, 1.0 - (2.0 * v / w - 1.0) ** 2)))

    say("=" * 96)
    say("准周期 hopping 调制 SSH：局域化转变 vs 拓扑转变，是否分离？")
    say("=" * 96)
    say(f"  L = {L} 胞 (2L = {2*L} 格点)   v = {v}   w = {w}   alpha = {alpha:.16f} (=1/phi)")
    say(f"  手征拓扑边界的**闭式预言**（几何平均）：v_c^topo(lam) = w(1+sqrt(1-lam^2))/2")
    say(f"    => 等效地  lam_c^topo = sqrt(1-(2v/w-1)^2) = {lam_c_pred:.6f}   （与 phi 无关）")

    lams = np.round(np.arange(0.0, 1.001, 0.05), 4)
    phis = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    res = {}
    for phi in phis:
        for lam in lams:
            H, wn = build_aa_ssh(L, v, w, lam, alpha, phi)
            d = diagnostics(H, 2 * L)
            d["gm"] = float(np.exp(np.mean(np.log(np.abs(wn)))))
            res[(round(phi, 6), float(lam))] = d

    for phi in phis:
        say("\n" + "=" * 96)
        say(f"phase phi = {phi:.6f}  ({phi/np.pi:.4f} pi)")
        say("=" * 96)
        say(f"  {'lam':>6s} {'GM(w_n)':>9s} {'n0':>5s} {'max_edge':>10s} "
            f"{'D2_bulk':>9s} {'min|eps|':>10s}   判定")
        for lam in lams:
            d = res[(round(phi, 6), float(lam))]
            topo = "拓扑" if d["max_edge"] > 0.1 else "平庸"
            loc = "局域" if d["d2_bulk"] < 0.5 else "扩展"
            say(f"  {lam:6.2f} {d['gm']:9.5f} {d['n0']:5d} {d['max_edge']:10.5f} "
                f"{d['d2_bulk']:9.5f} {d['min_abs']:10.2e}   {topo}/{loc}")

    say("\n" + "=" * 96)
    say("判决：两个转变的临界 lam")
    say("=" * 96)
    say("  拓扑判定：max_edge 从 >0.1 掉到 <0.1 的位置（近零模不再局域在边界）")
    say("  局域判定：D2_bulk 从 >0.5 掉到 <0.5 的位置")
    say("")
    say(f"  {'phi/pi':>8s} {'lam_c^topo':>12s} {'lam_c^loc':>12s} {'分离?':>8s}")
    out = []
    for phi in phis:
        lt = ll = None
        for i in range(1, len(lams)):
            a = res[(round(phi, 6), float(lams[i - 1]))]
            b = res[(round(phi, 6), float(lams[i]))]
            if lt is None and a["max_edge"] > 0.1 >= b["max_edge"]:
                lt = 0.5 * (lams[i - 1] + lams[i])
            if ll is None and a["d2_bulk"] > 0.5 >= b["d2_bulk"]:
                ll = 0.5 * (lams[i - 1] + lams[i])
        sep = "—"
        if lt is not None and ll is not None:
            sep = "是" if abs(lt - ll) > 0.05 else "否(重合)"
        out.append((phi, lt, ll, sep))
        say(f"  {phi/np.pi:8.4f} "
            f"{('%12.4f' % lt) if lt is not None else '        None':>12s} "
            f"{('%12.4f' % ll) if ll is not None else '        None':>12s} {sep:>8s}")
    say("")
    say(f"  闭式预言的拓扑边界 lam_c^topo = {lam_c_pred:.4f}（应与上表第二列一致）")
    say("=" * 96)
    return 0


if __name__ == "__main__":
    code = main()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "aa_ssh_separation_log.txt"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit(code)
