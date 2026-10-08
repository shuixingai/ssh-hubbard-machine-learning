#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_mobility_edge_check.py —— 准周期 hopping 调制 SSH：**迁移率边**在哪里？
================================================================================
上一脚本（aa_ssh_separation_check.py）结论：
  * 拓扑边界 = 几何平均闭式  v = w(1+sqrt(1-lam^2))/2，**与相位无关** => 解析可约
  * 局域化交叉在更小的 lam（0.825 vs 0.925）=> 两个转变**分离**
  * 但 D2_bulk 从 0.936 平滑滑到 0.27，不像单一尖锐转变 => 疑似**迁移率边**

本脚本直接测：固定 lam，把态按准能 eps 分箱，看 D2 随 eps 怎么变。
  * 若存在迁移率边 eps_c：D2 在 eps_c 处**尖锐**从 ~1（扩展）掉到 ~0（局域）
  * 若所有态同时局域化：D2 在整条谱上一起变
  * 分形/临界态：D2 在中间值（0.3~0.7）徘徊 —— AA 类模型的典型特征

用法
--------------------------------------------------------------------------------
    python aa_ssh_mobility_edge_check.py
"""
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


def build_aa_ssh(L, v, w, lam, alpha, phi):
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


def main():
    L, v, w = 500, 0.7, 1.0
    N = 2 * L
    alpha = 0.6180339887498949
    phi = 0.0
    lam_c_pred = float(np.sqrt(1.0 - (2.0 * v / w - 1.0) ** 2))

    say("=" * 98)
    say("准周期 hopping 调制 SSH：迁移率边扫描（D2 随准能 eps 的分布）")
    say("=" * 98)
    say(f"  L = {L} 胞 (N = {N} 格点)   v = {v}   w = {w}   alpha = 1/phi   phi = 0")
    say(f"  闭式拓扑边界 lam_c^topo = {lam_c_pred:.6f}")
    say(f"  D2 = -ln(IPR)/ln(N)：~1 = 扩展，~0 = 局域，0.3~0.7 = 临界/分形")
    say("  边缘权重 = 态在最外 5% 格点上的权重（>0.5 => 边界态）")

    for lam in (0.0, 0.3, 0.5, 0.7, 0.85, 0.95):
        H, wn = build_aa_ssh(L, v, w, lam, alpha, phi)
        eps, psi = np.linalg.eigh(H)
        ipr = np.sum(psi**4, axis=0)
        d2 = -np.log(ipr) / np.log(N)
        edge = max(4, N // 20)
        wed = (np.sum(psi[:edge, :] ** 2, axis=0)
               + np.sum(psi[-edge:, :] ** 2, axis=0))
        gm = float(np.exp(np.mean(np.log(np.abs(wn)))))

        say("\n" + "=" * 98)
        say(f"lam = {lam:.2f}    GM(w_n) = {gm:.6f}   "
            f"{'GM > v => 拓扑' if gm > v else 'GM < v => 平庸'}   "
            f"（闭式边界 {lam_c_pred:.4f}）")
        say("=" * 98)
        # 按 eps 分 16 箱（限制在 |eps| < 1.6 的主带内）
        e = np.abs(eps)
        say(f"  {'eps 区间':>16s} {'态数':>5s} {'D2 中位':>9s} {'D2 最小':>9s} "
            f"{'D2 最大':>9s} {'边缘权重中位':>12s}  性质")
        for k in range(16):
            lo, hi = 1.6 * k / 16, 1.6 * (k + 1) / 16
            m = (e >= lo) & (e < hi)
            if not np.any(m):
                continue
            d2m = d2[m]
            say(f"  [{lo:5.2f},{hi:5.2f}) {int(np.sum(m)):5d} "
                f"{np.median(d2m):9.4f} {np.min(d2m):9.4f} {np.max(d2m):9.4f} "
                f"{np.median(wed[m]):12.5f}  "
                f"{'边界态' if np.median(wed[m]) > 0.5 else ('扩展' if np.median(d2m) > 0.7 else ('局域' if np.median(d2m) < 0.3 else '临界/分形'))}")
        # 只取体态（边缘权重 < 0.1）看 D2 的 eps 依赖
        bulk = wed < 0.1
        if np.any(bulk):
            eb, db = e[bulk], d2[bulk]
            say(f"  体态（边缘权重<0.1，共 {int(np.sum(bulk))} 个）: "
                f"D2 范围 [{db.min():.4f}, {db.max():.4f}]，"
                f"|eps|<0.5 内 D2 中位 {np.median(db[eb < 0.5]):.4f}，"
                f"|eps|>1.0 内 D2 中位 {np.median(db[eb > 1.0]):.4f}")

    say("\n" + "=" * 98)
    say("读法")
    say("=" * 98)
    say("  * 若某 lam 下 D2 在某个 |eps| 处**尖锐**从 >0.8 掉到 <0.2（且不是边界态）")
    say("    => 存在**迁移率边** eps_c(lam)，这是一条**没有闭式**的曲线 => 可用作标签")
    say("  * 若 D2 在整条谱上一起平滑下降 => 无迁移率边，只有单一局域化交叉")
    say("=" * 98)
    return 0


if __name__ == "__main__":
    code = main()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "aa_ssh_mobility_edge_log.txt"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit(code)
