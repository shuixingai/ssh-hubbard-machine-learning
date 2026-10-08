#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_lyapunov_check.py —— **C1 + C4**：尺寸无关的局域化判据 + 「是否闭式」判决
================================================================================

为什么重写（v1 的教训，保留在案）
----------------------------------
v1 用「粗网格上 gamma 的最小值越过阈值」当判据，结果被两个东西污染：
  (i) 网格太粗（0.036）会**漏掉**窄的扩展窗口；
  (ii) lam -> 1 时 `1 + lam cos(2 pi alpha n)` 在黄金比 alpha 下可以逼近 0
       （三距离定理 ⇒ 最小可达 ~1e-9）⇒ 转移矩阵条件数爆炸 ⇒ 假信号。
本版：**细网格 (0.002) + lam 上限 0.99 + 用 xi_max = 1/gamma_min 作为序参量**。

序参量的选择（关键）
--------------------
    gamma(E) 是**有限尺寸无关**的量（Lyapunov 指数，N -> inf 的极限）。
    **xi_max(lam) = 1 / min_E gamma(E)** = 谱内最长的局域化长度。
    它是一条**尺寸无关的曲线**；而"转变点 lam_c"永远是**相对于你关心的尺寸 L** 说的
    （xi_max 跨过 L 的地方）。这正是 ML 数据集需要的量：
    数据集用 L 个胞 ⇒ 标签应该用 xi_max(lam) 与 L 的比较来定义，而不是用 D2 的平滑滑动。

v1 被它推翻的一个既有结论
--------------------------
`aa_ssh_separation_check.py` 用 D2（L=400）给出 lam_c^loc = 0.825（v/w = 0.7），
并据此在 §3.3.9 写下"拓扑转变与局域化转变**分离**"。本脚本的尺寸无关结果显示
xi_max 直到 lam ≈ 0.95 才降到几百个胞的量级 ⇒ **0.825 是 D2 的有限尺寸假象**。
（两个转变是否"分离"要看**同一尺寸口径**下的比较，见 B/C 节。）

模型（与既有脚本逐位一致）
--------------------------
    H = -v Σ_n (a†_n b_n + h.c.)  -  Σ_n w_n (b†_n a_{n+1} + h.c.)
    w_n = w (1 + lam cos(2 pi alpha n + phi))        # 只调制胞间跃迁，v 均匀

转移矩阵（det M_n = 1）
-----------------------
    E a_n = v b_n + w_{n-1} b_{n-1},   E b_n = v a_n + w_n a_{n+1}
    (a_{n+1}, b_n)^T = M_n (a_n, b_{n-1})^T,
    M_n = [[ (E^2-v^2)/(v w_n),  -E w_{n-1}/(v w_n) ],
           [  E/v,               -w_{n-1}/v         ]]
    gamma(E) = lim_N (1/N) Σ_n ln||Q_n||,  Q_{n+1} = M_n Q_n（每步归一化）

lam = 0 时模型是均匀 SSH，解析解 cos q = (E^2-v^2-w^2)/(2 v w) ⇒
    gamma_analytic(E) = arccosh(|E^2-v^2-w^2|/(2 v w))  （>1 时），否则 0。
这条闭式是 A 节的硬标准。

用法
----
    python aa_ssh_lyapunov_check.py
    python aa_ssh_lyapunov_check.py --quick
"""

import argparse
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = []
TOL = 1.5e-3          # gamma 低于此值视为"扩展"（对应 xi > 667 个胞）


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


# ----------------------------------------------------------------- 模型

def build_aa_ssh(L, v, w, lam, alpha, phi):
    """与 aa_ssh_mobility_edge_check.py 完全一致（OBC，L-1 条胞间键）。"""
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


def w_sequence(N, w, lam, alpha, phi):
    n = np.arange(N)
    return w * (1.0 + lam * np.cos(2.0 * np.pi * alpha * n + phi))


# ------------------------------------------------------- Lyapunov 指数

def gamma_batch(E, wseq, v, N):
    """对一组 E 批量算 gamma（np.matmul 批处理；N 步）。"""
    E = np.asarray(E, dtype=float)
    nE = E.size
    Q = np.zeros((nE, 2, 2))
    Q[:, 0, 0] = 1.0
    Q[:, 1, 1] = 1.0
    M = np.empty((nE, 2, 2))
    acc = np.zeros(nE)
    E2 = E * E
    invv = 1.0 / v
    M[:, 1, 0] = E * invv
    for n in range(N):
        wn = wseq[n]
        wm = wseq[n - 1] if n > 0 else wseq[0]
        iv = invv / wn
        M[:, 0, 0] = (E2 - v * v) * iv
        M[:, 0, 1] = -E * wm * iv
        M[:, 1, 1] = -wm * invv
        Q = np.matmul(M, Q)
        nrm = np.sqrt((Q * Q).sum(axis=(1, 2)))
        Q /= nrm[:, None, None]
        acc += np.log(nrm)
    return acc / N


def gamma_analytic_uniform(E, v, w):
    E = np.asarray(E, dtype=float)
    x = np.abs(E * E - v * v - w * w) / (2.0 * v * w)
    return np.where(x > 1.0, np.arccosh(np.maximum(x, 1.0)), 0.0)


# ================================================================ main

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--N", type=int, default=20000)
    ap.add_argument("--nE", type=int, default=1151)
    args = ap.parse_args()

    v0, w = 0.7, 1.0
    alpha_g = 0.6180339887498949
    phi0 = 0.0
    lam_topo = float(np.sqrt(1.0 - (2.0 * v0 / w - 1.0) ** 2))
    N = args.N
    EF = np.linspace(0.0, 2.3, args.nE)      # |E| 细网格

    say("=" * 100)
    say("aa_ssh_lyapunov_check.py  —— C1（尺寸无关判据）+ C4（闭式判决）")
    say("=" * 100)
    say(f"  v = {v0}   w = {w}   alpha = 1/golden   phi = {phi0}")
    say(f"  拓扑边界（闭式 GM(w_n) = v）：lam_topo = {lam_topo:.6f}")
    say(f"  Lyapunov: N = {N} 步，|E| 细网格 {args.nE} 点（间距 {EF[1]-EF[0]:.4f}），"
        f"扩展判据 TOL = {TOL}（即 xi > {1/TOL:.0f} 个胞）")
    say(f"  ★ 序参量：xi_max(lam) = 1 / min_E gamma(E)（**尺寸无关**）")
    say("")

    # ============================================================ A 自检
    say("【A】转移矩阵 Lyapunov 引擎的精确自检")
    say("-" * 100)
    w0 = w_sequence(N, w, 0.0, alpha_g, phi0)
    g_num = gamma_batch(EF, w0, v0, N)
    g_ana = gamma_analytic_uniform(EF, v0, w)
    m_gap = g_ana > 1e-6
    d_gap = float(np.abs(g_num[m_gap] - g_ana[m_gap]).max())
    say(f"  A1  lam=0（均匀 SSH）gamma 对撞解析闭式 arccosh(|E²−v²−w²|/(2vw))：")
    say(f"       带隙/带外 {int(m_gap.sum())} 点，最大偏差 = {d_gap:.3e}   "
        f"{'✅' if d_gap < 5e-3 else '❌'}")
    say(f"       带内 gamma 最大值 = {float(g_num[~m_gap].max()):.3e}（应为 ~lnN/N = "
        f"{np.log(N)/N:.1e} 的噪声量级）"
        f"   {'✅' if g_num[~m_gap].max() < 1e-3 else '❌'}")
    say(f"       解析带边界 |v−w| = {abs(v0-w):.3f}、v+w = {v0+w:.3f}")
    say("")
    say("  A2  换几个 v/w 复核带边界（排除 v=0.7 的巧合）：")
    for rt in (0.4, 0.7, 0.9):
        vv = rt * w
        ga = gamma_analytic_uniform(EF, vv, w)
        gn = gamma_batch(EF, w_sequence(N, w, 0.0, alpha_g, phi0), vv, N)
        mm = ga > 1e-6
        dd = float(np.abs(gn[mm] - ga[mm]).max())
        say(f"       v/w = {rt:.1f}  带隙/带外偏差 = {dd:.3e}   "
            f"带内最大 gamma = {float(gn[~mm].max()):.3e}   {'✅' if dd < 5e-3 else '❌'}")
    say("")
    say("  A3  N 收敛（lam=0，E=0.1 在带隙内）：")
    ge = float(gamma_analytic_uniform(np.array([0.1]), v0, w)[0])
    for NN in (2000, 8000, 32000, 128000):
        gg = float(gamma_batch(np.array([0.1]), w_sequence(NN, w, 0.0, alpha_g, phi0), v0, NN)[0])
        say(f"       N={NN:7d}   gamma = {gg:.8f}   偏差 = {abs(gg-ge):.2e}")
    say("")

    # ============================================== B xi_max(lam) 主结果
    say("【B】★ 主结果：xi_max(lam) = 1/min_E gamma(E)（尺寸无关）")
    say("-" * 100)
    say(f"  参考：拓扑边界 lam_topo = {lam_topo:.4f}（闭式，几何平均 GM(w_n) = v）")
    lam_scan = np.arange(0.05, 0.991, 0.02)
    if args.quick:
        lam_scan = np.arange(0.10, 0.991, 0.05)
    ratios = [0.4, 0.6, 0.7, 0.9]
    if args.quick:
        ratios = [0.4, 0.7]
    xi_tab = {}
    say(f"  {'lam':>6s} " + "".join(f"{'xi_max(v/w=%.1f)' % r:>17s}" for r in ratios))
    for lam in lam_scan:
        row = []
        for rt in ratios:
            vv = rt * w
            ws = w_sequence(N, w, lam, alpha_g, phi0)
            gmin = float(gamma_batch(EF, ws, vv, N).min())
            xi = 1.0 / gmin if gmin > 0 else np.inf
            row.append(xi)
            xi_tab.setdefault(rt, []).append(xi)
        say(f"  {lam:6.3f} " + "".join(f"{x:17.1f}" for x in row))
    say("")
    say("  ⇒ 操作化转变点（xi_max 跨过给定尺寸 L 的 lam）：")
    say(f"  {'v/w':>6s} {'lam_topo':>10s} " + "".join(f"{'lam(xi=L=%d)' % L:>15s}" for L in (50, 200, 1000)))
    lam_arr = np.array(lam_scan)
    for rt in ratios:
        xi = np.array(xi_tab[rt])
        cells = []
        for L in (50, 200, 1000):
            below = np.nonzero(xi < L)[0]
            cells.append(f"{lam_arr[below[0]]:.3f}" if below.size else ">0.99")
        lt = float(np.sqrt(max(0.0, 1.0 - (2.0 * rt - 1.0) ** 2)))
        say(f"  {rt:6.2f} {lt:10.4f} " + "".join(f"{c:>15s}" for c in cells))
    say("")
    say("  ⚠️ 对照：既有 `aa_ssh_separation_check.py` 用 **D2 + L=400** 给出")
    say("     lam_c^loc(v/w=0.7) = 0.825；本表可以检验那是不是 D2 的有限尺寸假象。")
    say("")

    # ============================================ C gamma(E) 与 xi(E) 曲线
    say("【C】gamma(E) 与 xi(E) = 1/gamma(E)：扩展窗口的边界就是迁移率边")
    say("-" * 100)
    for rt, lam in ((0.7, 0.0), (0.7, 0.3), (0.7, 0.6), (0.7, 0.85), (0.7, 0.95),
                    (0.4, 0.3), (0.4, 0.6), (0.4, 0.9)):
        vv = rt * w
        ws = w_sequence(N, w, lam, alpha_g, phi0)
        gE = gamma_batch(EF, ws, vv, N)
        ext = gE < TOL
        if np.any(ext):
            Ee = EF[ext]
            win = f"[{Ee.min():.3f}, {Ee.max():.3f}]"
            # 找不连续段
            cuts = np.nonzero(np.diff(ext.astype(int)) != 0)[0]
            nseg = max(1, int(np.sum(ext.astype(int)[1:] > ext.astype(int)[:-1]) + (1 if ext[0] else 0)))
            width = float(Ee.max() - Ee.min())
        else:
            win, width, nseg = "—", 0.0, 0
        say(f"  v/w={rt:.1f}  lam={lam:.2f}   xi_max={1.0/max(gE.min(),1e-12):12.1f}   "
            f"扩展窗口(|E|) {win:>20s}  覆盖宽度 {width:6.3f}  段数 {nseg}")
    say("")
    say("  逐点曲线（v/w=0.7, lam=0.6）：")
    vv = 0.7
    ws = w_sequence(N, w, 0.6, alpha_g, phi0)
    gE = gamma_batch(EF, ws, vv, N)
    say(f"    {'|E|':>7s} {'gamma':>11s} {'xi':>10s}   判定")
    for k in range(0, EF.size, max(1, EF.size // 26)):
        gg = float(gE[k])
        say(f"    {EF[k]:7.3f} {gg:11.5f} {(1/gg if gg>0 else np.inf):10.1f}   "
            f"{'扩展' if gg < TOL else ('局域' if gg > 5*TOL else '临界带')}")
    say("")

    # ==================================================== D 闭式判决
    say("【D】★★ 判决：迁移率边 eps_c(lam, alpha) 有闭式吗？")
    say("-" * 100)
    say("  判据（预注册）：若 eps_c 有只依赖 (v,w,lam) 的闭式，则它必须")
    say("     (i) 对**无理 alpha** 不敏感（热力学极限），且 (ii) 随 lam 单调、形状简单。")
    say("  下面同时测两件事：alpha 依赖 与 lam 依赖。")
    say("")
    say("  D1  alpha 依赖（固定 v/w=0.7，lam=0.6，细网格，N 收敛）")
    say(f"  {'alpha':>12s} {'注':>10s} {'扩展窗口(|E|)':>22s} {'覆盖宽度':>9s} {'xi_max':>11s}")
    al_list = [(0.6180339887498949, "golden"), (0.37, "0.37"),
               (0.7548776662466927, "silver?"), (0.4142135623730951, "sqrt2-1"),
               (0.3183098861837907, "1/pi")]
    if args.quick:
        al_list = al_list[:3]
    for al, tag in al_list:
        ws = w_sequence(N, w, 0.6, al, phi0)
        gE = gamma_batch(EF, ws, 0.7, N)
        ext = gE < TOL
        if np.any(ext):
            Ee = EF[ext]
            win = f"[{Ee.min():.3f}, {Ee.max():.3f}]"
            width = float(Ee.max() - Ee.min())
        else:
            win, width = "—", 0.0
        say(f"  {al:12.8f} {tag:>10s} {win:>22s} {width:9.3f} {1.0/max(gE.min(),1e-12):11.1f}")
    say("")
    say("  D2  phi 依赖（alpha = golden，其余同上）")
    for ph in (0.0, 0.25, 0.5, 0.75):
        ws = w_sequence(N, w, 0.6, alpha_g, np.pi * ph)
        gE = gamma_batch(EF, ws, 0.7, N)
        ext = gE < TOL
        if np.any(ext):
            Ee = EF[ext]
            win = f"[{Ee.min():.3f}, {Ee.max():.3f}]"
            width = float(Ee.max() - Ee.min())
        else:
            win, width = "—", 0.0
        say(f"  phi/pi = {ph:4.2f}   {win:>22s}   宽度 {width:9.3f}   "
            f"xi_max = {1.0/max(gE.min(),1e-12):11.1f}")
    say("")
    say("  D3  lam 依赖（v/w=0.7，alpha=golden）：eps_c(lam) 的形状与候选闭式对撞")
    say(f"  {'lam':>6s} {'eps_c 上边界':>12s} {'eps_c 下边界':>12s} {'覆盖宽度':>9s} "
        f"{'2(v+w)(1-lam)':>14s} {'(v+w)-lam':>11s}")
    eps_tab = []
    for lam in np.arange(0.10, 0.991, 0.05):
        ws = w_sequence(N, w, lam, alpha_g, phi0)
        gE = gamma_batch(EF, ws, 0.7, N)
        ext = gE < TOL
        if np.any(ext):
            Ee = EF[ext]
            say(f"  {lam:6.3f} {Ee.max():12.4f} {Ee.min():12.4f} "
                f"{Ee.max()-Ee.min():9.4f} {2*(0.7+1.0)*(1-lam):14.4f} {(0.7+1.0)-lam:11.4f}")
            eps_tab.append((lam, Ee.min(), Ee.max()))
        else:
            say(f"  {lam:6.3f} {'—':>12s} {'—':>12s} {0.0:9.4f}")
            eps_tab.append((lam, np.nan, np.nan))
    say("")
    say("  读法：")
    say("    * 若 D1 的窗口在无理 alpha 之间**一致**，且 D3 的 eps_c 形状简单 ⇒ 疑似闭式 ⇒ **主线危险**")
    say("    * 若 D1 的窗口**显著随 alpha 变**（且 N 已收敛）⇒ eps_c(lam, alpha) 依赖 alpha 的")
    say("      数论性质 ⇒ **不存在只依赖 (v,w,lam) 的闭式** ⇒ 主线的信息含量问题**被解决**")
    say("")

    say("=" * 100)
    n_ext = sum(1 for (_, a, b) in eps_tab if np.isfinite(a))
    say(f"总用时 {time.time() - t0:.1f}s；D3 中 {n_ext}/{len(eps_tab)} 个 lam 存在扩展窗口")
    say("=" * 100)

    with open(os.path.join(HERE, "aa_ssh_lyapunov_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
