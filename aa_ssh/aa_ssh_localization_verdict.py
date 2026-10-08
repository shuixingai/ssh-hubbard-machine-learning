#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_localization_verdict.py —— C 的**判决**脚本：本模型到底有没有"真扩展态"？
================================================================================

为什么需要这个脚本
------------------
`aa_ssh_lyapunov_check.py` 发现：用 `gamma(E) < TOL` 当"扩展"判据时，
扩展窗口是**碎的**（段数 6~14），即 `gamma(E)` 在 TOL 上下乱跳。
这说明有限 N 的 `gamma_min` 判不出"真扩展/真局域"。必须换判据：

    ★ 判据：gamma_min(N) 随 N 的行为
        - 真扩展（或临界）：gamma_min(N) ~ c/N  ⇒ 随 N **衰减**，且 gamma_min*N 趋于常数
        - 真局域：          gamma_min(N) -> const > 0 ⇒ **饱和**
    这是尺寸无关的判别，且不需要外推。

但**判据本身必须先在一个答案已知的模型上验证**，否则又是一次自说自话。
本脚本第一部分就是做这件事。

A 节：方法验证 —— 用 **on-site Aubry-André 模型**（答案已知）
------------------------------------------------------------
    H = t Σ (c†_n c_{n+1} + h.c.) + V Σ cos(2 pi alpha n + phi) n_n
    已知（精确、教科书级）：转变在 V = 2t；
         V < 2t  ⇒ 全部扩展（gamma ≡ 0 on the spectrum）
         V > 2t  ⇒ 迁移率边 |E_c| = V - 2t，**|E| < E_c 局域、|E| > E_c 扩展**
    转移矩阵：T_n = [[ (E - V_n)/t, -1 ], [ 1, 0 ]]

B 节：应用到本模型
------------------
    H = -v Σ (a†_n b_n + h.c.) - Σ w_n (b†_n a_{n+1} + h.c.),  w_n = w(1+lam cos)
    转移矩阵 M_n = [[ (E²-v²)/(v w_n), -E w_{n-1}/(v w_n) ], [ E/v, -w_{n-1}/v ]]
    （引擎已在 `aa_ssh_lyapunov_check.py` A 节对撞均匀 SSH 解析闭式通过，偏差 1.6e-4）

C 节：结论与对 v22 主线的影响

用法
----
    python aa_ssh_localization_verdict.py
    python aa_ssh_localization_verdict.py --quick
"""

import argparse
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = []
ALPHA = 0.6180339887498949


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


# ------------------------------------------------------------ 通用引擎

def lyap(E, seq, N, kind, par):
    """批量化 Lyapunov 指数。kind='aa' 用在位 AA，kind='ssh' 用两带 SSH。"""
    E = np.asarray(E, dtype=float)
    nE = E.size
    Q = np.zeros((nE, 2, 2))
    Q[:, 0, 0] = 1.0
    Q[:, 1, 1] = 1.0
    M = np.empty((nE, 2, 2))
    acc = np.zeros(nE)
    if kind == "aa":
        t = par
        for n in range(N):
            M[:, 0, 0] = (E - seq[n]) / t
            M[:, 0, 1] = -1.0
            M[:, 1, 0] = 1.0
            M[:, 1, 1] = 0.0
            Q = np.matmul(M, Q)
            nrm = np.sqrt((Q * Q).sum(axis=(1, 2)))
            Q /= nrm[:, None, None]
            acc += np.log(nrm)
    else:
        v = par
        E2 = E * E
        invv = 1.0 / v
        M[:, 1, 0] = E * invv
        for n in range(N):
            wn = seq[n]
            wm = seq[n - 1] if n > 0 else seq[0]
            iv = invv / wn
            M[:, 0, 0] = (E2 - v * v) * iv
            M[:, 0, 1] = -E * wm * iv
            M[:, 1, 1] = -wm * invv
            Q = np.matmul(M, Q)
            nrm = np.sqrt((Q * Q).sum(axis=(1, 2)))
            Q /= nrm[:, None, None]
            acc += np.log(nrm)
    return acc / N


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--nE", type=int, default=401)
    args = ap.parse_args()

    Ns = [5000, 20000, 80000, 320000]
    if args.quick:
        Ns = [5000, 20000, 80000]
    EF = np.linspace(0.0, 4.6, args.nE)

    say("=" * 100)
    say("aa_ssh_localization_verdict.py —— 判决：本模型有没有『真扩展态』？")
    say("=" * 100)
    say(f"  判据：gamma_min(N) 随 N 衰减(~c/N) ⇒ 真扩展/临界；饱和 ⇒ 真局域。")
    say(f"  |E| 网格 {args.nE} 点；N ∈ {Ns}")
    say("")

    # ================================================== A 方法验证（AA 对照）
    say("【A】方法验证：on-site Aubry-André（答案已知：转变在 V = 2t）")
    say("-" * 100)
    say("  已知相图（精确）：V < 2t 全扩展；**V > 2t 时全部局域（平坦 AA 没有迁移率边）**，")
    say("  且自对偶给出**精确值** min_E gamma(E) = ln(V / 2t)  （V > 2t）。")
    say("  ⚠️ 教科书里常说的『AA mobility edge』属于 **generalized** AA（GAA），不是本模型。")
    say("")
    t = 1.0
    say(f"  A1  全扩展区（V < 2t = {2*t}）：gamma_min(N) 应**衰减**（gamma_min ~ c/N）")
    say(f"  {'V':>6s} {'N':>8s} {'gamma_min':>14s} {'gamma_min*N':>13s}")
    for V in (0.5, 1.0, 1.5):
        seq = V * np.cos(2 * np.pi * ALPHA * np.arange(Ns[-1] + 1))
        row = []
        for N in Ns:
            gm = float(lyap(EF, seq[:N], N, "aa", t).min())
            row.append((N, gm, gm * N))
        for N, gm, gN in row:
            say(f"  {V:6.2f} {N:8d} {gm:14.6f} {gN:13.4f}")
    say("")
    V = 2.5
    lnpred = float(np.log(V / (2 * t)))
    say(f"  A2  局域区（V = 2.5 > 2t）：gamma_min(N) 应**饱和在精确值 ln(V/2t) = {lnpred:.6f}**")
    seq = V * np.cos(2 * np.pi * ALPHA * np.arange(Ns[-1] + 1))
    for N in Ns:
        gm = float(lyap(EF, seq[:N], N, "aa", t).min())
        say(f"      V={V}  N={N:8d}  gamma_min = {gm:12.6f}   gamma_min*N = {gm*N:12.3f}"
            f"   与 ln(V/2t) 之差 = {gm - lnpred:+.2e}")
    say("")
    say("     在该 V 下逐点 gamma(E)（N = Ns[-1]）：精确结论是 **全谱 gamma >= ln(V/2t)**，")
    say("     且下确界恰在 dual band 上取到（不是在某条『迁移率边』上）。")
    gE = lyap(EF, seq[:Ns[-1]], Ns[-1], "aa", t)
    say(f"     {'|E|':>7s} {'gamma':>12s} {'gamma-ln(V/2t)':>16s}   判定")
    for k in range(0, EF.size, max(1, EF.size // 22)):
        gg = float(gE[k])
        say(f"     {EF[k]:7.3f} {gg:12.6f} {gg - lnpred:+16.3e}   "
            f"{'✅ >= ln(V/2t)' if gg >= lnpred - 1e-3 else '❌ 低于下界'}")
    say("")
    say("  A3  临界点 V = 2t = 2：ln(V/2t) = 0 ⇒ 临界（gamma_min 应衰减，但比 1/N 慢）")
    seq = 2.0 * np.cos(2 * np.pi * ALPHA * np.arange(Ns[-1] + 1))
    for N in Ns:
        gm = float(lyap(EF, seq[:N], N, "aa", t).min())
        say(f"      V=2.0  N={N:8d}  gamma_min = {gm:12.6f}   gamma_min*N = {gm*N:12.3f}")
    say("")

    # ======================================== B 本模型：有没有真扩展态？
    say("【B】★ 应用到本模型（v/w = 0.7，alpha = golden，phi = 0）")
    say("-" * 100)
    say("  若 gamma_min(N) 衰减 ⇒ 存在真扩展态 ⇒ 存在真迁移率边 ⇒ 主线标签良定义。")
    say("  若 gamma_min(N) 饱和 ⇒ 无真扩展态（lambda>0 全部局域，xi(lam) 随 lam->0 指数发散）")
    say("     ⇒ 主线的『迁移率边』其实只是 xi ~ L 的**有限尺寸交叉**，需要改造标签。")
    say("")
    w, v = 1.0, 0.7
    EF2 = np.linspace(0.0, 2.3, args.nE)
    lam_topo = float(np.sqrt(1.0 - (2.0 * v / w - 1.0) ** 2))
    lam_list = [0.10, 0.30, 0.60, 0.80, 0.88, round(lam_topo, 4), 0.95, 0.99]
    if args.quick:
        lam_list = [0.10, 0.30, 0.60, 0.85]
    say(f"  拓扑边界（闭式 GM(w_n) = v）：lam_topo = {lam_topo:.4f}，下面**跨过**它取点。")
    say("")
    say("  ★ 待检验的**自对偶假设**（由 A2 的精确对照类推）：")
    say("       gamma_min(inf) = max( 0, ln( v / GM(w_n) ) ),   GM = w(1+sqrt(1-lam^2))/2")
    say("     若成立 ⇒ 局域化转变点与**拓扑边界是同一个** lam_topo（闭式）！")
    say("")
    say(f"  {'lam':>6s} {'GM(w_n)':>9s} {'ln(v/GM)':>10s} {'N':>8s} {'gamma_min':>13s} "
        f"{'gmin*N':>10s} {'xi_max':>13s}")
    summary = []
    for lam in lam_list:
        gm_aa = w * (1.0 + np.sqrt(max(0.0, 1.0 - lam ** 2))) / 2.0
        lnpred = float(np.log(v / gm_aa))
        seq = w * (1.0 + lam * np.cos(2 * np.pi * ALPHA * np.arange(Ns[-1] + 1)))
        gms = []
        for N in Ns:
            gm = float(lyap(EF2, seq[:N], N, "ssh", v).min())
            gms.append(gm)
            say(f"  {lam:6.3f} {gm_aa:9.5f} {lnpred:10.5f} {N:8d} {gm:13.6f} "
                f"{gm*N:10.3f} {1.0/max(gm,1e-12):13.1f}")
        decay = gms[-1] / gms[0] if gms[0] > 0 else np.nan
        summary.append((lam, gm_aa, lnpred, gms, decay))
        say(f"         ⇒ 比值(首→末) = {decay:.4f}（1/N 预期 {Ns[0]/Ns[-1]:.4f}）；"
            f"末值 {gms[-1]:.6f} vs 自对偶预言 {max(0.0, lnpred):.6f}  "
            f"{'★ 衰减 ⇒ 真扩展' if decay < 0.25 else ('饱和 ⇒ 真局域' if decay > 0.5 else '临界？')}")
        say("")
    say("")
    say("  B 汇总：")
    say(f"  {'lam':>6s} {'GM':>9s} {'ln(v/GM)':>10s} {'gmin(N首)':>14s} {'gmin(N末)':>14s} "
        f"{'比值':>8s} {'判定':>14s} {'与预言吻合?':>12s}")
    for lam, gm_aa, lnpred, gms, decay in summary:
        verdict = ("真扩展/临界" if decay < 0.25 else ("真局域" if decay > 0.5 else "临界？"))
        pred = max(0.0, lnpred)
        if pred > 1e-6:      # 预言为"真局域"：应饱和到 pred
            match = "✅" if abs(gms[-1] - pred) < 0.1 * max(pred, 1e-3) + 5e-3 else "❌"
        else:                # 预言为"扩展"：gamma_min 应衰减到 0
            match = "✅" if decay < 0.25 else "❌"
        say(f"  {lam:6.3f} {gm_aa:9.5f} {lnpred:10.5f} {gms[0]:14.6f} {gms[-1]:14.6f} "
            f"{decay:8.4f} {verdict:>14s} {match:>12s}")
    say("")
    say("  判定规则：自对偶假设成立 ⇔ 在 ln(v/GM) > 0 的 lam 上 gamma_min 饱和到该值，")
    say("                          且在 ln(v/GM) < 0 的 lam 上 gamma_min 衰减到 0。")
    say("  ⇒ 若是，则**局域化转变点 = 拓扑边界 = 闭式 lam_topo**（新主线的信息含量受威胁！）")
    say("  ⇒ 若否，则两个边界不同 ⇒ 需要给 eps_c / lam_c 的**非闭式**证据（D1 的 alpha 依赖）。")
    say("")

    # ===================================================== C 结论
    say("【C】结论与对 v22 主线的影响")
    say("-" * 100)
    n_ext = sum(1 for (_, _, _, _, d) in summary if d < 0.25)
    n_loc = sum(1 for (_, _, _, _, d) in summary if d > 0.5)
    # 自对偶假设检验
    hyp_ok = 0
    hyp_tot = 0
    for lam, gm_aa, lnpred, gms, decay in summary:
        pred = max(0.0, lnpred)
        hyp_tot += 1
        if pred > 1e-6:
            if abs(gms[-1] - pred) < 0.1 * max(pred, 1e-3) + 5e-3:
                hyp_ok += 1
        else:
            if decay < 0.25:
                hyp_ok += 1
    say(f"  {len(summary)} 个 lam 中：真扩展/临界 {n_ext} 个，真局域 {n_loc} 个。")
    say(f"  ★ 自对偶假设 gamma_min(inf) = max(0, ln(v/GM(w_n)))：{hyp_ok}/{hyp_tot} 命中。")
    if hyp_ok == hyp_tot:
        say("  ⇒ 假设**成立** ⇒ 局域化转变点 = 拓扑边界 = 闭式 lam_topo = "
            f"{lam_topo:.6f}。")
        say("     **对 v22 主线的影响（坏消息）**：两个边界重合且闭式 ⇒『迁移率边』这条")
        say("     路线的信息含量再次受威胁。但仍需检查 **eps_c(lam, alpha)** 本身（窗口边界）")
        say("     是否有闭式——转变*点*闭式不等于转变*曲线*闭式。")
    else:
        say("  ⇒ 假设**不成立** ⇒ 局域化边界与拓扑边界不是同一条闭式 ⇒ 支持主线。")
    say("")
    if n_ext > 0:
        say("  ⇒ 存在**真迁移率边**：主线的标签 eps_c(lam, alpha) 是良定义的、尺寸无关的量。")
        say("     下一步（C2/C3）：用大 N 把 eps_c(lam, alpha) 定出来，并对撞闭式候选。")
    else:
        say("  ⇒ **没有**真扩展态：lam>0 时全部局域，xi(lam) 随 lam->0 指数发散。")
        say("     主线的『迁移率边』只是 xi(lam) ~ L 的有限尺寸交叉 ⇒ 标签必须改造为")
        say("     **xi(lam, alpha) 本身**（仍是尺寸无关的连续量，仍是合法标签），")
        say("     或者回到『用 L 定义操作化 eps_c』并**明确声明**它是有限尺寸量。")
    say("")
    say(f"总用时 {time.time() - t0:.1f}s")
    with open(os.path.join(HERE, "aa_ssh_localization_verdict_log.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
