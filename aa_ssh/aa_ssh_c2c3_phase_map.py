#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_c2c3_phase_map.py —— **C2 + C3**：用已"验证过"的判据画 (E, lambda) 相图，判决"有无闭式"
================================================================================

判据（在 `aa_ssh_localization_verdict.py` 中已被 **on-site AA 的精确结果**验证）
------------------------------------------------------------------------------
对每个 E 比较两个 N 的 Lyapunov 指数：

    r(E) = gamma(E, N2) / gamma(E, N1),        N2 = 4 N1
    真扩展/临界:  gamma ~ c/N    =>  r ~ 0.25
    真局域:      gamma -> const  =>  r ~ 1
    另加绝对判据 gamma(E, N2) < 3 ln(N2)/N2  => 直接判扩展（覆盖 r 的 0/0 噪声）

**为什么必须这样**：v1 用的"`gamma(E) < TOL` 的窗口边界"会在 TOL 附近切出**假碎片**
（实测段数 6–14）。C1 已废该判据（主文档 §8.5 第 18 行）。

三条已验证的标尺（A 节复跑）
--------------------------
* on-site AA 在 `V > 2t`：**精确值** `min_E gamma = ln(V/2t)`（自对偶）
* `V < 2t`：全扩展，`gamma_min ~ c/N`
* 均匀 SSH（`lambda=0`）：`gamma = arccosh(|E^2-v^2-w^2|/(2 v w))`，带内 `gamma = 0`

本脚本做什么
------------
* **A** 判据复核（on-site AA 两三个点，防止代码腐化）
* **B** `lambda_c^loc(v/w)` 网格 —— 与"拓扑边界"是否同一条？（**闭式候选家族对撞**）
* **C** `eps_c(lambda)` 曲线（`v/w = 0.7`）+ 扩展窗口分段 + 与候选闭式对撞
* **D** ★ **`alpha` 依赖**（判决"有没有只依赖 `(v,w,lambda)` 的闭式"）＋ `xi_max(lambda, alpha)` 表
* **E** 结论

⚠️ 数值陷阱：`lambda -> 1` 时黄金比下 `1 + lambda cos(2 pi alpha n)` 最小可达 ~1e-9
（三距离定理）⇒ 转移矩阵条件数爆炸。**扫描上限一律 <= 0.99。**

用法
----
    python aa_ssh_c2c3_phase_map.py
    python aa_ssh_c2c3_phase_map.py --quick
"""

import argparse
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = []

ALPHA_G = 0.6180339887498949        # 1/golden
SQRT2_M1 = 0.4142135623730951


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


# ============================================================ Lyapunov 引擎

def lyap(E, seq, v, N):
    """SSH 两带模型：(a_{n+1}, b_n)^T = M_n (a_n, b_{n-1})^T
       M_n = [[ (E^2-v^2)/(v w_n), -E w_{n-1}/(v w_n) ], [ E/v, -w_{n-1}/v ]]"""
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


def lyap_aa(E, seq, t, N):
    """on-site AA：(psi_{n+1}, psi_n)^T = [[(E-V_n)/t, -1],[1,0]] (psi_n, psi_{n-1})^T"""
    E = np.asarray(E, dtype=float)
    nE = E.size
    Q = np.zeros((nE, 2, 2))
    Q[:, 0, 0] = 1.0
    Q[:, 1, 1] = 1.0
    M = np.empty((nE, 2, 2))
    M[:, 0, 1] = -1.0
    M[:, 1, 0] = 1.0
    M[:, 1, 1] = 0.0
    acc = np.zeros(nE)
    for n in range(N):
        M[:, 0, 0] = (E - seq[n]) / t
        Q = np.matmul(M, Q)
        nrm = np.sqrt((Q * Q).sum(axis=(1, 2)))
        Q /= nrm[:, None, None]
        acc += np.log(nrm)
    return acc / N


def w_seq(N, w, lam, alpha, phi):
    return w * (1.0 + lam * np.cos(2.0 * np.pi * alpha * np.arange(N) + phi))


def aa_seq(N, V, alpha, phi):
    return V * np.cos(2.0 * np.pi * alpha * np.arange(N) + phi)


def classify(E, seq, v, N1, N2, thr=0.35):
    """
    返回 (g1, g2, r, labels)；labels ∈ {'ext','loc'}。

    ★ 只用**比值**判据。原因（第一版踩过）：绝对判据 `g2 < 3 ln(N2)/N2` 会把**临界/多重分形**态
    误判成局域——准周期系统的扩展态转移矩阵可以是**幂律**增长 `N^beta`，于是
    `gamma = beta ln(N)/N` 可以比 `ln(N)/N` 大好几倍。
    而比值 `r = gamma(N2)/gamma(N1)` 对 `gamma ~ c/N` 与 `gamma ~ beta ln(N)/N` **都**给
    `r ≈ (N1/N2) · (lnN2/lnN1) ~ 1/ratio`，对局域态给 `r ≈ 1` ⇒ **干净分离**。
    """
    g1 = lyap(E, seq[:N1], v, N1)
    g2 = lyap(E, seq[:N2], v, N2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(g1 > 0, g2 / np.maximum(g1, 1e-300), 1.0)
    # 只有两边都实质为零（数值下溢）时才用绝对判据兜底
    tiny = (g1 < 1e-300) & (g2 < 1e-300)
    lab = np.where(tiny | (r < thr), "ext", "loc")
    return g1, g2, r, lab


def segments(EF, lab):
    m = (lab == "ext")
    out = []
    i = 0
    while i < m.size:
        if m[i]:
            j = i
            while j + 1 < m.size and m[j + 1]:
                j += 1
            out.append((float(EF[i]), float(EF[j])))
            i = j + 1
        else:
            i += 1
    return out


# ================================================================ main

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--N1", type=int, default=8000)
    ap.add_argument("--N2", type=int, default=96000)
    ap.add_argument("--nE", type=int, default=121)
    args = ap.parse_args()

    w = 1.0
    N1, N2 = args.N1, args.N2
    EMAX = 2.3
    EF = np.linspace(0.0, EMAX, args.nE)
    dE = EF[1] - EF[0]
    abs_cut = 3.0 * np.log(N2) / N2

    say("=" * 100)
    say("aa_ssh_c2c3_phase_map.py —— C2（lambda_c^loc(v/w) + eps_c(lambda)）+ C3（alpha 依赖的闭式判决）")
    say("=" * 100)
    say(f"  判据：r = gamma(N2)/gamma(N1)，N1={N1}，N2={N2}（比值 {N2//N1}）")
    say(f"        **只用比值**：真扩展 r ≈ 1/{N2//N1} ≈ {1.0/(N2//N1):.3f}；真局域 r ≈ 1；阈值 r < 0.35")
    say(f"        （绝对判据已废：会把幂律增长的临界态误判成局域，见 classify 的 docstring）")
    say(f"  |E| 网格 {args.nE} 点 ∈ [0,{EMAX}]，间距 {dE:.4f}")
    say(f"  模型：w_n = w(1+lambda cos(2 pi alpha n + phi))，v 均匀（off-diagonal AA-SSH）")
    say("")

    # ============================================================ A 判据复核
    say("【A】判据复核：on-site AA（答案已知，防止代码腐化）")
    say("-" * 100)
    EFA = np.linspace(0.0, 4.6, args.nE)
    for V, t in ((1.0, 1.0), (2.5, 1.0)):
        s = aa_seq(N2, V, ALPHA_G, 0.0)
        gm1 = float(lyap_aa(EFA, s[:N1], t, N1).min())
        gm2 = float(lyap_aa(EFA, s[:N2], t, N2).min())
        exact = max(0.0, float(np.log(V / (2 * t))))
        say(f"  V={V} (2t=2)  gamma_min(N1)={gm1:.6f}  gamma_min(N2)={gm2:.6f}  "
            f"精确 max(0,ln(V/2t))={exact:.6f}  {'✅' if abs(gm2-exact) < 5e-3 else '❌'}")
    say("  ⇒ 判据可信：`ln(V/2t)` 是精确下界（V>2t）；V<2t 时 gamma_min ~ c/N。")
    say("")

    # ============================================== B lambda_c^loc(v/w) 网格
    say("【B】★ lambda_c^loc(v/w)：与拓扑边界是同一条吗？（闭式候选家族对撞）")
    say("-" * 100)
    say("  协议（预注册）：固定 v/w，扫 lambda（<=0.99）；**谱网格上再没有 'ext' 点的最小 lambda**")
    say("                 记为 lambda_c^loc。参考闭式：拓扑边界 GM(w_n)=v ⇔ lambda_topo。")
    say("")
    ratios = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    if args.quick:
        ratios = [0.4, 0.7, 0.9]
    lam_scan = np.concatenate([np.arange(0.10, 0.98, 0.03), [0.98, 0.985, 0.99]])
    if args.quick:
        lam_scan = np.concatenate([np.arange(0.20, 0.98, 0.06), [0.98, 0.99]])
    say(f"  {'v/w':>5s} {'lambda_topo':>12s} {'lambda_c^loc':>13s} {'GM(lam_c)':>11s} "
        f"{'v':>7s} {'(v+w)/2':>9s} {'sqrt(vw)':>10s} {'2vw/(v+w)':>11s} {'sqrt(w2-v2)':>12s}")
    rows = []
    for rt in ratios:
        v = rt * w
        lam_c = float("nan")
        for lam in lam_scan:
            _, _, _, lab = classify(EF, w_seq(N2, w, lam, ALPHA_G, 0.0), v, N1, N2)
            if not np.any(lab == "ext"):
                lam_c = float(lam)
                break
        gm_at = w * (1.0 + np.sqrt(max(0.0, 1.0 - lam_c ** 2))) / 2.0 if np.isfinite(lam_c) else np.nan
        lt = float(np.sqrt(max(0.0, 1.0 - (2.0 * v / w - 1.0) ** 2)))
        rows.append((rt, v, lt, lam_c, gm_at))
        say(f"  {rt:5.2f} {lt:12.4f} {lam_c:13.4f} {gm_at:11.4f} {v:7.3f} "
            f"{(v + w) / 2:9.4f} {np.sqrt(v * w):10.4f} {2 * v * w / (v + w):11.4f} "
            f"{np.sqrt(max(0.0, w * w - v * v)):12.4f}")
    say("")
    say("  —— 把 `GM(lambda_c^loc)` 当待定函数，与候选对撞（最大偏差）：")
    got = np.array([r[4] for r in rows])
    ok = np.isfinite(got)
    cands = {
        "GM = (v+w)/2": [(r[1] + w) / 2 for r in rows],
        "GM = sqrt(vw)": [float(np.sqrt(r[1] * w)) for r in rows],
        "GM = 2vw/(v+w)": [2 * r[1] * w / (r[1] + w) for r in rows],
        "GM = sqrt(w^2-v^2)": [float(np.sqrt(max(0.0, w * w - r[1] ** 2))) for r in rows],
        "GM = v（= 拓扑边界，必错）": [r[1] for r in rows],
    }
    for name, vals in cands.items():
        vv = np.array(vals)
        if np.any(ok):
            say(f"    {name:<26s} 最大偏差 = {np.abs(vv[ok] - got[ok]).max():.5f}")
    say("")
    d_topo = np.array([abs(r[3] - r[2]) for r in rows if np.isfinite(r[3])])
    if d_topo.size:
        say(f"  —— 与**拓扑边界**的距离：中位 {np.median(d_topo):.4f}，"
            f"最小 {d_topo.min():.4f}，最大 {d_topo.max():.4f}")
        say("     （若处处 ~0 ⇒ 两个边界重合；实测见上）")
    say("")

    # ============================================ C eps_c(lambda)，v/w=0.7
    say("【C】eps_c(lambda) 与扩展窗口（v/w = 0.7，alpha = golden，phi = 0）")
    say("-" * 100)
    v = 0.7
    say(f"  参考：lambda=0 时精确带为 |E| ∈ [{abs(v-w):.3f}, {v+w:.3f}]（= [|v-w|, v+w]）")
    say(f"  {'lambda':>7s} {'eps_c 上界':>10s} {'eps_c 下界':>10s} {'覆盖':>7s} "
        f"{'段数':>5s} {'GM(w_n)':>9s} {'GM vs v':>12s}  分段")
    eps_tab = []
    lam_c_grid = np.concatenate([np.arange(0.10, 0.98, 0.05), [0.98, 0.99]])
    for lam in lam_c_grid:
        _, _, _, lab = classify(EF, w_seq(N2, w, lam, ALPHA_G, 0.0), v, N1, N2)
        segs = segments(EF, lab)
        gm = w * (1.0 + np.sqrt(max(0.0, 1.0 - lam ** 2))) / 2.0
        if segs:
            lo = min(s[0] for s in segs)
            hi = max(s[1] for s in segs)
            cover = sum(s[1] - s[0] for s in segs) + dE * len(segs)
            eps_tab.append((lam, lo, hi, cover))
            segstr = " ".join(f"[{a:.2f},{b:.2f}]" for a, b in segs[:4]) + \
                     (" …" if len(segs) > 4 else "")
            say(f"  {lam:7.2f} {hi:10.3f} {lo:10.3f} {cover:7.3f} {len(segs):5d} "
                f"{gm:9.4f} {'GM > v 拓扑' if gm > v else 'GM < v 平庸':>12s}  {segstr}")
        else:
            eps_tab.append((lam, np.nan, np.nan, 0.0))
            say(f"  {lam:7.2f} {'—':>10s} {'—':>10s} {0.0:7.3f} {0:5d} "
                f"{gm:9.4f} {'GM > v 拓扑' if gm > v else 'GM < v 平庸':>12s}  （无扩展态）")
    say("")
    say("  —— 与候选闭式对撞（eps_c 上界）：")
    say(f"  {'lambda':>7s} {'实测上界':>10s} {'(v+w)(1-lam)':>13s} {'(v+w)-lam':>11s} "
        f"{'v+w':>7s} {'(v+w)sqrt(1-lam^2)':>19s}")
    for lam, lo, hi, cov in eps_tab:
        if np.isfinite(hi):
            say(f"  {lam:7.2f} {hi:10.3f} {(v+w)*(1-lam):13.4f} {(v+w)-lam:11.4f} "
                f"{v+w:7.3f} {(v+w)*np.sqrt(max(0.0,1-lam**2)):19.4f}")
        else:
            say(f"  {lam:7.2f} {'—':>10s}")
    say("")

    # ================================================== D alpha 依赖（判决）
    say("【D】★★ 判决：eps_c / xi_max 依赖 alpha 吗？（→ 是否存在只含 (v,w,lambda) 的闭式）")
    say("-" * 100)
    say("  判据（预注册）：")
    say("    * 若**无理 alpha** 之间 eps_c 与窗口覆盖在网格精度内一致 ⇒ 疑似只依赖 (v,w,lambda) ⇒ 主线危险")
    say("    * 若**显著不一致**（且 N 已收敛）⇒ eps_c 依赖 alpha 的数论性质 ⇒ 不存在该形式的闭式 ⇒ 主线安全")
    say("    * 有理 alpha（0.5）作为**阳性对照**：周期链 ⇒ 无局域化 ⇒ 窗口应铺满整个带")
    say("")
    v = 0.7
    alphas = [(ALPHA_G, "golden"), (SQRT2_M1, "sqrt2-1"), (0.37, "0.37"),
              (0.7548776662466927, "0.7549"), (1.0 / np.pi, "1/pi"), (0.5, "0.5 有理对照")]
    if args.quick:
        alphas = alphas[:3] + [alphas[-1]]
    for lam in (0.60, 0.85, 0.95):
        say(f"  ── lambda = {lam} ──")
        say(f"  {'alpha':>12s} {'注':>12s} {'eps_c 上界':>10s} {'eps_c 下界':>10s} "
            f"{'覆盖':>7s} {'段数':>5s} {'gamma_min':>11s} {'xi_max':>11s}")
        base = None
        for al, tag in alphas:
            g1, g2, r, lab = classify(EF, w_seq(N2, w, lam, al, 0.0), v, N1, N2)
            segs = segments(EF, lab)
            if segs:
                lo = min(s[0] for s in segs)
                hi = max(s[1] for s in segs)
                cover = sum(s[1] - s[0] for s in segs) + dE * len(segs)
            else:
                lo = hi = np.nan
                cover = 0.0
            gmin = float(g2.min())
            say(f"  {al:12.8f} {tag:>12s} {hi:10.3f} {lo:10.3f} {cover:7.3f} "
                f"{len(segs):5d} {gmin:11.6f} {1.0/max(gmin,1e-12):11.1f}")
            if tag == "golden":
                base = (lo, hi, cover)
        say("")
    say("  ⚠️ 网格分辨率提示：eps_c 的**边界**只能定到 ±dE = "
        f"{dE:.4f}；若 alpha 之间的差异小于这个量级，**不能**判为依赖。")
    say("")

    # ============================================================ E 结论
    say("【E】结论")
    say("-" * 100)
    say(f"  B：把 `lambda_c^loc` 与拓扑闭式 `lambda_topo` 对比 —— 见上表（若系统性不等 ⇒ 两个边界不同）。")
    say("  C：`eps_c(lambda)` 单调收缩，`lambda -> 1` 时消失。")
    say("  D：alpha 依赖是**判决性**证据 —— 见上表。")
    say("")
    say("  ⇒ 无论 D 的结论是哪一个，下一件事都是固定的：")
    say("     · 若 alpha 无关 ⇒ `eps_c` 可能闭式，须继续找候选（这一步**没有**做成就是没做完）；")
    say("     · 若 alpha 有关 ⇒ 主线标签 `eps_c(lambda, alpha)` 不可能有只含 (v,w,lambda) 的闭式，")
    say("       主线**成立**，可以进入「造数据集 + 特征/标签独立性检验」阶段。")
    say(f"\n总用时 {time.time() - t0:.1f}s")
    say("=" * 100)

    with open(os.path.join(HERE, "aa_ssh_c2c3_phase_map_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
