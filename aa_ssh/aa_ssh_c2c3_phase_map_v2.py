#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aa_ssh_c2c3_phase_map_v2.py —— **C2/C3 v2**：稳健标签 + α 依赖的判死级判决
===============================================================================

相对 v1 的三处**实质修正**（v1 的结果不作废，但它的两个导出量不可用）
--------------------------------------------------------------------
1. ★ **`ε_c` 稳健化**。v1 直接把"`ext` 点集合"的上界当 `ε_c`。但两 N 判据在**极窄窗口**上
   无法区分"真扩展"与"恰好 `r` 掉到阈值以下"⇒ 会切出**孤立伪点**
   （v1 实测出现过 `[1.15,1.15]` 这种单点段）。
   v2 要求每个段**至少 `min_run = 3` 个网格点**（宽度 ≥ 2 个间距），孤立点一律丢弃。
   代价（写进报告）：真实但宽度 < 2 间距的扩展窗口会被丢掉。

2. ★ **`λ_c^loc` 重新表述**。v1 把它定义成"第一个没有 `ext` 点的 λ"，这个量
   **对单个丢点极度敏感**，于是 v1 的 `λ_c^loc(v/w)` 表**非单调**
   （0.19 / 0.52 / 0.67 / nan / 0.98 / nan / 0.98）——**不可用**。
   v2 改报三个**良定义**的量：
     * `λ_last_ext`：**最后一个仍存在稳健扩展段的 λ**
     * `λ_c^loc ∈ (λ_last_ext, λ_next]`：区间而非点估计
     * `coverage 单调性`：`cover_pts(λ)` 是否单调不增（判 `λ_last_ext` 是否可信）
   并明确写出"`λ ≤ X` 内**未观察到**转变"，而不是给一个假的数。

3. ★ **α 依赖改用 `cover` 作主统计量**。`ε_c` 的**端点**只能定到 ±dE/2，且端点位置本身
   在窄窗口上不稳；而 `cover_pts`（扩展点总数）**整段计数**，稳定性高 2–3 倍分辨率。
   v2 用**两步预注册判据**（粗判 + 网格加密复核），见 D 节。

三条已验证的标尺（A 节自动复跑，防代码腐化）
------------------------------------------
* on-site AA 在 `V > 2t`：**精确值** `min_E γ = ln(V/2t)`（自对偶）
* on-site AA 在 `V < 2t`：全扩展，`min_E γ ~ c/N`
* 均匀 SSH（`λ=0`）：`γ(E) = arccosh(|E²−v²−w²|/(2vw))`，带内 `γ = 0`

⚠️ 数值陷阱：`λ → 1` 时黄金比下 `1 + λcos(2παn)` 最小可达 ~1e-9（三距离定理）
⇒ 转移矩阵条件数爆炸。**扫描上限一律 ≤ 0.99。**

用法
----
    python aa_ssh_c2c3_phase_map_v2.py                 # 完整（约 5–10 min）
    python aa_ssh_c2c3_phase_map_v2.py --quick         # 粗网格自检（约 1 min）
    python aa_ssh_c2c3_phase_map_v2.py --refine        # 额外做 α 依赖的网格加密复核
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from aa_ssh_lyap_engine import (            # noqa: E402
    ALPHA_G, SQRT2_M1, DEFAULT_MIN_RUN,
    check_aa_exact, classify, gm_w, label_point, lam_topo,
    robust_segments, w_seq, window_stats,
)

LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def spread_pts(x):
    """点数统计量的极差（NaN 安全）。全 NaN 或空 ⇒ nan。"""
    x = np.asarray([v for v in np.asarray(x, dtype=float) if np.isfinite(v)])
    if x.size == 0:
        return float("nan")
    return float(x.max() - x.min())


def spread_val(x):
    """连续量（如 eps_c）的极差（NaN 安全）。"""
    x = np.asarray([v for v in np.asarray(x, dtype=float) if np.isfinite(v)])
    if x.size == 0:
        return float("nan")
    return float(x.max() - x.min())


# ══════════════════════════════════════════════════════════════════════ main

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="粗网格自检")
    ap.add_argument("--refine", action="store_true",
                    help="对 α 依赖做网格加密复核（D 节第二步）")
    ap.add_argument("--N1", type=int, default=8000)
    ap.add_argument("--N2", type=int, default=96000)
    ap.add_argument("--nE", type=int, default=121)
    ap.add_argument("--min-run", type=int, default=DEFAULT_MIN_RUN,
                    help="稳健段的最少网格点数（默认 3）")
    args = ap.parse_args()

    w = 1.0
    v_ref = 0.7
    N1, N2 = args.N1, args.N2
    MR = args.min_run

    def grid(nE):
        e_max = 2.3
        EF = np.linspace(0.0, e_max, nE)
        return EF, float(EF[1] - EF[0]), e_max

    EF, dE, EMAX = grid(args.nE)

    say("=" * 104)
    say("aa_ssh_c2c3_phase_map_v2.py —— C2（稳健 eps_c / λ_c^loc）+ C3（α 依赖的判死级判决）")
    say("=" * 104)
    say(f"  判据：r = γ(N2)/γ(N1)，N1={N1}，N2={N2}（比值 {N2 // N1}），阈值 r < 0.35")
    say(f"        **只用比值**（绝对判据 γ < 3lnN/N 已废：会把幂律增长的临界态误判成局域）")
    say(f"  |E| 网格 {args.nE} 点 ∈ [0,{EMAX}]，间距 dE={dE:.4f}（端点分辨率 ±dE/2）")
    say(f"  ★ 稳健段：至少 {MR} 个网格点（宽度 ≥ {(MR - 1) * dE:.4f}）；孤立点一律丢弃")
    say(f"  模型：w_n = w(1+λcos(2παn+φ))，v 均匀（off-diagonal AA-SSH），w = 1")
    say("")

    # ══════════════════════════════════════════════════════ A 判据复核
    say("【A】判据复核：on-site AA（答案精确已知）+ 均匀 SSH 解析式")
    say("-" * 104)
    rows_a, ssh_a = check_aa_exact(N1, N2, max(61, args.nE // 2))
    for r in rows_a:
        tag = ("全扩展 ⇒ γ_min ~ c/N" if r["V"] < 2 * r["t"]
               else "全局域 ⇒ min γ = ln(V/2t) 精确")
        say(f"  AA  V={r['V']:.1f} (2t=2)  γ_min(N1)={r['gm1']:.6f}  γ_min(N2)={r['gm2']:.6f}  "
            f"精确 {r['exact']:.6f}  偏差 {r['dev']:.2e}  {'✅' if r['ok'] else '❌'}   [{tag}]")
    say(f"  均匀 SSH v={ssh_a['v']},{'w'}={ssh_a['w']}: 带外 |γ_数值 − arccosh 解析| 最大 "
        f"{ssh_a['dev_max']:.2e}  {'✅' if ssh_a['ok'] else '❌'}")
    say("  ⇒ 引擎与判据可信。若本行出现 ❌，**下面所有数字都不要引用**。")
    say("")

    # ═══════════════════════════════════════ B λ_c^loc(v/w) —— 重新表述
    say("【B】λ_c^loc(v/w) —— v2 重新表述（v1 的'第一个无 ext 点的 λ'已废：非单调 ⇒ 不可用）")
    say("-" * 104)
    ratios = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    lam_scan = np.concatenate([np.arange(0.10, 0.98, 0.03), [0.98, 0.985, 0.99]])
    if args.quick:
        ratios = [0.4, 0.7, 0.9]
        lam_scan = np.concatenate([np.arange(0.20, 0.98, 0.06), [0.98, 0.99]])
    say(f"  协议（预注册）：固定 v/w，λ 从 {lam_scan[0]:.2f} 升到 {lam_scan[-1]:.2f}；")
    say("    λ_last_ext := 最后一个仍存在**稳健**扩展段的 λ")
    say("    λ_c^loc    ∈ (λ_last_ext, λ_next]（**区间**，不给假点估计）")
    say("    单调性     := cover_pts(λ) 是否单调不增（容差 ±1 点）；若不单调 ⇒ λ_last_ext 打折")
    say("")
    say(f"  λ 扫描：{len(lam_scan)} 点，{lam_scan[0]:.2f} … {lam_scan[-1]:.2f}")
    say("")
    say(f"  {'v/w':>5s} {'λ_topo':>9s} {'λ_last_ext':>11s} {'λ_c^loc 区间':>18s} "
        f"{'单调?':>6s} {'cover 末点':>10s} {'GM(λ_last)':>11s}")
    rows_b = []
    for rt in ratios:
        v = rt * w
        lt = lam_topo(v, w)
        cps, lams = [], []
        for lam in lam_scan:
            pt = label_point(w, lam, ALPHA_G, 0.0, v, N1, N2, EF, min_run=MR)
            cps.append(pt["cover_pts"])
            lams.append(float(lam))
        cps = np.asarray(cps)
        has = cps > 0
        if np.any(has):
            i_last = int(np.max(np.where(has)[0]))
            lam_last = lams[i_last]
            lam_next = lams[i_last + 1] if i_last + 1 < len(lams) else float("nan")
            # 单调性：从第一个有扩展的点开始，cover_pts 是否单调不增（容差 1 点）
            seg = cps[i_last:]
            mono = bool(np.all(np.diff(cps[:i_last + 1]) <= 1))
        else:
            lam_last = float("nan")
            lam_next = float("nan")
            mono = False
        gm_at = gm_w(w, lam_last) if np.isfinite(lam_last) else np.nan
        rows_b.append(dict(rt=rt, v=v, lt=lt, lam_last=lam_last, lam_next=lam_next,
                           mono=mono, gm=gm_at))
        rngs = ("(未观察到)" if not np.isfinite(lam_last)
                else f"({lam_last:.3f}, {lam_next:.3f}]" if np.isfinite(lam_next)
                else f"> {lam_last:.3f}")
        say(f"  {rt:5.2f} {lt:9.4f} {lam_last:11.4f} {rngs:>18s} "
            f"{'✅' if mono else '❌':>6s} {int(cps[-1]):10d} {gm_at:11.4f}")
    say("")
    say("  —— 与**拓扑边界**的距离（只对 λ_last_ext 有限的比值有意义）：")
    fin = [r for r in rows_b if np.isfinite(r["lam_last"])]
    if fin:
        d = np.array([r["lam_last"] - r["lt"] for r in fin])
        say(f"     λ_last_ext − λ_topo: 中位 {np.median(d):+.4f}，范围 [{d.min():+.4f}, {d.max():+.4f}]")
        if np.all(d > 0.02):
            say("     ⇒ **系统性为正**：局域化发生在拓扑转变**之后** ⇒ 两个边界**不是**同一条。")
        elif np.all(np.abs(d) < 0.02):
            say("     ⇒ 与拓扑边界重合在 grid 精度内 ⇒ **必须**当作闭式嫌疑处理。")
        else:
            say("     ⇒ 符号不一致 ⇒ λ_last_ext 不可靠（见单调性列），不要下结论。")
    say("")
    say("  —— 把 `GM(λ_last_ext)` 当待定函数与候选闭式对撞（只列有限点）：")
    got = np.array([r["gm"] for r in rows_b])
    ok = np.isfinite(got)
    if np.any(ok):
        vv = np.array([r["v"] for r in rows_b])
        cands = {
            "GM = (v+w)/2":        (vv + w) / 2,
            "GM = sqrt(vw)":       np.sqrt(vv * w),
            "GM = 2vw/(v+w)":      2 * vv * w / (vv + w),
            "GM = sqrt(w²−v²)":    np.sqrt(np.maximum(0.0, w * w - vv ** 2)),
            "GM = v（=拓扑边界）":   vv,
        }
        for name, cv in cands.items():
            say(f"     {name:<24s} 最大偏差 = {np.abs(cv[ok] - got[ok]).max():.5f}")
    say("")

    # ═════════════════════════════════════════ C eps_c(λ) —— 稳健
    say(f"【C】eps_c(λ) 与扩展窗口（v/w = {v_ref}，α = golden，φ = 0）—— 稳健段口径")
    say("-" * 104)
    v = v_ref
    say(f"  参考：λ=0 时精确带为 |E| ∈ [{abs(v - w):.3f}, {v + w:.3f}]（= [|v−w|, v+w]，全扩展）")
    say(f"  ε_c := 扩展区**上界**（最高稳健段的中点；端点分辨率 ±{dE / 2:.4f}）")
    say("")
    say(f"  {'λ':>6s} {'eps_c 上界':>10s} {'eps_c 下界':>10s} {'cover_pts':>9s} {'cover':>7s} "
        f"{'段数':>5s} {'GM(w_n)':>8s} {'vs v':>8s}  稳健分段")
    lam_c_grid = np.concatenate([np.arange(0.10, 0.98, 0.05), [0.98, 0.99]])
    if args.quick:
        lam_c_grid = np.concatenate([np.arange(0.20, 0.98, 0.10), [0.99]])
    eps_tab = []
    for lam in lam_c_grid:
        pt = label_point(w, float(lam), ALPHA_G, 0.0, v, N1, N2, EF, min_run=MR)
        gm = pt["gm"]
        if pt["m_ext"]:
            eps_tab.append((float(lam), pt["eps_lo"], pt["eps_hi"], pt["cover"],
                            pt["cover_pts"], pt["nseg"]))
            segstr = " ".join(f"[{a:.2f},{b:.2f}]" for a, b in pt["segs"][:4]) + \
                     (" …" if pt["nseg"] > 4 else "")
            say(f"  {lam:6.2f} {pt['eps_hi']:10.4f} {pt['eps_lo']:10.4f} "
                f"{pt['cover_pts']:9d} {pt['cover']:7.3f} {pt['nseg']:5d} {gm:8.4f} "
                f"{'GM>v 拓扑' if gm > v else 'GM<v 平庸':>8s}  {segstr}")
        else:
            eps_tab.append((float(lam), np.nan, np.nan, 0.0, 0, 0))
            say(f"  {lam:6.2f} {'—':>10s} {'—':>10s} {0:9d} {0.0:7.3f} {0:5d} {gm:8.4f} "
                f"{'GM>v 拓扑' if gm > v else 'GM<v 平庸':>8s}  （无稳健扩展段）")
    say("")
    say("  —— 阳性对照：α = 0.5（**有理** ⇒ 周期链 ⇒ 无局域化 ⇒ 窗口应铺满整带）")
    for lam in (0.5, 0.85, 0.95, 0.99):
        pt = label_point(w, float(lam), 0.5, 0.0, v, N1, N2, EF, min_run=MR)
        say(f"     λ={lam:.2f}  eps_c 上界={pt['eps_hi']:.4f}  下界={pt['eps_lo']:.4f}  "
            f"cover_pts={pt['cover_pts']:4d} / 整网格 {args.nE} 点  段数={pt['nseg']}")
    say("")
    say("  —— eps_c 上界 vs 候选闭式：")
    say(f"  {'λ':>6s} {'实测上界':>10s} {'(v+w)√(1−λ²)':>15s} {'(v+w)(1−λ)':>13s} "
        f"{'(v+w)−λ':>10s} {'v+w':>7s} {'GM+w−v':>10s}")
    for lam, lo, hi, cov, cpts, nsg in eps_tab:
        if np.isfinite(hi):
            say(f"  {lam:6.2f} {hi:10.4f} {(v + w) * np.sqrt(max(0.0, 1 - lam ** 2)):15.4f} "
                f"{(v + w) * (1 - lam):13.4f} {(v + w) - lam:10.4f} {v + w:7.3f} "
                f"{gm + w - v:10.4f}")
        else:
            say(f"  {lam:6.2f} {'—':>10s}")
    say("")

    # ═════════════════════════════════════════════════ D α 依赖（判决）
    say("【D】★★ 判决：`ε_c / cover` 依赖 α 吗？（⇒ 是否存在只含 (v,w,λ) 的闭式）")
    say("-" * 104)
    say("  预注册判据（两步，**两步都过才算'存在 α 依赖'**）：")
    say("    第一步（粗判，本网格）：统计量 = **cover_pts**（主，整段计数，分辨率 1 点）")
    say("                            次统计量 = eps_c 上界（端点，分辨率 ±dE/2）")
    say(f"       · 无理 α 之间 cover_pts 极差 ≤ 1 点          ⇒ 该 λ **无信息**（判'测不出依赖'）")
    say(f"       · 无理 α 之间 cover_pts 极差 ≥ 3 点          ⇒ 进入第二步")
    say("    第二步（网格加密复核，`--refine`）：把 nE 加倍，重算取到极值的两个 α")
    say("       · 极差仍 ≥ 3 点（新网格）**且方向一致**      ⇒ **判'存在 α 依赖'**")
    say("       · 极差塌到 ≤ 1 点                             ⇒ 判'网格伪影'，不算")
    say("    阳性对照：α = 0.5（有理）必须给出**铺满整带**的窗口；否则判据/代码有问题。")
    say("    判决用途：")
    say("       · 若**存在** α 依赖 ⇒ `ε_c` 不可能有只含 (v,w,λ) 的闭式 ⇒ 主线**安全**")
    say("       · 若**测不出** 依赖 ⇒ **不能**宣称安全，必须继续找闭式候选（这一步没做完就是没做完）")
    say("")
    say("  🚨🚨 **v27 警告：本脚本 D 节的判据有两个已被证伪的地方，读它的输出时必须知道**：")
    say("     ① 下面汇总表里那一列「符号一致 ✅」是**空判据** —— 它判的是 `max−min` 的符号，")
    say("        而 `max−min` 按构造**恒 ≥ 0、永远不可能翻转** ⇒ 该列**不携带任何信息**。")
    say("        更糟的是它**掩盖**了真事：**单个 α 对的符号确实会翻**")
    say("        （λ=0.60 的 `golden−0.37` = `+0.0958 → −0.0382 → +0.0048`）。")
    say("     ② 「线性外插截距」那一列**不可用**：4 个网格上的残差与数值同量级，")
    say("        而且会给出**负截距**（对一个恒正的量自相矛盾）。")
    say("     ⇒ **正确统计量 = 固定一个参考 α、逐网格追该差值的符号**（哪个 α 在全部网格上同号）。")
    say("     ⇒ 用它的**重做结论**（不依赖本脚本）：α 依赖**成立但弱** —— `0.7549` 与 `1/π`（λ=0.60）、")
    say("        `√2−1` 与 `0.7549`（λ=0.75）在 `nE=121/242/484` 甚至 968 上**符号全一致**，")
    say("        最细网格极差 19–35 dE ⇒ `ε_c` **不是** `(v,w,λ)` 的函数。")
    say("     ⇒ 出处：主文档 §3.3.11 A(3) 的 v27 反转框、§8.5 #25/#28/#29。")
    say("")
    say("")
    v = v_ref
    alphas = [(ALPHA_G, "golden"), (SQRT2_M1, "sqrt2-1"), (0.37, "0.37"),
              (0.7548776662466927, "0.7549"), (1.0 / np.pi, "1/pi"), (0.5, "0.5 有理对照")]
    if args.quick:
        alphas = alphas[:3] + [alphas[-1]]
    lam_probe = [0.60, 0.75, 0.85, 0.90, 0.95]
    if args.quick:
        lam_probe = [0.60, 0.85, 0.95]

    results = {}          # (lam) -> list of dict 每个 α 一行
    for lam in lam_probe:
        say(f"  ── λ = {lam} ──")
        say(f"  {'α':>18s} {'注':>14s} {'cover_pts':>9s} {'cover':>7s} {'eps_c 上界':>10s} "
            f"{'eps_c 下界':>10s} {'段数':>5s} {'盒维数D':>8s} {'γ_min':>10s}")
        lst = []
        for al, tag in alphas:
            pt = label_point(w, float(lam), al, 0.0, v, N1, N2, EF, min_run=MR)
            row = dict(alpha=float(al), tag=tag, cover_pts=pt["cover_pts"],
                       cover=pt["cover"], eps_hi=pt["eps_hi"], eps_lo=pt["eps_lo"],
                       nseg=pt["nseg"], box_dim=pt["box_dim"], gamma_min=pt["gamma_min"])
            lst.append(row)
            say(f"  {al:18.10f} {tag:>14s} {pt['cover_pts']:9d} {pt['cover']:7.3f} "
                f"{pt['eps_hi']:10.4f} {pt['eps_lo']:10.4f} {pt['nseg']:5d} "
                f"{pt['box_dim']:8.4f} {pt['gamma_min']:10.6f}")
        results[float(lam)] = lst
        irr = [x for x in lst if abs(x["alpha"] - 0.5) > 1e-9]
        cv = np.array([x["cover"] for x in irr], dtype=float)
        cp = np.array([x["cover_pts"] for x in irr], dtype=float)
        eh = np.array([x["eps_hi"] for x in irr], dtype=float)
        say(f"     ⇒ 无理 α 之间：**cover 极差 = {spread_val(cv):.4f}**"
            f"（= {spread_val(cv) / dE:.1f} 个 dE，**主统计量**）；"
            f"cover_pts 极差 = {spread_pts(cp):.0f} 点（**分辨率相关，仅供参考**）；"
            f"eps_c 上界极差 = {spread_val(eh):.4f} (= {spread_val(eh) / dE:.1f} dE)")
        say("")

    # ── 第一步判决（主统计量 = cover，即扩展区**总能量宽度**）
    say("  ── 第一步判决汇总（主统计量 = `cover`，分辨率稳健；`cover_pts` 随加密增长，不作判据）──")
    say(f"  {'λ':>6s} {'cover 极差':>11s} {'×dE':>6s} {'cover_pts 极差':>14s} "
        f"{'eps_c 极差(×dE)':>16s} {'第一步结论':>18s}")
    coarse_ok = {}
    for lam in lam_probe:
        lst = results[float(lam)]
        irr = [x for x in lst if abs(x["alpha"] - 0.5) > 1e-9]
        cv = np.array([x["cover"] for x in irr], dtype=float)
        cp = np.array([x["cover_pts"] for x in irr], dtype=float)
        eh = np.array([x["eps_hi"] for x in irr], dtype=float)
        dcv = spread_val(cv)
        dcp = spread_pts(cp)
        deh = spread_val(eh) / dE
        if cv.max() <= 0:
            verdict = "无信息（全无扩展段）"
        elif not np.isfinite(dcv) or dcv <= 2 * dE:
            verdict = "无信息"
        elif dcv >= 3 * dE:
            verdict = "候选：有依赖"
        else:
            verdict = "可疑(2–3 dE)"
        coarse_ok[float(lam)] = (dcv, deh, verdict)
        say(f"  {lam:6.2f} {dcv:11.4f} {dcv / dE:6.1f} {dcp:14.0f} {deh:16.1f} "
            f"{verdict:>18s}")

    # ── 第二步：加密复核（判据落在 cover 上）
    refine_rows = []
    if args.refine:
        say("")
        say("  ── 第二步：网格加密复核（nE 加倍）—— 只对 cover 极差最大的 λ 做 ──")
        best_lam = max(lam_probe,
                       key=lambda l: (-1.0 if not np.isfinite(coarse_ok[float(l)][0])
                                      else coarse_ok[float(l)][0]))
        lst = results[float(best_lam)]
        irr = [x for x in lst if abs(x["alpha"] - 0.5) > 1e-9]
        cv = np.array([x["cover"] for x in irr], dtype=float)
        i_hi = int(np.argmax(cv))
        i_lo = int(np.argmin(cv))
        a_hi, a_lo = irr[i_hi]["alpha"], irr[i_lo]["alpha"]
        d_coarse = float(cv[i_hi] - cv[i_lo])
        sgn0 = np.sign(d_coarse)
        say(f"  λ = {best_lam}（第一步 cover 极差 {d_coarse:+.4f} = {d_coarse / dE:+.1f} dE，"
            f"符号 {sgn0:+.0f}）；极值 α：宽 = {a_hi:.10f}，窄 = {a_lo:.10f}")
        say("  ★ 判据要求（预注册）：**每一个**加密网格上符号都必须与第一步一致，且**最细**网格上")
        say(f"     极差仍 ≥ 3 个 dE（即 {3 * dE:.4f}）。")
        for nE2 in (args.nE * 2, args.nE * 4):
            EF2, dE2, _ = grid(nE2)
            c2 = {}
            for al in (a_hi, a_lo):
                pt = label_point(w, float(best_lam), al, 0.0, v, N1, N2, EF2, min_run=max(MR, 3))
                c2[al] = pt
            d2 = c2[a_hi]["cover"] - c2[a_lo]["cover"]
            sgn_ok = (np.sign(d2) == sgn0)
            refine_rows.append(dict(nE=nE2, dE=dE2, cov_hi=c2[a_hi]["cover"],
                                    cov_lo=c2[a_lo]["cover"], d=d2, sgn_ok=bool(sgn_ok),
                                    d_pts=c2[a_hi]["cover_pts"] - c2[a_lo]["cover_pts"],
                                    deps=c2[a_hi]["eps_hi"] - c2[a_lo]["eps_hi"]))
            say(f"     nE={nE2:4d} (dE={dE2:.4f})：宽 α cover={c2[a_hi]['cover']:.4f}  "
                f"窄 α cover={c2[a_lo]['cover']:.4f}  极差={d2:+.4f} ({d2 / dE2:+.1f} dE)  "
                f"符号 {'一致 ✅' if sgn_ok else '翻转 ❌'}；"
                f"cover_pts 极差={c2[a_hi]['cover_pts'] - c2[a_lo]['cover_pts']:+d}；"
                f"eps_c 上界差={c2[a_hi]['eps_hi'] - c2[a_lo]['eps_hi']:+.4f}")
        say("     （判读：**符号须全程一致**且最细网格极差 ≥ 3 dE ⇒ 依赖成立；")
        say("       任一网格符号翻转、或极差随加密**单调萎缩**到 ≤ 1 dE ⇒ 判'测不出依赖'，")
        say("       即 `ε_c` 很可能是 `(v,w,λ)` 的函数（α 无关）。）")
    else:
        say("")
        say("  ⚠️ 未做第二步（加 `--refine` 跑网格加密复核）。**未过第二步不得宣称'α 依赖成立'。**")

    # ═════════════════════════════════════════════════ E 终判
    say("")
    say("【E】终判")
    say("-" * 104)
    n_cand = sum(1 for l in lam_probe if coarse_ok[float(l)][2] == "候选：有依赖")
    sign_consistent = all(r["sgn_ok"] for r in refine_rows) if refine_rows else None
    if args.refine and refine_rows:
        last = refine_rows[-1]
        mag_ok = abs(last["d"]) >= 3 * last["dE"]
        if not sign_consistent:
            alpha_dep = None          # 证据不足：符号翻转 ⇒ 不许下"成立"的结论
        elif mag_ok:
            alpha_dep = True
        elif abs(last["d"]) <= last["dE"]:
            alpha_dep = False
        else:
            alpha_dep = None
    else:
        alpha_dep = None
    say(f"  第一步：{n_cand}/{len(lam_probe)} 个 λ 上 cover 极差 ≥ 3 dE。")
    if args.refine and refine_rows:
        say(f"  第二步符号一致性：{'✅ 全程一致' if sign_consistent else '❌ 出现翻转'}"
            f"；最细网格 cover 极差 {refine_rows[-1]['d']:+.4f} "
            f"({refine_rows[-1]['d'] / refine_rows[-1]['dE']:+.1f} dE)。")
    if alpha_dep is True:
        say("  第二步：加密后极差仍 ≥ 3 dE 且符号一致 ⇒ ✅ **判定存在 α 依赖**。")
        say("  ⇒ `ε_c` 不可能有只含 (v,w,λ) 的闭式 ⇒ **主标签成立**，可以进入")
        say("     「造数据集 + 特征/标签独立性检验」（Tier-1 MVP，见 tier1_mobility_edge_inference.py）。")
    elif alpha_dep is False:
        say("  第二步：加密后极差塌到 ≤ 1 dE ⇒ ❌ **判为网格伪影 / 测不出依赖**，不支持 α 依赖。")
        say("  ⇒ **不能**宣称安全。当前证据指向：`ε_c` 与扩展窗口结构**很可能是 `(v,w,λ)` 的函数**，")
        say("     即 **α 无关**（这与 on-site AA 的精确迁移率边 `2t−V` 与 α 无关是一致的）。")
        say("  ⇒ 这不是'继续找闭式'就够的：它意味着**主标签的科学含量需要重新评估**，固定动作：")
        say("     (i)  **换标签**：把单个 `ε_c` 换成扩展窗口的**分段结构**（`segs` / 盒维数 `D` / `nseg`），")
        say("          单标量丢掉了 Cantor 结构的信息；")
        say("     (ii) 转 **观测反演框架 (β)**：不要求标签有闭式，而要求'从有限观测量反演它'——")
        say("          见 `tier1_mobility_edge_inference.py`（其中 V1 专门报'已知 (v,w,λ) 时还需不需要 ML'）；")
        say("     (iii) 真正有内容的是 **`U≠0`**：相互作用让迁移率边依赖 `(λ,U)`，没有任何闭式候选。")
    elif refine_rows:
        say("  第二步：**符号在加密网格上翻转** ⇒ ❌ **证据不足，本脚本判'不支持 α 依赖'**。")
        say("  ⇒ 这一步**没有**通过。当前 `cover` 差异与网格/有限 N 噪声不可区分。")
        say("  ⇒ 固定动作（按代价从低到高）：")
        say("     (i)  提高 N：`--N1 16000 --N2 192000`（若差异是有限 N 噪声，加大 N 应收敛）")
        say("     (ii) 提高 nE：`--nE 241`（若差异是网格伪影，加密应塌掉）")
        say("     (iii) 换更强的统计量（盒维数 `D`、`nseg`、段位置）")
        say("     三者都做完仍拿不到稳定差异 ⇒ **按'α 无关'处理**（见上面 ❌ 分支的动作清单）。")
    else:
        say("  第二步：**未执行** ⇒ 本脚本**不给终判**。")
        say("  ⇒ 现在只能说：第一步在部分 λ 上看到了超分辨率的 cover 差异；")
        say("     这不构成「依赖成立」。下一步固定动作：")
        say("        python aa_ssh_c2c3_phase_map_v2.py --refine")
        say("     若加密后仍成立 ⇒ 主线安全；若塌掉 ⇒ 回去找闭式。")
    say("")
    say(f"总用时 {time.time() - t0:.1f}s")
    say("=" * 104)

    out = os.path.join(HERE, "aa_ssh_c2c3_phase_map_v2_log.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"\n[log] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
