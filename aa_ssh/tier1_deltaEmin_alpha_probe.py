#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tier1_deltaEmin_alpha_probe.py —— 「政策 A 会不会杀掉 α 信息」的判据实验（只读）

背景
----
政策 A = 把"稳健段"判据从"≥ min_run 个**网格点**"换成"宽度 ≥ 固定物理量 `δE_min`"。
我此前的推荐里有一句**未经检验**的话：「A 保住 α 信息最强的外缘」。
风险：`δE_min` 丢掉的正是**最外层那些窄窗口**（3–14 dE 宽），而它们**可能正是 α 依赖的载体**
⇒ A 有可能反而**削弱** α 信号。本脚本直接用实测回答。

关键实现事实（省掉一次 54 min 重建）
----------------------------------
一个点的 `lab(E)`（ext/loc 布尔数组）**与判据无关** ⇒ 同一次 Lyapunov 计算可以同时给出
`ε_c⁺(min_run=3)` 与**任意** `δE_min` 的 `ε_c⁺` —— 只需对**同一批段**换过滤条件。
⇒ 「A 的标签长什么样、α 极差还剩多少」是几分钟的问题，不是一小时的问题。

用法：`python tier1_deltaEmin_alpha_probe.py`（约 3–5 min）
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import aa_ssh_lyap_engine as eng                      # noqa: E402
from tier1_labels_control_fineE import classify_fast, W_MODEL, V_MODEL  # noqa: E402

EMAX = 2.3
N1, N2 = 8000, 96000
LAMS = [0.30, 0.50, 0.60, 0.90]
ALPHAS = [eng.ALPHA_G, eng.SQRT2_M1, 0.37, 0.7548776662466927, 1.0 / np.pi]
DELTAS = [0.002, 0.005, 0.010, 0.020]
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def eps_hi_with(segs, dE):
    """给定段列表，取上界（沿用 `window_stats` 的 +dE/2 段中点口径）。"""
    if not segs:
        return float("nan")
    return max(s[1] for s in segs) + 0.5 * dE


def main():
    t0 = time.time()
    nE = 2301
    EF = np.linspace(0.0, EMAX, nE)
    dE = float(EF[1] - EF[0])
    say("=" * 104)
    say("tier1_deltaEmin_alpha_probe.py —— 政策 A（固定 δE_min）下的 α 信息还剩多少？（只读）")
    say("=" * 104)
    say(f"  E∈[0,{EMAX}]，nE={nE} ⇒ dE={dE:.5f}；N1={N1}, N2={N2}；min_run={eng.DEFAULT_MIN_RUN}")
    say(f"  段判据对同一批 lab 做后处理 ⇒ 「任意 δE_min」不需要重算 Lyapunov。")
    say("")
    out = {}
    for lam in LAMS:
        say(f"── λ={lam:.2f} ──")
        say(f"  {'α':>9s} | {'最外层段宽':>10s} {'点数':>5s} | {'min_run=3':>10s} | "
            + " ".join(f"{'dEmin='+format(d, '.3f'):>11s}" for d in DELTAS))
        rows = []
        for a in ALPHAS:
            seq = eng.w_seq(N2, W_MODEL, float(lam), float(a), 0.0)
            _, g2, _, lab = classify_fast(EF, seq, V_MODEL, N1, N2)
            raw = eng.raw_segments(EF, lab)
            keep_mr = eng.robust_segments(EF, lab, min_run=eng.DEFAULT_MIN_RUN)
            e_mr = eps_hi_with(keep_mr, dE)
            e_d = []
            for dm in DELTAS:
                keep = [(x, y) for (x, y) in raw if (y - x) >= dm - 1e-12]
                e_d.append(eps_hi_with(keep, dE))
            # **最外层**段（承担 ε_c⁺ 的那个）的宽度，不是最宽的段
            seg_out = max(raw, key=lambda s: s[1]) if raw else None
            w_out = (seg_out[1] - seg_out[0]) if seg_out else float("nan")
            rows.append(dict(a=a, w=w_out, e_mr=e_mr, e_d=e_d, n_raw=len(raw),
                             raw=sorted(raw, key=lambda s: -s[1])[:3]))
            say(f"  {a:9.6f} | {w_out:10.5f} {w_out/dE+1:5.1f} | {e_mr:+10.5f} | "
                + " ".join(f"{v:+11.5f}" for v in e_d))
        say(f"  {'α 极差':>9s} | {'':>10s} {'':>5s} | {max(r['e_mr'] for r in rows)-min(r['e_mr'] for r in rows):+10.5f} | "
            + " ".join(f"{max(r['e_d'][i] for r in rows)-min(r['e_d'][i] for r in rows):+11.5f}"
                       for i in range(len(DELTAS))))
        say(f"  {'（×dE）':>9s} | {'':>10s} {'':>5s} | "
            f"{(max(r['e_mr'] for r in rows)-min(r['e_mr'] for r in rows))/dE:10.1f} | "
            + " ".join(f"{(max(r['e_d'][i] for r in rows)-min(r['e_d'][i] for r in rows))/dE:11.1f}"
                       for i in range(len(DELTAS))))
        # 每个 α 最外侧 3 段的宽度（看 α 差异来自哪一档宽度）
        say(f"  （各 α 最外侧 3 段宽度：）")
        for r in rows:
            say(f"    α={r['a']:9.6f}: "
                + "  ".join(f"[{x:+.5f},{y:+.5f}]w={y-x:.5f}" for x, y in r["raw"]))
        out[lam] = rows
        say("")
    say("[判读] 若 `δE_min` 变大时 α 极差**保持** ⇒ A 保住了 α 信息；")
    say("       若极差**塌到 dE 量级** ⇒ A 会把 Tier-1 的 α 依赖一起切掉（那就该选 A0 = 只钉 dE）。")
    say("       （A0 = 判据不动、只把 dE 钉到 0.001，即刚跑完的那版对照。）")
    say(f"总用时 {time.time()-t0:.1f}s")
    say("=" * 104)
    with open(os.path.join(HERE, "tier1_deltaEmin_alpha_probe_log.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"\n[log] {os.path.join(HERE, 'tier1_deltaEmin_alpha_probe_log.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
