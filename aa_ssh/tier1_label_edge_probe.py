#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tier1_label_edge_probe.py —— 把 `ε_c` 的「外缘 vs 内缘」拆开看（只读诊断）

背景（接 `tier1_label_resolution_audit.py`）：同一批 λ 上
  * **外缘** `ε_c⁺ = sup(稳健扩展段上界)` —— 现行主标签，随 `dE` 大幅漂移（最多 −55%）；
  * **内缘** `ε_c⁻ = min{ s.lo : s.lo > 0 }`  —— 疑似收敛（`dE` 量化级误差）。
本脚本给两件**机制级**证据：

【1】在最细的可见网格上，打印**最内层**与**最外层**扩展段的 `[lo, hi]` 与**宽度**
     （宽度 ÷ `dE` = 该段占几个网格点）⇒ 直接看出「谁经得起加密」。
【2】★ 在**统一细网格、且专门覆盖 E≈0 附近**（`E ∈ [0, 0.35]`，`dE` 更小）上测
     5 个无理 α 的**内缘** `ε_c⁻` 极差 ⇒ 判断 `ε_c⁻` 是否也携带 α 信息。
     （外缘的 α 极差已在 `tier1_label_resolution_audit.py` §5 给出，两处一起看。）

⚠️ 只读：不写任何生产 npz / log。输出 `tier1_label_edge_probe_log.txt` + `.npz`。
用法：`python tier1_label_edge_probe.py`（约 12–15 min）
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

import aa_ssh_lyap_engine as eng                      # noqa: E402

W, V, EMAX = 1.0, 0.7, 2.3
LOG = []
OUT_LOG = os.path.join(HERE, "tier1_label_edge_probe_log.txt")
OUT_NPZ = os.path.join(HERE, "tier1_label_edge_probe.npz")


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def probe(EF, lam, alpha, phi, n1, n2):
    """返回该网格上的分段统计；`inner_lo` = 最内层正能扩展段的下界。"""
    seq = eng.w_seq(n2, W, float(lam), float(alpha), float(phi))
    _, g2, _, lab = eng.classify(EF, seq, V, n1, n2)
    st = eng.window_stats(EF, lab)
    pos = sorted((tuple(s) for s in st["segs"] if s[0] > 0.0), key=lambda s: s[0])
    if not pos:
        return dict(eps_hi=np.nan, inner=np.nan, nseg=0, cover=0.0,
                    seg_in=None, seg_out=None, gmin=float(g2.min()))
    return dict(eps_hi=float(st["hi"]), inner=float(pos[0][0]), nseg=len(pos),
                cover=float(st["cover"]), seg_in=pos[0], seg_out=pos[-1],
                gmin=float(g2.min()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N1", type=int, default=8000)
    ap.add_argument("--N2", type=int, default=96000)
    ap.add_argument("--nE-probe", type=int, default=1921)
    ap.add_argument("--nE-inner", type=int, default=561)
    ap.add_argument("--e-inner", type=float, default=0.35)
    ap.add_argument("--skip-1", action="store_true")
    ap.add_argument("--skip-2", action="store_true")
    args = ap.parse_args()

    lams = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98]
    alphas = [eng.ALPHA_G, eng.SQRT2_M1, 0.37, 0.7548776662466927, 1.0 / np.pi]
    alams = [0.30, 0.60, 0.90, 0.95]

    t0 = time.time()
    say("=" * 104)
    say("tier1_label_edge_probe.py —— 外缘 ε_c⁺ vs 内缘 ε_c⁻（只读诊断）")
    say("=" * 104)
    say(f"  min_run={eng.DEFAULT_MIN_RUN}；thr={eng.DEFAULT_THR}；N1={args.N1}, N2={args.N2}")
    say("")

    rows = {}

    # ── 1. 最内层 / 最外层段的宽度（机制）───────────────────────────────
    if not args.skip_1:
        nE = args.nE_probe
        dE = EMAX / (nE - 1)
        say(f"【1】nE={nE}（E∈[0,{EMAX}]，dE={dE:.5f}）上，最内层与最外层扩展段")
        say("-" * 104)
        say(f"  {'λ':>5s} {'nseg':>4s} | {'最内层 ε_c⁻':>12s} {'其 [lo, hi]':>22s} "
            f"{'宽度':>8s} {'点数':>6s} | {'最外层 [lo, hi]':>22s} {'宽度':>8s} {'点数':>6s}")
        for lam in lams:
            d = probe(np.linspace(0.0, EMAX, nE), lam, eng.ALPHA_G, 0.0, args.N1, args.N2)
            rows[lam] = d
            if d["nseg"] == 0:
                say(f"  {lam:5.2f} {0:4d} | （无扩展段）")
                continue
            a, b = d["seg_in"]
            c, e = d["seg_out"]
            say(f"  {lam:5.2f} {d['nseg']:4d} | {a:+12.5f} [{a:+.5f}, {b:+.5f}] "
                f"{b-a:8.5f} {(b-a)/dE+1:6.1f} | [{c:+.5f}, {e:+.5f}] {e-c:8.5f} "
                f"{(e-c)/dE+1:6.1f}")
        say("")
        say("  [判读] 最外层段的宽度 = 现行 ε_c⁺ 的「分辨率下限」：宽度 ≲ 3 dE 时，")
        say("         网格稍一变它就消失 ⇒ ε_c⁺ 必然漂移；若最内层段明显更宽 ⇒ ε_c⁻ 稳。")
        say("")

    # ── 2. 内缘的 α 依赖（窄网格、高分辨率、贴着 E≈0）────────────────────
    if not args.skip_2:
        nE = args.nE_inner
        ei = args.e_inner
        dE = ei / (nE - 1)
        say(f"【2】★ 内缘 ε_c⁻ 的 α 依赖（E∈[0,{ei}]，nE={nE}，dE={dE:.6f}）")
        say("-" * 104)
        say(f"  {'λ':>5s} " + " ".join(f"{('α'+str(i+1)):>10s}" for i in range(5))
            + f" {'极差':>9s} {'×dE':>7s} {'nseg(α1)':>9s}")
        for lam in alams:
            vals, d1 = [], None
            for ia, a in enumerate(alphas):
                d = probe(np.linspace(0.0, ei, nE), lam, a, 0.0, args.N1, args.N2)
                vals.append(d["inner"])
                if ia == 0:
                    d1 = d
            fin = [x for x in vals if np.isfinite(x)]
            sp = (max(fin) - min(fin)) if len(fin) >= 2 else float("nan")
            say(f"  {lam:5.2f} " + " ".join(f"{v:+10.5f}" for v in vals)
                + f" {sp:9.5f} {sp/dE:7.1f} {d1['nseg']:9d}")
        say("      （α1=golden, α2=√2−1, α3=0.37, α4=0.7549, α5=1/π）")
        say(f"      （ε_c⁻ 是网格值 ⇒ 真值在 [ε_c⁻−dE, ε_c⁻] 内，dE={dE:.6f}；")
        say("        外缘 ε_c⁺ 的 α 极差见 `tier1_label_resolution_audit_log.txt` §5。）")
        say("")

    # ── 3. 外缘/内缘沿 λ 的走势（细网格，供画图/判断极值位置）───────────
    if not args.skip_1 and rows:
        say("【3】内缘 ε_c⁻(λ) 的走势（nE=%d）——注意它是否有极小值" % args.nE_probe)
        say("-" * 104)
        say(f"  {'λ':>5s} {'ε_c⁻':>10s} {'Δ_win = 2ε_c⁻':>15s} {'ε_c⁺':>10s} {'cover':>8s}")
        for lam in lams:
            d = rows[lam]
            say(f"  {lam:5.2f} {d['inner']:+10.5f} {2*d['inner']:15.5f} "
                f"{d['eps_hi']:+10.5f} {d['cover']:8.4f}")
        say("  （手征对称：负能侧最内层段上界 = −ε_c⁻（已逐位验证）⇒ Δ_win = 2ε_c⁻）")
        say("")

    dump = dict(lams=np.asarray(lams), nE_probe=args.nE_probe, nE_inner=args.nE_inner,
                e_inner=args.e_inner, N1=args.N1, N2=args.N2)
    for k in ("inner", "eps_hi", "cover", "nseg"):
        dump[f"probe_{k}"] = np.asarray([rows[l][k] for l in lams]) if rows else np.array([])
    np.savez(OUT_NPZ, **dump)
    say(f"总用时 {time.time()-t0:.1f}s")
    say("=" * 104)
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"\n[log] {OUT_LOG}\n[npz] {OUT_NPZ}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
