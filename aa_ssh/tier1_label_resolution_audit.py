#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tier1_label_resolution_audit.py —— Tier-1 标签 `ε_c` 的**分辨率审计**（只读诊断）

为什么要做（主文档 §3.3.13 E / `aa_ssh/README.md` §2.6）
-----------------------------------------------------
生产 Tier-1 标签用 `EF = linspace(0, 2.3, nE=121)` ⇒ `dE = 0.01917`，
而稳健段判据是「**≥ min_run=3 个网格点**」⇒ 只接受宽度 ≥ `2·dE = 0.0383` 的扩展窗口。
但 D3 的政策扫描实测：`λ ≥ 0.95` 时承担 `ε_c` 的窗口只有 **0.002–0.005** 宽
⇒ 生产网格上它们**全部消失**（`λ = 0.95/0.97/0.98` 的 `ε_c = nan`、`m_ext = 0`）。

本脚本要给出**精确的 damage 表**（决策 A/C 都要用）：
  1. **复现**生产标签并与磁盘缓存逐点对账（证明本诊断与生产口径一致）；
  2. 同一约定（正能侧 `[0, 2.3]`）下把 `nE` 提到 961 / 1921，量化 `ε_c` 与 `m_ext` 的漂移；
  3. 同时报**内缘** `ε_c^- = min{ s.lo : s.lo > 0 }` 与 `Δ_win = 2·ε_c^-`
     （手征对称 ⇒ `outer_neg = −inner_pos`，已在 D3 上逐位验证）
     —— 这是政策 C′「换成宽特征当标签」的 `dE` 稳定性证据；
  4. 在**统一细网格**上重测 5 个无理 α 的 `ε_c` 极差，复核 Tier-1 设计书 §2.3 的 α 依赖。

⚠️ **只读**：不覆盖 `tier1_labels_*.npz` / `tier1_results.npz` / 任何已存在的 log。
    输出：`tier1_label_resolution_audit_log.txt` + `tier1_label_resolution_audit.npz`

用法
----
    python tier1_label_resolution_audit.py            # 约 5–6 min（默认环境，需 numpy）
    python tier1_label_resolution_audit.py --quick     # 冒烟（只测 3 个 λ，约 1 min）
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

W, V = 1.0, 0.7
EMAX_T1 = 2.3                     # Tier-1 生产脚本里的 EMAX（正能侧网格）
N1_DEF, N2_DEF = 8000, 96000
LOG = []
OUT_LOG = os.path.join(HERE, "tier1_label_resolution_audit_log.txt")
OUT_NPZ = os.path.join(HERE, "tier1_label_resolution_audit.npz")


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def positive_grid(nE, e_max=EMAX_T1):
    """Tier-1 生产约定：**只取正能侧** `[0, EMAX]`。"""
    return np.linspace(0.0, e_max, int(nE))


def label_at(EF, lam, alpha, phi, n1, n2, w=W, v=V):
    """在给定 E 网格上算一个点的标签（与 `label_point` 同一口径）。"""
    seq = eng.w_seq(n2, w, float(lam), float(alpha), float(phi))
    _, g2, _, lab = eng.classify(EF, seq, v, n1, n2)
    st = eng.window_stats(EF, lab)
    pos = [s for s in st["segs"] if s[0] > 0.0]
    inner = float(min(s[0] for s in pos)) if pos else float("nan")
    return dict(eps_hi=float(st["hi"]), inner=inner, delta_win=2.0 * inner,
                nseg=int(st["nseg"]), cover=float(st["cover"]),
                cover_pts=int(st["cover_pts"]), m_ext=int(st["found"]),
                gmin=float(g2.min()), segs=[tuple(s) for s in pos])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--N1", type=int, default=N1_DEF)
    ap.add_argument("--N2", type=int, default=N2_DEF)
    args = ap.parse_args()

    lams = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98]
    grids = [("nE121 (生产)", 121), ("nE961", 961), ("nE1921", 1921)]
    alphas_all = [eng.ALPHA_G, eng.SQRT2_M1, 0.37, 0.7548776662466927, 1.0 / np.pi]
    alams = [0.30, 0.60, 0.90, 0.95]                  # α 依赖复核用的 λ
    if args.quick:
        lams = [0.30, 0.90, 0.95]
        grids = [("nE121 (生产)", 121), ("nE961", 961)]
        alams = [0.30]

    t00 = time.time()
    say("=" * 104)
    say("tier1_label_resolution_audit.py —— Tier-1 标签 ε_c 的分辨率审计（只读）")
    say("=" * 104)
    say(f"  约定：正能侧网格 EF = linspace(0, {EMAX_T1}, nE)（**Tier-1 生产约定**）；"
        f"min_run={eng.DEFAULT_MIN_RUN}；thr={eng.DEFAULT_THR}")
    say(f"  Lyapunov：N1={args.N1}, N2={args.N2}, w={W}, v={V}")
    say(f"  ⇒ dE(nE=121)={EMAX_T1/120:.5f}   dE(961)={EMAX_T1/960:.5f}   "
        f"dE(1921)={EMAX_T1/1920:.5f}")
    say("  ⚠️ 本脚本只读：不写任何生产 npz / log。")
    say("")

    # ── 1. 与磁盘上的生产缓存对账 ────────────────────────────────────────
    cache = None
    for fn in sorted(os.listdir(HERE)):
        if fn.startswith("tier1_labels_nE121_") and fn.endswith(".npz"):
            cache = os.path.join(HERE, fn)
    if cache:
        z = np.load(cache)
        keys = [tuple(k) for k in z["keys"]]
        eps_cache = z["eps_hi"]
        mext_cache = z["m_ext"]
        nev = int((~np.isfinite(eps_cache)).sum())
        say("【1】生产标签缓存对账")
        say("-" * 104)
        say(f"  缓存：{os.path.basename(cache)}")
        say(f"  点数 {len(keys)}（λ {len(set(k[0] for k in keys))} × α "
            f"{len(set(k[1] for k in keys))} × φ {len(set(k[2] for k in keys))}）；"
            f"ε_c 有限 {len(keys)-nev}，nan {nev}；m_ext=1 的 {int(np.sum(mext_cache))}")
        say(f"  nE（缓存内记录）={int(z['nE'])}，min_run={int(z['min_run'])}")
        say("")
    else:
        z, keys, eps_cache, mext_cache = None, None, None, None
        say("  ⚠️ 没找到 tier1_labels_nE121_*.npz —— 跳过对账，只做细网格测量。")
        say("")

    # ── 2. 逐 λ 的 ε_c / 内缘 / m_ext（三档 nE）──────────────────────────
    say("【2】同一约定、加密 E 网格：ε_c（现行标签）、内缘 ε_c^-、Δ_win、m_ext")
    say("-" * 104)
    say(f"  {'λ':>5s} | " + " | ".join(f"{nm:^31s}" for nm, _ in grids))
    say(f"  {'':>5s} | " + " | ".join(f"{'ε_c':>9s} {'ε_c^-':>8s} {'Δ_win':>7s} {'me':>3s}"
                                       for _ in grids))
    res = {}
    for lam in lams:
        cells, row = [], {}
        for nm, nE in grids:
            d = label_at(positive_grid(nE), lam, eng.ALPHA_G, 0.0, args.N1, args.N2)
            row[nE] = d
            cells.append(f"{d['eps_hi']:+9.5f} {d['inner']:+8.5f} "
                         f"{d['delta_win']:7.5f} {d['m_ext']:3d}")
        res[lam] = row
        say(f"  {lam:5.2f} | " + " | ".join(cells))
    say("")

    # 与缓存逐点对账（golden, φ=0）
    if cache is not None:
        say("  对账（nE=121, α=golden, φ=0）：本脚本 vs 缓存")
        say(f"  {'λ':>5s} {'本脚本 ε_c':>12s} {'缓存 ε_c':>12s} {'|Δ|':>10s} "
            f"{'本脚本 me':>9s} {'缓存 me':>7s}")
        maxdev, nflip = 0.0, 0
        for lam in lams:
            try:
                i = keys.index((float(lam), float(eng.ALPHA_G), 0.0))
            except ValueError:
                continue
            a = res[lam][121]["eps_hi"]
            b = float(eps_cache[i])
            dev = abs(a - b) if (np.isfinite(a) and np.isfinite(b)) else float("nan")
            if np.isfinite(dev):
                maxdev = max(maxdev, dev)
            else:
                dev = float("nan")
            mflip = "  ← **不一致**" if res[lam][121]["m_ext"] != int(mext_cache[i]) else ""
            nflip += 1 if mflip else 0
            say(f"  {lam:5.2f} {a:+12.5f} {b:+12.5f} {dev:10.2e} "
                f"{res[lam][121]['m_ext']:9d} {int(mext_cache[i]):7d}{mflip}")
        say(f"  ⇒ 最大偏差 {maxdev:.2e}（应 ~1e-15 量级；若大 ⇒ 诊断与生产口径不一致）"
            f"；m_ext 不一致 {nflip} 处")
        say("")

    # ── 3. damage 表：加密到 961 / 1921 后标签变了多少 ───────────────────
    say("【3】★ damage 表：生产标签 ε_c(nE=121) 与细网格之差（= Tier-1 回溯要修的量）")
    say("-" * 104)
    say(f"  {'λ':>5s} {'ε_c(nE121)':>12s} {'ε_c(nE961)':>12s} {'ε_c(nE1921)':>13s} "
        f"{'内缘(nE1921)':>13s} {'m_ext 121→961→1921':>20s} {'相对误差(121vs1921)':>20s}")
    for lam in lams:
        r = res[lam]
        e1, e9, e19 = r[121]["eps_hi"], r[961]["eps_hi"], r[1921]["eps_hi"]
        ip = r[1921]["inner"]
        me = f"{r[121]['m_ext']}→{r[961]['m_ext']}→{r[1921]['m_ext']}"
        if np.isfinite(e1) and np.isfinite(e19) and abs(e19) > 1e-12:
            rel = f"{(e1-e19)/e19*100:+.1f}%"
        else:
            rel = "nan/—"
        say(f"  {lam:5.2f} {e1:+12.5f} {e9:+12.5f} {e19:+13.5f} {ip:+13.5f} "
            f"{me:>20s} {rel:>20s}")
    say("")
    say("  [判读] 若 λ≳0.90 的 ε_c 在 nE=121 上被**系统性低估**（或直接 nan、m_ext=0），")
    say("         则生产标签在那一带是错的；同时看**内缘 ε_c^-** 在三档网格上是否稳定。")
    say("")

    # ── 4. 段宽度分布（把「为什么」摊开）────────────────────────────────
    say("【4】细网格(nE=1921)上的正能段宽度分布：ε_c 由多窄的窗口承担？")
    say("-" * 104)
    for lam in lams:
        if lam < 0.85:
            continue
        segs = res[lam][1921]["segs"]
        dE = EMAX_T1 / 1920.0
        ws = sorted((s[1] - s[0]) for s in segs)
        txt = "  ".join(f"{x:.5f}" for x in ws) if ws else "（无扩展段）"
        say(f"  λ={lam:.2f}  nseg={len(segs):2d}  dE={dE:.5f}  段宽（升序）：{txt}")
        if ws:
            say(f"           最窄 {ws[0]:.5f}（{ws[0]/dE:.1f}×dE）  最宽 {ws[-1]:.5f}"
                f"  内缘 ε_c^-={res[lam][1921]['inner']:+.5f}")
    say("")

    # ── 5. 统一细网格上的 α 依赖复核 ────────────────────────────────────
    say("【5】统一网格上的 α 依赖复核（Tier-1 设计书 §2.3 的 α 依赖是否在细网格上存活）")
    say("-" * 104)
    for nE in (121, 961):
        say(f"  ── nE={nE}（dE={EMAX_T1/(nE-1):.5f}）──")
        say(f"  {'λ':>5s} " + " ".join(f"{('α'+str(i+1)):>10s}" for i in range(5))
            + f" {'极差':>9s} {'×dE':>6s}")
        for lam in alams:
            vals = [label_at(positive_grid(nE), lam, a, 0.0, args.N1, args.N2)["eps_hi"]
                    for a in alphas_all]
            fin = [x for x in vals if np.isfinite(x)]
            sp = (max(fin) - min(fin)) if len(fin) >= 2 else float("nan")
            say(f"  {lam:5.2f} " + " ".join(f"{v:+10.5f}" for v in vals)
                + f" {sp:9.5f} {sp/(EMAX_T1/(nE-1)):6.1f}")
        say("      （α1=golden, α2=√2−1, α3=0.37, α4=0.7549, α5=1/π）")
        say("")

    # ── 落盘 ────────────────────────────────────────────────────────────
    dump = dict(lams=np.asarray(lams), N1=args.N1, N2=args.N2, e_max=EMAX_T1,
                nEs=np.asarray([g[1] for g in grids]))
    for nE in [g[1] for g in grids]:
        dump[f"eps_hi_nE{nE}"] = np.asarray([res[l][nE]["eps_hi"] for l in lams])
        dump[f"inner_nE{nE}"] = np.asarray([res[l][nE]["inner"] for l in lams])
        dump[f"m_ext_nE{nE}"] = np.asarray([res[l][nE]["m_ext"] for l in lams])
        dump[f"nseg_nE{nE}"] = np.asarray([res[l][nE]["nseg"] for l in lams])
        dump[f"cover_nE{nE}"] = np.asarray([res[l][nE]["cover"] for l in lams])
    np.savez(OUT_NPZ, **dump)
    say(f"总用时 {time.time()-t00:.1f}s")
    say("=" * 104)
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"\n[log] {OUT_LOG}\n[npz] {OUT_NPZ}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
