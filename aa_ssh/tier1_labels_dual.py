#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tier1_labels_dual.py —— **双标签**构建器（L1 = A 口径的 `ε_c⁺`，L2 = `Δ_win = 2ε_c⁻`）

为什么需要它（2026-10-15 定案，见 `README.md` §2.6⑥、主文档 §3.3.13 E(8)）
---------------------------------------------------------------
Tier-1 的标签定案为**并列标签**：
* **L1（ML 主标签）** = `ε_c⁺(δE_min = 0.005)` —— 政策 A：稳健段判据从"≥ min_run 个**网格点**"
  换成"宽度 ≥ 固定物理量 `δE_min`"，配 `dE ≤ δE_min/5`。
  ⇒ 标签**按构造与 `dE` 无关**（可跨流水线复用），且实测 α 极差保住（42/171/538/64 ×dE）。
* **L2（物理标签）** = `Δ_win = 2 ε_c⁻` —— 半满 `E_F=0` 处的迁移率隙。
  dE-稳定、与环谱 `Δ_sp` 独立吻合 1–2%、λ→0 时 → `2(w−v)=0.6`、**极小值落在 λ≈λ_topo**。
* **A0（参考口径）** = 判据不动（`min_run=3`）、`dE=0.001` —— 本次一并算出来，用于对账与网格灵敏度对照。

★ 关键工程事实：三者的**分类数组 `lab(E)` 完全相同**（判据只影响"哪些段算数"，不影响每点的 ext/loc）
⇒ **一次 Lyapunov pass 就能并列产出三套标签**，并把**段列表**存下来 ⇒ 以后换任何 `δE_min` 都**零成本**。

与生产脚本的兼容
----------------
两个缓存都用**生产 schema**（`keys/eps_hi/eps_lo/cover_pts/nseg/m_ext/gm/lt/nE/N1/N2/min_run`），
所以生产脚本 / `tier1_control_rerun.py --cache <path>` 能直接读：
* `..._L1.npz`：`eps_hi` = L1（`ε_c⁺(δE_min)`）
* `..._L2.npz`：`eps_hi` = L2（`Δ_win`）
* `..._segs.npz`：每点的**段列表**（`seg_lo/seg_hi/seg_owner`，扁平拼接）

★ 自检（内建、不额外花时间）：本脚本同时算出 A0 列（`min_run=3`），跑完会与磁盘上已有的
`tier1_labels_nE2301_*_mr3_*.npz` **逐点逐位对账**（该文件是 2026-10-15 的对照版，且其内核已验收
260/260 逐位相同）⇒ 若对不上，说明本脚本的实现与已验证口径不一致，**不要用它的输出**。

用法
----
    python tier1_labels_dual.py --limit 3                 # ★ 冒烟（约 20–60 s，不写文件）
    python tier1_labels_dual.py --verify-only --limit 6   # 只对账指定点数（不写文件）
    python tier1_labels_dual.py                           # 全量 260 点（约 30–60 min，写 3 个 npz）

参数：`--nE 2301`（默认，`dE=0.001`）、`--delta-e-min 0.005`、`--N1 8000 --N2 96000`。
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

import aa_ssh_lyap_engine as eng                                   # noqa: E402
from tier1_labels_control_fineE import (                           # noqa: E402
    classify_fast, prod_grids, _grid_sig,
)

W_MODEL, V_MODEL = 1.0, 0.7
EMAX = 2.3
N1_DEF, N2_DEF = 8000, 96000
MR_DEF = eng.DEFAULT_MIN_RUN          # 3（A0 口径）
DE_MIN_DEF = 0.005                    # L1 口径（政策 A）
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def _hi(segs, dE):
    return (max(b for a, b in segs) + 0.5 * dE) if segs else float("nan")


def _lo(segs, dE):
    return (min(a for a, b in segs) + 0.5 * dE) if segs else float("nan")


def labels_from_lab(EF, lab, delta_e_min, min_run=MR_DEF):
    """从同一个 `lab(E)` 数组产出三套口径（A0 / L1 / L2）。"""
    dE = float(EF[1] - EF[0])
    raw = eng.raw_segments(EF, lab)
    segs_mr = eng.robust_segments(EF, lab, min_run=min_run)          # A0
    segs_a = [(a, b) for (a, b) in raw if (b - a) >= delta_e_min - 1e-12]   # L1
    st_a0 = eng.window_stats(EF, lab, min_run=min_run)               # 用引擎原函数，保证 A0 口径一致
    pos = [s for s in segs_a if s[0] > 0.0]
    inner = float(min(a for a, b in pos)) if pos else float("nan")
    return dict(
        # ── A0（参考口径；与生产/对照缓存逐位可比）──
        eps_hi_mr3=float(st_a0["hi"]), eps_lo_mr3=float(st_a0["lo"]),
        cover_pts_mr3=int(st_a0["cover_pts"]), nseg_mr3=int(st_a0["nseg"]),
        m_ext_mr3=int(st_a0["found"]),
        # ── L1（政策 A）──
        eps_hi_a=_hi(segs_a, dE), eps_lo_a=_lo(segs_a, dE),
        nseg_a=len(segs_a), cover_a=float(sum(b - a for a, b in segs_a)),
        m_ext_a=int(bool(segs_a)),
        # ── L2（`Δ_win = 2 ε_c⁻`；手征对称 ⇒ 负侧内缘 = −inner）──
        eps_inner=inner, delta_win=2.0 * inner,
        segs_a=segs_a,
    )


def point_labels(nE, lam, alpha, phi, n1, n2, delta_e_min):
    EF = np.linspace(0.0, EMAX, int(nE))
    seq = eng.w_seq(n2, W_MODEL, float(lam), float(alpha), float(phi))
    _, g2, _, lab = classify_fast(EF, seq, V_MODEL, n1, n2)
    d = labels_from_lab(EF, lab, delta_e_min)
    d["gmin"] = float(g2.min())
    d["dE"] = float(EF[1] - EF[0])
    return d


def save_prod_schema(path, keys, res, field_hi, field_lo, field_mext, nE, n1, n2, min_run,
                     delta_e_min, tag):
    np.savez(path, keys=np.asarray(keys),
             eps_hi=np.array([res[k][field_hi] for k in keys]),
             eps_lo=np.array([res[k][field_lo] for k in keys]),
             cover_pts=np.array([res[k]["cover_pts_mr3"] for k in keys]),
             nseg=np.array([res[k]["nseg_a"] for k in keys]),
             m_ext=np.array([res[k][field_mext] for k in keys]),
             gm=np.array([eng.gm_w(W_MODEL, k[0]) for k in keys]),
             lt=np.array([eng.lam_topo(V_MODEL, W_MODEL) for k in keys]),
             nE=int(nE), N1=int(n1), N2=int(n2), min_run=int(min_run),
             e_max=EMAX, dE=EMAX / (int(nE) - 1),
             delta_e_min=float(delta_e_min), kernel="flat2x2", label_tag=tag,
             definition=("L1: robust segment width >= delta_e_min" if tag == "L1"
                         else "L2: Delta_win = 2*eps_c^-(inner edge of extended set)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nE", type=int, default=2301)
    ap.add_argument("--delta-e-min", type=float, default=DE_MIN_DEF)
    ap.add_argument("--N1", type=int, default=N1_DEF)
    ap.add_argument("--N2", type=int, default=N2_DEF)
    ap.add_argument("--min-run", type=int, default=MR_DEF)
    ap.add_argument("--limit", type=int, default=0, help=">0 只算前 N 点（冒烟）")
    ap.add_argument("--verify-only", action="store_true", help="只与已有 A0 缓存对账，不写文件")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    lams, alphas, phis = prod_grids()
    sig = _grid_sig(lams, alphas, phis)
    keys = [(float(l), float(a), float(p)) for l in lams for a in alphas for p in phis]
    dE = EMAX / (args.nE - 1)

    say("=" * 104)
    say("tier1_labels_dual.py —— 双标签构建器（L1 = ε_c⁺(δE_min)，L2 = Δ_win = 2ε_c⁻）")
    say("=" * 104)
    say(f"  网格：E∈[0,{EMAX}]，nE={args.nE} ⇒ dE={dE:.6f}；判据 L1: 宽度 ≥ {args.delta_e_min}"
        f"（= {args.delta_e_min/dE:.1f} dE）；A0: ≥{args.min_run} 点（= {args.min_run-1} dE）")
    say(f"  Lyapunov：N1={args.N1}, N2={args.N2}；w={W_MODEL}, v={V_MODEL}；点数 {len(keys)}")
    if dE > args.delta_e_min / 5.0:
        say(f"  ❌ dE={dE:.6f} > δE_min/5={args.delta_e_min/5:.6f} ⇒ 不满足政策 A 的使用条件，停止。")
        return 2
    say(f"  ✅ dE ≤ δE_min/5（{dE:.6f} ≤ {args.delta_e_min/5:.6f}）")
    say("")

    # ── 已存在的 A0 参照（用于逐位对账）────────────────────────────────
    ref = None
    for fn in sorted(os.listdir(HERE)):
        if fn.startswith(f"tier1_labels_nE{args.nE}_") and fn.endswith(".npz") and "_L1" not in fn \
                and "_L2" not in fn and "_segs" not in fn:
            ref = os.path.join(HERE, fn)
    say(f"  A0 参照缓存：{os.path.basename(ref) if ref else '（未找到，跳过对账）'}")
    say("")

    ntodo = args.limit if args.limit > 0 else len(keys)
    res = {}
    t1 = time.time()
    for i, k in enumerate(keys[:ntodo]):
        res[k] = point_labels(args.nE, k[0], k[1], k[2], args.N1, args.N2, args.delta_e_min)
        if (i + 1) % 10 == 0 or i + 1 == ntodo:
            el = time.time() - t1
            d = res[k]
            say(f"    [{i+1:4d}/{ntodo}] {el:6.1f}s  ETA {el/(i+1)*(ntodo-i-1):6.1f}s  "
                f"λ={k[0]:.2f} α={k[1]:.4f} φ={k[2]:.3f} | L1={d['eps_hi_a']:+.5f} "
                f"L2={d['delta_win']:+.5f} A0={d['eps_hi_mr3']:+.5f}")
    say("")

    # ── 与 A0 参照逐点逐位对账（免费的自检）────────────────────────────
    if ref:
        z = np.load(ref)
        ik = {tuple(float(x) for x in kk): i for i, kk in enumerate([tuple(k) for k in z["keys"]])}
        nbit = nfin = 0
        maxdev = 0.0
        mism = []
        for k in keys[:ntodo]:
            if k not in ik:
                continue
            i = ik[k]
            a = res[k]["eps_hi_mr3"]
            b = float(z["eps_hi"][i])
            if (np.isnan(a) and np.isnan(b)) or a == b:
                nbit += 1
            else:
                mism.append((k, a, b))
            if np.isfinite(a) and np.isfinite(b):
                nfin += 1
                maxdev = max(maxdev, abs(a - b))
            if res[k]["m_ext_mr3"] != int(z["m_ext"][i]):
                mism.append((k, "m_ext", res[k]["m_ext_mr3"], int(z["m_ext"][i])))
        say(f"  ★ 自检（A0 列 vs 参照缓存）：逐位相同 {nbit}/{ntodo}（有限值 {nfin}，max|Δ|={maxdev:.3e}）"
            f"；不一致 {len(mism)} 处")
        for m in mism[:10]:
            say(f"     {m}")
        if mism:
            say("  ⚠️ 有不一致 ⇒ 本脚本口径与已验证口径不符，**不要使用它的输出**（先查 EF/判据）。")
    say("")

    if args.verify_only or args.limit > 0:
        say("  （--verify-only / --limit：未写任何文件）")
        say(f"总用时 {time.time()-t0:.1f}s")
        with open(os.path.join(HERE, "tier1_labels_dual_log.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(LOG) + "\n")
        return 0

    # ── 写三个缓存 ──────────────────────────────────────────────────────
    base = f"tier1_labels_dual_nE{args.nE}_N1{args.N1}_N2{args.N2}_dEmin{args.delta_e_min:g}_{sig}"
    p1 = os.path.join(HERE, base + "_L1.npz")
    p2 = os.path.join(HERE, base + "_L2.npz")
    ps = os.path.join(HERE, base + "_segs.npz")
    if os.path.exists(p1) and not args.force:
        say(f"  ⚠️ 已存在 {os.path.basename(p1)}；加 --force 覆盖。")
        return 3
    save_prod_schema(p1, keys, res, "eps_hi_a", "eps_lo_a", "m_ext_a",
                     args.nE, args.N1, args.N2, args.min_run, args.delta_e_min, "L1")
    save_prod_schema(p2, keys, res, "delta_win", "eps_inner", "m_ext_a",
                     args.nE, args.N1, args.N2, args.min_run, args.delta_e_min, "L2")
    # 段列表（扁平化）
    lo, hi, own = [], [], []
    for i, k in enumerate(keys):
        for a, b in res[k]["segs_a"]:
            lo.append(a)
            hi.append(b)
            own.append(i)
    np.savez(ps, seg_lo=np.asarray(lo), seg_hi=np.asarray(hi),
             seg_owner=np.asarray(own, dtype=int),
             keys=np.asarray(keys), nkeys=len(keys),
             nE=int(args.nE), N1=int(args.N1), N2=int(args.N2),
             e_max=EMAX, dE=dE, delta_e_min=float(args.delta_e_min))
    say(f"  [写入] {os.path.basename(p1)}（L1: eps_hi = ε_c⁺(δE_min)）")
    say(f"  [写入] {os.path.basename(p2)}（L2: eps_hi = Δ_win = 2ε_c⁻）")
    say(f"  [写入] {os.path.basename(ps)}（段列表 {len(lo)} 段，换 δE_min 可零成本重算）")
    say("")

    # ── 摘要表（α=golden, φ=0）──────────────────────────────────────────
    say("  λ    L1=ε_c⁺(δEmin)   L2=Δ_win    A0=ε_c⁺(min_run3)  ε_c⁻      nseg(L1)  A0/L1 − 1")
    for lam in lams:
        k = (float(lam), float(eng.ALPHA_G), 0.0)
        d = res[k]
        rel = ((d["eps_hi_mr3"] - d["eps_hi_a"]) / d["eps_hi_a"] * 100
               if np.isfinite(d["eps_hi_a"]) and d["eps_hi_a"] != 0 else float("nan"))
        say(f"  {lam:4.2f} {d['eps_hi_a']:13.5f} {d['delta_win']:12.5f} "
            f"{d['eps_hi_mr3']:16.5f} {d['eps_inner']:9.5f} {d['nseg_a']:8d} {rel:+11.2f}%")
    say("")
    say("  下一步（Tier-1 对照重跑，各约 1.5 min）：")
    say(f"    python data_creation/aa_ssh/tier1_control_rerun.py --nE {args.nE} "
        f"--cache {os.path.basename(p1)} --tag L1")
    say(f"    python data_creation/aa_ssh/tier1_control_rerun.py --nE {args.nE} "
        f"--cache {os.path.basename(p2)} --tag L2")
    say(f"总用时 {time.time()-t0:.1f}s")
    say("=" * 104)
    with open(os.path.join(HERE, "tier1_labels_dual_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"\n[log] {os.path.join(HERE, 'tier1_labels_dual_log.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
