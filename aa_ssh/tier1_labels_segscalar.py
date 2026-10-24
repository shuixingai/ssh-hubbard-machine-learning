#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tier1_labels_segscalar.py —— 从 `_segs.npz` 零成本生成「分段结构标量」标签缓存（不重跑 Lyapunov）

背景（2026-10-17，A 测试）
------------------------
L1（`ε_c⁺`）与 L2（`Δ_win`）两个标量都跑完 Tier-1，V2 都 ❌。要测的假设：
"单标量 `ε_c` 丢掉了扩展窗口的 Cantor 分段结构" ⇒ 换成**分段结构标量**，看是否比 `ε_c⁺`
更可预测（S2/S4 更高、B1 更低 = 不再 trivial）。

候选（全部由 `_segs.npz` 的段列表后处理，零 Lyapunov；正能侧 E∈[0,2.3]，段判据 = 宽度 ≥ δE_min=0.005）：
  * nseg    = 正能侧扩展段数量（碎片化程度；整数）
  * totw    = Σ(hi−lo) 正能侧扩展总宽度（扩展集的"测度"）
  * logtotw = log10(totw)（压动态范围，totw 从 ~0.02 到 ~1.7）
  * outer_w = 最外层（最高能）扩展段的宽度（`ε_c⁺` 所在那一段的宽度）

做法：拿 `_L1.npz` 当生产 schema 模板（keys/cover_pts/nseg/m_ext/gm/lt/eps_lo 原样复制），
只把 `eps_hi` 换成候选标量 ⇒ 生产脚本 / `tier1_control_rerun.py --cache` 直接认。

用法
----
    python tier1_labels_segscalar.py --preview     # 只预览候选的 λ/α 结构，不写文件
    python tier1_labels_segscalar.py              # 写 4 个缓存（秒级）
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import aa_ssh_lyap_engine as eng          # noqa: E402（只用 ALPHA_G 常量）

# 与 tier1_labels_dual.py 全量运行产出的文件名一致
BASE = "tier1_labels_dual_nE2301_N18000_N296000_dEmin0.005_250c381a"
SEGS = os.path.join(HERE, BASE + "_segs.npz")
TMPL = os.path.join(HERE, BASE + "_L1.npz")   # 生产 schema 模板

CANDIDATES = ("nseg", "totw", "logtotw", "outer_w")
TAG = "seg"   # 输出缓存名的短标签


def gather_segments(segs_npz):
    """把扁平化的段列表按 owner 归并成 per-point 段列表（按 lo 升序）。"""
    lo = np.asarray(segs_npz["seg_lo"])
    hi = np.asarray(segs_npz["seg_hi"])
    own = np.asarray(segs_npz["seg_owner"], dtype=int)
    nkeys = int(segs_npz["nkeys"])
    per = [[] for _ in range(nkeys)]
    for a, b, i in zip(lo, hi, own):
        per[i].append((float(a), float(b)))
    for segs in per:
        segs.sort(key=lambda s: s[0])
    return per


def candidate_values(per):
    """返回 (dict[cand]=array(n), m_ext=array(n))；m_ext=0 的点候选全置 NaN（与 L1/L2 一致）。"""
    n = len(per)
    out = {c: np.full(n, np.nan) for c in CANDIDATES}
    mext = np.zeros(n, dtype=int)
    for i, segs in enumerate(per):
        if not segs:
            continue
        mext[i] = 1
        totw = sum(b - a for a, b in segs)
        out["nseg"][i] = float(len(segs))
        out["totw"][i] = float(totw)
        out["logtotw"][i] = float(np.log10(totw))
        out["outer_w"][i] = float(segs[-1][1] - segs[-1][0])
    return out, mext


def load_template():
    with np.load(TMPL) as t:
        keys = np.asarray(t["keys"])
        cover_pts = np.asarray(t["cover_pts"])
        nseg_col = np.asarray(t["nseg"])
        m_ext_t = np.asarray(t["m_ext"])
        gm = np.asarray(t["gm"])
        lt = np.asarray(t["lt"])
        eps_lo = np.asarray(t["eps_lo"])
        meta = {k: (t[k].item() if np.asarray(t[k]).ndim == 0 else np.asarray(t[k]).tolist())
                for k in t.files
                if k not in ("keys", "eps_hi", "eps_lo", "cover_pts", "nseg", "m_ext", "gm", "lt",
                             "label_tag", "definition")}
    return keys, cover_pts, nseg_col, m_ext_t, gm, lt, eps_lo, meta


def write_cache(path, keys, eps_hi, eps_lo, cover_pts, nseg, m_ext, gm, lt, meta, cand):
    np.savez(path, keys=keys, eps_hi=eps_hi, eps_lo=eps_lo,
             cover_pts=cover_pts, nseg=nseg, m_ext=m_ext, gm=gm, lt=lt,
             **meta, label_tag="segscalar_%s" % cand,
             definition="segment-structure scalar: %s" % cand)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="只预览 λ/α 结构，不写文件")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not (os.path.exists(SEGS) and os.path.exists(TMPL)):
        print("缺少输入：\n  %s\n  %s" % (SEGS, TMPL))
        print("请先跑 `python tier1_labels_dual.py` 生成这两个文件。")
        return 2

    per = gather_segments(np.load(SEGS))
    vals, mext = candidate_values(per)
    keys, cover_pts, nseg_col, m_ext_t, gm, lt, eps_lo, meta = load_template()

    # ★ 免费自检：m_ext 应逐点等于模板 m_ext；nseg 应在 m_ext=1 的点逐点等于模板 nseg
    #   （m_ext=0 的点：模板 nseg=0、我的候选 nseg=NaN，语义等价但数值不同，故只比 m_ext=1）
    mask_has = nseg_col > 0
    ok_mext = bool(np.array_equal(mext, m_ext_t))
    ok_nseg = bool(np.allclose(vals["nseg"][mask_has], nseg_col[mask_has].astype(float)))
    ok = ok_mext and ok_nseg
    print("=" * 100)
    print("tier1_labels_segscalar.py —— 分段结构标量（零 Lyapunov）")
    print("=" * 100)
    print("  模板：%s" % os.path.basename(TMPL))
    print("  段源：%s" % os.path.basename(SEGS))
    print("  自检 m_ext 逐点一致：%s；nseg(重建, m_ext=1) vs 模板：%s"
          % ("✅" if ok_mext else "❌", "✅" if ok_nseg else "❌"))
    if not ok:
        print("  ⚠️ 段重建与模板不一致，停止。")
        return 3

    lams = sorted(set(float(k[0]) for k in keys))
    alphas = sorted(set(float(k[1]) for k in keys))

    def idx(lam, alpha, phi):
        return keys.tolist().index([lam, alpha, phi])

    # ── 预览表（α=golden, φ=0）──────────────────────────────────────────
    print("\n  ── 预览（α=golden, φ=0）──")
    print("  %5s %8s %9s %10s %9s" % ("λ", "nseg", "totw", "logtotw", "outer_w"))
    for lam in lams:
        i = idx(lam, float(eng.ALPHA_G), 0.0)
        print("  %5.2f %8d %9.4f %10.3f %9.4f"
              % (lam, int(vals["nseg"][i]), vals["totw"][i], vals["logtotw"][i], vals["outer_w"][i]))

    # ── α 极差预览（φ=0，极差 = max−min over 5 个无理 α）────────────────
    print("\n  ── α 极差预览（φ=0；值越大 = 越带 α 信息）──")
    print("  %5s %8s %9s %10s %9s" % ("λ", "nseg", "totw", "logtotw", "outer_w"))
    for lam in lams:
        row = []
        for c in CANDIDATES:
            v = np.array([vals[c][idx(lam, a, 0.0)] for a in alphas])
            row.append(np.nanmax(v) - np.nanmin(v))
        print("  %5.2f %8.0f %9.4f %10.3f %9.4f" % (lam, row[0], row[1], row[2], row[3]))

    if args.preview:
        print("\n  （--preview：未写任何文件）")
        return 0

    # ── 写缓存 ──────────────────────────────────────────────────────────
    print("\n  ── 写缓存 ──")
    for cand in CANDIDATES:
        p = os.path.join(HERE, "tier1_labels_seg_%s_250c381a.npz" % cand)
        if os.path.exists(p) and not args.force:
            print("  ⚠️ 已存在 %s；加 --force 覆盖。" % os.path.basename(p))
            continue
        write_cache(p, keys, vals[cand], eps_lo, cover_pts, nseg_col, mext, gm, lt, meta, cand)
        print("  [写入] %s（eps_hi = %s）" % (os.path.basename(p), cand))

    print("\n  下一步（各约 3 min，跑完贴结果）：")
    for cand in CANDIDATES:
        print("    python data_creation/aa_ssh/tier1_control_rerun.py --nE 2301 "
              "--cache tier1_labels_seg_%s_250c381a.npz --tag seg_%s" % (cand, cand))
    return 0


if __name__ == "__main__":
    sys.exit(main())
