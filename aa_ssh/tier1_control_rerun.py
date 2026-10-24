#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tier1_control_rerun.py —— 用**指定标签缓存**重跑 Tier-1，并做三方并排（零改动生产脚本）

做法（**不修改任何生产文件**）
--------------------------
生产脚本 `tier1_mobility_edge_inference.py` 的输出路径是模块级全局量（`OUT_LOG` / `OUT_NPZ`），
标签缓存路径由模块级函数 `label_cache_path()` 决定。本驱动 import 它之后：
  * 改 `OUT_LOG` / `OUT_NPZ` ⇒ 结果落**新文件**；
  * `--cache` 时把 `T.label_cache_path` 换成一个**返回指定路径**的 lambda ⇒ 想用哪个标签就用哪个。
其余（特征 / 切分 / 模型 / 超参网格 / bootstrap / 随机种子）**一律不动**。

三方并排
--------
`--ref-coarse`（默认 = 生产粗标签 `tier1_results_nE121_prod.bak.npz`）
`--ref-fine`（默认 = A0 对照 `tier1_control_results_nE2301.npz`，存在才显示）
本次结果 ⇒ 三列并排，直接看出"换标签口径"动了多少。

用法
----
    # L1（政策 A：ε_c⁺(δE_min=0.005)）
    python tier1_control_rerun.py --nE 2301 --cache <...>_L1.npz --tag L1
    # L2（物理标签：Δ_win = 2ε_c⁻）
    python tier1_control_rerun.py --nE 2301 --cache <...>_L2.npz --tag L2
    # A0（判据不动、只钉 dE=0.001）—— 不指定 --cache
    python tier1_control_rerun.py --nE 2301 --tag A0
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SPLITS = ("S1", "S2", "S4", "S5")
SPLIT_NAME = {"S1": "S1 参数点", "S2": "S2 跨 L", "S4": "S4 跨 α", "S5": "S5 跨 φ"}
KEYS = ("R2_ml", "hp_med", "R2_B1", "dR2", "B4_mean_R2")


def _fmt(v):
    return "n/a" if v is None else "%+.4f" % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nE", type=int, default=2301)
    ap.add_argument("--N1", type=int, default=8000)
    ap.add_argument("--N2", type=int, default=96000)
    ap.add_argument("--min-run", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cache", default="",
                    help="标签缓存路径（相对本目录即可）；空 = 走生产默认命名")
    ap.add_argument("--tag", default="", help="输出文件名标签（默认 = nE 值）")
    ap.add_argument("--ref-coarse", default=os.path.join(HERE, "tier1_results_nE121_prod.bak.npz"))
    ap.add_argument("--ref-fine", default=os.path.join(HERE, "tier1_control_results_nE2301.npz"))
    args = ap.parse_args()

    tag = args.tag or ("nE%d" % args.nE)
    import tier1_mobility_edge_inference as T            # noqa: E402

    # ★ 只改输出路径与标签来源，其余一律不动
    T.OUT_LOG = os.path.join(HERE, "tier1_control_log_%s.txt" % tag)
    T.OUT_NPZ = os.path.join(HERE, "tier1_control_results_%s.npz" % tag)
    if args.cache:
        cpath = args.cache if os.path.isabs(args.cache) else os.path.join(HERE, args.cache)
        if not os.path.exists(cpath):
            print("缺少标签缓存：%s" % cpath)
            return 2
        T.label_cache_path = lambda *a, **k: cpath       # ★ 只换标签来源
    sys.argv = ["tier1_mobility_edge_inference.py",
                "--nE", str(args.nE), "--N1", str(args.N1), "--N2", str(args.N2),
                "--min-run", str(args.min_run), "--n-boot", str(args.n_boot),
                "--reuse-labels"]
    print("=" * 104)
    print("tier1_control_rerun.py —— 指定标签重跑（tag=%s，nE=%d）" % (tag, args.nE))
    print("  生产脚本：%s（未修改）" % os.path.basename(T.__file__))
    if args.cache:
        print("  标签缓存：%s" % os.path.basename(args.cache))
    print("  输出：%s / %s" % (os.path.basename(T.OUT_LOG), os.path.basename(T.OUT_NPZ)))
    print("=" * 104)
    rc = T.main()
    if rc:
        return rc

    # ── 三方并排 ────────────────────────────────────────────────────────
    cur = np.load(T.OUT_NPZ)
    coarse = np.load(args.ref_coarse) if os.path.exists(args.ref_coarse) else None
    fine = np.load(args.ref_fine) if os.path.exists(args.ref_fine) else None
    if coarse is None and fine is None:
        print("\n（两个参照 npz 都不存在，跳过并排）")
        return 0

    def g(z, k):
        return float(z[k]) if (z is not None and k in z.files) else None

    print("")
    print("=" * 104)
    print("【三方并排】粗标签(生产 nE=121) | A0(同定义 nE=2301) | 本次(%s)" % tag)
    print("=" * 104)
    print("  %10s %14s %14s %14s %14s" % ("切分", "量", "粗标签", "A0", "本次(%s)" % tag))
    for s in SPLITS:
        for k in KEYS + ("B2_primary_R2", "B2_all_R2"):
            kk = "%s_%s" % (s, k)
            print("  %10s %14s %14s %14s %14s"
                  % (SPLIT_NAME[s], k, _fmt(g(coarse, kk)), _fmt(g(fine, kk)),
                     _fmt(g(cur, kk))))
        print()

    # ── 预注册判决量 ────────────────────────────────────────────────────
    rows = [
        # (显示名, key, 阈值, 判「OK」的规则)
        ("V0 S1 自检 R2_ml", "S1_R2_ml", 0.90, "ge"),
        ("V1 B1@S2（触发=(a)死）", "S2_R2_B1", 0.95, "ge"),
        ("V2 ML@S2", "S2_R2_ml", 0.85, "ge"),
        ("V2 ML@S4", "S4_R2_ml", 0.85, "ge"),
        ("V2 谱中位@S2", "S2_hp_med", 0.85, "ge"),
        ("V2 谱中位@S4", "S4_hp_med", 0.85, "ge"),
        ("V3 单特征@S2（OK=不平庸）", "S2_B2_all_R2", 0.95, "lt"),
        ("V4 打乱@S1（OK=无效）", "S1_B4_mean_R2", 0.05, "le"),
        ("V5 ML@S2（OK=未判死）", "S2_R2_ml", 0.50, "ge"),
    ]
    print("  ── 预注册判决量（OK/NO 按该行阈值判定）──")
    for nm, kk, thr, mode in rows:
        cells = []
        for z in (coarse, fine, cur):
            v = g(z, kk)
            if v is None:
                cells.append("n/a")
            else:
                ok = (v >= thr) if mode == "ge" else ((v <= thr) if mode == "le" else (v < thr))
                cells.append("%s %+.4f" % ("OK" if ok else "NO", v))
        print("    %-32s 粗 %-12s A0 %-12s 本次 %s" % (nm, cells[0], cells[1], cells[2]))
    print("=" * 104)
    print("  （提醒：V2 要求 S2 **且** S4 都 ≥0.85；V1 的「OK」= 触发 = 代理模型框架 (α) 死。）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
